# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet), tools/extract_instance_prototypes.py.
"""Instance-token feature extraction for prototype clustering.

Extracts one ``hidden_dim`` token per annotated instance by forwarding an image batch through a feature extractor (the
RF-DETR ``Backbone`` by default) and mean-pooling the feature vectors inside each annotation box. The resulting
:class:`ExtractedTokens` payload is what :func:`rfdetr.prototypes.cluster.cluster_tokens` clusters into per-class
prototypes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import (
    ModelConfig,
    RFDETRLargeConfig,
    RFDETRMediumConfig,
    RFDETRNanoConfig,
    RFDETRSmallConfig,
    TrainConfig,
)
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms
from rfdetr.datasets.yolo import YoloDetection
from rfdetr.models.backbone import Joiner
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.lwdetr import build_model, build_model_from_config
from rfdetr.models.weights import load_pretrain_weights
from rfdetr.utilities.io import _safe_torch_load
from rfdetr.utilities.tensors import NestedTensor, make_collate_fn

__all__ = [
    "ExtractedTokens",
    "build_feature_extractor",
    "extract_instance_features",
    "main",
    "tokens_from_boxes",
]

_EXTRACT_VERSION = 1

# Console-script model choices: configs in the released RF-DETR detection family.
_MODEL_CONFIGS: dict[str, Callable[[], ModelConfig]] = {
    "rfdetr-nano": RFDETRNanoConfig,
    "rfdetr-small": RFDETRSmallConfig,
    "rfdetr-medium": RFDETRMediumConfig,
    "rfdetr-large": RFDETRLargeConfig,
}


def _split_scale(spatial_scale: float | tuple[float, float]) -> tuple[float, float]:
    """Split a spatial scale into an explicit ``(scale_y, scale_x)`` pair.

    Args:
        spatial_scale: A single uniform scale or a ``(scale_y, scale_x)`` tuple.

    Returns:
        ``(scale_y, scale_x)`` with both values as floats.

    Examples:
        >>> _split_scale(0.25)
        (0.25, 0.25)
        >>> _split_scale((0.5, 0.25))
        (0.5, 0.25)
    """
    if isinstance(spatial_scale, tuple):
        if len(spatial_scale) != 2:
            raise ValueError(f"spatial_scale tuple must have exactly 2 elements, got {len(spatial_scale)}")
        return float(spatial_scale[0]), float(spatial_scale[1])
    scale = float(spatial_scale)
    return scale, scale


def tokens_from_boxes(features: Tensor, boxes: Tensor, spatial_scale: float | tuple[float, float]) -> Tensor:
    """Mean-pool the feature vectors inside each annotation box into one token.

    Boxes are given in image coordinates (xyxy) and mapped into the feature grid
    by *spatial_scale* (feature units per image unit). The mapped rectangle is
    clamped into ``[0, H)`` / ``[0, W)`` with a minimum span of one cell, so boxes
    near or past the image border still produce a well-defined (if biased) token.

    Args:
        features: Single-channel spatial feature map of shape ``(C, H, W)``.
        boxes: ``(N, 4)`` bounding boxes in xyxy image coordinates.
        spatial_scale: Uniform scale or ``(scale_y, scale_x)`` feature-per-image ratio.

    Returns:
        Instance tokens of shape ``(N, C)``.

    Examples:
        >>> features = torch.arange(2 * 4 * 4).reshape(2, 4, 4).float()
        >>> boxes = torch.tensor([[0.0, 0.0, 16.0, 16.0]])
        >>> tokens_from_boxes(features, boxes, spatial_scale=0.25).shape
        torch.Size([1, 2])
        >>> tokens_from_boxes(features, boxes, spatial_scale=0.25)[0].tolist()
        [7.5, 23.5]
    """
    boxes = boxes.to(device=features.device)
    scale_y, scale_x = _split_scale(spatial_scale)
    h, w = features.shape[-2], features.shape[-1]
    y1 = torch.floor(boxes[:, 1] * scale_y).long().clamp(min=0, max=h - 1)
    x1 = torch.floor(boxes[:, 0] * scale_x).long().clamp(min=0, max=w - 1)
    y2 = torch.ceil(boxes[:, 3] * scale_y).long().clamp(min=1, max=h)
    x2 = torch.ceil(boxes[:, 2] * scale_x).long().clamp(min=1, max=w)
    y2 = torch.maximum(y2, y1 + 1)
    x2 = torch.maximum(x2, x1 + 1)

    rows = torch.arange(h, device=features.device).view(1, -1, 1)
    cols = torch.arange(w, device=features.device).view(1, 1, -1)
    in_box = (
        (rows >= y1[:, None, None])
        & (rows < y2[:, None, None])
        & (cols >= x1[:, None, None])
        & (cols < x2[:, None, None])
    )
    counts = in_box.float().sum(dim=(1, 2)).clamp(min=1)
    pooled = torch.einsum("nhw,chw->nc", in_box.float(), features)
    return pooled / counts[:, None]


def _normalise_features(output: Any, level_index: int) -> Tensor:
    """Normalise a feature-extractor output into a single batched feature map.

    Accepts the three output shapes produced by real and stub extractors:

    * a batched ``(B, C, H, W)`` tensor — returned unchanged;
    * a per-image ``list[Tensor]`` of ``(C, H, W)`` maps — stacked along a new batch dim;
    * a backbone-style ``(levels, cross_attn_levels)`` tuple where ``levels`` is a
      list of :class:`~rfdetr.utilities.tensors.NestedTensor` — the
      ``level_index``-th level's padded tensor is returned.

    Args:
        output: The extractor's forward output.
        level_index: Index into ``levels`` when *output* is backbone-style.

    Returns:
        A batched feature map of shape ``(B, C, H, W)``.

    Raises:
        TypeError: If *output* has an unrecognised structure.
    """
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and output:
        output = output[0]
    if isinstance(output, list):
        if not output:
            raise ValueError("feature extractor returned no feature maps")
        first = output[0]
        if isinstance(first, NestedTensor):
            return cast(Tensor, output[level_index].tensors)
        if isinstance(first, torch.Tensor) and first.dim() == 3:
            return torch.stack(list(output))
        raise TypeError(
            f"unsupported feature extractor output: expected tensors or NestedTensors, got {type(first).__name__}"
        )
    raise TypeError(f"unsupported feature extractor output type: {type(output).__name__}")


def _per_sample_size(mask: Tensor | None, index: int, fallback: tuple[int, int]) -> tuple[int, int]:
    """Return the real ``(height, width)`` of sample *index* given a padding mask.

    The NestedTensor mask marks the padded canvas; the real image is the smallest
    rectangle covering all ``True`` cells. When *mask* is ``None`` the batch-level
    *fallback* size is used.

    Args:
        mask: Padding mask of shape ``(B, H, W)``, or ``None``.
        index: Sample index within the batch.
        fallback: Padded ``(height, width)`` used when the mask is absent.

    Returns:
        The per-sample real ``(height, width)`` as ints.
    """
    if mask is None:
        return fallback
    valid = mask[index]
    rows = valid.any(dim=1).nonzero()
    cols = valid.any(dim=0).nonzero()
    height = int(rows.max()) + 1 if rows.numel() else fallback[0]
    width = int(cols.max()) + 1 if cols.numel() else fallback[1]
    return height, width


def _coerce_image_id(raw: Any, fallback: int) -> int:
    """Coerce a target's ``image_id`` into a plain int.

    Datasets store ``image_id`` as either an int or a length-1 tensor; targets that
    omit it fall back to a caller-supplied sequential index.

    Args:
        raw: The ``image_id`` from a dataset target.
        fallback: Index used when *raw* is ``None`` or an empty tensor.

    Returns:
        The integer image id.
    """
    if raw is None:
        return fallback
    if isinstance(raw, torch.Tensor):
        flat = raw.reshape(-1)
        return int(flat[0]) if flat.numel() else fallback
    return int(raw)


def _remap_labels(labels: Tensor) -> Tensor:
    """Remap arbitrary integer labels onto a contiguous ``[0, num_classes)`` range.

    Dataset targets may carry sparse or 1-based category ids (e.g. COCO category
    ids start at 1), while prototype clustering requires a contiguous range. Each
    distinct label is mapped to its rank in sorted order, so the smallest label
    becomes class 0 and a subset of a larger taxonomy collapses onto ``[0, C)``.

    Args:
        labels: Integer labels of shape ``(N,)``.

    Returns:
        Labels remapped into ``[0, num_classes)`` in sorted-unique order.

    Examples:
        >>> _remap_labels(torch.tensor([5, 1, 5, 3]))
        tensor([2, 0, 2, 1])
        >>> _remap_labels(torch.empty(0, dtype=torch.long)).shape
        torch.Size([0])
    """
    if labels.numel() == 0:
        return labels
    unique_labels = torch.unique(labels)
    return torch.searchsorted(unique_labels, labels)


@dataclass
class ExtractedTokens:
    """Per-instance feature tokens ready for prototype clustering.

    Args:
        tokens: Token embeddings of shape ``(N, embed_dim)``.
        labels: Integer class label per token, of shape ``(N,)``.
        class_names: Optional per-class names; populated by the clustering step.
        image_ids: Optional source image id per token, of length ``N``.
    """

    tokens: Tensor
    labels: Tensor
    class_names: list[str] | None = None
    image_ids: list[int] | None = None

    def save(self, path: str | Path) -> None:
        """Serialize the tokens to *path* via ``torch.save``.

        Args:
            path: Destination file path; parent directories are created if missing.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _EXTRACT_VERSION,
            "tokens": self.tokens,
            "labels": self.labels,
            "class_names": self.class_names,
            "image_ids": self.image_ids,
        }
        torch.save(payload, path)

    @classmethod
    def from_file(cls, path: str | Path, *, trust: bool = False) -> ExtractedTokens:
        """Load tokens previously written by :meth:`save`.

        The payload is loaded through :func:`rfdetr.utilities.io._safe_torch_load`.

        Args:
            path: Path to the serialized tokens.
            trust: Forwarded to ``_safe_torch_load`` as its ``trust`` argument.

        Returns:
            An :class:`ExtractedTokens` instance restored from the file.
        """
        payload = _safe_torch_load(path, trust=trust)
        return cls(
            tokens=payload["tokens"],
            labels=payload["labels"],
            class_names=payload.get("class_names"),
            image_ids=payload.get("image_ids"),
        )


def extract_instance_features(
    feature_extractor: Callable[[NestedTensor], Any],
    dataloader: Iterable[Any],
    device: torch.device,
    level_index: int = 0,
) -> ExtractedTokens:
    """Extract one mean-pooled token per annotated instance from a dataloader.

    Each batch must collate into ``(images, *targets)`` where ``images`` is a
    :class:`~rfdetr.utilities.tensors.NestedTensor` (as produced by
    :func:`rfdetr.utilities.tensors.make_collate_fn`) and every target carries
    ``boxes`` (xyxy image coordinates) and integer ``labels``. The feature map is
    obtained by forwarding ``images`` through *feature_extractor* and picking the
    ``level_index``-th level; the per-sample spatial scale is derived from the
    feature and (padding-corrected) image sizes. Labels are remapped onto a
    contiguous ``[0, num_classes)`` range via :func:`_remap_labels` so that
    dataset-specific category ids (e.g. 1-based COCO ids) cluster cleanly.

    Args:
        feature_extractor: Callable mapping a NestedTensor image batch to a feature
            output compatible with :func:`_normalise_features`.
        dataloader: Iterable of ``(NestedTensor, *targets)`` batches.
        device: Device onto which images and features are moved.
        level_index: Feature level to extract from multi-level extractors.

    Returns:
        :class:`ExtractedTokens` with one row per annotated instance, or empty
        tensors when no instances were found.
    """
    all_tokens: list[Tensor] = []
    all_labels: list[Tensor] = []
    all_image_ids: list[int] = []
    sample_index = 0
    for batch in dataloader:
        images_nt, *rest = batch
        if len(rest) == 1 and isinstance(rest[0], (tuple, list)):
            rest = list(rest[0])
        targets: list[dict[str, Any]] = list(rest)
        images = images_nt.tensors.to(device)
        features = _normalise_features(feature_extractor(images_nt), level_index).to(device).float()
        if features.dim() == 3:
            features = features.unsqueeze(0)
        mask = images_nt.mask
        for i, target in enumerate(targets):
            boxes = target["boxes"].to(device).float()
            labels = target["labels"].to(device).long()
            if boxes.numel() == 0:
                sample_index += 1
                continue
            real_h, real_w = _per_sample_size(mask, i, (images.shape[-2], images.shape[-1]))
            scale_y = features.shape[-2] / real_h
            scale_x = features.shape[-1] / real_w
            tokens = tokens_from_boxes(features[i], boxes, (scale_y, scale_x))
            all_tokens.append(tokens)
            all_labels.append(labels)
            image_id = _coerce_image_id(target.get("image_id"), sample_index)
            all_image_ids.extend([image_id] * len(boxes))
            sample_index += 1

    if all_tokens:
        tokens = torch.cat(all_tokens)
        labels = _remap_labels(torch.cat(all_labels))
    else:
        tokens = torch.empty(0, 0)
        labels = torch.empty(0, dtype=torch.long)
    return ExtractedTokens(tokens=tokens, labels=labels, class_names=None, image_ids=all_image_ids or None)


def build_feature_extractor(config: ModelConfig, *, pretrained: bool = True) -> Backbone:
    """Build the RF-DETR backbone (DinoV2 encoder + projector) for a model config.

    The returned :class:`~rfdetr.models.backbone.backbone.Backbone` produces
    feature maps in the projector's ``hidden_dim`` space — the same space decoder
    queries live in, so its tokens can feed :func:`tokens_from_boxes` directly.

    Args:
        config: Model architecture config, e.g. ``RFDETRSmallConfig()``.
        pretrained: If ``True``, build the full model and load its pretrained
            checkpoint weights into the backbone. If ``False``, return a
            randomly-initialised backbone without touching the network.

    Returns:
        The ``Backbone`` (``Joiner[0]``), whose forward takes a NestedTensor and
        returns ``(levels, cross_attn_levels)``.
    """
    if pretrained:
        model = build_model_from_config(config)
        if config.pretrain_weights is not None:
            load_pretrain_weights(model, config)
        return cast(Backbone, model.backbone[0])
    ns = _namespace_from_configs(config, TrainConfig(dataset_dir=".", output_dir="."))
    ns.backbone_only = True
    ns.pretrain_weights = None
    built = build_model(ns)
    joiner = built[0] if isinstance(built, tuple) else built.backbone
    return cast(Backbone, cast(Joiner, joiner)[0])


def _build_dataset(args: argparse.Namespace, config: ModelConfig) -> Dataset[Any]:
    """Construct a dataset from CLI arguments.

    Args:
        args: Parsed CLI namespace (``dataset_format``, ``images``, ``annotations``).
        config: Model config used for the transform resolution.

    Returns:
        A dataset yielding ``(image, target)`` pairs.

    Raises:
        ValueError: If the requested ``dataset_format`` is unsupported or missing
            the annotation file it requires.
    """
    resolution = config.resolution
    transforms = make_coco_transforms("val", resolution, patch_size=config.patch_size, num_windows=config.num_windows)
    if args.dataset_format == "coco":
        if args.annotations is None:
            raise ValueError("--annotations (COCO JSON file) is required for coco format")
        return cast(
            Dataset[Any], CocoDetection(img_folder=args.images, ann_file=args.annotations, transforms=transforms)
        )
    if args.dataset_format == "yolo":
        if args.annotations is None:
            raise ValueError("--annotations (data.yaml file) is required for yolo format")
        return cast(
            Dataset[Any],
            YoloDetection(
                img_folder=args.images,
                lb_folder=args.images,
                data_file=args.annotations,
                transforms=transforms,
            ),
        )
    raise ValueError(f"unsupported --dataset-format: {args.dataset_format}")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for ``rfdetr-prototypes-extract``.

    Builds a feature extractor, iterates the dataset in batches, and writes an
    :class:`ExtractedTokens` payload to ``--out`` for later clustering.

    Args:
        argv: CLI arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description="Extract per-instance feature tokens for prototype clustering.")
    parser.add_argument("--dataset-format", choices=["coco", "yolo"], default="coco")
    parser.add_argument("--images", required=True, help="Directory containing the dataset images.")
    parser.add_argument("--annotations", default=None, help="COCO JSON annotation file or YOLO data.yaml.")
    parser.add_argument(
        "--model",
        default="rfdetr-small",
        choices=sorted(_MODEL_CONFIGS),
        help="RF-DETR model variant whose backbone is used for extraction.",
    )
    parser.add_argument("--feature-level", type=int, default=0, help="Backbone feature level to extract tokens from.")
    parser.add_argument("--out", default="extracted_tokens.pkl", help="Output *.pkl path for the extracted tokens.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-pretrained", action="store_true", help="Use a random-init backbone and touch no network.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)

    config = _MODEL_CONFIGS[args.model]()
    feature_extractor = build_feature_extractor(config, pretrained=not args.no_pretrained)
    feature_extractor.eval()

    dataset = _build_dataset(args, config)
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=make_collate_fn(block_size=config.patch_size * config.num_windows),
    )
    with torch.no_grad():
        result = extract_instance_features(feature_extractor, loader, torch.device(args.device), args.feature_level)
    result.save(args.out)
    print(f"Saved {result.tokens.shape[0]} instance tokens to {args.out}.")
