# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet), tools/run_sinkhorn_cluster.py.
"""Offline clustering of extracted instance tokens into per-class prototypes.

Consumes the :class:`rfdetr.prototypes.extract.ExtractedTokens` payload written by
``rfdetr-prototypes-extract`` and runs :class:`rfdetr.prototypes.learner.PrototypeLearner`
over it for a number of epochs, then reports per-class self-consistency and saves a
prototype payload loadable by :class:`rfdetr.prototypes.classifier.PrototypeClassifier`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from rfdetr.prototypes.classifier import PrototypeClassifier
from rfdetr.prototypes.extract import ExtractedTokens
from rfdetr.prototypes.learner import PrototypeLearner

__all__ = ["ClusterResult", "cluster_tokens", "load_prototypes", "main", "save_prototypes"]

_PROTOTYPE_FILE_VERSION = 1


@dataclass
class ClusterResult:
    """Per-class prototypes plus a self-consistency report.

    Args:
        prototypes: Prototype tensor of shape ``(num_classes, num_prototypes, embed_dim)``.
        class_names: Optional class names, one per prototype row.
        overall_acc: Fraction of tokens whose predicted label matches the ground truth.
        class_accs: Per-class overall-accuracy equivalent, ordered by label index.
    """

    prototypes: Tensor
    class_names: list[str] | None = None
    overall_acc: float = 0.0
    class_accs: list[float] = field(default_factory=list)


def _validate_labels(labels: Tensor) -> int:
    """Validate that labels form a contiguous ``[0, num_classes)`` range.

    Args:
        labels: Integer labels of shape ``(N,)``.

    Returns:
        ``num_classes``, i.e. ``labels.max() + 1``.

    Raises:
        ValueError: If *labels* is empty, negative, or skips an intermediate class.
    """
    if labels.numel() == 0:
        raise ValueError("labels must be non-empty")
    if labels.min().item() < 0:
        raise ValueError("labels must be non-negative")
    num_classes = int(labels.max().item()) + 1
    present = torch.sort(torch.unique(labels)).values
    if not torch.equal(present, torch.arange(num_classes, device=labels.device)):
        raise ValueError("labels must form a contiguous 0..num_classes-1 range")
    return num_classes


def cluster_tokens(
    tokens: Tensor,
    labels: Tensor,
    *,
    num_prototypes: int,
    epochs: int,
    momentum: float,
    queue_size: int,
    batch_size: int = 512,
    iterations: int = 5,
    epsilon: float = 1e-2,
    normalize: bool = True,
    seed: int = 1,
    class_names: list[str] | None = None,
    device: torch.device | None = None,
) -> ClusterResult:
    """Cluster extracted instance tokens into per-class prototypes.

    Runs :class:`PrototypeLearner` over shuffled ``(token, label)`` batches for
    ``epochs`` epochs, then measures self-consistency by predicting the training
    tokens and comparing against their labels (mirroring ReSet's
    ``run_sinkhorn_cluster.py`` evaluation).

    Args:
        tokens: Token embeddings of shape ``(N, embed_dim)``.
        labels: Integer class label per token, of shape ``(N,)``. Must be a
            contiguous ``[0, num_classes)`` range.
        num_prototypes: Number of prototypes kept per class.
        epochs: Number of passes over the token set.
        momentum: EMA momentum for the learner.
        queue_size: Capacity of the learner's rolling replay queue.
        batch_size: Tokens per learner update.
        iterations: Sinkhorn iterations per update.
        epsilon: Entropic regularisation for the Sinkhorn assignment.
        normalize: If ``True``, L2-normalise tokens before assignment.
        seed: RNG seed for the shuffle and the learner.
        class_names: Optional class names, one per label index.
        device: Device to run the learner on; defaults to ``tokens.device``.

    Returns:
        A :class:`ClusterResult` with the learned prototypes and accuracy report.

    Raises:
        ValueError: If *tokens* is empty or *labels* is malformed.
    """
    if tokens.numel() == 0:
        raise ValueError("tokens must be non-empty")
    if tokens.dim() != 2:
        raise ValueError(f"expected 2D tokens of shape (N, embed_dim), got {tuple(tokens.shape)}")
    num_classes = _validate_labels(labels)
    if class_names is not None and len(class_names) != num_classes:
        raise ValueError(f"expected {num_classes} class names, got {len(class_names)}")
    device = device or tokens.device

    learner = PrototypeLearner(
        num_classes=num_classes,
        num_prototypes=num_prototypes,
        embed_dim=tokens.shape[1],
        queue_size=queue_size,
        momentum=momentum,
        iterations=iterations,
        epsilon=epsilon,
        normalize=normalize,
        seed=seed,
    ).to(device)

    dataset = TensorDataset(tokens, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for batch_tokens, batch_labels in loader:
            learner.update(batch_tokens.to(device), batch_labels.to(device))

    with torch.no_grad():
        pred_parts: list[Tensor] = []
        for chunk in torch.split(tokens, batch_size):
            pred = learner.predict(chunk.to(device))
            pred_parts.append(cast(Tensor, pred).cpu())
    pred_labels = torch.cat(pred_parts)
    match = pred_labels == labels

    class_accs: list[float] = []
    for class_id in range(num_classes):
        class_mask = labels == class_id
        class_accs.append(float(match[class_mask].float().mean().item()) if class_mask.any() else 0.0)
    overall_acc = float(match.float().mean().item())

    return ClusterResult(
        prototypes=learner.prototypes.detach().view(num_classes, num_prototypes, tokens.shape[1]),
        class_names=class_names,
        overall_acc=overall_acc,
        class_accs=class_accs,
    )


def save_prototypes(
    path: str | Path,
    prototypes: Tensor,
    *,
    class_names: list[str] | None = None,
    log_scale: float = 1.0,
    background_logit: float | None = None,
) -> None:
    """Serialize a prototype tensor into a classifier-loadable payload.

    The written payload matches the schema of
    :meth:`rfdetr.prototypes.classifier.PrototypeClassifier.save`, so it can be
    loaded with either :func:`load_prototypes` or
    :class:`PrototypeClassifier`'s ``from_file``.

    Args:
        path: Destination file path; parent directories are created if missing.
        prototypes: Prototype tensor of shape ``(num_classes, num_prototypes, embed_dim)``.
        class_names: Optional class names, one per prototype row.
        log_scale: Scoring scale recorded for the loaded classifier.
        background_logit: Optional fixed background logit recorded for the loaded classifier.

    Raises:
        ValueError: If ``prototypes`` is not three-dimensional.
    """
    if prototypes.dim() != 3:
        raise ValueError(
            f"expected prototypes of shape (num_classes, num_prototypes, embed_dim), got {tuple(prototypes.shape)}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": _PROTOTYPE_FILE_VERSION,
        "prototypes": prototypes.detach().cpu(),
        "class_names": class_names,
        "num_prototypes": prototypes.shape[1],
        "embed_dim": prototypes.shape[2],
        "log_scale": log_scale,
        "normalize": True,
        "background_logit": background_logit,
    }
    torch.save(payload, path)


def load_prototypes(path: str | Path, *, trust: bool = False) -> PrototypeClassifier:
    """Load a prototype payload written by :func:`save_prototypes` as a classifier.

    Args:
        path: Path to the serialized prototype payload.
        trust: Forwarded to :func:`rfdetr.utilities.io._safe_torch_load`; set ``True``
            only for payloads you explicitly trust.

    Returns:
        A :class:`PrototypeClassifier` scoring with the saved prototypes.
    """
    return PrototypeClassifier.from_file(path, trust=trust)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for ``rfdetr-prototypes-cluster``.

    Loads an :class:`ExtractedTokens` payload, clusters it into per-class
    prototypes, prints per-class self-consistency, and saves a classifier-loadable
    prototype payload.

    Args:
        argv: CLI arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description="Cluster extracted instance tokens into per-class prototypes.")
    parser.add_argument(
        "--input", required=True, help="Path to an extracted-tokens *.pkl from rfdetr-prototypes-extract."
    )
    parser.add_argument("--num-prototypes", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--momentum", type=float, default=0.002)
    parser.add_argument("--queue-size", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out",
        default=None,
        help="Output *.pkl path; defaults to '<input stem>.p{num_prototypes}.sk.pkl'.",
    )
    args = parser.parse_args(argv)

    data = ExtractedTokens.from_file(args.input)
    result = cluster_tokens(
        data.tokens,
        data.labels,
        num_prototypes=args.num_prototypes,
        epochs=args.epochs,
        momentum=args.momentum,
        queue_size=args.queue_size,
        batch_size=args.batch_size,
        seed=args.seed,
        device=torch.device(args.device),
    )

    class_names = data.class_names or [f"class_{i}" for i in range(result.prototypes.shape[0])]
    out_path = args.out or f"{Path(args.input).stem}.p{args.num_prototypes}.sk.pkl"
    save_prototypes(out_path, result.prototypes, class_names=class_names)

    for class_id, (name, acc) in enumerate(zip(class_names, result.class_accs)):
        print(f"- {name} = {acc:.04f}")
    print(f"Overall acc = {result.overall_acc:.04f}")
    print(f"Saved prototypes for {result.prototypes.shape[0]} classes to {out_path}.")
