# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for :mod:`rfdetr.prototypes.extract`."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from rfdetr.prototypes.extract import (
    ExtractedTokens,
    _normalise_features,
    extract_instance_features,
    tokens_from_boxes,
)
from rfdetr.utilities.tensors import NestedTensor, make_collate_fn

from .helpers import _StubFeatureExtractor, _SyntheticDataset


def _reference_pool(features: Tensor, y1: int, x1: int, y2: int, x2: int) -> Tensor:
    """Mean-pool a rectangular feature region by explicit slicing.

    Reference implementation for :func:`tokens_from_boxes`. Callers map
    image-coordinate boxes into integer feature-grid coordinates first, so this
    helper only exercises the averaging itself.

    Args:
        features: Feature map of shape ``(C, H, W)``.
        y1: First row (inclusive).
        x1: First column (inclusive).
        y2: Last row (exclusive).
        x2: Last column (exclusive).

    Returns:
        The channel-wise mean of the region, of shape ``(C,)``.

    Examples:
        >>> feats = torch.arange(18).reshape(2, 3, 3).float()
        >>> _reference_pool(feats, 0, 0, 2, 2).tolist()
        [2.0, 11.0]
    """
    return features[:, y1:y2, x1:x2].mean(dim=(1, 2))


class TestTokensFromBoxes:
    """Pure pooling of per-instance feature tokens."""

    def test_full_image_box_equals_feature_mean(self) -> None:
        features = torch.rand(2, 4, 4)
        boxes = torch.tensor([[0.0, 0.0, 16.0, 16.0]])
        token = tokens_from_boxes(features, boxes, spatial_scale=0.25)[0]
        assert torch.allclose(token, features.mean(dim=(1, 2)), atol=1e-6)

    def test_top_left_quadrant_matches_reference(self) -> None:
        features = torch.rand(2, 4, 4)
        boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0]])
        token = tokens_from_boxes(features, boxes, spatial_scale=0.25)[0]
        assert torch.allclose(token, _reference_pool(features, 0, 0, 2, 2), atol=1e-6)

    def test_box_overflowing_grid_is_clamped(self) -> None:
        features = torch.rand(2, 4, 4)
        # Box extends past the bottom-right edge; it maps onto the last feature cell.
        boxes = torch.tensor([[12.0, 12.0, 24.0, 24.0]])
        token = tokens_from_boxes(features, boxes, spatial_scale=0.25)[0]
        assert torch.allclose(token, _reference_pool(features, 3, 3, 4, 4), atol=1e-6)

    def test_axis_specific_scale_matches_uniform(self) -> None:
        features = torch.rand(2, 4, 4)
        boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0]])
        uniform = tokens_from_boxes(features, boxes, spatial_scale=0.25)[0]
        axis = tokens_from_boxes(features, boxes, spatial_scale=(0.25, 0.25))[0]
        assert torch.allclose(uniform, axis, atol=1e-6)
        assert torch.allclose(axis, _reference_pool(features, 0, 0, 2, 2), atol=1e-6)

    def test_multiple_boxes_shape(self) -> None:
        features = torch.rand(3, 4, 4)
        boxes = torch.tensor([[0.0, 0.0, 16.0, 16.0], [0.0, 0.0, 8.0, 8.0]])
        tokens = tokens_from_boxes(features, boxes, spatial_scale=0.25)
        assert tokens.shape == (2, 3)

    def test_box_fully_outside_image_is_finite(self) -> None:
        features = torch.rand(3, 4, 4)
        boxes = torch.tensor([[100.0, 100.0, 120.0, 120.0]])
        token = tokens_from_boxes(features, boxes, spatial_scale=0.25)[0]
        assert torch.isfinite(token).all()


class TestNormaliseFeatures:
    """Normalisation of extractor outputs into a single batched feature map."""

    def test_plain_tensor_passthrough(self) -> None:
        feats = torch.rand(2, 4, 4)
        assert torch.equal(_normalise_features(feats, 0), feats)

    def test_backbone_tuple_uses_level_index(self) -> None:
        levels = [NestedTensor(torch.rand(2, 4, 4), None) for _ in range(4)]
        got = _normalise_features((levels, None), 2)
        assert got.shape == (2, 4, 4)
        assert torch.equal(got, levels[2].tensors)

    def test_per_image_list_is_stacked(self) -> None:
        maps = [torch.rand(3, 4, 4) for _ in range(2)]
        got = _normalise_features(maps, 0)
        assert got.shape == (2, 3, 4, 4)
        assert torch.equal(got[0], maps[0])


class TestExtractInstanceFeatures:
    """End-to-end extraction through a dataloader."""

    def test_tokens_equal_image_mean_colour(self) -> None:
        dataset = _SyntheticDataset(n_images=4, num_classes=3, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())
        stub = _StubFeatureExtractor(scale=0.5)
        result = extract_instance_features(lambda nt: stub(nt.tensors), loader, torch.device("cpu"))
        assert result.tokens.shape == (4, 3)
        for i, (img, _) in enumerate(dataset):
            assert torch.allclose(result.tokens[i], img.mean(dim=(1, 2)), atol=1e-5)

    def test_labels_are_recorded_per_instance(self) -> None:
        dataset = _SyntheticDataset(n_images=4, num_classes=3, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())
        stub = _StubFeatureExtractor(scale=0.5)
        result = extract_instance_features(lambda nt: stub(nt.tensors), loader, torch.device("cpu"))
        assert result.labels.tolist() == [0, 1, 2, 0]

    def test_ones_based_labels_are_remapped_to_contiguous_range(self) -> None:
        # COCO category ids are 1-based; clustering needs a contiguous [0, C) range.
        class _OneBasedDataset(_SyntheticDataset):
            def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
                img, target = super().__getitem__(index)
                target["labels"] = target["labels"] + 1
                return img, target

        dataset = _OneBasedDataset(n_images=3, num_classes=2, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())
        stub = _StubFeatureExtractor(scale=0.5)
        result = extract_instance_features(lambda nt: stub(nt.tensors), loader, torch.device("cpu"))
        assert result.labels.tolist() == [0, 1, 0]

    def test_sparse_labels_are_remapped_to_contiguous_range(self) -> None:
        # Category ids 10 and 30 (e.g. a subset of a larger taxonomy) -> 0 and 1.
        class _SparseLabelDataset(_SyntheticDataset):
            def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
                img, target = super().__getitem__(index)
                target["labels"] = target["labels"] + torch.tensor([10, 20])[index]
                return img, target

        dataset = _SparseLabelDataset(n_images=2, num_classes=2, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())
        stub = _StubFeatureExtractor(scale=0.5)
        result = extract_instance_features(lambda nt: stub(nt.tensors), loader, torch.device("cpu"))
        assert result.labels.tolist() == [0, 1]

    def test_image_ids_fall_back_to_sequential_index(self) -> None:
        dataset = _SyntheticDataset(n_images=4, num_classes=3, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())
        stub = _StubFeatureExtractor(scale=0.5)
        result = extract_instance_features(lambda nt: stub(nt.tensors), loader, torch.device("cpu"))
        assert result.image_ids == [0, 1, 2, 3]

    def test_backbone_style_extractor(self) -> None:
        # A wrapper mimicking the Backbone forward contract: (levels, masks) tuple.
        dataset = _SyntheticDataset(n_images=2, num_classes=2, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())

        def backbone_style(nt: NestedTensor) -> tuple[list[NestedTensor], None]:
            stub = _StubFeatureExtractor(scale=0.5)
            levels = [NestedTensor(torch.stack(stub(nt.tensors)), None)]
            return levels, None

        result = extract_instance_features(backbone_style, loader, torch.device("cpu"), level_index=0)
        assert result.tokens.shape == (2, 3)
        for i, (img, _) in enumerate(dataset):
            assert torch.allclose(result.tokens[i], img.mean(dim=(1, 2)), atol=1e-5)

    def test_empty_boxes_are_skipped(self) -> None:
        class _SparseDataset(_SyntheticDataset):
            def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
                img, target = super().__getitem__(index)
                if index == 1:
                    target["boxes"] = torch.empty(0, 4)
                    target["labels"] = torch.empty(0, dtype=torch.long)
                return img, target

        dataset = _SparseDataset(n_images=3, num_classes=2, img_size=32, seed=0)
        loader = DataLoader(dataset, batch_size=2, collate_fn=make_collate_fn())
        stub = _StubFeatureExtractor(scale=0.5)
        result = extract_instance_features(lambda nt: stub(nt.tensors), loader, torch.device("cpu"))
        assert result.tokens.shape == (2, 3)
        assert result.labels.tolist() == [0, 0]
        assert result.image_ids == [0, 2]


class TestExtractedTokensSerialization:
    """save/from_file round-trips."""

    def test_roundtrip(self, tmp_path: Path) -> None:
        tokens = torch.rand(5, 8)
        labels = torch.tensor([0, 1, 0, 1, 0])
        original = ExtractedTokens(tokens=tokens, labels=labels, image_ids=[3, 4, 5, 6, 7])
        path = tmp_path / "extracted.pkl"
        original.save(path)
        loaded = ExtractedTokens.from_file(path)
        assert torch.allclose(loaded.tokens, tokens)
        assert torch.equal(loaded.labels, labels)
        assert loaded.image_ids == [3, 4, 5, 6, 7]
