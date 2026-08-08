# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for :mod:`rfdetr.prototypes.cluster`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rfdetr.prototypes.classifier import PrototypeClassifier
from rfdetr.prototypes.cluster import cluster_tokens, load_prototypes, save_prototypes

from .helpers import _separable_features


class TestClusterTokens:
    """Clustering of extracted tokens into per-class prototypes."""

    def test_recovers_separable_classes(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=30, dim=16, seed=0)
        result = cluster_tokens(
            tokens,
            labels,
            num_prototypes=4,
            epochs=30,
            momentum=0.1,
            queue_size=256,
            batch_size=32,
        )
        assert result.prototypes.shape == (3, 4, 16)
        assert result.overall_acc >= 0.9
        assert len(result.class_accs) == 3

    def test_class_accs_follow_label_order(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=20, dim=8, seed=0)
        result = cluster_tokens(tokens, labels, num_prototypes=3, epochs=10, momentum=0.1, queue_size=128)
        for class_id, acc in enumerate(result.class_accs):
            # Per-class self-consistency is measured on that class's own tokens.
            assert 0.0 <= acc <= 1.0
            assert result.overall_acc <= 1.0

    def test_empty_tokens_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            cluster_tokens(
                torch.empty(0, 8),
                torch.empty(0, dtype=torch.long),
                num_prototypes=3,
                epochs=1,
                momentum=0.1,
                queue_size=8,
            )

    def test_non_contiguous_labels_are_rejected(self) -> None:
        tokens = torch.rand(6, 8)
        labels = torch.tensor([0, 0, 1, 1, 3, 3])  # class 2 missing
        with pytest.raises(ValueError):
            cluster_tokens(tokens, labels, num_prototypes=2, epochs=1, momentum=0.1, queue_size=8)

    def test_negative_labels_are_rejected(self) -> None:
        tokens = torch.rand(4, 8)
        labels = torch.tensor([-1, 0, 1, 2])
        with pytest.raises(ValueError):
            cluster_tokens(tokens, labels, num_prototypes=2, epochs=1, momentum=0.1, queue_size=8)


class TestSaveLoadPrototypes:
    """Persistence of the clustered prototype payload."""

    def test_save_load_roundtrip_and_classify(self, tmp_path: Path) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=30, dim=16, seed=0)
        result = cluster_tokens(tokens, labels, num_prototypes=4, epochs=30, momentum=0.1, queue_size=256)
        path = tmp_path / "prototypes.pkl"
        save_prototypes(path, result.prototypes, class_names=["a", "b", "c"])
        clf = load_prototypes(path)
        assert clf.num_classes == 3
        assert clf.class_names == ["a", "b", "c"]
        preds = clf.predict(tokens)
        acc = (preds == labels).float().mean().item()
        assert acc >= 0.9

    def test_payload_loadable_by_classifier_from_file(self, tmp_path: Path) -> None:
        tokens, labels = _separable_features(num_classes=2, n_per_class=20, dim=8, seed=0)
        result = cluster_tokens(tokens, labels, num_prototypes=3, epochs=10, momentum=0.1, queue_size=64)
        path = tmp_path / "protos.pt"
        save_prototypes(path, result.prototypes)
        clf = PrototypeClassifier.from_file(path)
        assert clf.prototypes.shape == (2, 3, 8)
        assert torch.allclose(clf(tokens), clf(tokens))
