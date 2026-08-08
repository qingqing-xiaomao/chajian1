# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for :class:`rfdetr.prototypes.classifier.PrototypeClassifier`."""

from __future__ import annotations

import pytest
import torch

from rfdetr.prototypes.classifier import PrototypeClassifier
from rfdetr.prototypes.learner import PrototypeLearner

from .helpers import _separable_features


def _unit_prototypes() -> PrototypeClassifier:
    """Build a 2-class classifier with explicit one-hot prototypes.

    Examples:
        >>> clf = _unit_prototypes()
        >>> clf.num_classes
        2
        >>> clf.prototypes.shape
        torch.Size([2, 1, 4])
    """
    clf = PrototypeClassifier(embed_dim=4, num_classes=0, num_prototypes=1)
    clf.prototypes = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]])
    return clf


class TestForward:
    """Logit computation and output shapes."""

    def test_output_shape_matches_leading_dims(self) -> None:
        clf = PrototypeClassifier(embed_dim=8, num_classes=3, num_prototypes=4)
        x = torch.rand(2, 5, 8)
        assert clf(x).shape == (2, 5, 3)

    def test_single_query_one_prototype_is_scaled_cosine(self) -> None:
        clf = PrototypeClassifier(embed_dim=4, num_classes=0, num_prototypes=1, log_scale=5.0)
        clf.prototypes = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]])
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        logits = clf(x)
        assert logits.shape == (1, 2)
        assert torch.isclose(logits[0, 0], torch.tensor(5.0), atol=1e-5)
        assert logits[0, 1] < logits[0, 0]

    def test_max_over_multiple_prototypes(self) -> None:
        clf = PrototypeClassifier(embed_dim=4, num_classes=0, num_prototypes=2)
        clf.prototypes = torch.tensor([[[1.0, 0, 0, 0], [0.5, 0, 0, 0]], [[0, 1, 0, 0], [0, 0, 1, 0]]])
        x = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        logits = clf(x)  # class 0 best proto cos = 0.0, class 1 best = 1.0
        assert torch.isclose(logits[0, 1], torch.tensor(1.0), atol=1e-5)
        assert torch.isclose(logits[0, 0], torch.tensor(0.0), atol=1e-5)

    def test_background_logit_appended_at_last_index(self) -> None:
        clf = PrototypeClassifier(embed_dim=4, num_classes=0, num_prototypes=1, background_logit=-3.0)
        clf.prototypes = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]])
        logits = clf(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        assert logits.shape == (1, 3)
        assert torch.isclose(logits[0, 2], torch.tensor(-3.0))  # background is the last slot
        assert logits[0, 0] > logits[0, 1]

    def test_no_background_when_none(self) -> None:
        clf = _unit_prototypes()
        assert clf(torch.rand(3, 4)).shape == (3, 2)


class TestAddClass:
    """Dynamic class growth."""

    def test_grows_buffer_and_preserves_old_classes(self) -> None:
        clf = PrototypeClassifier(embed_dim=4, num_classes=2, num_prototypes=2)
        old = clf.prototypes.clone()
        clf.add_class(torch.ones(2, 4))
        assert clf.num_classes == 3
        assert clf.prototypes.shape == (3, 2, 4)
        assert torch.allclose(clf.prototypes[:2], old)

    def test_add_class_records_name(self) -> None:
        clf = PrototypeClassifier(embed_dim=4, num_classes=1, num_prototypes=1)
        clf.add_class(torch.ones(1, 4), class_name="dog")
        assert clf.class_names == ["class_0", "dog"]

    def test_add_class_validates_shape(self) -> None:
        clf = PrototypeClassifier(embed_dim=4, num_classes=1, num_prototypes=2)
        with pytest.raises(ValueError):
            clf.add_class(torch.ones(2, 5))  # wrong embed_dim
        with pytest.raises(ValueError):
            clf.add_class(torch.ones(3, 4))  # wrong num_prototypes
        with pytest.raises(ValueError):
            clf.add_class(torch.ones(4))  # not 2D


class TestAccuracy:
    """End-to-end accuracy on separable clusters."""

    def test_classifies_from_learner_prototypes(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=30, dim=16, seed=0)
        train_idx = torch.arange(0, len(tokens), 2)
        test_idx = torch.arange(1, len(tokens), 2)
        learner = PrototypeLearner(num_classes=3, num_prototypes=4, embed_dim=16, queue_size=64, momentum=0.1, seed=0)
        for _ in range(50):
            learner.update(tokens[train_idx], labels[train_idx])
        clf = PrototypeClassifier.from_prototypes(learner.values.view(3, 4, 16))
        preds = clf.predict(tokens[test_idx])
        acc = (preds == labels[test_idx]).float().mean().item()
        assert acc >= 0.9

    def test_predict_returns_labels_and_scores(self) -> None:
        clf = _unit_prototypes()
        x = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0]])
        labels = clf.predict(x)
        labels_s, logits = clf.predict(x, return_score=True)
        assert torch.equal(labels, torch.tensor([0, 1]))
        assert torch.equal(labels_s, labels)
        assert logits.shape == (2, 2)

    def test_probabilities_are_sigmoid(self) -> None:
        clf = _unit_prototypes()
        probs = clf.probabilities(torch.tensor([[1.0, 0, 0, 0]]))
        assert probs.shape == (1, 2)
        assert torch.allclose(probs, torch.sigmoid(clf(torch.tensor([[1.0, 0, 0, 0]]))), atol=1e-6)


class TestSerialization:
    """save/from_file round-trips."""

    def test_save_and_from_file_roundtrip(self, tmp_path: pytest.TempPathFactory) -> None:
        clf = PrototypeClassifier(embed_dim=8, num_classes=3, num_prototypes=2, log_scale=2.0, background_logit=-1.0)
        clf.class_names = ["a", "b", "c"]
        path = tmp_path / "proto.pt"
        clf.save(path)
        loaded = PrototypeClassifier.from_file(path)
        assert loaded.num_classes == 3
        assert torch.allclose(loaded.prototypes, clf.prototypes)
        assert loaded.class_names == ["a", "b", "c"]
        assert loaded.log_scale == 2.0
        assert loaded.background_logit == -1.0
        x = torch.rand(4, 8)
        assert torch.allclose(loaded(x), clf(x))

    def test_from_file_without_background(self, tmp_path: pytest.TempPathFactory) -> None:
        clf = _unit_prototypes()
        path = tmp_path / "unit.pt"
        clf.save(path)
        loaded = PrototypeClassifier.from_file(path)
        assert loaded.background_logit is None
        x = torch.rand(2, 4)
        assert torch.allclose(loaded(x), clf(x))

    def test_from_prototypes_uses_private_copy(self) -> None:
        source = torch.rand(2, 3, 8)
        clf = PrototypeClassifier.from_prototypes(source)
        source[0, 0] = 99.0
        assert not torch.equal(clf.prototypes[0, 0], source[0, 0])

    def test_from_prototypes_validates_shape(self) -> None:
        with pytest.raises(ValueError):
            PrototypeClassifier.from_prototypes(torch.rand(3, 8))
