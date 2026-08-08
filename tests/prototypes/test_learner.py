# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for :class:`rfdetr.prototypes.learner.PrototypeLearner`."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.prototypes.learner import PrototypeLearner
from rfdetr.prototypes.sinkhorn import mask_sinkhorn

from .helpers import _separable_features


def _reference_single_step(learner: PrototypeLearner, tokens: Tensor, labels: Tensor) -> Tensor:
    """Hand-compute the learner's single-step EMA update class-by-class.

    Replicates ``learner.update`` assuming ``normalize=True`` and that the whole batch
    fits in the replay queue: per class ``c``, run a full-mask :func:`mask_sinkhorn`
    between class ``c``'s prototypes and class ``c``'s tokens (equivalent to the
    learner's block-diagonal masked Sinkhorn), then apply the EMA.

    Args:
        learner: A freshly constructed ``PrototypeLearner`` (used for its init + config).
        tokens: Raw token embeddings of shape ``(N, embed_dim)``.
        labels: Integer class labels of shape ``(N,)``.

    Returns:
        The flat prototype tensor after the reference update, of shape
        ``(num_classes * num_prototypes, embed_dim)``.

    Examples:
        >>> _ = torch.manual_seed(1)
        >>> learner = PrototypeLearner(num_classes=2, num_prototypes=2, embed_dim=8, queue_size=32)
        >>> tokens = torch.rand(6, 8)
        >>> labels = torch.tensor([0, 0, 0, 1, 1, 1])
        >>> ref = _reference_single_step(learner, tokens, labels)
        >>> learner.update(tokens, labels)
        >>> torch.allclose(learner.prototypes, ref, atol=1e-5)
        True
    """
    tokens = F.normalize(tokens, dim=-1)
    ref = learner.prototypes.clone().view(learner.num_classes, learner.num_prototypes, -1)
    for c in torch.unique(labels).tolist():
        cls_tks = tokens[labels == int(c)]
        m = cls_tks.shape[0]
        cost = -(ref[int(c)] @ cls_tks.T)
        pi = mask_sinkhorn(
            cost,
            torch.ones_like(cost, dtype=torch.bool),
            torch.full((learner.num_prototypes,), learner.num_prototypes),
            torch.full((m,), m),
            iterations=learner.iterations,
            epsilon=learner.epsilon,
        )
        pi = pi / pi.sum(0, keepdim=True)
        ref[int(c)] = (1 - learner.momentum) * ref[int(c)] + learner.momentum * (pi @ cls_tks)
    return F.normalize(ref.flatten(0, 1), dim=-1)


class TestSingleStepUpdate:
    """One update against an independent hand-computed reference."""

    def test_matches_hand_computed_reference_with_absent_class(self) -> None:
        torch.manual_seed(1)
        labels = torch.randint(0, 10, size=(40,))
        labels[labels == 2] = 0  # drop class 2 from the batch
        tokens = torch.rand(40, 256)
        learner = PrototypeLearner(
            num_classes=10,
            num_prototypes=3,
            embed_dim=256,
            queue_size=100,
            momentum=0.1,
            epsilon=0.01,
            iterations=10,
        )
        ref = _reference_single_step(learner, tokens, labels)
        learner.update(tokens, labels)
        assert torch.allclose(learner.prototypes, ref, atol=1e-5)

    def test_class_without_tokens_keeps_prototypes(self) -> None:
        torch.manual_seed(1)
        labels = torch.randint(0, 10, size=(40,))
        labels[labels == 2] = 0
        tokens = torch.rand(40, 256)
        learner = PrototypeLearner(num_classes=10, num_prototypes=3, embed_dim=256, queue_size=100, momentum=0.1)
        before = learner.prototypes.clone()
        learner.update(tokens, labels)
        cls2_rows = slice(2 * learner.num_prototypes, 3 * learner.num_prototypes)
        assert torch.allclose(learner.prototypes[cls2_rows], before[cls2_rows], atol=1e-5)


class TestConvergence:
    """Iterated updates should recover separable class structure."""

    def test_recovers_separable_classes(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=20, dim=16, seed=0)
        learner = PrototypeLearner(num_classes=3, num_prototypes=5, embed_dim=16, queue_size=128, momentum=0.1, seed=0)
        for _ in range(100):
            learner.update(tokens, labels)
        preds = learner.predict(tokens)
        acc = (preds == labels).float().mean().item()
        assert acc >= 0.95


class TestDelayedUpdate:
    """``delay=True`` + :meth:`PrototypeLearner.flush_delayed_updates`."""

    def test_flush_applies_delayed_update(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=10, dim=8, seed=0)
        learner = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=32, momentum=0.1)
        before = learner.prototypes.clone()
        learner.update(tokens, labels, delay=True)
        assert torch.allclose(learner.prototypes, before, atol=1e-8)  # not applied yet
        learner.flush_delayed_updates()
        assert not torch.allclose(learner.prototypes, before, atol=1e-8)  # applied now

    def test_flush_matches_immediate_update(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=10, dim=8, seed=0)
        immediate = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=32, momentum=0.1)
        delayed = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=32, momentum=0.1)
        delayed.prototypes = immediate.prototypes.clone()
        initial = delayed.prototypes.clone()
        immediate.update(tokens, labels)
        delayed.update(tokens, labels, delay=True)
        # The delayed update is buffered: the prototypes buffer is still untouched.
        assert torch.equal(delayed.prototypes, initial)
        delayed.flush_delayed_updates()
        assert torch.allclose(delayed.prototypes, immediate.prototypes, atol=1e-8)


class TestNormalization:
    """Behaviour of the ``normalize`` flag."""

    def test_prototypes_stay_unit_norm_when_normalized(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=10, dim=8, seed=0)
        learner = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=32, normalize=True)
        for _ in range(5):
            learner.update(tokens, labels)
        assert torch.allclose(learner.prototypes.norm(dim=-1), torch.ones(9), atol=1e-4)

    def test_unnormalized_prototypes_keep_raw_norms(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=10, dim=8, seed=0)
        learner = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=32, normalize=False)
        for _ in range(5):
            learner.update(tokens, labels)
        assert not torch.allclose(learner.prototypes.norm(dim=-1), torch.ones(9), atol=1e-3)


class TestPredict:
    """Prediction entry points."""

    def test_predict_shapes_and_return_score(self) -> None:
        learner = PrototypeLearner(num_classes=3, num_prototypes=4, embed_dim=8, queue_size=16)
        x = torch.rand(6, 8)
        labels = learner.predict(x)
        labels_s, scores = learner.predict(x, return_score=True)
        assert labels.shape == (6,)
        assert labels_s.shape == (6,)
        assert scores.shape == (6, 3)
        assert torch.equal(labels, labels_s)

    def test_values_returns_flat_prototypes(self) -> None:
        learner = PrototypeLearner(num_classes=3, num_prototypes=4, embed_dim=8, queue_size=16)
        assert learner.values.shape == (12, 8)
        assert torch.equal(learner.values, learner.prototypes)


class TestQueue:
    """Rolling replay-queue bookkeeping."""

    def test_queue_fill_caps_at_max_queue_size(self) -> None:
        tokens, labels = _separable_features(num_classes=3, n_per_class=20, dim=8, seed=0)  # 60 tokens
        learner = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=10)
        for _ in range(5):
            learner.update(tokens, labels)
        assert learner.queue_fill == 10

    def test_update_with_empty_batch_is_noop(self) -> None:
        learner = PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=10)
        before = learner.prototypes.clone()
        learner.update(torch.zeros(0, 8), torch.zeros(0, dtype=torch.long))
        assert torch.equal(learner.prototypes, before)


class TestConstructorValidation:
    """Input validation on construction."""

    def test_rejects_invalid_sizes(self) -> None:
        with pytest.raises(ValueError):
            PrototypeLearner(num_classes=0, num_prototypes=3, embed_dim=8, queue_size=16)
        with pytest.raises(ValueError):
            PrototypeLearner(num_classes=3, num_prototypes=0, embed_dim=8, queue_size=16)
        with pytest.raises(ValueError):
            PrototypeLearner(num_classes=3, num_prototypes=3, embed_dim=8, queue_size=0)
