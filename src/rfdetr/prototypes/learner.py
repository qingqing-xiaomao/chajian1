# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet), lib/prototype_learner.py.
"""Online prototype clustering with EMA updates (``PrototypeLearner``).

The learner maintains ``num_classes * num_prototypes`` prototype vectors and refines them with a rolling replay queue:
each :meth:`PrototypeLearner.update` pushes the incoming ``(token, label)`` pairs into a fixed-size queue, runs
:func:`mask_sinkhorn` to softly assign every prototype only to same-class tokens, and moves each prototype by an
exponential moving average toward its assigned token mass.

Unlike the original ReSet implementation, distributed synchronisation reuses
:func:`rfdetr.utilities.distributed.all_gather`: every rank gathers the full token/label batch, so all ranks compute the
identical EMA update and no explicit prototype all-gather is needed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.prototypes.sinkhorn import mask_sinkhorn
from rfdetr.utilities.distributed import all_gather, get_world_size

__all__ = ["PrototypeLearner"]


class PrototypeLearner(nn.Module):
    """Online prototype learner that clusters tokens with a masked Sinkhorn assignment.

    Args:
        num_classes: Number of classes.
        num_prototypes: Number of prototypes kept per class.
        embed_dim: Dimensionality of the input token embeddings.
        queue_size: Capacity of the rolling replay queue (in tokens).
        momentum: EMA factor applied toward the newly assigned token mass.
        iterations: Number of Sinkhorn iterations per update.
        epsilon: Entropic regularisation for the Sinkhorn assignment.
        normalize: If ``True``, L2-normalise tokens (and the prototypes) before assignment.
        seed: RNG seed; reserved for future distributed class-shard shuffling.

    Examples:
        >>> learner = PrototypeLearner(num_classes=3, num_prototypes=4, embed_dim=8, queue_size=16)
        >>> tokens = torch.rand(8, 8)
        >>> labels = torch.randint(0, 3, (8,))
        >>> learner.update(tokens, labels)
        >>> learner.prototypes.shape
        torch.Size([12, 8])
        >>> learner.predict(tokens).shape
        torch.Size([8])
    """

    prototypes: Tensor
    queue: Tensor
    class_id: Tensor
    group_size: Tensor
    _pending: Tensor | None

    def __init__(
        self,
        num_classes: int,
        num_prototypes: int,
        embed_dim: int,
        queue_size: int,
        momentum: float = 0.02,
        iterations: int = 5,
        epsilon: float = 1e-2,
        normalize: bool = True,
        seed: int = 1,
    ) -> None:
        super().__init__()
        if num_classes < 1 or num_prototypes < 1 or embed_dim < 1:
            raise ValueError("num_classes, num_prototypes and embed_dim must all be >= 1")
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.embed_dim = embed_dim
        self.momentum = momentum
        self.iterations = iterations
        self.epsilon = epsilon
        self.normalize = normalize
        self.max_queue_size = queue_size
        self.seed = seed

        init_prototypes = torch.zeros(num_classes * num_prototypes, embed_dim)
        nn.init.xavier_uniform_(init_prototypes)
        if normalize:
            init_prototypes = F.normalize(init_prototypes, dim=-1)
        self.register_buffer("prototypes", init_prototypes)

        # Rolling replay queue: each row stores a (token, label) pair.
        self.register_buffer("queue", torch.zeros(queue_size, embed_dim + 1))
        self.queue_fill = 0

        # Class index of every prototype row, plus the per-row count of same-class
        # prototypes (constant ``num_prototypes`` per row) used as Sinkhorn row margins.
        class_id = torch.arange(num_classes).repeat_interleave(num_prototypes)
        self.register_buffer("class_id", class_id)
        self.register_buffer("group_size", (class_id[:, None] == class_id[None, :]).sum(1))

        self._pending = None

    @property
    def values(self) -> Tensor:
        """Return the flat ``(num_classes * num_prototypes, embed_dim)`` prototype tensor."""
        return self.prototypes

    def _ensure_buffers_on(self, device: torch.device) -> None:
        """Move learner buffers to *device* if they live elsewhere."""
        for name in ("prototypes", "queue", "class_id", "group_size"):
            buffer = getattr(self, name)
            if buffer.device != device:
                setattr(self, name, buffer.to(device))

    def _gather_batch(self, tokens: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Concatenate this rank's ``(tokens, labels)`` with every other rank's.

        When ``world_size == 1`` this is the identity. In distributed mode every rank gathers the same batch, so all
        ranks compute an identical EMA update and the prototype buffers stay in sync without an explicit all-gather of
        their own.
        """
        if get_world_size() <= 1:
            return tokens, labels
        gathered = all_gather((tokens, labels), device=tokens.device)
        tokens_list = [pair[0] for pair in gathered]
        labels_list = [pair[1] for pair in gathered]
        return torch.cat(tokens_list), torch.cat(labels_list)

    def _push_queue(self, tokens: Tensor, labels: Tensor) -> None:
        """Append ``(tokens, labels)`` to the rolling replay queue, evicting the oldest."""
        n = tokens.shape[0]
        data = torch.cat([tokens, labels[:, None].to(tokens.dtype)], dim=1)
        if n > self.max_queue_size:
            data = data[-self.max_queue_size :]
            n = self.max_queue_size
        self.queue = torch.roll(self.queue, n, dims=0)
        self.queue[:n] = data
        self.queue_fill = min(self.queue_fill + tokens.shape[0], self.max_queue_size)

    def update(self, tokens: Tensor, labels: Tensor, delay: bool = False) -> None:
        """Refine the prototypes using the given ``(tokens, labels)`` batch.

        Args:
            tokens: Token embeddings of shape ``(N, embed_dim)``.
            labels: Integer class label for each token, of shape ``(N,)``.
            delay: If ``True``, buffer the new prototypes without writing them; apply them
                later with :meth:`flush_delayed_updates`.
        """
        if self.normalize:
            tokens = F.normalize(tokens, dim=-1)
        tokens, labels = self._gather_batch(tokens, labels)
        device = tokens.device
        self._ensure_buffers_on(device)
        if tokens.numel() == 0:
            return

        self._push_queue(tokens, labels)

        qtokens = self.queue[: self.queue_fill, :-1]
        qlabels = self.queue[: self.queue_fill, -1].long()
        label_group_size = (qlabels[:, None] == qlabels[None, :]).sum(1)
        mask = self.class_id[:, None] == qlabels[None, :]
        # Cost matrix: negative cosine similarity (prototypes x tokens).
        C = -(self.prototypes @ qtokens.T)  # noqa: N806
        pi = mask_sinkhorn(
            C,
            mask,
            self.group_size,
            label_group_size,
            iterations=self.iterations,
            epsilon=self.epsilon,
        )
        # Column-normalise the plan so each token contributes unit mass.
        pi_ = pi / pi.sum(0, keepdim=True)
        new_prototypes = pi_ @ qtokens
        local_prototypes = (1 - self.momentum) * self.prototypes + self.momentum * new_prototypes
        if self.normalize:
            local_prototypes = F.normalize(local_prototypes, dim=-1)

        if delay:
            self._pending = local_prototypes
        else:
            self.prototypes.copy_(local_prototypes)

    def flush_delayed_updates(self) -> None:
        """Apply the most recent delayed update (from a ``delay=True`` call), if any."""
        if self._pending is not None:
            self.prototypes.copy_(self._pending)
            self._pending = None

    def predict(self, x: Tensor, return_score: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Predict the class label for each token by max cosine similarity over prototypes.

        Args:
            x: Token embeddings of shape ``(..., embed_dim)``.
            return_score: If ``True``, also return the per-class scores.

        Returns:
            Predicted labels of shape ``(...,)``, or a tuple ``(labels, scores)`` where
            ``scores`` has shape ``(..., num_classes)`` when ``return_score`` is ``True``.
        """
        return self.predict_(
            self.prototypes,
            x,
            return_score=return_score,
            normalize=self.normalize,
            num_classes=self.num_classes,
        )

    @staticmethod
    def predict_(
        prototypes: Tensor,
        x: Tensor,
        return_score: bool = False,
        normalize: bool = True,
        num_classes: int = 60,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Predict labels from a flat prototype tensor (stateless).

        Args:
            prototypes: Flat prototype tensor of shape ``(num_classes * num_prototypes, embed_dim)``.
            x: Token embeddings of shape ``(..., embed_dim)``.
            return_score: If ``True``, also return per-class scores.
            normalize: If ``True``, L2-normalise ``x`` before scoring.
            num_classes: Number of classes; prototypes are assumed ordered class-major.

        Returns:
            Predicted labels of shape ``(...,)``, or ``(labels, scores)`` when ``return_score``.
        """
        if normalize:
            x = F.normalize(x, dim=-1)
        num_prototypes = len(prototypes) // num_classes
        scores = (x @ prototypes.T).reshape(x.shape[:-1] + (num_classes, num_prototypes)).max(-1).values
        labels = scores.argmax(-1)
        if return_score:
            return labels, scores
        return labels
