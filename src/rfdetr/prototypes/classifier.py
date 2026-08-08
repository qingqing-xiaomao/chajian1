# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet), lib/prototype_learner.py.
"""Inference-time prototype similarity classification head.

:class:`PrototypeClassifier` scores a query embedding by its maximum cosine
similarity against a set of per-class prototypes and emits raw per-class logits,
the format expected by RF-DETR's focal criterion and matcher. It is the
inference-side counterpart of :class:`rfdetr.prototypes.learner.PrototypeLearner`
(which learns the prototypes online) and supports adding new classes at runtime
without retraining: just supply prototype vectors for the new class.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.utilities.io import _safe_torch_load

__all__ = ["PrototypeClassifier"]

_PROTOTYPE_FILE_VERSION = 1


class PrototypeClassifier(nn.Module):
    """Prototype-based classification head producing raw per-class logits.

    Args:
        embed_dim: Dimensionality of the query embeddings.
        num_classes: Number of initial classes to allocate random prototypes for.
        num_prototypes: Number of prototypes kept per class.
        normalize: If ``True``, L2-normalise both queries and prototypes before scoring.
        log_scale: Scalar multiplied onto the max cosine similarity per class.
        background_logit: Optional fixed logit appended as the last column (the RF-DETR
            background slot is index ``num_classes``). ``None`` emits no background column.

    Examples:
        >>> clf = PrototypeClassifier(embed_dim=4, num_classes=2, num_prototypes=1)
        >>> clf.prototypes = torch.tensor([[[1.0, 0, 0, 0]], [[0, 1, 0, 0]]])
        >>> x = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0]])
        >>> clf(x).shape
        torch.Size([2, 2])
        >>> clf.predict(x)
        tensor([0, 1])
    """

    prototypes: Tensor
    class_names: list[str] | None
    embed_dim: int
    num_prototypes: int
    normalize: bool
    log_scale: float
    background_logit: float | None

    def __init__(
        self,
        embed_dim: int,
        num_classes: int = 0,
        num_prototypes: int = 10,
        normalize: bool = True,
        log_scale: float = 1.0,
        background_logit: float | None = None,
    ) -> None:
        super().__init__()
        if embed_dim < 1 or num_prototypes < 1:
            raise ValueError("embed_dim and num_prototypes must be >= 1")
        self.embed_dim = embed_dim
        self.num_prototypes = num_prototypes
        self.normalize = normalize
        self.log_scale = log_scale
        self.background_logit = background_logit
        self.class_names: list[str] | None = None
        self.register_buffer("prototypes", torch.zeros(0, num_prototypes, embed_dim))
        for _ in range(num_classes):
            init = torch.zeros(num_prototypes, embed_dim)
            nn.init.xavier_uniform_(init)
            self.add_class(init)

    @property
    def num_classes(self) -> int:
        """Number of foreground classes, derived from the prototypes buffer."""
        return self.prototypes.shape[0]

    def add_class(self, vectors: Tensor, class_name: str | None = None) -> None:
        """Append a new class with its ``num_prototypes`` prototype vectors.

        Rebuilds the prototypes buffer by concatenation, preserving existing classes.

        Args:
            vectors: Prototype vectors of shape ``(num_prototypes, embed_dim)``.
            class_name: Optional name for the new class, appended to :attr:`class_names`.

        Raises:
            ValueError: If ``vectors`` does not have shape ``(num_prototypes, embed_dim)``.
        """
        if vectors.dim() != 2 or vectors.shape != (self.num_prototypes, self.embed_dim):
            raise ValueError(
                f"expected prototype vectors of shape ({self.num_prototypes}, {self.embed_dim}), "
                f"got {tuple(vectors.shape)}"
            )
        self.prototypes = torch.cat([self.prototypes, vectors.unsqueeze(0)], dim=0)
        if class_name is not None:
            if self.class_names is None:
                # Backfill default names for pre-existing classes so names stay aligned.
                self.class_names = [f"class_{i}" for i in range(self.num_classes - 1)]
            self.class_names = self.class_names + [class_name]
        elif self.class_names is not None:
            self.class_names.append(f"class_{self.num_classes - 1}")

    def forward(self, x: Tensor) -> Tensor:
        """Map query embeddings to raw per-class logits.

        Each query is scored by its maximum cosine similarity over the class's
        prototypes, scaled by ``log_scale``. When ``background_logit`` is set, a
        background column is appended at the last index, matching RF-DETR's
        convention that the background slot is the final logit.

        Args:
            x: Query embeddings of shape ``(..., embed_dim)``.

        Returns:
            Raw logits of shape ``(..., C)`` or ``(..., C + 1)`` when ``background_logit`` is set.
        """
        if self.num_classes == 0:
            return x.new_empty((*x.shape[:-1], 0))
        if self.normalize:
            x = F.normalize(x, dim=-1)
            protos = F.normalize(self.prototypes, dim=-1)
        else:
            protos = self.prototypes
        scores = torch.einsum("...d,ckd->...ck", x, protos)
        logits = scores.max(dim=-1).values * self.log_scale
        if self.background_logit is not None:
            bg = torch.full((*logits.shape[:-1], 1), self.background_logit, device=logits.device)
            logits = torch.cat([logits, bg], dim=-1)
        return logits

    def probabilities(self, x: Tensor) -> Tensor:
        """Return ``sigmoid`` of the per-class logits.

        Args:
            x: Query embeddings of shape ``(..., embed_dim)``.

        Returns:
            Sigmoid probabilities with the same shape as :meth:`forward`.
        """
        return torch.sigmoid(self.forward(x))

    def predict(self, x: Tensor, return_score: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Predict the class label for each query by argmax over the logits.

        Args:
            x: Query embeddings of shape ``(..., embed_dim)``.
            return_score: If ``True``, also return the raw logits.

        Returns:
            Predicted labels of shape ``(...,)``, or ``(labels, logits)`` when ``return_score``.
        """
        logits = self.forward(x)
        labels = logits.argmax(dim=-1)
        if return_score:
            return labels, logits
        return labels

    def save(self, path: str | Path) -> None:
        """Serialize the classifier to *path* via ``torch.save``.

        Args:
            path: Destination file path; parent directories are created if missing.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _PROTOTYPE_FILE_VERSION,
            "prototypes": self.prototypes,
            "class_names": self.class_names,
            "log_scale": self.log_scale,
            "normalize": self.normalize,
            "num_prototypes": self.num_prototypes,
            "embed_dim": self.embed_dim,
            "background_logit": self.background_logit,
        }
        torch.save(payload, path)

    @classmethod
    def from_file(cls, path: str | Path, *, trust: bool = False) -> PrototypeClassifier:
        """Load a classifier previously written by :meth:`save`.

        The payload is loaded through :func:`rfdetr.utilities.io._safe_torch_load`, so
        weights-only loading applies by default.

        Args:
            path: Path to the serialized classifier.
            trust: Forwarded to ``_safe_torch_load`` as its ``trust`` argument; set ``True``
                only for checkpoints you explicitly trust.

        Returns:
            A :class:`PrototypeClassifier` restored with the saved prototypes and config.
        """
        payload = _safe_torch_load(path, trust=trust)
        classifier = cls(
            embed_dim=payload["embed_dim"],
            num_classes=0,
            num_prototypes=payload["num_prototypes"],
            normalize=payload["normalize"],
            log_scale=payload["log_scale"],
            background_logit=payload["background_logit"],
        )
        classifier.prototypes = payload["prototypes"]
        classifier.class_names = payload["class_names"]
        return classifier

    @classmethod
    def from_prototypes(
        cls,
        prototypes: Tensor,
        *,
        normalize: bool = True,
        log_scale: float = 1.0,
        background_logit: float | None = None,
        class_names: list[str] | None = None,
    ) -> PrototypeClassifier:
        """Build a classifier directly from a prototype tensor.

        Args:
            prototypes: Prototype tensor of shape ``(num_classes, num_prototypes, embed_dim)``.
            normalize: Forwarded to the constructor.
            log_scale: Forwarded to the constructor.
            background_logit: Forwarded to the constructor.
            class_names: Optional per-class names, one per prototype row.

        Returns:
            A :class:`PrototypeClassifier` using a private copy of *prototypes*.

        Raises:
            ValueError: If ``prototypes`` is not three-dimensional.
        """
        if prototypes.dim() != 3:
            raise ValueError(
                f"expected prototypes of shape (num_classes, num_prototypes, embed_dim), got {tuple(prototypes.shape)}"
            )
        num_classes, num_prototypes, embed_dim = prototypes.shape
        classifier = cls(
            embed_dim=embed_dim,
            num_classes=0,
            num_prototypes=num_prototypes,
            normalize=normalize,
            log_scale=log_scale,
            background_logit=background_logit,
        )
        classifier.prototypes = prototypes.detach().clone()
        classifier.class_names = class_names
        return classifier
