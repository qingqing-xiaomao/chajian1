# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Shared test helpers for the prototype test suite.

Plain classes and functions (not pytest fixtures) shared across multiple test
modules to avoid verbatim duplication. Import with a relative import::

    from .helpers import _separable_features, _StubFeatureExtractor, _synthetic_dataset
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset


def _separable_features(num_classes: int, n_per_class: int, dim: int, seed: int = 0) -> tuple[Tensor, Tensor]:
    """Generate separable Gaussian clusters centred at near-orthogonal one-hot vectors.

    Each class ``c`` is a Gaussian cloud around the scaled one-hot vector ``e_{c % dim}``,
    so clusters are well separated in normalized space. Used to check that prototype
    learners/classifiers recover the true class structure.

    Args:
        num_classes: Number of classes (clusters).
        n_per_class: Number of samples per class.
        dim: Embedding dimension.
        seed: RNG seed for reproducibility.

    Returns:
        Tuple of ``(features, labels)`` with shapes ``(num_classes * n_per_class, dim)``
        and ``(num_classes * n_per_class,)``, deterministically shuffled together.

    Examples:
        >>> feats, labels = _separable_features(3, 10, 8, seed=0)
        >>> feats.shape
        torch.Size([30, 8])
        >>> labels.shape
        torch.Size([30])
        >>> sorted(labels.unique().tolist())
        [0, 1, 2]
    """
    generator = torch.Generator().manual_seed(seed)
    clusters: list[Tensor] = []
    labels_list: list[Tensor] = []
    for c in range(num_classes):
        mean = torch.zeros(dim)
        mean[c % dim] = 2.0
        clusters.append(mean + 0.1 * torch.randn(n_per_class, dim, generator=generator))
        labels_list.append(torch.full((n_per_class,), c, dtype=torch.long))
    features = torch.cat(clusters)
    labels = torch.cat(labels_list)
    perm = torch.randperm(len(features), generator=generator)
    return features[perm], labels[perm]


class _StubFeatureExtractor(torch.nn.Module):
    """Deterministic feature extractor returning a constant-per-image feature map.

    Each image produces a single feature map whose per-location vector is the image's
    per-channel mean colour. This keeps extracted instance tokens trivially checkable:
    every token for image ``i`` equals ``images[i].mean(dim=(1, 2))``.

    Examples:
        >>> stub = _StubFeatureExtractor(scale=0.5)
        >>> imgs = torch.ones(2, 3, 8, 8)
        >>> feats = stub(imgs)
        >>> [f.shape for f in feats]
        [torch.Size([3, 4, 4]), torch.Size([3, 4, 4])]
        >>> torch.allclose(feats[0], torch.ones(3, 4, 4))
        True
    """

    def __init__(self, scale: float = 0.5) -> None:
        """Initialise the stub with a spatial scale factor.

        Args:
            scale: Ratio of feature-map height/width to image height/width.
        """
        super().__init__()
        self.scale = scale
        self.feature_dim = 3

    def forward(self, images: Tensor) -> list[Tensor]:
        """Map a batch of ``(B, 3, H, W)`` images in ``[0, 1]`` to feature maps.

        Args:
            images: Image batch of shape ``(B, 3, H, W)``.

        Returns:
            List of one feature map per image, each of shape ``(3, Hf, Wf)`` where
            ``Hf = max(round(H * scale), 1)`` and ``Wf = max(round(W * scale), 1)``.
        """
        if images.dim() != 4 or images.shape[1] != 3:
            raise ValueError("expected a (B, 3, H, W) image batch")
        _, _, h, w = images.shape
        hf, wf = max(round(h * self.scale), 1), max(round(w * self.scale), 1)
        out: list[Tensor] = []
        for img in images:
            mean = img.mean(dim=(1, 2))  # (3,)
            out.append(mean.view(3, 1, 1).expand(3, hf, wf).contiguous())
        return out


class _SyntheticDataset(Dataset[tuple[Tensor, dict[str, Tensor]]]):
    """Minimal image dataset returning ``(image, targets)`` pairs.

    Targets follow the standard rf-detr convention with ``boxes`` in xyxy image
    coordinates and integer ``labels``.

    Examples:
        >>> ds = _SyntheticDataset(2, 3, img_size=16, seed=0)
        >>> len(ds)
        2
        >>> img, target = ds[0]
        >>> img.shape
        torch.Size([3, 16, 16])
        >>> target["labels"].shape
        torch.Size([1])
    """

    def __init__(self, n_images: int, num_classes: int, img_size: int, seed: int = 0) -> None:
        """Build ``n_images`` solid-colour images with one bounding box each.

        Args:
            n_images: Number of images.
            num_classes: Number of distinct labels; image ``i`` gets label ``i % num_classes``.
            img_size: Height and width of the square images.
            seed: RNG seed for the image colours.
        """
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand(n_images, 3, img_size, img_size, generator=generator)
        self.targets: list[dict[str, Tensor]] = []
        for i in range(n_images):
            label = i % num_classes
            quarter = img_size // 4
            three_quarters = 3 * img_size // 4
            box = torch.tensor([[quarter, quarter, three_quarters, three_quarters]], dtype=torch.float32)
            self.targets.append({"boxes": box, "labels": torch.tensor([label], dtype=torch.long)})

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        """Return the ``(image, targets)`` pair at ``index``."""
        return self.images[index], self.targets[index]


def _synthetic_dataset(n_images: int = 4, num_classes: int = 3, img_size: int = 32, seed: int = 0) -> _SyntheticDataset:
    """Build a minimal synthetic dataset for end-to-end extraction tests.

    Args:
        n_images: Number of images.
        num_classes: Number of distinct labels.
        img_size: Height and width of the square images.
        seed: RNG seed for the image colours.

    Returns:
        A :class:`_SyntheticDataset` instance.

    Examples:
        >>> ds = _synthetic_dataset(n_images=4, seed=0)
        >>> len(ds)
        4
        >>> img, target = ds[0]
        >>> img.shape
        torch.Size([3, 32, 32])
        >>> target["labels"].shape
        torch.Size([1])
    """
    return _SyntheticDataset(n_images, num_classes, img_size, seed=seed)
