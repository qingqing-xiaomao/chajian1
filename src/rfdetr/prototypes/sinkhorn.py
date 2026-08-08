# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet), lib/prototype_learner.py.
"""Sinkhorn optimal-transport helpers.

These pure functions are the building blocks for the online prototype
clustering used by :class:`rfdetr.prototypes.learner.PrototypeLearner`. They
run log-domain Sinkhorn iterations that produce a soft transport plan ``pi``
between two discrete distributions (prototypes and feature tokens).

The unmasked variant returns the transport cost alongside the plan; the masked
variant restricts transport to a caller-supplied "allowed" mask (for example,
prototype ``i`` may only transport to tokens of the *same class*) so that mass
never flows between different classes.

Examples:
    >>> C = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    >>> cost, pi = sinkhorn(C, iterations=300, epsilon=0.05)
    >>> pi.shape
    torch.Size([2, 2])
    >>> torch.allclose(pi.sum(dim=1), torch.full((2,), 0.5), atol=1e-3)
    True
"""

from __future__ import annotations

from typing import Literal, overload

import torch
from torch import Tensor

__all__ = ["sinkhorn", "mask_sinkhorn"]


def sinkhorn(C: Tensor, iterations: int = 10, epsilon: float = 0.01) -> tuple[Tensor, Tensor]:  # noqa: N803
    """Run log-domain Sinkhorn iterations on a cost matrix.

    Computes the transport plan :math:`\\pi = \\mathrm{diag}(a) K \\mathrm{diag}(b)` where
    ``K`` is the (log-domain) Boltzmann kernel :math:`\\exp(-C / \\varepsilon)`, projected so
    that the plan's row and column marginals match the uniform measures ``a`` and ``b``.

    Args:
        C: Cost matrix of shape ``(rows, cols)``; lower entries encourage transport.
        iterations: Number of Sinkhorn updates to run.
        epsilon: Entropic regularisation strength. Smaller values give sharper plans.

    Returns:
        Tuple of the transport cost ``sum(pi * C)`` and the transport plan ``pi`` of shape
        ``(rows, cols)`` with row/column marginals ``1/rows`` and ``1/cols``.

    Examples:
        >>> C = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        >>> cost, pi = sinkhorn(C, iterations=300, epsilon=0.05)
        >>> torch.allclose(pi.sum(dim=1), torch.full((2,), 0.5), atol=1e-3)
        True
    """
    a = torch.ones(C.shape[0], device=C.device, dtype=C.dtype) / C.shape[0]
    b = torch.ones(C.shape[1], device=C.device, dtype=C.dtype) / C.shape[1]

    # Initialise the dual-potential approximation vectors in the log domain.
    u = torch.zeros_like(a)
    v = torch.zeros_like(b)

    def _log_boltzmann_kernel(u: Tensor, v: Tensor, C: Tensor) -> Tensor:  # noqa: N803
        kernel = -C + u.unsqueeze(1) + v.unsqueeze(0)
        return kernel / epsilon

    for _ in range(iterations):
        # u^{l+1} = a / (K v^l)
        K = _log_boltzmann_kernel(u, v, C)  # noqa: N806  # noqa: N806
        u_ = torch.log(a + 1e-8) - torch.logsumexp(K, dim=1)
        u = epsilon * u_ + u

        # v^{l+1} = b / (K^T u^{l+1})
        K_t = _log_boltzmann_kernel(u, v, C).transpose(-2, -1)  # noqa: N806
        v_ = torch.log(b + 1e-8) - torch.logsumexp(K_t, dim=1)
        v = epsilon * v_ + v

    # Transport plan pi = diag(a) K diag(b).
    K = _log_boltzmann_kernel(u, v, C)  # noqa: N806
    pi = torch.exp(K)

    # Sinkhorn distance.
    cost = (pi * C).sum(dim=(-2, -1))
    return cost, pi


@overload
def mask_sinkhorn(
    C: Tensor,  # noqa: N803
    mask: Tensor,
    row_group_size: Tensor,
    col_group_size: Tensor,
    iterations: int = 10,
    epsilon: float = 0.01,
    return_cost: Literal[False] = False,
) -> Tensor: ...


@overload
def mask_sinkhorn(
    C: Tensor,  # noqa: N803
    mask: Tensor,
    row_group_size: Tensor,
    col_group_size: Tensor,
    iterations: int = 10,
    epsilon: float = 0.01,
    return_cost: Literal[True] = True,
) -> tuple[Tensor, Tensor]: ...


def mask_sinkhorn(
    C: Tensor,  # noqa: N803
    mask: Tensor,
    row_group_size: Tensor,
    col_group_size: Tensor,
    iterations: int = 10,
    epsilon: float = 0.01,
    return_cost: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run masked Sinkhorn iterations that forbid transport on ``mask == False``.

    Same log-domain iteration as :func:`sinkhorn`, but forbidden entries are set to
    ``-inf`` in the log kernel (so ``exp`` gives exactly ``0``), and the row/column
    marginals are scaled by per-row/per-column group sizes rather than uniform
    ``1/rows``, ``1/cols``.

    Args:
        C: Cost matrix of shape ``(rows, cols)``.
        mask: Boolean matrix of shape ``(rows, cols)``; transport is only allowed where ``True``.
        row_group_size: Per-row group sizes (e.g. the number of same-class prototypes per row).
        col_group_size: Per-column group sizes (e.g. the number of same-class tokens per column).
        iterations: Number of Sinkhorn updates to run.
        epsilon: Entropic regularisation strength.
        return_cost: If ``True``, also return the transport cost ``sum(pi * C)``.

    Returns:
        The transport plan ``pi`` of shape ``(rows, cols)``, or a tuple ``(cost, pi)`` when
        ``return_cost`` is ``True``. Entries where ``mask`` is ``False`` are exactly ``0``.

    Examples:
        >>> C = torch.tensor([[0.0, 5.0], [5.0, 0.0]])
        >>> mask = torch.tensor([[True, False], [False, True]])
        >>> pi = mask_sinkhorn(C, mask, torch.tensor([1, 1]), torch.tensor([1, 1]), iterations=50)
        >>> pi[0, 1].item()
        0.0
    """
    mask = mask.bool()
    a = torch.ones(C.shape[0], device=C.device, dtype=C.dtype) / row_group_size.to(device=C.device, dtype=C.dtype)
    b = torch.ones(C.shape[1], device=C.device, dtype=C.dtype) / col_group_size.to(device=C.device, dtype=C.dtype)

    u = torch.zeros_like(a)
    v = torch.zeros_like(b)

    inf_mask = torch.zeros_like(C)
    inf_mask[~mask] = -torch.inf

    def _log_boltzmann_kernel(u: Tensor, v: Tensor, C: Tensor) -> Tensor:  # noqa: N803
        kernel = -C + u.unsqueeze(1) + v.unsqueeze(0)
        kernel /= epsilon
        return kernel * mask + inf_mask

    for _ in range(iterations):
        K = _log_boltzmann_kernel(u, v, C)  # noqa: N806  # noqa: N806
        u_ = torch.log(a + 1e-8) - torch.logsumexp(K, dim=1)
        u_ = torch.nan_to_num(u_, posinf=0)
        u = epsilon * u_ + u

        K_t = _log_boltzmann_kernel(u, v, C).transpose(-2, -1)  # noqa: N806
        v_ = torch.log(b + 1e-8) - torch.logsumexp(K_t, dim=1)
        v_ = torch.nan_to_num(v_, posinf=0)
        v = epsilon * v_ + v

    K = _log_boltzmann_kernel(u, v, C)  # noqa: N806
    pi = torch.exp(K)

    if return_cost:
        cost = (pi * C).sum(dim=(-2, -1))
        return cost, pi
    return pi
