# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the Sinkhorn optimal-transport helpers in ``rfdetr.prototypes``."""

from __future__ import annotations

import torch
from torch import Tensor

from rfdetr.prototypes.sinkhorn import mask_sinkhorn, sinkhorn


def _block_diagonal_mask(rows: int, cols: int, block_size: int) -> Tensor:
    """Build a mask with two square blocks along the diagonal.

    Args:
        rows: Number of rows (must equal ``2 * block_size``).
        cols: Number of columns (must equal ``2 * block_size``).
        block_size: Side length of each diagonal block.

    Returns:
        Boolean mask with ``True`` in the two diagonal blocks.

    Examples:
        >>> _block_diagonal_mask(4, 4, 2)
        tensor([[ True,  True, False, False],
                [ True,  True, False, False],
                [False, False,  True,  True],
                [False, False,  True,  True]])
    """
    mask = torch.zeros(rows, cols, dtype=torch.bool)
    mask[:block_size, :block_size] = True
    mask[block_size:, block_size:] = True
    return mask


class TestSinkhorn:
    """Unmasked log-domain Sinkhorn iterations."""

    def test_plan_marginals_match_uniform_distributions(self) -> None:
        cost_mat = torch.rand(8, 12)
        _, pi = sinkhorn(cost_mat, iterations=300, epsilon=0.05)
        assert torch.allclose(pi.sum(dim=1), torch.full((8,), 1 / 8), atol=1e-3)
        assert torch.allclose(pi.sum(dim=0), torch.full((12,), 1 / 12), atol=1e-3)

    def test_plan_is_nonnegative_and_totals_one(self) -> None:
        cost_mat = torch.rand(5, 5)
        _, pi = sinkhorn(cost_mat, iterations=50)
        assert torch.all(pi >= 0)
        assert torch.isclose(pi.sum(), torch.tensor(1.0), atol=1e-4)

    def test_cost_matches_manual_weighted_sum(self) -> None:
        cost_mat = torch.rand(4, 6)
        cost, pi = sinkhorn(cost_mat, iterations=50)
        assert torch.isclose(cost, (pi * cost_mat).sum(), atol=1e-5)

    def test_symmetric_cost_yields_symmetric_plan(self) -> None:
        cost_mat = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
        _, pi = sinkhorn(cost_mat, iterations=300, epsilon=0.05)
        assert torch.allclose(pi, pi.T, atol=1e-3)


class TestMaskSinkhorn:
    """Masked variant that forbids cross-class transport."""

    def test_forbidden_entries_are_exactly_zero(self) -> None:
        cost_mat = torch.tensor([[0.0, 10.0], [10.0, 0.0]])
        mask = torch.tensor([[True, False], [False, True]])
        row_groups = torch.tensor([1, 1])
        col_groups = torch.tensor([1, 1])
        pi = mask_sinkhorn(cost_mat, mask, row_groups, col_groups, iterations=50)
        assert pi[0, 1].item() == 0.0
        assert pi[1, 0].item() == 0.0
        assert torch.all(pi[mask] > 0)

    def test_block_diagonal_matches_unmasked_subproblems(self) -> None:
        cost_mat = torch.rand(4, 4)
        mask = _block_diagonal_mask(4, 4, 2)
        row_groups = torch.full((4,), 2)
        col_groups = torch.full((4,), 2)
        pi = mask_sinkhorn(cost_mat, mask, row_groups, col_groups, iterations=300, epsilon=0.05)
        for block in ((slice(0, 2), slice(0, 2)), (slice(2, 4), slice(2, 4))):
            _, pi_sub = sinkhorn(cost_mat[block], iterations=300, epsilon=0.05)
            assert torch.allclose(pi[block], pi_sub, atol=1e-3)

    def test_full_mask_matches_unmasked_sinkhorn(self) -> None:
        cost_mat = torch.rand(4, 5)
        mask = torch.ones(4, 5, dtype=torch.bool)
        row_groups = torch.full((4,), 4)
        col_groups = torch.full((5,), 5)
        _, pi_masked = mask_sinkhorn(
            cost_mat, mask, row_groups, col_groups, iterations=300, epsilon=0.05, return_cost=True
        )
        _, pi = sinkhorn(cost_mat, iterations=300, epsilon=0.05)
        assert torch.allclose(pi_masked, pi, atol=1e-3)

    def test_block_row_and_col_marginals(self) -> None:
        cost_mat = torch.rand(4, 6)
        mask = torch.zeros(4, 6, dtype=torch.bool)
        mask[:2, :3] = True
        mask[2:, 3:] = True
        row_groups = torch.full((4,), 2)
        col_groups = torch.full((6,), 3)
        pi = mask_sinkhorn(cost_mat, mask, row_groups, col_groups, iterations=300, epsilon=0.05)
        assert torch.allclose(pi.sum(dim=1), torch.full((4,), 0.5), atol=1e-3)
        assert torch.allclose(pi.sum(dim=0), torch.full((6,), 1 / 3), atol=1e-3)
        assert torch.all(pi[~mask] == 0)

    def test_return_cost_flag(self) -> None:
        cost_mat = torch.rand(3, 3)
        mask = torch.ones(3, 3, dtype=torch.bool)
        row_groups = torch.full((3,), 3)
        col_groups = torch.full((3,), 3)
        cost, pi = mask_sinkhorn(cost_mat, mask, row_groups, col_groups, iterations=50, return_cost=True)
        assert torch.isclose(cost, (pi * cost_mat).sum(), atol=1e-5)
