"""Per-expert activation transforms for routed MoE (version-free math).

When a MoE layer runs a *learning-based* algorithm (FlatQuant / LHT / OmniQuant),
each local expert owns its own transform. The dispatcher hands the layer the
routed tokens grouped by expert (``group_list``), so the transform must be
applied per expert and padding rows must pass through unchanged.

This module is pure torch: the version-coupled pieces (``group_list`` layout,
``cumsum_group_list``) stay in the host adapter; here we only need the
cumulative boundaries tensor plus the per-expert parameters.

Math (matches the calibrated AMCT export):
    ``x' = L_e^T @ (reshape(x, L, R) * diag_e) @ R_e``
"""

from __future__ import annotations

import torch

__all__ = [
    "FLATQUANT_MAX_ROWS_PER_CHUNK",
    "apply_per_expert_flatquant",
    "row_to_expert",
    "validate_expert_boundaries",
]

#: Rows per chunk in the vectorized per-expert transform (bounds the gathered
#: per-row parameter tables, so arbitrarily large batches stay memory-safe).
FLATQUANT_MAX_ROWS_PER_CHUNK = 2048


def validate_expert_boundaries(
    boundaries: torch.Tensor,
    num_experts: int,
    active_rows: int,
    name: str,
) -> list[int]:
    """Validate cumulative expert boundaries and return them as host ints.

    ``boundaries`` is the cumulative end offset of each local expert's token
    segment (``cumsum(group_list)``); it must have one entry per local expert,
    be monotonic and stay within the active rows.
    """
    if boundaries.numel() != num_experts:
        raise ValueError(
            f"{name} group_list does not match local transforms: "
            f"{boundaries.numel()} groups vs {num_experts} transforms."
        )
    ends = boundaries.tolist()
    start = 0
    for end in ends:
        if end < start or end > active_rows:
            raise ValueError(f"{name} received invalid expert token boundaries.")
        start = end
    return ends


def row_to_expert(boundaries: torch.Tensor, rows: int) -> torch.Tensor:
    """Map each dispatched row to its local physical expert id.

    Padding rows beyond the dispatched tokens map to ``len(boundaries)`` (one
    past the last expert) so they index the identity entry appended to the
    padded parameter tables.
    """
    row_idx = torch.arange(rows, device=boundaries.device)
    return torch.searchsorted(boundaries.to(torch.int64), row_idx, right=True)


def apply_per_expert_flatquant(
    hidden_states: torch.Tensor,
    left_trans: torch.Tensor,
    right_trans: torch.Tensor,
    diag_scale: torch.Tensor | None,
    expert_index: torch.Tensor,
) -> torch.Tensor:
    """Apply each row's expert FlatQuant activation transform (vectorized).

    ``left_trans``/``right_trans`` are ``[E, L, L]`` / ``[E, R, R]``; optional
    ``diag_scale`` is ``[E, L * R]``; ``expert_index`` is the per-row expert id
    from :func:`row_to_expert` (``E`` itself denotes a padding row).
    """
    rows = hidden_states.shape[0]
    if rows == 0:
        return hidden_states

    left_dim = left_trans.shape[-1]
    right_dim = right_trans.shape[-1]
    input_dim = hidden_states.shape[-1]
    if left_dim * right_dim != input_dim:
        raise ValueError(
            f"FlatQuant transform dimension mismatch: left({left_dim}) * right({right_dim}) != input({input_dim})."
        )
    if left_trans.shape[0] != right_trans.shape[0]:
        raise ValueError(
            f"FlatQuant expert count mismatch: left has {left_trans.shape[0]}, right has {right_trans.shape[0]}."
        )
    if diag_scale is not None and diag_scale.shape[0] != left_trans.shape[0]:
        raise ValueError(
            f"FlatQuant diag_scale expert count mismatch: {diag_scale.shape[0]} vs {left_trans.shape[0]}."
        )

    dtype, device = hidden_states.dtype, hidden_states.device
    # Padded tables: the last entry is the identity, used by padding rows.
    left_table = torch.cat([left_trans.to(dtype), torch.eye(left_dim, dtype=dtype, device=device).unsqueeze(0)])
    right_table = torch.cat([right_trans.to(dtype), torch.eye(right_dim, dtype=dtype, device=device).unsqueeze(0)])
    diag_table = None
    if diag_scale is not None:
        diag_table = torch.cat([diag_scale.to(dtype), torch.ones(1, input_dim, dtype=dtype, device=device)])

    out = torch.empty_like(hidden_states)
    for chunk_start in range(0, rows, FLATQUANT_MAX_ROWS_PER_CHUNK):
        chunk_end = min(chunk_start + FLATQUANT_MAX_ROWS_PER_CHUNK, rows)
        idx = expert_index[chunk_start:chunk_end]
        x3 = hidden_states[chunk_start:chunk_end].reshape(-1, left_dim, right_dim)
        if diag_table is not None:
            x3 = x3 * diag_table.index_select(0, idx).reshape(-1, left_dim, right_dim)
        mid = torch.bmm(left_table.index_select(0, idx).transpose(1, 2), x3)
        out[chunk_start:chunk_end] = torch.bmm(mid, right_table.index_select(0, idx)).reshape(
            chunk_end - chunk_start, input_dim
        )
    return out
