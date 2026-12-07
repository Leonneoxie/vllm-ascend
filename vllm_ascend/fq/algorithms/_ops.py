"""Pure tensor ops shared by algorithm transforms.

The two Hadamard helpers are verbatim ports of the validated branch's
``vllm_ascend/quantization/fake_quant.py`` (see ``tools/_legacy/hadamard_ops.py``);
``tests/test_legacy_parity.py`` asserts bit-for-bit equality, so any refactor of
this file must keep that test green.
"""

from __future__ import annotations

import math

import torch


def inverse_fp32(matrix: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
    """Verbatim port of the validated branch's ``_inverse_fp32`` (solve, not inv).

    Transposes the *source* before solving, which is not bit-identical to
    ``inv(matrix).T``; the parity test pins this behaviour.
    """
    # AMCT (producer) does inv(matrix).transpose(0, 1); match that path exactly.
    result = torch.linalg.inv(matrix.to(torch.float32))
    return result.transpose(0, 1) if transpose else result


def make_rademacher_signs(size: int, seed: int) -> torch.Tensor:
    """Verbatim port of the validated branch's ``_make_rademacher_signs``."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    signs = torch.randint(0, 2, (size,), generator=generator, dtype=torch.int8)
    return signs.mul_(2).sub_(1)


def learned_hadamard_transform(tensor: torch.Tensor, transform_weight: torch.Tensor) -> torch.Tensor:
    """AMCT-Q learned blockwise Hadamard: ``reshape(value, -1, K) @ Q`` (port)."""
    if not tensor.is_floating_point():
        raise TypeError(f"Hadamard Learning requires a floating tensor, got {tensor.dtype}.")
    if transform_weight.ndim != 2 or transform_weight.shape[0] != transform_weight.shape[1]:
        raise ValueError(f"LHT transform must be a square 2-D matrix, got {tuple(transform_weight.shape)}.")
    matrix_size = transform_weight.shape[0]
    if tensor.shape[-1] % matrix_size:
        raise ValueError(
            f"LHT input dimension ({tensor.shape[-1]}) must be divisible by matrix_size ({matrix_size})."
        )
    original_shape = tensor.shape
    transformed = tensor.reshape(-1, matrix_size).matmul(transform_weight.to(device=tensor.device, dtype=tensor.dtype))
    return transformed.reshape(original_shape).to(tensor.dtype)


def randomized_hadamard_transform(tensor: torch.Tensor, signs: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Normalised randomized Walsh-Hadamard transform by group (port).

    ``signs`` is the Rademacher diagonal in ``H @ D``; it may carry ``group_size``
    values (broadcast to every block) or one value per input element.
    """
    if not tensor.is_floating_point():
        raise TypeError(f"RHT requires a floating tensor, got {tensor.dtype}.")
    if group_size <= 0 or group_size & (group_size - 1):
        raise ValueError(f"RHT group_size must be a positive power of two, got {group_size}.")
    if tensor.shape[-1] % group_size:
        raise ValueError(f"RHT input dimension ({tensor.shape[-1]}) must be divisible by group_size ({group_size}).")
    if signs.numel() not in (group_size, tensor.shape[-1]):
        raise ValueError(
            f"RHT signs must contain either group_size ({group_size}) or the full input dimension "
            f"({tensor.shape[-1]}) values, got {signs.numel()}."
        )

    original_shape = tensor.shape
    original_dtype = tensor.dtype
    blocked = tensor.to(torch.float32).reshape(*original_shape[:-1], -1, group_size)
    sign_blocks = signs.reshape(1, group_size) if signs.numel() == group_size else signs.reshape(-1, group_size)
    blocked = blocked * sign_blocks.to(device=tensor.device, dtype=torch.float32)

    step = 1
    while step < group_size:
        butterfly = blocked.reshape(*blocked.shape[:-1], group_size // (2 * step), 2, step)
        left, right = butterfly[..., 0, :], butterfly[..., 1, :]
        blocked = torch.cat((left + right, left - right), dim=-1).reshape(*blocked.shape)
        step *= 2

    return (blocked / math.sqrt(group_size)).reshape(original_shape).to(original_dtype)




#: FlatQuant transforms are Kronecker factors; AMCT caps their total size.
MAX_FLATQUANT_TRANSFORM_DIM = 256
#: Tolerance for deciding that a row-parallel transform never mixes TP ranks.
FLATQUANT_TP_BLOCK_DIAGONAL_TOLERANCE = 1e-6


def decompose_flatquant_dims(size: int, tp_size: int = 1) -> tuple[int, int]:
    """Decompose a feature size into FlatQuant (left_dim, right_dim).

    ``size`` is the *local* feature dimension of the layer. For a row-parallel
    layer the full feature dimension is ``size * tp_size``; AMCT's rule then
    caps the left factor at :data:`MAX_FLATQUANT_TRANSFORM_DIM` and grows the
    right factor, so the returned pair describes the full-dimension transform.
    """
    import math

    left_candidate = math.isqrt(size)
    if left_candidate * left_candidate < size:
        left_candidate += 1
    while True:
        difference = left_candidate * left_candidate - size
        right_candidate = math.isqrt(difference)
        if right_candidate * right_candidate == difference:
            break
        left_candidate += 1
    left_dim = left_candidate - right_candidate
    right_dim = left_candidate + right_candidate
    if left_dim + right_dim > MAX_FLATQUANT_TRANSFORM_DIM:
        raise ValueError(
            f"FlatQuant left and right transform dimensions must not exceed "
            f"{MAX_FLATQUANT_TRANSFORM_DIM} in total (got {left_dim}+{right_dim})."
        )
    if left_dim * tp_size > MAX_FLATQUANT_TRANSFORM_DIM:
        return MAX_FLATQUANT_TRANSFORM_DIM, tp_size * size // MAX_FLATQUANT_TRANSFORM_DIM
    return left_dim, right_dim


def is_tp_block_diagonal_transform(transform, tp_size: int) -> bool:
    """Return whether a row-parallel transform has no cross-rank terms.

    When true, the full transform splits into independent per-rank blocks, so a
    row-parallel layer can slice it locally instead of all-gathering the input.
    """
    import torch

    if tp_size <= 1:
        return True
    if transform.ndim != 2 or transform.shape[0] != transform.shape[1] or transform.shape[0] % tp_size:
        return False
    block = transform.shape[0] // tp_size
    off = transform.clone()
    for rank in range(tp_size):
        start = rank * block
        off[start:start + block, start:start + block] = 0
    return bool(torch.max(torch.abs(off)) <= FLATQUANT_TP_BLOCK_DIAGONAL_TOLERANCE)



def slice_flatquant_block(left_trans, diag_scale, tp_size: int, tp_rank: int):
    """Slice a block-diagonal FlatQuant transform to one TP rank.

    A row-parallel layer owns ``feature_dim / tp_size`` of the feature
    dimension. When ``left_trans`` is block diagonal over the TP split, each
    rank only needs its own block (and the matching ``diag_scale`` slice), so
    no all-gather is required.
    """
    if tp_size <= 1:
        return left_trans, diag_scale, left_trans.shape[0]
    block = left_trans.shape[0] // tp_size
    start = tp_rank * block
    left = left_trans[start:start + block, start:start + block].contiguous()
    diag = None
    if diag_scale is not None:
        diag_block = diag_scale.shape[0] // tp_size
        d_start = tp_rank * diag_block
        diag = diag_scale[d_start:d_start + diag_block].contiguous()
    return left, diag, block
