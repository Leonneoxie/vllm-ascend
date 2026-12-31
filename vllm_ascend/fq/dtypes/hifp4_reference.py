# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Pure-PyTorch HiFP4 (HiFloat4) and HiFloat8 packing references.

Transcribed from AMCT's ``amct_pytorch/quantization/dtypes/hifp_impl.py``
(three-level block quantization: block 64 = 8x2x4 with shared exponents).
This module is the *fallback* backend; :mod:`hifp_ops` prefers the AMCT ops
kernels (``amct_ops.hifloat4_cast``) when they are installed and the tensor is
on an NPU.
"""

from typing import NamedTuple

import torch

# ---- HiF4 encode / pack ------------------------------------------------
E6_OFFSET = 48
E6M2_MBITS = 2
N_FMT = 4
NG = N_FMT - 2  # S1PNg, Ng=2 -> in-group code 3 bits

# Bit-exact primitives (aligned with HiFloat4-private _exact.py)
FP32_ABS_MASK = 0x7FFFFFFF
FP32_EXP_MASK = 0x7F800000
FP32_MANTISSA_MASK = 0x007FFFFF
#: ``None`` = not probed yet; False = this device lacks an exact ``torch.frexp``.
_FREXP_SUPPORTED: bool | None = False  # frexp falls back to CPU on NPU (0.3 s/tensor); bit path is 6x faster


def _floor_log2_fp32(x):
    """Exact floor(log2(abs(x))) for fp32.

    ``torch.frexp`` decomposes the binary representation exactly
    (``x = m * 2**e`` with ``m`` in [0.5, 1)), so ``floor(log2|x|) = e - 1`` for
    every finite non-zero value, subnormals included. It is a single fused op,
    unlike the previous 23-iteration ``where`` loop over the mantissa bits,
    which dominated the HiF4 cost (~1 s per 16k-token linear on NPU).
    """
    global _FREXP_SUPPORTED
    if x.dtype != torch.float32:
        raise TypeError("_floor_log2_fp32 expects torch.float32")
    if _FREXP_SUPPORTED is not False:
        try:
            _, exp = torch.frexp(x)
            exponent = (exp - 1).to(torch.float32)
            _FREXP_SUPPORTED = True
        except (RuntimeError, NotImplementedError):
            _FREXP_SUPPORTED = False
    if _FREXP_SUPPORTED is False:
        bits = x.contiguous().view(torch.int32) & FP32_ABS_MASK
        exp_field = (bits & FP32_EXP_MASK) >> 23
        mantissa = bits & FP32_MANTISSA_MASK
        # bit_length(m) - 1 for the integer mantissa; log2 is fused on device and
        # exact for the small integers fp32 represents exactly.
        msb = torch.floor(torch.log2(mantissa.clamp_min(1).to(torch.float32))).to(torch.int32)
        exponent = torch.where(exp_field == 0, msb - 149, exp_field - 127).to(torch.float32)
    exponent = torch.where(torch.isfinite(x), exponent, x)
    zero = x == 0
    return torch.where(zero, torch.full_like(exponent, -torch.inf), exponent)


def _ldexp_fp32(x, exp):
    """Scale by an integral power of two without perturbing HiFP4 rounding ties."""
    if not torch.is_tensor(exp):
        return x * (2.0 ** exp)
    # A3 exp2 can miss even 2**(-2) by one ULP. Construct normal powers
    # directly from the FP32 biased exponent. Keep the reference behaviour
    # for exceptional inputs and subnormal powers before scale clamping.
    exponent = exp.to(torch.float32)
    bits = (exponent.to(torch.int32) + 127) * 8388608
    exact = bits.contiguous().view(torch.float32)
    normal = (exponent >= -126) & (exponent <= 127)
    return x * torch.where(normal, exact, torch.exp2(exponent))


def _pow2(e):
    """Exact 2**e via ldexp (bit-exact on NPU)."""
    return _ldexp_fp32(torch.ones_like(e, dtype=torch.float32), e)


def _to_bf16(x):
    """Round to bf16 (round-half-to-even) and widen back to fp32.

    Aligned with round_to_bf16_fp32 in the HiFloat4 reference (_exact.py): the
    bf16 cast is RNE on CPU and bit-exact RNE on Ascend NPU. A hand-rolled int32
    bit trick is not used here because it mis-rounds values whose low 16 bits
    exceed half-ULP while the bf16 mantissa LSB is set.
    """
    return x.to(torch.float32).to(torch.bfloat16).to(torch.float32)


def _ste_floor(x):
    """floor with a straight-through gradient (identity on the backward pass)."""
    return (torch.floor(x) - x).detach() + x


def _ste_round(x):
    """round with a straight-through gradient."""
    return (torch.round(x) - x).detach() + x


def _ste_clamp(x, min_val, max_val):
    """clamp with a straight-through gradient."""
    return (torch.clamp(x, min_val, max_val) - x).detach() + x


# HiAutoRound compensation-term bounds: k shifts the level-3 exponent input,
# v shifts the mantissa. Both are clamped so they cannot run away once a
# downstream clamp kills their gradient.
_K_MAX = 2.0
_V_MAX = 2.0 - 2.0 ** (-NG)


class _HifxPrims(NamedTuple):
    """Arithmetic primitives that differ between the two HiF4 quant paths.

    The deploy/reference path uses bit-exact, non-differentiable ops (IEEE-754
    bit extraction + ldexp) so it matches the NPU kernel exactly. The
    HiAutoRound training path swaps in torch.log2/exp2 plus straight-through
    estimators so gradients reach the learnable k/v terms.
    """

    floor_log2: object
    round: object
    floor: object
    clamp: object
    pow2: object
    mul_pow2: object  # a * 2**e


def _exact_mul_pow2(a, e):
    if not torch.is_tensor(e):
        e = torch.full_like(a, float(e))
    return _ldexp_fp32(a, e)


def _ste_mul_pow2(a, e):
    if torch.is_tensor(e):
        return a * torch.exp2(e)
    return a * (2.0**e)


_EXACT_PRIMS = _HifxPrims(
    floor_log2=_floor_log2_fp32,
    round=torch.round,
    floor=torch.floor,
    clamp=torch.clamp,
    pow2=_pow2,
    mul_pow2=_exact_mul_pow2,
)

_STE_PRIMS = _HifxPrims(
    floor_log2=lambda x: _ste_floor(torch.log2(x)),
    round=_ste_round,
    floor=_ste_floor,
    clamp=_ste_clamp,
    pow2=torch.exp2,
    mul_pow2=_ste_mul_pow2,
)


def _hifx_three_level_quantize(x, qdim, *, prims, k=None, v=None):
    """quant_hifx three-level block quantization (HiFloat4-private QFuncs/hifx.py).

    Shared by the bit-exact reference (``prims=_EXACT_PRIMS``, k=v=None, matches
    the NPU kernel) and HiAutoRound's STE fake-quant (``prims=_STE_PRIMS`` with a
    learnable ``k`` per innermost 4-element group and ``v`` per element). ``qdim``
    must be negative and the quant-dim length a multiple of 64.
    """
    x = x.to(torch.float32)
    xg = x.unflatten(qdim, (-1, 8, 2, 4))
    special_mask = ~torch.isfinite(xg)
    x_finite = torch.where(special_mask, torch.zeros_like(xg), xg)
    x_unsigned = torch.abs(x_finite)
    sign = torch.sign(x_finite)

    max_lv3 = torch.amax(x_unsigned, dim=qdim, keepdim=True)
    max_lv2 = torch.amax(max_lv3, dim=qdim - 1, keepdim=True)
    max_lv1 = torch.amax(max_lv2, dim=qdim - 2, keepdim=True)
    zero_group = max_lv1 == 0

    div7 = _to_bf16(torch.ones_like(max_lv1) / 7.0)
    scale_factor = max_lv1 * div7
    safe_scale = torch.where(
        scale_factor > 0, scale_factor, torch.ones_like(scale_factor)
    )
    e_sf = prims.floor_log2(safe_scale)
    mant_sf = prims.mul_pow2(safe_scale, -e_sf + 7.0)
    scale_factor = prims.mul_pow2(prims.round(mant_sf), e_sf - 7.0)
    scale_factor = scale_factor.clamp(min=2.0 ** (-48), max=49152.0)

    e_sf = prims.floor_log2(scale_factor)
    scale_factor = prims.mul_pow2(
        prims.round(prims.mul_pow2(scale_factor, 2.0 - e_sf)), e_sf - 2.0
    )
    scale_factor = torch.where(
        zero_group, torch.full_like(scale_factor, 2.0 ** (-48)), scale_factor
    )

    rec_sf = (1.0 / scale_factor).to(torch.bfloat16).to(x.dtype)

    scale_lv2_exp = prims.floor((max_lv2 * rec_sf).clamp(0, 4) * 0.25)
    scale_lv2 = prims.pow2(scale_lv2_exp)
    scale_lv3_input = prims.mul_pow2(max_lv3 * rec_sf, -scale_lv2_exp)
    if k is not None:
        k = _ste_clamp(k, -_K_MAX, _K_MAX)
        scale_lv3_input = scale_lv3_input + k.reshape(scale_lv3_input.shape)
    scale_lv3_exp = prims.floor(scale_lv3_input.clamp(0, 2) * 0.5)
    scale_lv3 = prims.pow2(scale_lv3_exp)

    mant = prims.mul_pow2(x_unsigned * rec_sf, -scale_lv2_exp - scale_lv3_exp)
    mant = _to_bf16(mant)
    if v is not None:
        v = _ste_clamp(v, -_V_MAX, _V_MAX)
        mant = mant + v.reshape(mant.shape)
    mant = prims.mul_pow2(prims.floor(prims.mul_pow2(mant, NG) + 0.5), -NG)
    mant = prims.clamp(mant, -2.0 + 2.0 ** (-NG), 2.0 - 2.0 ** (-NG))

    out = sign * mant * scale_lv2 * scale_lv3 * scale_factor

    group_nan = special_mask.any(dim=qdim, keepdim=True)
    group_nan = group_nan.any(dim=qdim - 1, keepdim=True)
    group_nan = group_nan.any(dim=qdim - 2, keepdim=True)
    out = torch.where(
        group_nan, torch.full_like(out, torch.nan), out
    )

    return out.flatten(qdim - 3, qdim)


@torch.no_grad()
def _hif4_reference_quantize(x, qdim):
    """Bit-exact quant_hifx three-level block quantization on padded fp32 input."""
    return _hifx_three_level_quantize(x, qdim, prims=_EXACT_PRIMS)


@torch.no_grad()
def hif4_fake_quant_reference(fp_tensor, qdim=-1, *, powers=None):
    """Pure-torch HiF4 fake-quant, aligned with HiFloat4-private quant_hifx."""
    dtype_ori = fp_tensor.dtype
    x = fp_tensor.to(torch.float32)

    if qdim >= 0:
        qdim = qdim - len(x.shape)

    # The quant dim must be a multiple of 64 (the block spans 8x2x4 elements);
    # non-aligned input raises instead of being silently padded.
    dim_len = x.shape[qdim]
    if dim_len % 64 != 0:
        raise RuntimeError(
            "hifloat4_fake_quant: quant dim length must be a multiple of 64, "
            "got {}".format(dim_len)
        )

    if powers is None:
        return _hif4_reference_quantize(x, qdim).to(dtype_ori)

    # ACLGraph decode can produce NaN scales with dtype reinterpretation.
    # Preload FP32 powers 2**[-149..127] before capture. Correct log2 near
    # exact power boundaries by comparing against the adjacent table entries.
    def power(e):
        indices = e.clamp(-149, 127).long() + 149
        return torch.index_select(powers, 0, indices.reshape(-1)).reshape(e.shape)

    def floor_log(a):
        e = torch.floor(torch.log2(a))
        return e - (power(e) > a).float() + ((e < 127) & (power(e + 1) <= a)).float()

    def mul(a, e):
        return a * power(e) if torch.is_tensor(e) else a * (2.0 ** e)

    ops = _HifxPrims(floor_log, torch.round, torch.floor, torch.clamp, power, mul)
    return _hifx_three_level_quantize(x, qdim, prims=ops).to(dtype_ori)
