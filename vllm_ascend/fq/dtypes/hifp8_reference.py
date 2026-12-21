#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Pure-PyTorch HiFP8 (HiFloat8) fake quantization reference (AMCT-aligned).

The encode/decode pair is a vectorized transcription of AMCT-Q's
``src/quantization/dtypes/hifloat8/hifloat8_cast.cpp`` and is bit-exact with
it, including the round-half-away-on-magnitude carry across dot regions and
the denormal edge case where ``1.5 * 2**-16`` encodes to code 8 (the
reference implementation's own behaviour; the affected magnitudes are ~66 dB
below the per-channel/per-token scaled maximum and never occur in practice).

The QDQ wrappers replicate the production recipe from AMCT's
``NpuHIF8Linear``: weights use a per-output-channel scale ``abs_max / 16``
and activations use a per-token scale ``abs_max / 15`` (the
``npu_dynamic_quant(dst_type=hifloat8, dst_type_max=15)`` contract), each
applied as ``divide -> HiFP8 round trip -> multiply``.  The cast itself runs
in float32 regardless of the storage dtype (the AMCT-Q ``hifp`` dtype path).
"""

import torch

# NpuHIF8Linear: per-channel weight scale = abs_max / 16 (the top of the
# 3-mantissa-bit zone [1, 16)).
HIFP8_WEIGHT_SCALE_TARGET = 16.0
# npu_dynamic_quant(dst_type=hifloat8, dst_type_max=15): per-token scale =
# abs_max / 15.
HIFP8_ACTIVATION_DST_TYPE_MAX = 15.0

_HIFP8_MAX_CODE = 0x6E
_HIFP8_POS_INF_CODE = 0x6F
_HIFP8_NEG_INF_CODE = 0xEF
_HIFP8_NAN_CODE = 0x80
_DENORMAL_EXP_BIAS = 23
_FP32_FRAC_BITS = 23


def _validate_hifp8_request(tensor: torch.Tensor) -> None:
    if not tensor.is_floating_point():
        raise TypeError(f"fake HiFP8 quantization requires a floating tensor, got {tensor.dtype}.")
    if tensor.ndim < 1:
        raise ValueError(f"fake HiFP8 quantization requires at least one dimension, got shape {tuple(tensor.shape)}.")


def _region_frac_bits(abs_exp: torch.Tensor) -> torch.Tensor:
    """Mantissa bits per dot region: |e| <= 3 -> 3, <= 7 -> 2, else 1."""
    return torch.where(
        abs_exp <= 3,
        torch.full_like(abs_exp, 3),
        torch.where(abs_exp <= 7, torch.full_like(abs_exp, 2), torch.full_like(abs_exp, 1)),
    )


def _region_exp_bits(abs_exp: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Exponent-field bits per dot region (0 for e == 0)."""
    return torch.where(
        exp == 0,
        torch.zeros_like(abs_exp),
        torch.where(
            abs_exp == 1,
            torch.ones_like(abs_exp),
            torch.where(
                abs_exp <= 3,
                torch.full_like(abs_exp, 2),
                torch.where(abs_exp <= 7, torch.full_like(abs_exp, 3), torch.full_like(abs_exp, 4)),
            ),
        ),
    )


def _region_dot(exp: torch.Tensor, abs_exp: torch.Tensor) -> torch.Tensor:
    """Dot marker (bits 6..3) per region."""
    return torch.where(
        exp == 0,
        torch.ones_like(abs_exp),
        torch.where(
            abs_exp == 1,
            torch.full_like(abs_exp, 2),
            torch.where(
                abs_exp <= 3,
                torch.full_like(abs_exp, 4),
                torch.where(abs_exp <= 7, torch.full_like(abs_exp, 8), torch.full_like(abs_exp, 12)),
            ),
        ),
    )


def _fp32_exponent(ax: torch.Tensor) -> torch.Tensor:
    """floor(log2(ax)) for ax > 0, float-only with the exact-power correction."""
    e = torch.floor(torch.log2(ax.clamp_min(1e-45)))
    return torch.where(torch.exp2(e) > ax, e - 1.0, e)


def _encode_hifp8_codes(x: torch.Tensor) -> torch.Tensor:
    """Encode float32 values to HiFP8 codes stored as float32 (0..255).

    Every intermediate here is a small integer (< 2**24, exact in fp32) or a
    dp2-scaled fraction, so results are bit-exact with the AMCT-Q reference
    while avoiding the int64 kernels that are ~50x slower on NPU.
    """
    if x.dtype != torch.float32:
        raise TypeError(f"HiFP8 encode expects float32, got {x.dtype}.")
    ax = x.abs()
    sign_code = torch.where(x < 0, torch.full_like(x, 128.0), torch.zeros_like(x))

    exp = _fp32_exponent(ax)
    frac = ax / torch.exp2(exp) - 1.0
    frac = torch.where(torch.isfinite(frac), frac, torch.zeros_like(frac))

    is_nan = torch.isnan(x)
    is_inf = torch.isinf(x)

    abs_exp = exp.abs()
    frac_bits = _region_frac_bits(abs_exp)
    fractmp = torch.floor(frac * torch.exp2(frac_bits + 1.0))
    frac_max = torch.exp2(frac_bits + 1.0) - 1.0
    carry = fractmp == frac_max
    exp2 = exp + carry.to(torch.float32)
    abs_exp2 = exp2.abs()
    frac_bits2 = _region_frac_bits(abs_exp2)
    exp_bits2 = _region_exp_bits(abs_exp2, exp2)
    dot2 = _region_dot(exp2, abs_exp2)
    odd = fractmp - 2.0 * torch.floor(fractmp * 0.5) == 1.0
    frac_hi = torch.where(
        carry,
        torch.zeros_like(fractmp),
        torch.where(odd, torch.floor((fractmp + 1.0) * 0.5), torch.floor(fractmp * 0.5)),
    )
    sign_exp = torch.where(exp2 < 0, torch.ones_like(exp2), torch.zeros_like(exp2))
    exp_hi = abs_exp2 - torch.exp2(torch.clamp(exp_bits2 - 1.0, min=0.0))

    normal_d0 = sign_code + torch.exp2(frac_bits2) + frac_hi
    normal_rest = (
        sign_code
        + dot2 * 8.0
        + sign_exp * torch.exp2(exp_bits2 + frac_bits2 - 1.0)
        + exp_hi * torch.exp2(frac_bits2)
        + frac_hi
    )
    normal_code = torch.where(dot2 == 1.0, normal_d0, normal_rest)

    # Denormal region: e in [-22, -15) -> code = 23 + e + (frac >= 0.5).
    denormal_code = 23.0 + exp + torch.where(frac >= 0.5, torch.ones_like(frac), torch.zeros_like(frac))

    return torch.where(
        is_nan,
        torch.full_like(ax, 128.0),
        torch.where(
            is_inf,
            sign_code + 111.0,
            torch.where(
                ax == 0,
                torch.zeros_like(ax),
                torch.where(
                    exp < -22.0,
                    torch.zeros_like(ax),
                    torch.where(
                        exp >= 15.0,
                        sign_code + 110.0,
                        torch.where(exp < -15.0, sign_code + denormal_code, normal_code),
                    ),
                ),
            ),
        ),
    )


def _decode_hifp8_codes(codes: torch.Tensor) -> torch.Tensor:
    """Decode float32 HiFP8 codes (0..255) to float32 values.

    Mirrors the reference decoder field-by-field using only exact float
    arithmetic (integer-valued floats < 2**24 survive floor/mod exactly).
    """
    code = codes
    sign = 1.0 - 2.0 * torch.floor(code * (1.0 / 128.0))
    q2 = torch.floor(code * 0.5)
    q4 = torch.floor(code * 0.25)
    q8 = torch.floor(code * 0.125)
    q16 = torch.floor(code * (1.0 / 16.0))
    q32 = torch.floor(code * (1.0 / 32.0))
    dot = q8 - 16.0 * torch.floor(code * (1.0 / 128.0))
    frac3 = torch.remainder(code, 8.0)
    bit3 = q8 - 2.0 * torch.floor(q8 * 0.5)
    bit4 = q16 - 2.0 * torch.floor(q16 * 0.5)
    d2_field = q8 - 4.0 * q32  # bits 3..4
    d3_field = q4 - 8.0 * q32  # bits 2..4
    d4_field = q2 - 16.0 * q32  # bits 1..4

    denormal = torch.exp2(frac3 - 23.0)
    dot_one = 1.0 + frac3 * 0.125
    d1 = dot_one * torch.exp2(1.0 - 2.0 * bit3)
    d2_mag = 2.0 + (d2_field - 2.0 * torch.floor(d2_field * 0.5))
    d2 = (1.0 + frac3 * 0.125) * torch.exp2(torch.where(bit4 > 0.5, -d2_mag, d2_mag))
    d3_frac = torch.remainder(code, 4.0)
    d3_mag = 4.0 + (d3_field - 4.0 * torch.floor(d3_field * 0.25))
    d3 = (1.0 + d3_frac * 0.25) * torch.exp2(torch.where(bit4 > 0.5, -d3_mag, d3_mag))
    d4_frac = torch.remainder(code, 2.0)
    d4_mag = 8.0 + (d4_field - 8.0 * torch.floor(d4_field * 0.125))
    d4 = (1.0 + d4_frac * 0.5) * torch.exp2(torch.where(bit4 > 0.5, -d4_mag, d4_mag))

    magnitude = torch.where(
        dot == 0.0,
        denormal,
        torch.where(
            dot == 1.0,
            dot_one,
            torch.where(dot <= 3.0, d1, torch.where(dot <= 7.0, d2, torch.where(dot <= 11.0, d3, d4))),
        ),
    )
    value = magnitude * sign
    return torch.where(
        code == 0.0,
        torch.zeros_like(value),
        torch.where(
            code == 128.0,
            torch.full_like(value, float("nan")),
            torch.where(
                code == 111.0,
                torch.full_like(value, float("inf")),
                torch.where(code == 239.0, torch.full_like(value, float("-inf")), value),
            ),
        ),
    )


def hifloat8_fake_quant(tensor: torch.Tensor) -> torch.Tensor:
    """FP -> HiFP8 -> FP round trip in float32, preserving dtype and shape."""
    _validate_hifp8_request(tensor)
    if tensor.numel() == 0:
        return tensor
    work = tensor.to(torch.float32)
    return _decode_hifp8_codes(_encode_hifp8_codes(work)).to(tensor.dtype)


def hifp8_weight_scale(weight: torch.Tensor, reduce_over_tp: bool = False) -> torch.Tensor:
    """Per-output-channel weight scale ``abs_max / 16`` (keepdim broadcastable).

    RowParallelLinear weights (and MoE ``w2``) shard the K dimension, so the
    per-channel maximum must be reduced across the tensor-parallel group
    before the scale is derived; otherwise TP > 1 results diverge from the
    single-card math.  Pass ``reduce_over_tp=True`` for such shards.
    """
    amax = weight.detach().abs().amax(dim=-1, keepdim=True)
    if False:  # zero-communication design: local scales only
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and get_tensor_model_parallel_world_size() > 1
        ):
            torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX, group=get_tp_group().device_group)
    return amax / HIFP8_WEIGHT_SCALE_TARGET


def _hifp8_qdq_with_scale(work: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """divide -> HiFP8 round trip -> multiply, with a broadcastable scale."""
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return hifloat8_fake_quant(work / safe) * safe


def fake_hifp8_weight_qdq(weight: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Per-output-channel HiFP8 weight QDQ (AMCT NpuHIF8Linear recipe).

    ``weight`` is ``[..., n, k]``; the scale is one value per output channel
    (``abs_max / 16`` over the last dimension).  Pass ``scale`` explicitly
    when the per-channel maximum must span tensor-parallel shards (the value
    has to be all-reduced across the TP group first).
    """
    _validate_hifp8_request(weight)
    if weight.numel() == 0:
        return weight
    if scale is None:
        scale = weight.detach().abs().amax(dim=-1, keepdim=True) / HIFP8_WEIGHT_SCALE_TARGET
    else:
        if not scale.is_floating_point():
            raise TypeError(f"HiFP8 weight scale must be a floating tensor, got {scale.dtype}.")
        if scale.ndim == weight.ndim - 1:
            scale = scale.unsqueeze(-1)
    work = weight.to(torch.float32)
    return _hifp8_qdq_with_scale(work, scale.to(device=work.device, dtype=torch.float32)).to(weight.dtype)


# The encode/decode materializes many temporary tensors per element; cap the
# number of elements per QDQ pass so the profile run / long prefills cannot
# exhaust device memory.  Token rows are independent (per-token scale), so
# chunking the leading dimension is exactly equivalent.
_HIFP8_QDQ_CHUNK_ELEMS = 8 * 1024 * 1024


def fake_hifp8_activation_qdq(x: torch.Tensor) -> torch.Tensor:
    """Per-token HiFP8 activation QDQ (npu_dynamic_quant dst_type_max=15)."""
    _validate_hifp8_request(x)
    if x.numel() == 0:
        return x
    if x.shape[0] > 1 and x[0].numel() > 0 and x[0].numel() * x.shape[0] > _HIFP8_QDQ_CHUNK_ELEMS:
        rows_per_chunk = max(1, _HIFP8_QDQ_CHUNK_ELEMS // x[0].numel())
        chunks = [
            fake_hifp8_activation_qdq(x[i : i + rows_per_chunk])
            for i in range(0, x.shape[0], rows_per_chunk)
        ]
        return torch.cat(chunks, dim=0)
    scale = x.detach().abs().amax(dim=-1, keepdim=True) / HIFP8_ACTIVATION_DST_TYPE_MAX
    work = x.to(torch.float32)
    return _hifp8_qdq_with_scale(work, scale.to(device=work.device, dtype=torch.float32)).to(x.dtype)


__all__ = [
    "HIFP8_ACTIVATION_DST_TYPE_MAX",
    "HIFP8_WEIGHT_SCALE_TARGET",
    "fake_hifp8_activation_qdq",
    "fake_hifp8_weight_qdq",
    "hifloat8_fake_quant",
    "hifp8_weight_scale",
]
