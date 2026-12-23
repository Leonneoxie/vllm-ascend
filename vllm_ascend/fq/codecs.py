"""Self-contained codecs: every checkpoint layout <-> bf16, both directions.

Why in ``fq`` and not in the quantization package: the framework must be
importable and testable **without** vllm-ascend's quantization tree (that tree
is what breaks on import-order and what changes between releases).  A codec is
two pure functions plus the layout's parameter names — nothing version-specific.

Conventions (verified against real DeepSeek-V4.1 tensors):
* ``fp8_block32`` — F8_E4M3 weight + ue8m0 scale per 32x32 tile (DeepSeek V4 linear)
* ``mxfp8``       — F8_E4M3 weight + shared exponent per 32 values of the last dim
* ``mxfp4_packed``— two E2M1 codes per byte (low nibble first) + e8m0 per 32 values
* ``int8_per_channel`` — signed int8 weight + one fp32 scale per output channel
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

E4M3_MAX = 448.0
MXFP4_MAX = 6.0
MXFP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
# Midpoints between consecutive |E2M1| values: the nearest-code boundaries of
# ``(value - MXFP4_LUT).abs().argmin(-1)`` (ties go to the lower code).
_MXFP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


# -- e8m0 -------------------------------------------------------------------
def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """``F8_E8M0`` bytes (or an fp32 copy) -> float32 powers of two.

    A ``float8_e8m0`` tensor is bit-identical to its uint8 form, but the view between them is not
    supported on every device (Ascend raises ``ERR00007 PTA feature not supported`` for exactly
    this cast). The exponent is integer arithmetic, so the non-integer dtypes (e8m0 here, fp8
    hosts elsewhere) are reinterpreted on the host instead of on the device.
    """
    if scale.dtype == torch.float32:
        return scale
    if scale.dtype not in (torch.uint8, torch.int8):
        raw = scale.detach().cpu().view(torch.uint8).to(torch.int32)
        decoded_cpu = torch.pow(2.0, raw.to(torch.float32) - 127.0)
        decoded_cpu = torch.where(raw == 0xFF, torch.full_like(decoded_cpu, float("nan")), decoded_cpu)
        return decoded_cpu.to(scale.device)
    raw = scale.view(torch.uint8).to(torch.int32)
    decoded = torch.pow(2.0, raw.to(torch.float32) - 127.0)
    return torch.where(raw == 0xFF, torch.full_like(decoded, float("nan")), decoded)


def encode_e8m0(scale_f32: torch.Tensor) -> torch.Tensor:
    """float32 powers of two -> ``F8_E8M0`` (inverse of :func:`decode_e8m0`)."""
    safe = torch.where(torch.isnan(scale_f32), torch.zeros_like(scale_f32), scale_f32)
    exps = torch.floor(torch.log2(safe.clamp_min(2.0 ** -127)))
    raw = (exps + 127.0).clamp(0.0, 254.0).to(torch.uint8)
    if not hasattr(torch, "float8_e8m0fnu"):
        return raw
    # Build the e8m0 view on the host: the device cannot cast uint8 -> e8m0 in place.
    device = raw.device
    return raw.detach().cpu().view(torch.float8_e8m0fnu).to(device)


def _pow2(exps: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return torch.pow(torch.tensor(2.0, device=like.device, dtype=torch.float32), exps)


def _shared_exponent(amax: torch.Tensor, emax: int) -> torch.Tensor:
    """MX shared exponent: ``2**e`` with ``amax/2**e <= 1.75`` (AMCT rule)."""
    base = torch.floor(torch.log2(amax.clamp_min(2.0 ** -127)))
    mantissa = amax / torch.pow(torch.tensor(2.0, device=amax.device, dtype=torch.float32), base)
    base = base + (mantissa > 1.75).float()
    return base - emax


def _as_grid(scale: torch.Tensor, shape, block: int) -> torch.Tensor:
    """Normalise a block scale to the ``(out_blocks, in_blocks)`` grid.

    Only *shape-provable* layouts are accepted (same grid, its transpose, or the
    packed ``(..., in_blocks // 2, 2)`` pair form). Guessing from the element count
    silently scrambles a scale that has a different grid — which looks exactly like
    "the model went garbage after injection".
    """
    grid = (shape[-2] // block, shape[-1] // block)
    if tuple(scale.shape[-2:]) == grid:
        return scale
    if tuple(scale.shape[-2:]) == grid[::-1]:
        return scale.transpose(-1, -2)
    if (
        scale.dim() >= 3
        and scale.shape[-1] == 2
        and tuple(scale.shape[-3:-1][-1:]) == (grid[1] // 2,)
        and scale.numel() == grid[0] * grid[1]
    ):
        return scale.reshape(grid)
    raise ValueError(
        f"scale shape {tuple(scale.shape)} cannot be mapped to the {grid} block grid "
        f"of a weight with shape {tuple(shape)}"
    )


def _block_amax(x: torch.Tensor, block: int) -> torch.Tensor:
    out_dim, in_dim = x.shape[-2], x.shape[-1]
    view = x.float().reshape(*x.shape[:-2], out_dim // block, block, in_dim // block, block)
    return view.abs().amax(dim=(-3, -1))


def _expand_2d(scale: torch.Tensor, block: int, shape) -> torch.Tensor:
    expanded = scale.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    return expanded[..., : shape[-2], : shape[-1]]


# -- fp8 block 32x32 (DeepSeek V4 linear) -----------------------------------
def decode_fp8_block32(weight: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"fp8_block32 expects float8_e4m3fn, got {weight.dtype}")
    expanded = _expand_2d(decode_e8m0(_as_grid(scale, weight.shape, block)), block, weight.shape[-2:])
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)


def encode_fp8_block32(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    amax = _block_amax(x, block)
    exps = torch.floor(torch.log2((amax / E4M3_MAX).clamp_min(2.0 ** -127)))
    scale_f32 = _pow2(exps, x)
    expanded = _expand_2d(scale_f32, block, x.shape[-2:])
    q = (x.float() / expanded).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, encode_e8m0(scale_f32)


# -- MXFP8 (1x32 along the last dim) ---------------------------------------
def _as_row_grid(scale: torch.Tensor, weight: torch.Tensor, block: int) -> torch.Tensor:
    """Normalise an MXFP8 scale to ``[..., out, in // block]`` (grouping on the last axis).

    ``npu_dynamic_mx_quant`` may return ``[..., in // (2 * block), 2]`` (two E8M0
    values packed per entry). Anything else is *not* provable and must be skipped
    rather than reshaped — a wrong reshape is silent model corruption.
    """
    want = (weight.shape[-2], -(-weight.shape[-1] // block))
    if tuple(scale.shape[-2:]) == want:
        return scale
    if (
        scale.dim() == len(weight.shape) + 1
        and tuple(scale.shape[:-2]) == tuple(weight.shape[:-1])
        and scale.shape[-1] == 2
        and scale.shape[-2] * 2 == want[1]
    ):
        return scale.reshape(*weight.shape[:-1], want[1])
    raise ValueError(
        f"scale shape {tuple(scale.shape)} cannot be mapped to {want} for weight "
        f"{tuple(weight.shape)}"
    )


def decode_mxfp8(weight: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    scale_f32 = decode_e8m0(_as_row_grid(scale, weight, block))
    expanded = scale_f32.repeat_interleave(block, dim=-1)[..., : weight.shape[-1]]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)


def encode_mxfp8(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    blocked = x.float().unflatten(-1, (-1, block))
    amax = blocked.abs().amax(dim=-1, keepdim=True).clamp_min(2.0 ** -127)
    exps = _shared_exponent(amax, 8)
    scale_f32 = _pow2(exps, x)
    q = (blocked / scale_f32).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q.flatten(-2, -1), encode_e8m0(scale_f32).squeeze(-1)


# -- MXFP4 packed (two E2M1 per byte) --------------------------------------
def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    """int8-packed fp4 (low nibble first) -> float32 values.

    No strided writes: ``out[..., 0::2] = ...`` is a PTA feature Ascend rejects
    (``ERR00007``), and it is what kept the expert axis un-injected. The two nibbles are gathered
    as whole tensors and interleaved by shape instead.
    """
    raw = packed.view(torch.uint8).to(torch.int32)
    device = packed.device
    lut = MXFP4_LUT.to(torch.float32)
    try:
        lo = lut.to(device)[(raw & 0xF)]
        hi = lut.to(device)[(raw >> 4) & 0xF]
        stacked = torch.stack((lo, hi), dim=-1)
        return stacked.reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    except Exception:  # noqa: BLE001 - device gather unsupported: do the lookup on the host
        raw_cpu = raw.detach().cpu()
        lut_cpu = MXFP4_LUT.to(torch.float32)
        lo = lut_cpu[(raw_cpu & 0xF)]
        hi = lut_cpu[(raw_cpu >> 4) & 0xF]
        out = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
        return out.to(device)


def pack_fp4(values: torch.Tensor) -> torch.Tensor:
    """float32 values -> int8-packed fp4 (low nibble first).

    Nearest-E2M1 boundaries are applied directly. The former 16-way LUT ``argmin``
    materialised ``values[..., None] - LUT`` (16x the tensor) and dominated
    ``encode_mxfp4_packed``: 41.7 s of 47.5 s for 377M elements on the 39 host CPU.
    Ties resolve to the lower code, exactly like ``argmin`` (``3.0`` is between
    ``2.0`` and ``4.0``; ``0.25`` picks code 0, not 1).
    """
    magnitude = values.abs()
    codes = torch.zeros_like(magnitude, dtype=torch.uint8)
    for threshold in _MXFP4_THRESHOLDS:
        codes = codes + (magnitude > threshold).to(torch.uint8)
    negative = (values < 0) & (codes > 0)
    codes = codes + negative.to(torch.uint8) * 8
    # Same reason as unpack_fp4: split by shape, never by strided index.
    pairs = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)
    return packed.view(torch.int8)


def decode_mxfp4_packed(packed: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    if packed.dtype not in (torch.int8, torch.uint8):
        raise ValueError(
            f"packed fp4 host expects an int8/uint8 container, got {packed.dtype}"
        )
    values = unpack_fp4(packed)
    expanded = scale.repeat_interleave(1, dim=-1)  # placeholder for shape clarity
    scale_f32 = decode_e8m0(scale)
    expanded = scale_f32.repeat_interleave(block, dim=-1)[..., : values.shape[-1]]
    return (values * expanded).to(torch.bfloat16)


def encode_mxfp4_packed(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    blocked = x.float().unflatten(-1, (-1, block))
    amax = blocked.abs().amax(dim=-1, keepdim=True).clamp_min(2.0 ** -127)
    exps = _shared_exponent(amax, 2)
    scale_f32 = _pow2(exps, x)
    values = (blocked / scale_f32).clamp(-MXFP4_MAX, MXFP4_MAX).flatten(-2, -1)
    return pack_fp4(values), encode_e8m0(scale_f32).squeeze(-1)


# -- int8 per output channel ------------------------------------------------
def _per_channel_scale(scale: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Broadcast a per-output-channel scale onto ``weight`` regardless of leading dims.

    Fused MoE experts are ``[experts, out, in]`` with scale ``[experts, out, 1]``;
    plain linears are ``[out, in]`` with scale ``[out, 1]`` or ``[out]``.
    """
    s = scale.to(torch.float32)
    if s.dim() == weight.dim() - 1:  # [..., out] -> [..., out, 1]
        s = s.unsqueeze(-1)
    return s


def decode_int8_per_channel(weight: torch.Tensor, scale: torch.Tensor, block: int = 1) -> torch.Tensor:
    return (weight.to(torch.float32) * _per_channel_scale(scale, weight)).to(torch.bfloat16)


def encode_int8_per_channel(x: torch.Tensor, block: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """LAYOUTS entry for the symmetric mode; see :func:`encode_int8_fresh`."""
    return encode_int8_fresh(x)


def decode_int8_per_channel_rt(weight: torch.Tensor, scale: torch.Tensor,
                               block: int = 1) -> torch.Tensor:
    """Post-prepare (runtime) int8 layout: ``weight`` is ``[in, out]``, ``scale`` is ``[out]``.

    Shape source: measured, not assumed - 206 A3 rc2 FQ_DUMP post-prepare probe on
    Qwen3.6-27B-w8a8 ``mlp.down_proj`` (evidence: ``qwen36-27b-rc2-carrier-int4``). The host
    transposes the weight and flattens the scale during prepare; do not "fix" these shapes
    from checkpoint intuition.

    Identical algebra to :func:`decode_int8_per_channel`, but the broadcast axis is the last one
    because the host has already transposed the weight and flattened the scale.
    """
    if weight.ndim != 2 or weight.dtype != torch.int8:
        raise ValueError("runtime per-channel weight must be a 2-D INT8 tensor")
    if scale.shape != (weight.shape[1],) or not scale.is_floating_point():
        raise ValueError("runtime per-channel scale must be a flat floating tensor of length out")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("runtime per-channel scale must be finite and positive")
    return weight.float() * scale.float()


def encode_int8_per_channel_rt(x: torch.Tensor,
                               block: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-encode an ``[in, out]`` weight; returns int8 codes and a flat ``[out]`` scale.

    Reuses the tested per-output-channel grid by transposing into the checkpoint orientation.
    """
    codes, scale = encode_int8_fresh(x.t().contiguous())
    return codes.t().contiguous(), scale.reshape(-1)


def encode_int8_runtime_on_grid(x: torch.Tensor, host_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode runtime [in, out] on the symmetric host grid (kernel applies no offset)."""
    scale = host_scale.float().reshape(-1, 1)
    codes, new_scale = encode_int8_on_grid(x.t().contiguous(), scale, torch.zeros_like(scale))
    return codes.t().contiguous(), new_scale.flatten()


# -- the two int8 re-encode modes ---------------------------------------------
# Injecting into a quantized host means: decode with the host's own scale, QDQ to the target
# format, then hand the result back in the host's format. "Hand back" has two legitimate
# readings, and which one is correct depends on who reads the tensors afterwards:
#
#   encode_int8_fresh   derive a new symmetric grid (amax/127, clamp -127..127). The injector
#                       owns the grid, so it fits the QDQ'd values exactly. Used by the
#                       host-inline / post-load-carrier routes (api.inject_weights -> proxy.
#                       inject_weight), which write (codes, scale) back to the layer and let
#                       the native path consume the pair as a unit.
#
#                       This mode is symmetric-only, and that is safe *only* because those routes
#                       refuse asymmetric checkpoints up front: ``proxy._check_offset`` raises
#                       NotImplementedError when a layer carries a non-zero ``weight_offset`` and
#                       the layout does not model it. Remove that guard and this encoder silently
#                       drops the zero point. The two must be changed together.
#
#   encode_int8_on_grid reuse the checkpoint's calibrated grid wherever the values still fit
#                       it, widening only the channels that do not (clamp -128..127, and
#                       offset-aware). Used by the overlay route, where the native Ascend
#                       kernel dequantises with ``(code - offset) * scale`` and the scale is
#                       part of the contract with that kernel.
#
# They are NOT the same function and must not be silently swapped: fresh is symmetric about
# zero and ignores any stored zero point, on-grid mirrors the kernel. Both live here, next to
# each other, so the difference is a documented choice rather than two files drifting apart.


def encode_int8_fresh(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """New symmetric per-output-channel grid: ``scale = amax/127``, ``clamp(-127, 127)``."""
    x32 = x.float()
    amax = x32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 127.0  # [..., out, 1]
    q = (x32 / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-1)


def encode_int8_on_grid(
    weight: torch.Tensor, host_scale: torch.Tensor, offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 codes plus fp32 ``(out, 1)`` scales, reusing the host grid where it still fits.

    ``offset`` is the zero point the *kernel* applies, which is not necessarily the one stored
    in the checkpoint (Ascend's W8A8 path never passes ``weight_offset`` to
    ``npu_quant_matmul``; decoding with it shifted every weight by up to ``20*scale`` and
    collapsed a served model). Inputs are not mutated.
    """
    qmax = 127
    qmin = -128
    out = int(weight.shape[0])
    rows = weight.reshape(out, -1).to(torch.float32)
    high = rows.max(dim=1, keepdim=True)[0]
    low = rows.min(dim=1, keepdim=True)[0]
    # q = round(w / scale) + offset, so the representable window shifts with offset.
    positive_room = (qmax - offset).clamp_min(1.0)
    negative_room = (-qmin + offset).clamp_min(1.0)
    required = torch.maximum(high / positive_room, -low / negative_room).clamp_min(1e-9)
    host_scale = host_scale.to(torch.float32).reshape(out, 1)
    # A decoded bf16 value can round past its exact fp32 bound; don't widen in that case.
    high_bf = high.to(torch.bfloat16)
    low_bf = low.to(torch.bfloat16)
    upper = (positive_room * host_scale).to(torch.bfloat16)
    lower = (-negative_room * host_scale).to(torch.bfloat16)
    fits = (high_bf <= upper) & (low_bf >= lower)
    scale = torch.where(fits, host_scale, required)
    quantized = torch.round(rows / scale) + offset
    codes = quantized.clamp(qmin, qmax).to(torch.int8).reshape(weight.shape)
    return codes, scale


def decode_int8_per_group(weight: torch.Tensor, scale: torch.Tensor, block: int = 0) -> torch.Tensor:
    """int8 weight with one scale per (output channel, input group).

    ModelSlim's w8a8_dynamic checkpoints scale along the **input** dimension in groups (128 by
    default), so the scale broadcasts over the last axis and must be repeat_interleaved, not
    broadcast per row like ``int8_per_channel``.
    """
    if block <= 0:
        raise ValueError("int8_per_group needs the group size (block)")
    rows, cols = weight.shape
    scale = scale.to(torch.float32)
    if scale.dim() == 1 and scale.numel() == rows:
        # a 1-D scale is per output channel even in a per-group checkpoint (some layers keep that)
        return decode_int8_per_channel(weight, scale, block)
    flat = scale.reshape(rows, -1)
    if flat.shape[-1] == 1:
        # one value per output row is a per-channel scale: a "group" checkpoint whose experts are
        # actually per-channel is common (compressed-tensors declares group_size but stores one
        # scale per row). Adapt to the tensor, do not trust the declaration.
        return decode_int8_per_channel(weight, scale.reshape(rows), block)
    if flat.shape[-1] * block < cols:
        raise ValueError(
            f"scale has {flat.shape[-1]} group(s) of {block} but the weight has {cols} column(s)")
    expanded = flat.repeat_interleave(block, dim=-1)[:, :cols]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)


def encode_int8_per_group(x: torch.Tensor, block: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-encode with the *checkpoint's* group layout so the scale buffer keeps its shape."""
    if block <= 0:
        raise ValueError("int8_per_group needs the group size (block)")
    x32 = x.float()
    rows, cols = x32.shape
    groups = (cols + block - 1) // block
    amax = x32.abs().reshape(rows, groups, block).amax(dim=-1).clamp_min(1e-8)
    scale = amax / 127.0
    q = (x32.reshape(rows, groups, block) / scale.unsqueeze(-1)).round().clamp(-127, 127)
    return q.reshape(rows, cols).to(torch.int8), scale


def decode_identity(weight: torch.Tensor, scale: torch.Tensor | None = None, block: int = 0) -> torch.Tensor:
    """bf16 host: nothing to decode."""
    return weight


# -- MXFP4 packed, grouped along the *input* axis (runtime MoE layout) -------
# Runtime reality on vllm-ascend (V4.1, measured 2026-12-15):
#   weight (..., in // 2, out) uint8      # two E2M1 per byte, packed along `in`
#   scale  (..., in // (2 * block), out, 2) e8m0
# `in` here is the *unpacked* value dim, so the scale formula is exactly the mxfp8_in
# one: blocks*2*block == in. The infer recipe states the same thing for the kernel:
#   "mxscale: x[..:-1] + [ceil(ceil(EPR/32)/2), 2]", EPR = x[-1] / 2.
def decode_mxfp4_packed_in(packed: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    if packed.dtype not in (torch.int8, torch.uint8):
        raise ValueError(
            f"packed fp4 host expects an int8/uint8 container, got {packed.dtype}"
        )
    lead = packed.shape[:-2]
    in_bytes, out_dim = packed.shape[-2], packed.shape[-1]
    in_dim = in_bytes * 2
    if scale.shape[-2:] != (out_dim, 2) or scale.shape[-3] * 2 * block != in_dim:
        raise ValueError(
            f"mxfp4_packed_in expects scale (..., {max(in_dim // (2 * block), 1)}, {out_dim}, 2), "
            f"got {tuple(scale.shape)} for packed {tuple(packed.shape)}"
        )
    groups2 = scale.shape[-3]
    flat = scale.reshape(*lead, groups2, out_dim, 2).permute(*range(len(lead)), -3, -1, -2)
    flat = flat.reshape(*lead, groups2 * 2, out_dim)
    expanded = decode_e8m0(flat).to(torch.bfloat16).repeat_interleave(block, dim=-2)
    values = unpack_fp4(packed.transpose(-1, -2)).transpose(-1, -2)   # (..., in, out)
    return values * expanded


def encode_mxfp4_packed_in(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    lead = x.shape[:-2]
    in_dim, out_dim = x.shape[-2], x.shape[-1]
    if in_dim % (2 * block) != 0:
        raise ValueError(f"input dim {in_dim} is not a multiple of {2 * block}")
    groups = in_dim // block
    blocked = x.float().reshape(*lead, groups, block, out_dim)
    amax = blocked.abs().amax(dim=-2).clamp_min(2.0 ** -127)
    exps = _shared_exponent(amax, 2)
    scale_f32 = _pow2(exps, x)
    q = (blocked / scale_f32.unsqueeze(-2)).clamp(-MXFP4_MAX, MXFP4_MAX)
    q = q.reshape(*lead, in_dim, out_dim)
    packed = pack_fp4(q.transpose(-1, -2)).transpose(-1, -2).contiguous()
    scale_packed = (
        encode_e8m0(scale_f32)
        .reshape(*lead, groups // 2, 2, out_dim)
        .permute(*range(len(lead)), -3, -1, -2)
        .contiguous()
    )
    return packed, scale_packed


def encode_identity(x: torch.Tensor, block: int = 0) -> tuple[torch.Tensor, None]:
    """bf16 host: write the QDQ result straight back, no scale to re-encode."""
    return x, None


# -- int8 per output channel, asymmetric (modelslim weight_offset) --------
def decode_int8_asym(
    weight: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor | None = None,
    block: int = 1,
) -> torch.Tensor:
    """Ascend antiquant convention: ``dequant = (q - offset) * scale``."""
    q = weight.to(torch.float32)
    if offset is not None:
        o = offset.to(torch.float32)
        q = q - (o.unsqueeze(-1) if o.dim() == weight.dim() - 1 else o)
    return (q * _per_channel_scale(scale, weight)).to(torch.bfloat16)


def encode_int8_asym(x: torch.Tensor, block: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric re-encode with an explicit zero offset (a symmetric target needs no offset)."""
    q, scale = encode_int8_fresh(x)
    return q, scale, torch.zeros_like(scale)


#: layout id -> (decode, encode, weight params, scale params, block size)

# -- MXFP8, grouped along the *input* (reduction) axis, packed E8M0 pairs ----
# Runtime reality on vllm-ascend (V4.1, measured 2026-12-02):
#   weight (..., in, out) float8_e4m3fn
#   scale  (..., in // 64, out, 2)  uint8      # two E8M0 values per entry
def decode_mxfp8_in(weight: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    lead = weight.shape[:-2]
    in_dim, out_dim = weight.shape[-2], weight.shape[-1]
    if scale.shape[-2:] != (out_dim, 2) or scale.shape[-3] * 2 * block != in_dim:
        raise ValueError(
            f"mxfp8_in expects scale (..., {in_dim // (2 * block)}, {out_dim}, 2), "
            f"got {tuple(scale.shape)} for weight {tuple(weight.shape)}"
        )
    groups2 = scale.shape[-3]
    flat = scale.reshape(*lead, groups2, out_dim, 2).permute(*range(len(lead)), -3, -1, -2)
    flat = flat.reshape(*lead, groups2 * 2, out_dim)
    # bf16 math keeps the peak host footprint half of fp32: these tensors are 40 MB+
    expanded = decode_e8m0(flat).to(torch.bfloat16).repeat_interleave(block, dim=-2)
    return weight.to(torch.bfloat16) * expanded


def encode_mxfp8_in(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    lead = x.shape[:-2]
    in_dim, out_dim = x.shape[-2], x.shape[-1]
    if in_dim % (2 * block) != 0:
        raise ValueError(f"input dim {in_dim} is not a multiple of {2 * block}")
    groups = in_dim // block
    blocked = x.float().reshape(*lead, groups, block, out_dim)
    amax = blocked.abs().amax(dim=-2).clamp_min(2.0 ** -127)
    exps = _shared_exponent(amax, 8)
    scale_f32 = _pow2(exps, x)
    q = (blocked / scale_f32.unsqueeze(-2)).clamp(-E4M3_MAX, E4M3_MAX)
    q = q.reshape(*lead, in_dim, out_dim).to(torch.float8_e4m3fn)
    packed = (
        encode_e8m0(scale_f32)
        .reshape(*lead, groups // 2, 2, out_dim)
        .permute(*range(len(lead)), -3, -1, -2)
        .contiguous()
    )
    return q, packed


LAYOUTS: dict[str, tuple[Any, Any, tuple[str, ...], tuple[str, ...], int]] = {
    "mxfp8_in": (
        decode_mxfp8_in,
        encode_mxfp8_in,
        ("weight", "w13_weight", "w2_weight", "weight_list"),
        ("weight_scale", "weight_scale_list"),
        32,
    ),
    "fp8_block32": (
        decode_fp8_block32,
        encode_fp8_block32,
        ("weight",),
        ("weight_scale", "weight_scale_inv", "scale"),
        32,
    ),
    "mxfp8": (decode_mxfp8, encode_mxfp8, ("weight",), ("weight_scale", "weight_scale_inv", "scale"), 32),
    "mxfp4_packed": (
        decode_mxfp4_packed,
        encode_mxfp4_packed,
        ("weight", "w13_weight", "w2_weight"),
        ("weight_scale", "w13_weight_scale", "w2_weight_scale", "scale"),
        32,
    ),
    "mxfp4_packed_w2": (
        decode_mxfp4_packed,
        encode_mxfp4_packed,
        ("w2_weight",),
        ("w2_weight_scale",),
        32,
    ),
    "mxfp4_packed_in": (
        decode_mxfp4_packed_in,
        encode_mxfp4_packed_in,
        ("w13_weight", "w2_weight"),
        ("w13_weight_scale", "w2_weight_scale"),
        32,
    ),
    "int8_per_channel_asym": (
        decode_int8_asym,
        encode_int8_asym,
        ("weight", "w13_weight", "w2_weight"),
        ("weight_scale", "w13_weight_scale", "w2_weight_scale", "scale"),
        1,
    ),
    "bf16": (decode_identity, encode_identity, ("weight", "w13_weight", "w2_weight"), (), 0),
    "bf16_w2": (decode_identity, encode_identity, ("w2_weight",), (), 0),
    "int8_per_group": (
        decode_int8_per_group,
        encode_int8_per_group,
        ("weight",),
        ("weight_scale", "scale"),
        128,
    ),
    "int8_per_channel": (
        decode_int8_per_channel,
        encode_int8_per_channel,
        ("weight", "w13_weight", "w2_weight"),
        ("weight_scale", "w13_weight_scale", "w2_weight_scale", "scale"),
        1,
    ),
    "int8_per_channel_rt": (
        decode_int8_per_channel_rt,
        encode_int8_per_channel_rt,
        ("weight", "w13_weight", "w2_weight"),
        ("weight_scale", "w13_weight_scale", "w2_weight_scale", "scale"),
        1,
    ),
}


# -- declarative description of every preset ---------------------------------
# The functions above stay the implementation; this layer says *what* each layout is, so a
# combination can be validated instead of discovered during a load. `check_presets()` asserts the
# two stay in step, and the byte-level behaviour is unchanged by construction (same functions).
@dataclass(frozen=True)
class Format:
    """What a layout means: numeric kind, widths, scale representation, granularity."""

    name: str
    kind: str                      # "int" | "fp" | "identity"
    bits: int
    exp: int | None = None         # fp only: exponent bits
    man: int | None = None         # fp only: mantissa bits
    scale_dtype: str | None = None  # "e8m0" | "e4m3" | "fp32" | None
    granularity: str = "none"      # "channel" | "group" | "block2d" | "none"
    block: int = 0
    symmetric: bool = True
    packed: bool = False
    zero_point: bool = False

    def validate(self) -> None:
        if self.kind == "fp":
            if self.exp is None or self.man is None:
                raise ValueError(f"{self.name}: an fp format needs exp and man")
            if self.exp + self.man + 1 != self.bits:
                raise ValueError(
                    f"{self.name}: sign + exp({self.exp}) + man({self.man}) != bits({self.bits})")
        elif self.kind == "int":
            if self.exp is not None or self.man is not None:
                raise ValueError(f"{self.name}: an int format has no exp/man")
        elif self.kind != "identity":
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")
        if self.scale_dtype not in (None, "e8m0", "e4m3", "e5m2", "fp32"):
            raise ValueError(f"{self.name}: unsupported scale dtype {self.scale_dtype!r}")
        if self.scale_dtype == "e8m0" and self.granularity not in ("group", "block2d"):
            raise ValueError(
                f"{self.name}: an e8m0 scale is a per-group/block power of two, not {self.granularity}")
        if self.granularity == "group" and self.block <= 0:
            raise ValueError(f"{self.name}: group granularity needs a block size")
        if self.granularity == "block2d" and self.block <= 0:
            raise ValueError(f"{self.name}: block2d granularity needs a block size")
        if self.packed and self.bits > 4:
            raise ValueError(f"{self.name}: packing only makes sense below 8 bits")
        if self.symmetric and self.zero_point:
            raise ValueError(f"{self.name}: symmetric and zero_point are mutually exclusive")
        if self.kind == "identity" and (self.scale_dtype or self.granularity != "none"):
            raise ValueError(f"{self.name}: an identity/bf16 layout carries no scale")


FORMATS: dict[str, Format] = {
    "bf16": Format("bf16", "identity", 16),
    "bf16_w2": Format("bf16_w2", "identity", 16),
    "int8_per_channel": Format("int8_per_channel", "int", 8, scale_dtype="fp32",
                               granularity="channel", block=1),
    "int8_per_channel_rt": Format("int8_per_channel_rt", "int", 8, scale_dtype="fp32",
                                  granularity="channel", block=1),
    "int8_per_channel_asym": Format("int8_per_channel_asym", "int", 8, scale_dtype="fp32",
                                    granularity="channel", block=1, symmetric=False,
                                    zero_point=True),
    "int8_per_group": Format("int8_per_group", "int", 8, scale_dtype="fp32",
                             granularity="group", block=128),
    "fp8_block32": Format("fp8_block32", "fp", 8, exp=4, man=3, scale_dtype="e8m0",
                          granularity="block2d", block=32),
    "mxfp8": Format("mxfp8", "fp", 8, exp=4, man=3, scale_dtype="e8m0",
                    granularity="group", block=32),
    "mxfp8_in": Format("mxfp8_in", "fp", 8, exp=4, man=3, scale_dtype="e8m0",
                       granularity="group", block=32),
    "mxfp4_packed": Format("mxfp4_packed", "fp", 4, exp=2, man=1, scale_dtype="e8m0",
                           granularity="group", block=32, packed=True),
    "mxfp4_packed_w2": Format("mxfp4_packed_w2", "fp", 4, exp=2, man=1, scale_dtype="e8m0",
                              granularity="group", block=32, packed=True),
    "mxfp4_packed_in": Format("mxfp4_packed_in", "fp", 4, exp=2, man=1, scale_dtype="e8m0",
                              granularity="group", block=32, packed=True),
}

for _format in FORMATS.values():
    _format.validate()


def format_of(name: str) -> Format:
    if name not in FORMATS:
        raise KeyError(f"unknown layout {name!r}; known: {sorted(FORMATS)}")
    return FORMATS[name]


def check_presets() -> None:
    """Every implementation preset must have a description, and vice versa."""
    missing = sorted(set(LAYOUTS) - set(FORMATS))
    extra = sorted(set(FORMATS) - set(LAYOUTS))
    if missing or extra:
        raise AssertionError(
            f"layout/format mismatch: without description {missing}, without implementation {extra}")
    for name, entry in LAYOUTS.items():
        described = FORMATS[name]
        if described.block != entry[4]:
            raise AssertionError(
                f"{name}: format says block={described.block}, implementation says {entry[4]}")
