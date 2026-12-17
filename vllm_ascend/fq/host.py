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
"""Host profiles for the insert/adapt pipeline.

A host profile owns the *host* numeric format a real W8A8 scheme would use:
weight decode/encode at the host's precision, one-time post-load preparation,
and the linear ``apply``.  The QDQ insertion layer is built on top of it, so a
host can be swapped (bf16 identity vs. real INT8) without touching the pipeline.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .quantizers.axis import encode_int8_channel_weights

__all__ = [
    "FP8BlockHostProfile",
    "Int8GroupHostProfile",
    "MXHostProfile",
    "IdentityHostProfile",
    "IntHostProfile",
    "Int8DynamicHostProfile",
    "Int8ReplaceHostProfile",
    "Int8StaticHostProfile",
    "CompressedTensorsHostProfile",
    "DelegatingHostProfile",
    "moe_param_names",
]

def moe_param_names(layer: torch.nn.Module, gemm: str) -> tuple[str, str, str | None]:
    """Attribute names of one expert GEMM's INT8 weight / scale / zero point.

    ``gemm`` is ``"w13"`` or ``"w2"``. ModelSlim W8A8 names the zero point
    ``<gemm>_weight_offset``; compressed-tensors MoE names it
    ``<gemm>_weight_zero_point`` and may omit it entirely for symmetric formats.
    """
    weight = f"{gemm}_weight"
    scale = f"{gemm}_weight_scale"
    zero_point = None
    for candidate in ("weight_offset", "weight_zero_point"):
        if hasattr(layer, f"{gemm}_{candidate}"):
            zero_point = f"{gemm}_{candidate}"
            break
    return weight, scale, zero_point

#: Symmetric INT8 weight quantization qmax (mirrors the core INT codec).
class IdentityHostProfile:
    """bf16 host: the weight is used as-is, with no host-side quantization."""

    is_identity = True
    name = "bf16"

    def prepare_weights_after_loading(self, layer: torch.nn.Module, scheme) -> None:
        return None

    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        """Identity host = the checkpoint already holds float weights; nothing to decode.

        A quantized checkpoint routed here would be silently treated as if its int8/fp8
        storage were real values - refuse instead, so a wrong `host` cannot produce
        plausible-looking garbage.
        """
        weight = layer.weight.data
        if not weight.is_floating_point():
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: identity (bf16) host got {weight.dtype} "
                "weights. This layer is stored low-precision, so a bf16 host would drop the host's own "
                "quantisation and replace its kernel - the result measures something other than the "
                "deployed model (and usually does not fit in memory). Declare the layer's host pair in "
                "`hosts` instead; the pipeline will then decode -> inject -> re-encode on the host layout."
            )
        return weight

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        layer.weight.data = weight

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)


class _DelegatingWeightProfile:
    """Shared skeleton for hosts that own storage but delegate declaration and compute.

    A profile in this family never implements a kernel: it decodes the stored weight so the
    target QDQ runs on real values, re-encodes it back into the host's own layout, and hands
    parameter declaration / preparation / compute to the host's scheme (``base``). What
    differs per subclass is only *which* base it needs and how the bytes are decoded -
    which is why int4 is a **sibling** of int8, not a kind of int8.
    """

    is_identity = False
    name = "host"

    def __init__(self, base=None) -> None:
        if base is None:
            base = self._default_base()
        self.base = base
        self._prepared_layers: set[int] = set()

    def _default_base(self):
        """The scheme this host delegates to when the caller does not pass one."""
        raise ValueError(
            f"[fake_quant_pipeline] {type(self).__name__} needs the checkpoint's own scheme "
            "(base); this host has no default one."
        )

    def prepare_weights_after_loading(self, layer: torch.nn.Module, scheme) -> None:
        """Run the base scheme's preparation (transpose/NZ/scale) exactly once."""
        key = id(layer)
        if os.environ.get("FQ_DEBUG"):
            prefix = getattr(layer, "prefix", type(layer).__name__)
            already = key in self._prepared_layers
            print(f"[fq-trace] prepare {prefix} first_time={not already} "
                  f"weight_shape={tuple(layer.weight.data.shape)}", flush=True)
        if key in self._prepared_layers:
            return None
        self.base.process_weights_after_loading(layer)
        self._prepared_layers.add(key)
        return None

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self.base.apply(layer, x, bias)


class Int8DynamicHostProfile(_DelegatingWeightProfile):
    """W8A8_DYNAMIC host: decode to bf16 for the target QDQ, re-encode to INT8."""

    is_identity = False
    name = "int8"

    def __init__(self, base=None, grid: str | None = None) -> None:
        #: int8 re-encode grid (work-34 M2): None/"on_grid" reuse the host calibration
        #: grid (default, unchanged); "fresh" derives a new symmetric grid.
        if grid is not None and grid not in ("fresh", "on_grid"):
            raise ValueError(
                f"[fake_quant_pipeline] {type(self).__name__} grid must be 'fresh' or "
                f"'on_grid' (the two int8 re-encode grids), got {grid!r}.")
        super().__init__(base=base)
        self._grid = grid

    def _default_base(self):
        # Imported lazily: the w8a8 package imports the fake_quant_pipeline package,
        # so a module-level import here is circular.
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

        return AscendW8A8DynamicLinearMethod()

    # ------------------------------------------------------------------
    # host parameter names: Ascend W8A8 uses weight_offset, compressed-tensors
    # (llm-compressor) uses weight_zero_point; both are symmetric (zeros) here.
    # ------------------------------------------------------------------
    @staticmethod
    def _zero_point(layer: torch.nn.Module):
        for name in ("weight_offset", "weight_zero_point"):
            value = getattr(layer, name, None)
            if value is not None:
                return name, value
        return None, None

    # ------------------------------------------------------------------
    # weight: decode -> (target QDQ inserted by the caller) -> re-encode
    # ------------------------------------------------------------------
    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        if layer.weight.dtype != torch.int8:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: insert int8 host expects an int8 base weight, "
                f"got {layer.weight.dtype}; the layer does not hold the W8A8 base layout."
            )
        scale = getattr(layer, "weight_scale", None)
        if scale is None or scale.dim() != 2 or scale.shape[1] != 1:
            shape = None if scale is None else tuple(scale.shape)
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: insert int8 host expects a per-output-channel "
                f"weight_scale of shape [out, 1], got {shape}."
            )
        offset = self._offset_float(layer)
        decoded = (layer.weight.data.to(torch.float32) - offset) * layer.weight_scale.data
        return decoded.to(torch.bfloat16)

    #: The stored zero point is **not** part of this backend's decode contract. Three
    #: independent pieces of evidence, in increasing strength:
    #:
    #: 1. The kernel signature. ``w8a8_dynamic.py::apply`` calls
    #:    ``npu_quant_matmul(quantized_x, layer.weight, layer.weight_scale,
    #:    pertoken_scale=..., bias=..., output_dtype=...)`` - there is no offset argument.
    #: 2. The producer's own documentation. ``vllm_ascend/quantization/method_adapters.py``
    #:    lists ``weight_offset`` in ``get_computed_params()`` ("computed, not loaded from
    #:    checkpoint") and annotates it "Zero for symmetric quantization". On the main path it
    #:    is a placeholder that stays zero, not data read from the checkpoint.
    #: 3. The tree. ``grep -rn "zero_points" vllm_ascend/`` finds nothing, and ``weight_offset``
    #:    only appears under ``_310p/`` and ``w8a8_static`` - neither is the A2/A3 path.
    #:
    #: Measurement agrees: decoding with the stored offset shifted every weight by up to
    #: 20*scale (~0.4 against a std of 0.01) and collapsed a served model from mean logprob
    #: -1.78 to -11.50. So this is not a convenience flag - the injector must mirror the kernel.
    #:
    #: Revisit only if a 310P or ``w8a8_static`` target is added: those paths do create and
    #: flatten ``weight_offset``, and whether their kernels consume it has not been checked.
    use_offset = False

    def _offset_float(self, layer: torch.nn.Module) -> torch.Tensor:
        """Per-output-channel zero point actually used by the host kernel (zeros here)."""
        weight = layer.weight.data
        out = int(weight.shape[0])
        zeros = torch.zeros((out, 1), dtype=torch.float32, device=weight.device)
        if not self.use_offset:
            return zeros
        _, zero = self._zero_point(layer)
        if zero is None:
            return zeros
        return zero.data.to(device=weight.device, dtype=torch.float32)

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        """Write INT8 weights and scales, leaving the stored offset untouched.

        Default re-encode is on-grid: reuse the host calibration scale, which is the
        Ascend kernel's dequant contract. ``grid="fresh"`` (declared per layer through
        ``hosts``) derives a new symmetric grid instead; it is refused for a layer with
        a nonzero offset, which fresh would silently drop.
        """
        weight_shape = layer.weight.data.shape
        host_scale = layer.weight_scale.data
        offset = self._offset_float(layer)
        if self._grid == "fresh":
            if offset is not None and bool(offset.any()):
                raise ValueError(
                    "[fake_quant_pipeline] grid='fresh' would silently drop the asymmetric "
                    "zero point; 'on_grid' is the only legal grid for this layer.")
            from .codecs import encode_int8_fresh

            codes, scale = encode_int8_fresh(weight)
        else:
            codes, scale = encode_int8_channel_weights(weight, host_scale, offset)
        layer.weight.data = codes.reshape(weight_shape)
        layer.weight_scale.data = scale.to(host_scale.dtype).reshape(host_scale.shape)


class Int8ReplaceHostProfile(Int8DynamicHostProfile):
    """W8A8_DYNAMIC checkpoint, replace semantics: target QDQ is the only quantiser.

    Insert (``host="int8"``) keeps the native INT8 dynamic quantiser and kernel and
    stacks the target QDQ before them (double quantization).  Replace decodes the
    stored INT8 weight once, applies the target weight QDQ, **replaces** the stored
    INT8 parameter with the bf16 compute weight (freeing the INT8 storage), and runs
    the activation target QDQ once before ``F.linear`` - the native INT8 quantiser and
    matmul are not called.  Declaration still comes from the native W8A8 scheme so the
    checkpoint loader maps the checkpoint tensors; post-load preparation is skipped
    because the INT8 layout is never consumed.
    """

    is_identity = False
    name = "int8_replace"

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        # Replace (not shadow) the stored parameter: keeping the INT8 tensor alive next to
        # the bf16 copy doubles memory and makes full-model replace need ~3x the checkpoint.
        layer.weight = torch.nn.Parameter(
            weight.detach().to(torch.bfloat16).contiguous(), requires_grad=False
        )

    def prepare_weights_after_loading(self, layer: torch.nn.Module, scheme) -> None:
        weight = getattr(layer, "weight", None)
        if weight is not None and weight.is_floating_point():
            # The INT8 parameter was replaced by the bf16 target weight; the native
            # transpose/NZ preparation must not run on it.
            return None
        return super().prepare_weights_after_loading(layer, scheme)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        weight = getattr(layer, "weight", None)
        if weight is not None and weight.is_floating_point():
            return F.linear(x, weight.to(x.dtype), bias)
        # No target weight was injected for this layer: preserve the native host path.
        return self.base.apply(layer, x, bias)


class Int8StaticHostProfile(Int8DynamicHostProfile):
    """W8A8 static host: per-tensor calibrated activation scale, per-channel int8 weights.

    The **weight layout is identical** to the dynamic host - int8 codes plus a
    per-output-channel symmetrical scale - so decode/encode stay shared. What differs is
    where the scale is authoritative, and that difference is why this cannot be the same
    profile:

    * ``W8A8_DYNAMIC`` stores ``weight_scale``; the kernel takes it directly.
    * ``W8A8`` (static, ModelSlim) stores ``deq_scale = input_scale * weight_scale`` and
      **need not store** ``weight_scale`` at all - ``process_weights_after_loading``
      recovers it as ``deq_scale / input_scale`` (``w8a8_static.py:156``). Decoding from
      ``weight_scale`` here would read an empty placeholder, because injection runs
      *before* that recovery step.

    So decode goes through ``deq_scale``, and every write preserves the one invariant the
    downstream fused quantities depend on:

        input_scale * weight_scale == deq_scale

    That matters beyond ``deq_scale`` itself: the producer folds the layer bias into an
    int32 ``quant_bias = round(bias / deq_scale)``
    (``amct_pytorch/optimizer/insert_bias_quant_pass.py:61``), which cannot be recomputed
    from the layer and is never touched here. Keeping ``deq_scale`` fixed is what keeps it
    correct.

    The base scheme is the static one, so parameter declaration
    (``input_scale``/``deq_scale``/``quant_bias``), the post-load preparation and the
    kernel all stay the vendor's.
    """

    name = "int8_static"

    def __init__(self, base=None, grid: str | None = None) -> None:
        if base is None:
            # Lazily: the w8a8 package imports the fake_quant_pipeline package.
            from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod

            base = AscendW8A8LinearMethod()
        super().__init__(base=base, grid=grid)

    # ------------------------------------------------------------------
    # deq_scale is the authority; weight_scale is derived from it
    # ------------------------------------------------------------------
    @staticmethod
    def _deq_scale_float(layer: torch.nn.Module) -> torch.Tensor:
        """Per-output-channel ``deq_scale`` as float32, unpacking the FP16 bit convention."""
        deq = getattr(layer, "deq_scale", None)
        if deq is None:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: static int8 host expects a "
                "`deq_scale` parameter. A checkpoint without it is not a static W8A8 layout - "
                "route the layer to host='int8_dynamic' instead of guessing. (A "
                "compressed-tensors checkpoint belongs on host='compressed-tensors': it stores "
                "`weight_scale`/`input_scale` and computes the fused scale itself.)"
            )
        deq = deq.data
        if deq.dtype == torch.int64:
            # FP16 quant_matmul stores the FP32 bits in the low 32 bits (w8a8_static.py:161).
            deq = deq.to(torch.int32).view(torch.float32)
        return deq.reshape(-1).to(torch.float32)

    @staticmethod
    def _input_scale_float(layer: torch.nn.Module) -> float:
        scale = getattr(layer, "input_scale", None)
        if scale is None:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: static int8 host expects a "
                "per-tensor `input_scale` (the calibrated activation scale). Without it the "
                "layer is not running static activation quantisation."
            )
        value = float(scale.data.reshape(-1)[0].to(torch.float32))
        if value == 0.0:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: static int8 host got "
                "input_scale == 0, which cannot describe a real activation range."
            )
        return value

    def _weight_scale(self, layer: torch.nn.Module) -> torch.Tensor:
        """``[out, 1]`` per-channel scale implied by ``deq_scale``, as the host stores it."""
        scale = (self._deq_scale_float(layer) / self._input_scale_float(layer)).reshape(-1, 1)
        dtype = getattr(layer.weight_scale, "dtype", torch.float32)
        return scale.to(dtype)

    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        if layer.weight.dtype != torch.int8:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: static int8 host expects an int8 "
                f"base weight, got {layer.weight.dtype}."
            )
        offset = self._offset_float(layer)
        decoded = (layer.weight.data.to(torch.float32) - offset) * self._weight_scale(layer).to(torch.float32)
        return decoded.to(torch.bfloat16)

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        """Write codes; touch the scales only when the grid actually moved.

        ``deq_scale`` is the checkpoint's authority here, and the producer already folded
        the layer bias into ``quant_bias = round(bias / deq_scale)``. Rewriting the scale on
        a round trip that did not change it would perturb that fold for no reason, so the
        scales are left exactly as loaded unless ``encode_int8_on_grid`` widened a row.
        """
        weight_shape = layer.weight.data.shape
        input_scale = self._input_scale_float(layer)
        grid = (self._deq_scale_float(layer) / input_scale).reshape(-1, 1)
        codes, scale = encode_int8_channel_weights(weight, grid, self._offset_float(layer))
        layer.weight.data = codes.reshape(weight_shape)

        new_grid = scale.reshape(-1).to(torch.float32)
        if torch.equal(new_grid, grid.reshape(-1)):
            return  # same grid: leave weight_scale/deq_scale untouched

        layer.weight_scale.data = new_grid.to(layer.weight_scale.dtype).reshape(layer.weight_scale.shape)
        deq = new_grid * input_scale
        stored = layer.deq_scale.data
        if stored.dtype == torch.int64:
            layer.deq_scale.data = deq.view(torch.int32).to(torch.int64).reshape(stored.shape)
        else:
            layer.deq_scale.data = deq.to(stored.dtype).reshape(stored.shape)


def _unpack_int4(packed: torch.Tensor, order: str = "low_first") -> torch.Tensor:
    """int32 lanes -> int4 values along the **last** axis (two's complement)."""
    raw = packed.to(torch.int32)
    low = (raw & 0xF).to(torch.int8)
    high = ((raw >> 4) & 0xF).to(torch.int8)
    low = torch.where(low > 7, low - 16, low)
    high = torch.where(high > 7, high - 16, high)
    stacked = torch.stack((low, high), dim=-1)
    if order != "low_first":
        stacked = stacked.flip(-1)
    return stacked.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _pack_int4(values: torch.Tensor, order: str = "low_first") -> torch.Tensor:
    """int4 values along the **last** axis -> int32 lanes (inverse of _unpack_int4)."""
    flat = values.to(torch.int32).reshape(*values.shape[:-1], values.shape[-1] // 2, 2)
    if order != "low_first":
        flat = flat.flip(-1)
    nibbles = flat & 0xF
    return (nibbles[..., 0] | (nibbles[..., 1] << 4)).to(torch.int32)


def check_int4_layout(packed: torch.Tensor, unpacked_last_dim: int) -> None:
    """Validate only what the tensor can prove: dtype and 2-nibbles-per-lane packing.

    Nibble **order** is deliberately NOT inferred here. pack(unpack(w, o), o) == w holds
    for every ``o``, so the bytes cannot tell us which nibble is the first element - only a
    end-to-end identity check against a reference can. The order is therefore an explicit
    declaration (``nibble_order``), never a guess.
    """
    # ``uint8`` is what the real products ship: DeepSeek-V4-Flash MXFP4 stores an expert
    # weight as ``uint8 [2048, 2048]`` for 4096 logical inputs (two nibbles per byte).
    # Accepting only signed lanes made every genuine MXFP4 checkpoint fail this check.
    if packed.dtype not in (torch.uint8, torch.int8, torch.int32, torch.int64):
        raise ValueError(
            f"[fake_quant_pipeline] int4 host expects packed integer weights, got {packed.dtype}."
        )
    lanes = packed.shape[-1]
    if lanes * 2 != unpacked_last_dim:
        raise ValueError(
            f"[fake_quant_pipeline] int4 host layout mismatch: packed last dim {lanes} * 2 != "
            f"unpacked last dim {unpacked_last_dim}."
        )


class IntHostProfile(_DelegatingWeightProfile):
    """INT host whose weight bit-width is a parameter (4 or 8).

    ``bits=8`` **composes** an :class:`Int8DynamicHostProfile` - the int8 storage and compute
    are exactly what it needs, so it reuses them instead of inheriting a class it is not a
    kind of. ``bits=4`` adds packed-int4 decode/encode driven by the layer's own
    ``packed_dim``/``packed_factor``, and requires the checkpoint's own scheme as ``base``:
    this vllm-ascend version registers ``W4A16`` for ``moe`` only, so there is no linear
    scheme to own int4 storage/compute (falling back to the int8 scheme would drive an int4
    packed weight through an int8 kernel - silently wrong). The nibble order is never
    assumed: it is proven byte-exact against the stored tensor at preparation time, and a
    layout that cannot be reproduced is refused instead of silently decoded wrong.
    """

    def __init__(self, bits: int = 8, base=None, nibble_order: str = "low_first") -> None:
        if bits not in (4, 8):
            raise ValueError(f"[fake_quant_pipeline] int host supports bits 4 or 8, got {bits}.")
        if nibble_order not in ("low_first", "high_first"):
            raise ValueError(
                f"[fake_quant_pipeline] int4 nibble_order must be 'low_first' or 'high_first', got {nibble_order!r}."
            )
        self.bits = bits
        self.nibble_order = nibble_order
        self.name = f"int{bits}"
        if bits == 8:
            self._int8 = Int8DynamicHostProfile(base=base)
            super().__init__(base=self._int8.base)
        else:
            if base is None:
                raise ValueError(
                    "[fake_quant_pipeline] int4 host needs the checkpoint's own scheme (base): "
                    "'W4A16' is registered for 'moe' only in this vllm-ascend version, so no "
                    "linear scheme owns the int4 storage/compute."
                )
            self._int8 = None
            super().__init__(base=base)

    # -- int4 helpers -----------------------------------------------------
    def _order(self, layer: torch.nn.Module) -> str:
        """Declared order, validated against the tensor's packing shape (not inferred)."""
        factor = self._group_axis(layer)
        check_int4_layout(layer.weight.data, layer.weight.data.shape[-1] * 2)
        if factor % 2:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: int4 group size {factor} must be even."
            )
        return self.nibble_order

    def _group_axis(self, layer: torch.nn.Module) -> int:
        """Group size along the reduction axis, taken from the layer's packed metadata."""
        factor = getattr(layer, "packed_factor", None)
        if not factor:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: int4 host needs packed_factor on the layer."
            )
        return int(factor)

    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        if self.bits == 8:
            return self._int8.decode_weight(layer)
        order = self._order(layer)
        packed = layer.weight.data
        unpacked = _unpack_int4(packed, order).to(torch.float32)
        scale = getattr(layer, "weight_scale", None)
        if scale is None:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: int4 host needs weight_scale."
            )
        group = self._group_axis(layer)
        if unpacked.shape[-1] % group:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: unpacked last dim {unpacked.shape[-1]} "
                f"is not a multiple of the int4 group size {group}."
            )
        # the scale is per *group* over the unpacked reduction dim
        expanded = scale.data.to(torch.float32).repeat_interleave(group, dim=-1)
        if expanded.shape[-1] != unpacked.shape[-1]:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: weight_scale expands to "
                f"{tuple(expanded.shape)} but the unpacked weight is {tuple(unpacked.shape)}."
            )
        decoded = unpacked * expanded
        return decoded.to(torch.bfloat16)

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        if self.bits == 8:
            return self._int8.encode_weight(layer, weight)
        order = self._order(layer)
        group = self._group_axis(layer)
        qmax = 7
        flat = weight.to(torch.float32)
        grouped = flat.reshape(*flat.shape[:-1], flat.shape[-1] // group, group)
        scale = (grouped.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-9)
        quantized = torch.round(grouped / scale).clamp(-qmax - 1, qmax)
        quantized = quantized.reshape(flat.shape)
        layer.weight.data = _pack_int4(quantized.to(torch.int8), order).reshape(layer.weight.data.shape)
        scale_shape = layer.weight_scale.data.shape
        layer.weight_scale.data = scale.reshape(scale_shape).to(layer.weight_scale.data.dtype)


#: e4m3 largest finite magnitude (used to derive a per-block scale from amax).
FP8_E4M3_MAX = 448.0


def _scale_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Normalise a block scale to float32, decoding the e8m0 exponent form if present.

    DeepSeek V4/V4.1 store block scales as ``float8_e8m0fnu``: the byte is a biased
    binary exponent (value = 2 ** (byte - 127), 0x7f == 1.0). Multiplying an fp8 weight by
    such a scale needs the decoded float, not the raw byte.
    """
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None and scale.dtype == e8m0:
        raw = scale.contiguous().view(torch.uint8).to(torch.int32)
        return torch.pow(2.0, (raw - 127).to(torch.float32))
    if scale.dtype == torch.uint8:
        # AMCT-deployed MX products store the E8M0 exponent as a **raw uint8 byte**
        # (measured on DeepSeek-V4-Flash-MXFP8/MXFP4): same value = 2 ** (byte - 127).
        return torch.pow(2.0, (scale.to(torch.int32) - 127).to(torch.float32))
    return scale.to(torch.float32)



def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


class CompressedTensorsHostProfile(Int8DynamicHostProfile):
    """INT8 host produced by llm-compressor / compressed-tensors checkpoints.

    Same insert semantics as :class:`Int8DynamicHostProfile` (decode the host
    INT8 weight, insert the target QDQ, re-encode symmetrically), but the base
    scheme comes from :class:`AscendCompressedTensorsConfig` instead of the
    ModelSlim W8A8 scheme, and the zero-point parameter is named
    ``weight_zero_point``.
    """

    is_identity = False
    name = "compressed-tensors"

    def __init__(self, base) -> None:
        super().__init__(base=base)

    def check_static_branch(self) -> None:
        """Refuse when the base is a static scheme whose branch key is now wrong.

        ``AscendW8A8LinearMethod.process_weights_after_loading`` picks its scale recovery
        from the **live** quant config:

            if self.quant_method == "compressed-tensors":
                deq_scale = input_scale * weight_scale        # the CT producer's convention
            else:
                weight_scale = deq_scale / input_scale        # ModelSlim's recovery

        ``self.quant_method`` is captured in ``__init__`` from
        ``get_current_vllm_config().quant_config.get_name()``. This overlay *replaces* that
        config, so the name is ours and a compressed-tensors static checkpoint takes the
        ModelSlim branch: it rewrites ``weight_scale`` from a ``deq_scale`` placeholder that
        no checkpoint tensor ever loaded. The parameter exists (it is declared by
        ``get_perchannel_param``), so nothing raises - the layer just starts computing with a
        garbage scale. Fail here instead.
        """
        captured = getattr(self.base, "quant_method", None)
        if captured is None or captured == "compressed-tensors":
            return
        raise NotImplementedError(
            f"[fake_quant_pipeline] compressed-tensors host got a static W8A8 base scheme "
            f"whose quant_method branch key is {captured!r} instead of 'compressed-tensors'. "
            "That scheme would take ModelSlim's `weight_scale = deq_scale / input_scale` "
            "recovery, but a compressed-tensors checkpoint never loads `deq_scale` - the "
            "rewrite would silently corrupt the weight scale. The overlay renames the quant "
            "config, which is what loses the original branch key: use host='int8_dynamic' "
            "for this checkpoint (compressed-tensors int8 weights are per-channel int8 either "
            "way), or serve it with its native config and inject only the activation axis."
        )

    def prepare_weights_after_loading(self, layer: torch.nn.Module, scheme) -> None:
        self.check_static_branch()
        return super().prepare_weights_after_loading(layer, scheme)
class DelegatingHostProfile:
    """Host whose numeric format is owned by the checkpoint's own scheme.

    Phase 1 of the delegating-host design: the *compute* is delegated wholesale
    (``apply``), and the host's own ``process_weights_after_loading`` builds the
    storage layout. Nothing here decodes or re-encodes weights, so activation-axis
    injection works on any host format (MXFP8 / INT4 / FP8 / ...), while weight-axis
    injection is refused with a clear error instead of guessing a scale layout.

    Weight decode/encode arrive in a later phase, keyed by storage layout family
    (int_sym/int_asym/int_group/fp8/mxfp), not by quant method class.
    """

    is_identity = False
    name = "delegating"

    def __init__(self, base) -> None:
        if base is None:
            raise ValueError("[fake_quant_pipeline] host='delegating' requires the host scheme (base).")
        self.base = base

    # -- storage layout: owned by the host scheme -------------------------
    def prepare_weights_after_loading(self, layer: torch.nn.Module, scheme) -> None:
        self.base.process_weights_after_loading(layer)

    # -- compute: delegated wholesale -------------------------------------
    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self.base.apply(layer, x, bias)

    # -- weight axis: not in phase 1 --------------------------------------
    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        raise NotImplementedError(
            "[fake_quant_pipeline] host='delegating' does not decode weights yet: the weight axis "
            "needs a layout-family adapter (int_sym/int_group/fp8/mxfp). Use the activation axis "
            "only, or exclude the weight axis for this layer."
        )

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        raise NotImplementedError(
            "[fake_quant_pipeline] host='delegating' cannot re-encode weights yet; insert semantics "
            "on this host are unavailable until the layout-family encoder lands."
        )


class FP8BlockHostProfile(DelegatingHostProfile):
    """FP8 host with 128x128 block scales (DeepSeek V4/V4.1 native: ``quant_method=fp8``).

    Compute stays the vendor scheme's (fp8 kernel), so this profile only owns the
    **weight** axis: decode ``fp8 * scale`` to bf16 for the target QDQ, then re-encode with a
    freshly derived per-block scale. That keeps path B (kernel unchanged).

    ``scale_fmt=ue8m0`` means scales are powers of two: encoding rounds the block scale up
    to the next power of two, which is exactly what the checkpoint format stores.
    """

    name = "fp8_block"
    is_identity = False

    def __init__(self, base, block: int = 128, ue8m0: bool | None = None, rounding: str = "ceil") -> None:
        """``rounding`` picks how a block scale snaps to the ue8m0 grid.

        Producers disagree here: some round the exponent up (never clip), some round to
        nearest. The rule is the host's, so it is declared, not assumed.
        """
        super().__init__(base=base)
        self.block = int(block)
        # ``None`` = follow the checkpoint: e8m0 scale bytes are power-of-two by definition,
        # float32 scales are not (forcing pow2 there would break the round trip).
        self.ue8m0 = ue8m0
        if rounding not in ("ceil", "nearest"):
            raise ValueError(f"[fake_quant_pipeline] fp8 scale rounding must be 'ceil' or 'nearest', got {rounding!r}.")
        self.rounding = rounding

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _scale_tensor(layer: torch.nn.Module):
        for name in ("weight_scale_inv", "weight_scale", "scale"):
            value = getattr(layer, name, None)
            if value is not None:
                return name, value.data
        raise ValueError(
            f"[fake_quant_pipeline] {type(layer).__name__}: fp8 host needs a block scale "
            "(weight_scale_inv / weight_scale / scale)."
        )

    def _expand(self, scale: torch.Tensor, out: int, inp: int) -> torch.Tensor:
        block = self.block
        want = (_ceil_div(out, block), _ceil_div(inp, block))
        if tuple(scale.shape) != want:
            raise ValueError(
                f"[fake_quant_pipeline] fp8 block scale shape {tuple(scale.shape)} != expected {want} "
                f"for weight {out}x{inp} with block {block}."
            )
        expanded = scale.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
        return expanded[:out, :inp]

    # -- weight axis ------------------------------------------------------
    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        weight = layer.weight.data
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: fp8 block host expects an fp8 weight, "
                f"got {weight.dtype}."
            )
        _, scale = self._scale_tensor(layer)
        expanded = self._expand(_scale_to_float(scale), weight.shape[0], weight.shape[1])
        return (weight.to(torch.float32) * expanded).to(torch.bfloat16)

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        name, scale = self._scale_tensor(layer)
        target = layer.weight.data
        block = self.block
        out, inp = target.shape
        nbo, nbi = _ceil_div(out, block), _ceil_div(inp, block)
        padded = torch.zeros(nbo * block, nbi * block, dtype=torch.float32)
        padded[:out, :inp] = weight.to(torch.float32)
        blocks = padded.reshape(nbo, block, nbi, block)
        amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)          # (nbo, nbi)
        required = amax / FP8_E4M3_MAX
        e8m0_scale = getattr(torch, "float8_e8m0fnu", None)
        ue8m0 = self.ue8m0 if self.ue8m0 is not None else (e8m0_scale is not None and scale.dtype == e8m0_scale)
        if ue8m0:
            exponent = torch.log2(required)
            exponent = torch.ceil(exponent) if self.rounding == "ceil" else torch.round(exponent)
            required = torch.pow(2.0, exponent)
        # An error injector must return the tensor to the SAME grid: keep the host's block
        # scale unless the injected values need a wider one (otherwise they would clip).
        host_scale = _scale_to_float(scale).reshape(nbo, nbi)
        fits = amax <= host_scale * FP8_E4M3_MAX
        scale_new = torch.where(fits, host_scale, required)
        quantised = (blocks / scale_new[:, None, :, None]).reshape(nbo * block, nbi * block)
        quantised = quantised[:out, :inp].clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        layer.weight.data = quantised.to(target.dtype)
        stored = scale_new.reshape(scale.shape)
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is not None and scale.dtype == e8m0:
            codes = (torch.round(torch.log2(stored)).to(torch.int32) + 127).clamp(0, 254)
            getattr(layer, name).data = codes.to(torch.uint8).view(e8m0).reshape(scale.shape)
        else:
            getattr(layer, name).data = stored.to(scale.dtype)

    def describe(self) -> str:
        mode = "auto" if self.ue8m0 is None else self.ue8m0
        return f"{self.name}: block={self.block} ue8m0={mode} rounding={self.rounding}"


#: e2m1 (MXFP4 element) magnitudes for exponent field 0..7 (sign handled separately).
E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MX_BLOCK = 32


def _unpack_e2m1(packed: torch.Tensor, order: str = "low_first") -> torch.Tensor:
    """uint8 lanes -> float values of e2m1 (two elements per byte)."""
    table = torch.tensor(E2M1_TABLE, dtype=torch.float32)
    raw = packed.to(torch.int32)
    low = raw & 0xF
    high = (raw >> 4) & 0xF
    nibbles = torch.stack((low, high), dim=-1)
    if order != "low_first":
        nibbles = nibbles.flip(-1)
    codes = nibbles.reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sign = torch.where((codes & 0x8) != 0, -1.0, 1.0)
    magnitude = table[(codes & 0x7).long()]
    return sign * magnitude


def _pack_e2m1(values: torch.Tensor, order: str = "low_first") -> torch.Tensor:
    """float values -> e2m1 codes packed two per byte (inverse of _unpack_e2m1)."""
    table = torch.tensor(E2M1_TABLE, dtype=torch.float32)
    flat = values.to(torch.float32).reshape(*values.shape[:-1], values.shape[-1] // 2, 2)
    if order != "low_first":
        flat = flat.flip(-1)
    magnitude = flat.abs()
    indices = (magnitude.unsqueeze(-1) - table).abs().argmin(dim=-1).to(torch.int32)
    # e2m1 has a signed zero: real products store 0x8 for -0.0 (9% of bytes on GLM-5.3-mxfp4).
    # ``flat < 0`` is False for -0.0, so the sign bit must come from signbit().
    negative = (flat < 0) | ((flat == 0) & torch.signbit(flat))
    codes = indices | torch.where(negative, 8, 0)
    return (codes[..., 0] | (codes[..., 1] << 4)).to(torch.uint8)


class MXHostProfile(DelegatingHostProfile):
    """OCP microscaling host: MXFP8 (e4m3) or MXFP4 (e2m1), 32-element blocks, E8M0 scale.

    Compute stays the vendor scheme's (``base``), so this profile owns the weight axis only:
    decode ``value * 2 ** (scale_byte - 127)`` per 32-element block, then re-encode with a
    freshly derived power-of-two block scale. Packing order for MXFP4 is declared, not
    inferred - the same rule as int4, because the bytes cannot prove it.
    """

    name = "mxfp"
    is_identity = False

    def __init__(self, base, bits: int = 8, block: int = MX_BLOCK, nibble_order: str = "low_first") -> None:
        super().__init__(base=base)
        if bits not in (4, 8):
            raise ValueError(f"[fake_quant_pipeline] MX host supports bits 4 or 8, got {bits}.")
        if block != MX_BLOCK:
            raise ValueError(f"[fake_quant_pipeline] MX blocks are {MX_BLOCK} elements, got {block}.")
        if nibble_order not in ("low_first", "high_first"):
            raise ValueError(f"[fake_quant_pipeline] MXFP4 nibble_order must be low/high_first, got {nibble_order!r}.")
        self.bits = bits
        self.block = block
        self.nibble_order = nibble_order
        self.name = f"mxfp{bits}"
        self.max_value = 448.0 if bits == 8 else E2M1_TABLE[-1]

    @staticmethod
    def _scale_tensor(layer):
        for name in ("weight_scale_inv", "weight_scale", "scale", "weight_scale_e8m0"):
            value = getattr(layer, name, None)
            if value is not None:
                return name, value.data
        raise ValueError(
            f"[fake_quant_pipeline] {type(layer).__name__}: MX host needs a block scale "
            "(weight_scale_inv / weight_scale / scale)."
        )

    def _expand(self, scale: torch.Tensor, out: int, inp: int) -> torch.Tensor:
        blocks = _ceil_div(inp, self.block)
        if scale.dim() != 2 or scale.shape != (out, blocks):
            raise ValueError(
                f"[fake_quant_pipeline] MX scale shape {tuple(scale.shape)} != expected {(out, blocks)} "
                f"for weight {out}x{inp} with block {self.block}."
            )
        expanded = _scale_to_float(scale).repeat_interleave(self.block, dim=1)
        return expanded[:, :inp]

    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        weight = layer.weight.data
        _, scale = self._scale_tensor(layer)
        if self.bits == 8:
            if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"[fake_quant_pipeline] MXFP8 host got weight dtype {weight.dtype}.")
            values = weight.to(torch.float32)
        else:
            # Real products disagree on the container dtype of the packed nibbles: the converted
            # DeepSeek-V4-Flash MXFP4 export uses uint8, the official V4.1-Flash export uses int8
            # (both hold two e2m1 codes per byte). Accept either and unpack the raw bytes.
            if weight.dtype not in (torch.uint8, torch.int8):
                raise ValueError(
                    f"[fake_quant_pipeline] MXFP4 host expects packed uint8/int8 weights, got {weight.dtype}."
                )
            raw = weight.view(torch.uint8) if weight.dtype is torch.int8 else weight
            values = _unpack_e2m1(raw, self.nibble_order)
        expanded = self._expand(scale, values.shape[0], values.shape[1])
        return (values * expanded).to(torch.bfloat16)

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        name, scale = self._scale_tensor(layer)
        target = layer.weight.data
        values = weight.to(torch.float32)
        out, inp = values.shape
        grouped = values.reshape(out, _ceil_div(inp, self.block), self.block)
        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        required = torch.pow(2.0, torch.ceil(torch.log2(amax / self.max_value))).squeeze(-1)
        # The producer's scale is a power of two; bf16 rounding can make amax look one ULP
        # larger and would double the scale on ~every block. Only widen when values clip.
        host_scale = _scale_to_float(self._scale_tensor(layer)[1])
        fits = amax.squeeze(-1) <= host_scale * self.max_value
        new_scale = torch.where(fits, host_scale, required)
        quantised = (grouped / new_scale.unsqueeze(-1)).reshape(out, -1)[:, :inp]
        quantised = quantised.clamp(-self.max_value, self.max_value)
        if self.bits == 8:
            layer.weight.data = quantised.to(target.dtype)
            stored = new_scale
        else:
            packed = _pack_e2m1(quantised, self.nibble_order).reshape(target.shape)
            # Write back in the container dtype the checkpoint used, otherwise the native loader
            # sees a dtype change on a tensor it will later consume.
            layer.weight.data = packed if target.dtype is torch.uint8 else packed.view(target.dtype)
            stored = new_scale
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        codes = (torch.round(torch.log2(stored)).to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
        if scale.dtype == torch.uint8:
            getattr(layer, name).data = codes.reshape(scale.shape)
        elif e8m0 is not None and scale.dtype == e8m0:
            getattr(layer, name).data = codes.reshape(scale.shape).view(e8m0)
        else:
            getattr(layer, name).data = stored.to(scale.dtype)

    def describe(self) -> str:
        return f"{self.name}: block={self.block} e8m0 nibble_order={self.nibble_order}"


class Int8GroupHostProfile(DelegatingHostProfile):
    """INT8 host with per-(row, group) **E8M0** scales (DeepSeek V4/V4.1 experts).

    Layout measured on the real checkpoint: ``w1.weight`` is ``int8`` of shape
    ``(out, in)`` and ``w1.scale`` is ``float8_e8m0fnu`` of shape
    ``(out, in // group)`` - one scale per output row per group along the reduction axis.
    Compute stays the vendor scheme's, so this profile only owns the weight axis
    (decode -> target QDQ -> encode), which keeps path B (kernel unchanged).
    """

    name = "int8_group"
    is_identity = False

    def __init__(self, base, group: int | None = None) -> None:
        super().__init__(base=base)
        self.group = int(group) if group else None

    @staticmethod
    def _scale_tensor(layer):
        for name in ("weight_scale_inv", "weight_scale", "scale"):
            value = getattr(layer, name, None)
            if value is not None:
                return name, value.data
        raise ValueError(
            f"[fake_quant_pipeline] {type(layer).__name__}: int8-group host needs a per-group scale "
            "(weight_scale_inv / weight_scale / scale)."
        )

    def _group_of(self, layer, out: int, inp: int) -> int:
        _, scale = self._scale_tensor(layer)
        if scale.dim() != 2 or scale.shape[0] != out or not scale.shape[1] or inp % scale.shape[1]:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: int8-group scale shape "
                f"{tuple(scale.shape)} does not describe weight {out}x{inp}."
            )
        return inp // scale.shape[1]

    def decode_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        weight = layer.weight.data
        if weight.dtype != torch.int8:
            raise ValueError(
                f"[fake_quant_pipeline] {type(layer).__name__}: int8-group host expects int8 weights, "
                f"got {weight.dtype}."
            )
        out, inp = weight.shape
        group = self._group_of(layer, out, inp)
        _, scale = self._scale_tensor(layer)
        expanded = _scale_to_float(scale).repeat_interleave(group, dim=1)
        return (weight.to(torch.float32) * expanded[:, :inp]).to(torch.bfloat16)

    def encode_weight(self, layer: torch.nn.Module, weight: torch.Tensor) -> None:
        name, scale = self._scale_tensor(layer)
        target = layer.weight.data
        out, inp = target.shape
        group = self._group_of(layer, out, inp)
        values = weight.to(torch.float32).reshape(out, -1, group)
        low, high = values.amin(dim=-1), values.amax(dim=-1)
        # Reuse the host grid wherever it fits the signed int8 range: -128 fits at
        # scale 1, but +128 does not. Widen to a power of two only when needed.
        host_scale = _scale_to_float(scale)
        fits = (low >= -128.0 * host_scale) & (high <= 127.0 * host_scale)
        required = torch.maximum(high / 127.0, -low / 128.0).clamp_min(1e-12 / 128.0)
        new_scale = torch.where(fits, host_scale, torch.pow(2.0, torch.ceil(torch.log2(required))))
        quantised = (values / new_scale.unsqueeze(-1)).round().clamp(-128, 127)
        stored_weight = quantised.reshape(out, inp).to(torch.int8)
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if scale.dtype == torch.uint8 or (e8m0 is not None and scale.dtype == e8m0):
            codes = (torch.round(torch.log2(new_scale)).to(torch.int32) + 127).clamp(0, 254)
            stored_scale = codes.to(torch.uint8).reshape(scale.shape).view(scale.dtype)
        else:
            stored_scale = new_scale.reshape(scale.shape).to(scale.dtype)

        # Prepare both tensors before replacing either half of the host representation.
        layer.weight.data = stored_weight
        getattr(layer, name).data = stored_scale

    def describe(self) -> str:
        return f"{self.name}: per-(row,group) e8m0 scales"
