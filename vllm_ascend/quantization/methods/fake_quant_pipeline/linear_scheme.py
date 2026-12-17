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
"""Ascend linear scheme for the fake-quant pipeline (error injection only).

The scheme's weight format is owned by a host profile: ``get_weight`` delegates
to it, and ``process_weights_after_loading`` decodes the weight, rewrites it with
``codec.fake_quant(w)`` exactly once and re-encodes it through the profile. The
forward path applies the cached activation ``AxisQuantizer`` to the input exactly
once and then runs the host profile's matmul.

Weight layout follows vllm-ascend's other linear schemes before their
``process_weights_after_loading`` transpose: ``weight`` is ``[out, in]`` and is
consumed by ``torch.nn.functional.linear``. The pipeline does not need the
transposed/NZ layout because the matmul stays in the original dtype.

"""

from __future__ import annotations

import os

from collections.abc import Mapping, Sequence
from typing import Any

import pathlib

import torch

from vllm_ascend.fq.pipeline import (
    PipelineConfig,
    build_axis_quantizer,
    check_block_alignment,
    resolve_layer_spec,
)
from vllm_ascend.fq.host import (
    IdentityHostProfile,
    Int8DynamicHostProfile,
    Int8ReplaceHostProfile,
)
from vllm_ascend.fq.sidecar import (
    SidecarSpec,
    check_stage_coverage,
    resolve_stage_params,
)
from vllm_ascend.fq.spec import LayerSpec
from vllm_ascend.fq.algorithms._ops import (
    is_tp_block_diagonal_transform,
    slice_flatquant_block,
)

from ..base import AscendLinearScheme
from ..registry import register_scheme

#: Registry name used by ``create_scheme_for_layer`` / ``--quantization``.
SCHEME_NAME = "FAKE_QUANT_PIPELINE"

# Per-layer bookkeeping attributes (never parameters, so they do not touch the
# checkpoint or the state dict).
_FQ_DEBUG = os.environ.get("FQ_DEBUG", "").strip() not in ("", "0", "false")
_FQ_DEBUG_BUDGET = [0]


def _fq_dump_layer(layer: object, where: str, suffix: str = "post") -> None:
    """Dump the post-preparation tensors for the first N matching layers (diagnostics)."""
    import os

    out_dir = os.environ.get("FQ_DUMP_DIR")
    if not out_dir:
        return
    needle = os.environ.get("FQ_DUMP_MATCH", "linear_attn")
    if needle and needle not in where:
        return
    budget = int(os.environ.get("FQ_DUMP_LIMIT", "1") or 1)
    counters = _fq_dump_layer.__dict__.setdefault("_used", {})
    used = counters.get(suffix, 0)
    if used >= budget:
        return
    counters[suffix] = used + 1

    import json

    import torch

    def _format(tensor):
        try:
            import torch_npu

            return int(torch_npu.get_npu_format(tensor))
        except Exception:  # noqa: BLE001
            return None

    record = {}
    for name in ("weight", "weight_scale", "weight_scale_fp32", "weight_offset"):
        value = getattr(layer, name, None)
        tensor = getattr(value, "data", value)
        if not isinstance(tensor, torch.Tensor):
            continue
        record[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "min": float(tensor.float().min()),
            "max": float(tensor.float().max()),
            "abs_mean": float(tensor.float().abs().mean()),
            "contiguous": bool(tensor.is_contiguous()),
            "npu_format": _format(tensor),
        }
    path = pathlib.Path(out_dir) / f"dump-{suffix}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"where": where, "tensors": record}, ensure_ascii=False) + "\n")


def _fq_trace(message: str) -> None:
    if not _FQ_DEBUG or _FQ_DEBUG_BUDGET[0] >= 12:
        return
    _FQ_DEBUG_BUDGET[0] += 1
    import sys as _sys

    print(f"[fq-trace] {message}", file=_sys.stderr, flush=True)


#: Unified marker channel (opt-in). Unlike ``FQ_DEBUG`` this has no line budget and
#: emits the exact bracketed form ``verify_runtime_markers.py`` already parses, so an
#: overlay run and a hook run produce comparable evidence with one consumer.
_FQ_MARK = os.environ.get("FQ_MARK", "").strip() not in ("", "0", "false")


#: Per-(label, module) emission budget. Activation marks fire on every forward, so an
#: uncapped emitter produced 612 lines for a single 21-token request (36 layers x 17
#: steps). A weight mark fires once per layer and is unaffected.
_FQ_MARK_BUDGET: dict[tuple[str, str], tuple[int, float]] = {}
_FQ_MARK_MAX = 3
_FQ_MARK_GAP = 1.0


def _fq_mark(label: str, value: str) -> None:
    """Emit ``[<label>] <value> <epoch>`` within a small, time-spaced budget.

    Cheap on purpose: no tensor access and no formatting of tensor values, so this
    stays safe inside the compiled request path. The budget keeps a warmup burst to
    one line while still letting a real request add its own, which is what makes an
    ``after_ready`` observation trustworthy.
    """
    try:
        import torch as _torch
        if _torch.compiler.is_compiling():
            # Markers are eager-phase diagnostics: print + module-level dict mutation are
            # not fullgraph-capturable (torch._dynamo.exc.Unsupported, gb0007). Under graph
            # capture the whole apply is in-graph, so no eager segment exists to print from;
            # activation execution is then evidenced by the gate and the load-time markers.
            # Validated on 206 A3 rc2 (h3-noneager-rc2 arm 5: capture 28s FULL, gate 4/4).
            return
    except Exception:  # noqa: BLE001 - diagnostics must never break a compiled path
        pass
    if not _FQ_MARK:
        return
    import sys as _sys
    import time as _time

    key = (label, value)
    count, last = _FQ_MARK_BUDGET.get(key, (0, 0.0))
    if count >= _FQ_MARK_MAX:
        return
    now = _time.time()
    if count and now - last < _FQ_MARK_GAP:
        return
    _FQ_MARK_BUDGET[key] = (count + 1, now)
    print(f"[{label}] {value} {now:.3f}", file=_sys.stderr, flush=True)

_WEIGHT_QUANTIZER_ATTR = "_fake_quant_weight_quantizer"
_WEIGHT_APPLIED_ATTR = "_fake_quant_weight_applied"
_ACT_QUANTIZER_ATTR = "_fake_quant_act_quantizer"
#: Set when a row-parallel layer needs the gathered (full) feature dimension.
_TP_FULL_TRANSFORM_ATTR = "_fake_quant_tp_full_transform"

#: Host names served by the *dynamic* int8 profile. ``"int8"`` is the family pin a `hosts`
#: block may write (a format node cannot express static vs dynamic); the config narrows it
#: to ``int8_dynamic``/``int8_static`` from the checkpoint before the scheme sees it.
INT8_DYNAMIC_HOSTS = ("int8", "int8_dynamic")
#: Every host whose weight is stored INT8 (both flavours). They share decode/encode.
INT8_HOSTS = INT8_DYNAMIC_HOSTS + ("int8_static",)


def uses_full_feature_transform(quantizer) -> bool:
    """Whether the algorithm stack mixes feature dimensions (RHT/LHT/FlatQuant/OmniQuant).

    Plain RTN is pure value quantization and works on any shard; the other
    algorithms reshape the feature dimension, so a row-parallel layer must see
    the gathered full dimension.
    """
    return any(
        str(getattr(t, "name", None) or type(t).__name__).lower() != "rtn"
        for t in getattr(quantizer, "transforms", ())
    )


def layer_tp_rank(layer: torch.nn.Module) -> int:
    """TP rank of a layer: the layer attribute first (like the baseline), then the getter."""
    rank = getattr(layer, "tp_rank", None)
    if rank is not None:
        return int(rank)
    from vllm.distributed import get_tensor_model_parallel_rank

    return int(get_tensor_model_parallel_rank())


def slice_feature_dim(x: torch.Tensor, tp_size: int, tp_rank: int) -> torch.Tensor:
    """Take this rank's shard back out of a full feature-dimension tensor."""
    if tp_size <= 1:
        return x
    return x.chunk(tp_size, dim=-1)[tp_rank]


@register_scheme(SCHEME_NAME, "linear")
class FakeQuantPipelineLinearScheme(AscendLinearScheme):
    """Inject fake-quant error into one linear layer's weight and input.

    Args:
        layer_spec: the layer's plan (``None`` = FLOAT layer, no injection).
            Use ``pipeline`` instead when constructing from a raw config.
        submodules: for a fused vLLM projection (``qkv_proj``,
            ``gate_up_proj``, ...), the checkpoint sub-module names that the
            fused parameter packs (e.g. ``["q_proj", "k_proj", "v_proj"]``),
            taken from the model's ``packed_modules_mapping``.
        host: the host numeric format the scheme is driven by: ``"bf16"``
            (identity host, weights stay float) or ``"int8"``
            (W8A8_DYNAMIC host, weights are stored INT8).
    """

    def __init__(
        self,
        layer_spec: LayerSpec | None = None,
        tp_size: int = 1,
        pipeline: PipelineConfig | None = None,
        sidecar: SidecarSpec | None = None,
        submodules: Sequence[str] | None = None,
        host: str = "bf16",
        host_scheme=None,
    ) -> None:
        self.layer_spec = layer_spec
        self.tp_size = max(int(tp_size), 1)
        self.pipeline = pipeline
        self.sidecar = sidecar
        self.submodules = tuple(submodules) if submodules else None
        if host == "bf16":
            self.host_profile = IdentityHostProfile()
        elif host in INT8_DYNAMIC_HOSTS:
            # "int8" is the family name a `hosts` block can write; the config refines it to
            # one of the two concrete names from the checkpoint before we get here.
            self.host_profile = Int8DynamicHostProfile(
                grid=self.layer_spec.grid if self.layer_spec is not None else None)
        elif host == "int8_replace":
            self.host_profile = Int8ReplaceHostProfile(
                grid=self.layer_spec.grid if self.layer_spec is not None else None)
        elif host == "int8_static":
            from vllm_ascend.fq.host import Int8StaticHostProfile

            if self.layer_spec is not None and self.layer_spec.grid == "fresh":
                raise ValueError(
                    "[fake_quant_pipeline] grid='fresh' is not implemented for the "
                    "int8_static host (its calibration grid is host-owned by contract); "
                    "declare 'on_grid' or remove the grid declaration")
            self.host_profile = Int8StaticHostProfile(
                grid=self.layer_spec.grid if self.layer_spec is not None else None)
        elif host == "delegating":
            from vllm_ascend.fq.host import DelegatingHostProfile

            if host_scheme is None:
                raise ValueError(
                    "[fake_quant_pipeline] host='delegating' requires the checkpoint's own scheme (host_scheme)."
                )
            self.host_profile = DelegatingHostProfile(base=host_scheme)
        elif host == "fp8_block":
            from vllm_ascend.fq.host import FP8BlockHostProfile

            if host_scheme is None:
                raise ValueError(
                    "[fake_quant_pipeline] host='fp8_block' requires the checkpoint's own fp8 scheme "
                    "(host_scheme) for the compute path."
                )
            self.host_profile = FP8BlockHostProfile(
                base=host_scheme,
                block=int(pipeline.host_block) if getattr(pipeline, "host_block", None) else 128,
                ue8m0=getattr(pipeline, "host_ue8m0", None),
            )
        elif host == "int8_group":
            from vllm_ascend.fq.host import Int8GroupHostProfile

            if host_scheme is None:
                raise ValueError(
                    "[fake_quant_pipeline] host='int8_group' requires the checkpoint's own scheme "
                    "(host_scheme) for the compute path."
                )
            self.host_profile = Int8GroupHostProfile(base=host_scheme)
        elif host == "int4":
            # W4A16 exists only as a MoE scheme in this version (`wna16/w4a16.py`
            # registers "W4A16" for "moe" only), so there is no linear scheme to own the
            # int4 storage and compute. Handing the profile a base anyway would build the
            # *int8* dynamic scheme and drive an int4 packed weight through an int8 kernel:
            # silently wrong is worse than loudly unsupported.
            raise ValueError(
                "[fake_quant_pipeline] host='int4' (W4A16 linear) has no scheme in this "
                "vllm-ascend version: 'W4A16' is registered for 'moe' only, so no linear "
                "scheme owns the int4 storage/compute. Use host='delegating' when the "
                "checkpoint's own scheme exists, or inject through the invasive "
                "(source-inline) route; do not assume the int4 host is wired."
            )
        elif host == "compressed-tensors":
            from vllm_ascend.fq.host import CompressedTensorsHostProfile

            if host_scheme is None:
                raise ValueError(
                    "[fake_quant_pipeline] host='compressed-tensors' requires the per-layer "
                    "compressed-tensors scheme (host_scheme)."
                )
            self.host_profile = CompressedTensorsHostProfile(host_scheme)
        else:
            raise ValueError(
                f"[fake_quant_pipeline] unknown host {host!r}; expected 'bf16', 'int8', "
                "'int8_dynamic', 'int8_static', 'delegating', 'fp8_block', 'int8_group' or "
                "'compressed-tensors'."
            )
        self.host = host

    # ------------------------------------------------------------------
    # scheme interface
    # ------------------------------------------------------------------
    def _host_base(self):
        """The host's own scheme, when the profile has one.

        Parameter *declaration* belongs to whoever owns the host kernel, not to us:
        the profile that re-encodes a stored weight must also declare that weight's
        parameters, or the checkpoint tensors have nowhere to land.  Hard-coding one
        concrete scheme here (previously ``AscendW8A8DynamicLinearMethod``) coupled
        every int8 host to W8A8_DYNAMIC's parameter set - a static ``W8A8`` host
        declares ``input_scale``/``deq_scale``/``quant_bias`` on top, and would have
        been handed the dynamic set instead.
        """
        return getattr(self.host_profile, "base", None)

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        """Weight placeholder; the host profile owns the stored weight format.

        The per-channel ``weight_scale``/``weight_offset`` are deliberately NOT
        merged into this dict: the linear adapter attaches the *weight* loader to
        every entry it receives here, while the per-channel params need the
        layer's per-channel loader (it shards ``[out, 1]`` along dim 0 for a
        column-parallel layer).  They are returned by ``get_perchannel_param``
        instead, exactly like the base W8A8 scheme.
        """
        base = self._host_base()
        if base is not None:
            return base.get_weight(input_size, output_size, params_dtype)
        return {"weight": torch.empty(output_size, input_size, dtype=params_dtype)}

    def _declare(self, name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Ask the host's own scheme to declare ``name``'s parameters; ``{}`` when it has none.

        ``{}`` is the base class's default for every parameter family, so an identity
        (float) host keeps exactly the declaration it had before.
        """
        base = self._host_base()
        if base is None:
            return {}
        return getattr(base, name)(*args, **kwargs)

    def get_pertensor_param(self, params_dtype: torch.dtype, **kwargs: Any) -> dict[str, Any]:
        """Per-tensor params (``input_scale``/``input_offset``) owned by the host scheme."""
        return self._declare("get_pertensor_param", params_dtype, **kwargs)

    def get_perchannel_param(self, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        """Per-output-channel params (``weight_scale``/``weight_offset``) owned by the host scheme."""
        return self._declare("get_perchannel_param", output_size, params_dtype)

    def get_pergroup_param(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        layer_type: str | None = None,
    ) -> dict[str, Any]:
        """Per-group params (MX / grouped int8) owned by the host scheme.

        Not overridden before, so it fell through to the base class ``{}``: a grouped
        host's group scales had no parameter to land in, and the failure surfaced inside
        vLLM's native loader far from the cause.
        """
        return self._declare(
            "get_pergroup_param", input_size, output_size, params_dtype, layer_type=layer_type
        )

    def __getattr__(self, name: str) -> Any:
        """Delegate host-owned extras (``group_size``, ``supports_unaligned_tp_groups``, ...).

        The base class cannot enumerate every vendor scheme's vocabulary: vLLM reads
        ``group_size`` behind a ``hasattr`` guard and the MX scale loader keys off it.
        Without this, a delegating host's own attributes stay invisible here and the
        grouped path is skipped silently -- the same class of bug as an undeclared
        parameter. Only *missing* names are delegated (a name defined here never reaches
        this method), and ``AttributeError`` is preserved when the host has no base or no
        such attribute, so ``hasattr`` keeps telling the truth.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        # This also runs before ``__init__`` finishes (copy/pickle, probing), so read the
        # profile out of ``__dict__`` rather than through ``self.host_profile``.
        profile = object.__getattribute__(self, "__dict__").get("host_profile")
        base = getattr(profile, "base", None) if profile is not None else None
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepare and inject once, using the selected host lifecycle."""
        spec = self._spec_for(layer)
        if spec is None:
            # No target injection. A host-quantized layer still needs the base layout
            # preparation (transpose/NZ/scale); a float layer needs nothing.
            if not self.host_profile.is_identity:
                self.host_profile.prepare_weights_after_loading(layer, self)
            return
        if getattr(layer, _WEIGHT_APPLIED_ATTR, False):
            raise RuntimeError(
                f"[fake_quant_pipeline] {self._prefix(layer)}: weight fake-quant was already applied. "
                "The pipeline injects exactly once per axis; refusing to inject twice."
            )
        where = f"{self._prefix(layer)}.weight"
        weight_shape = layer.weight.data.shape
        post_prepare = self.host in INT8_DYNAMIC_HOSTS and os.environ.get("FQ_INT8_POST_PREPARE") == "1"
        if post_prepare and (
            self.tp_size != 1 or self.sidecar is not None or spec.stages
            or spec.act.bits != 16 or (spec.weight.family, spec.weight.bits) != ("int", 4)
            or not self._prefix(layer).endswith(".mlp.down_proj")
        ):
            raise ValueError(
                f"[fake_quant_pipeline] {where}: experimental post-prepare supports only "
                "TP1 mlp.down_proj INT4 weight QDQ without stages or sidecar"
            )
        quantizer = build_axis_quantizer(
            spec,
            "weight",
            tp_size=self.tp_size,
            stage_params=self._stage_params(layer, spec, weight_shape[-1], where=where),
        )
        check_block_alignment(quantizer.codec, weight_shape[-1], where=where)
        if post_prepare:
            from vllm_ascend.fq.proxy import inject_weight

            self.host_profile.prepare_weights_after_loading(layer, self)
            if not inject_weight(layer, quantizer.codec, "int8_per_channel_rt", self._prefix(layer), "mlp_down"):
                raise RuntimeError(f"[fake_quant_pipeline] {where}: requested post-prepare injection did not run")
            setattr(layer, _WEIGHT_APPLIED_ATTR, True)
            return
        decoded = self.host_profile.decode_weight(layer)
        _fq_dump_layer(layer, where + "#pre", suffix="pre")
        row_parallel_gather = (
            self.tp_size > 1
            and self._is_row_parallel(layer)
            and getattr(layer, _TP_FULL_TRANSFORM_ATTR, False)
        )
        local_input = decoded.shape[-1]
        rank = 0
        if row_parallel_gather:
            from vllm.distributed import tensor_model_parallel_all_gather

            rank = layer_tp_rank(layer)
            decoded = tensor_model_parallel_all_gather(decoded, dim=-1)
        quantized = quantizer(decoded, is_weight=True)
        if row_parallel_gather:
            quantized = quantized.narrow(-1, rank * local_input, local_input).contiguous()
        if quantized.shape != weight_shape:
            raise RuntimeError(
                f"[fake_quant_pipeline] {where}: fake-quant changed the weight shape "
                f"{tuple(weight_shape)} -> {tuple(quantized.shape)}."
            )
        self.host_profile.encode_weight(layer, quantized)
        if _FQ_DEBUG:
            # Statistics are debug-only: they cost two full reductions plus an
            # elementwise compare per layer and must never run on the load path.
            decoded_mean = float(decoded.abs().mean())
            quantized_mean = float(quantized.abs().mean())
            changed = int((quantized.reshape(-1) != decoded.reshape(-1)).sum())
            _fq_trace(f"weight {where} host={self.host} spec={spec.describe()} "
                      f"decoded|w|={decoded_mean:.6g} qdq|w|={quantized_mean:.6g} changed={changed}")
        self.host_profile.prepare_weights_after_loading(layer, self)
        _fq_dump_layer(layer, where)
        setattr(layer, _WEIGHT_QUANTIZER_ATTR, quantizer)
        setattr(layer, _WEIGHT_APPLIED_ATTR, True)
        # Marker value must be the module name (scope rows are modules), not the
        # parameter name: ``where`` carries a ``.weight`` suffix and would never
        # match a resolved scope row.
        _fq_mark("fq_weight_hit", self._prefix(layer))

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        """Apply the act AxisQuantizer ONCE (cached on the layer) then matmul."""
        spec = self._spec_for(layer)
        if spec is None:
            # Not injected. If the checkpoint still quantized this layer, keep the host
            # quantization (host-only path); otherwise stay a plain float matmul.
            if not self.host_profile.is_identity:
                return self.host_profile.apply(layer, x, bias)
            return torch.nn.functional.linear(x, layer.weight, bias)

        quantizer = getattr(layer, _ACT_QUANTIZER_ATTR, None)
        if quantizer is None:
            where = f"{self._prefix(layer)}.act"
            quantizer = build_axis_quantizer(
                spec,
                "act",
                tp_size=self.tp_size,
                stage_params=self._stage_params(layer, spec, x.shape[-1], where=where),
            )
            check_block_alignment(
                quantizer.codec,
                x.shape[-1],
                where=where,
            )
            setattr(layer, _ACT_QUANTIZER_ATTR, quantizer)

        needs_gather = (
            self.tp_size > 1
            and self._is_row_parallel(layer)
            and getattr(layer, _TP_FULL_TRANSFORM_ATTR, False)
        )
        if needs_gather:
            # A row-parallel layer holds only its shard of the feature dimension,
            # while RHT/LHT/FlatQuant transforms are defined on the full one:
            # gather -> transform+QDQ -> take this rank's shard back.
            from vllm.distributed import tensor_model_parallel_all_gather

            rank = tp_rank if tp_rank is not None else layer_tp_rank(layer)
            x = tensor_model_parallel_all_gather(x, dim=-1)
            x = quantizer(x, is_weight=False)
            x = slice_feature_dim(x, self.tp_size, rank)
            return self.host_profile.apply(layer, x, bias)
        x = quantizer(x, is_weight=False)
        if _FQ_DEBUG:
            # The message must stay shape-only: a tensor reduction here is a
            # data-dependent expression that breaks torch.compile capture even
            # when tracing is disabled (the f-string is evaluated eagerly).
            _fq_trace(f"apply {self._prefix(layer)} host={self.host} shape={tuple(x.shape)}")
        _fq_mark("fq_act_hit" if spec.act.bits != 16 else "fq_activation_observed",
                 self._prefix(layer))
        return self.host_profile.apply(layer, x, bias)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _is_row_parallel(layer: torch.nn.Module) -> bool:
        from vllm.model_executor.layers.linear import RowParallelLinear

        return isinstance(layer, RowParallelLinear)

    def _spec_for(self, layer: torch.nn.Module) -> LayerSpec | None:
        if self.layer_spec is not None:
            return self.layer_spec
        if self.pipeline is not None:
            return resolve_layer_spec(self.pipeline, self._prefix(layer), type(layer).__name__)
        raise RuntimeError(
            "[fake_quant_pipeline] the scheme has no LayerSpec. Construct it with "
            "FakeQuantPipelineLinearScheme(spec) or FakeQuantPipelineLinearScheme(pipeline=...)."
        )

    def _stage_params(self, layer: torch.nn.Module, spec: LayerSpec, feature_dim: int, *, where: str):
        """Sidecar-resolved stage kwargs for this layer axis (``None`` = no sidecar)."""
        if self.sidecar is None:
            return None
        check_stage_coverage(spec, self.sidecar, where)
        row_parallel = self.tp_size > 1 and self._is_row_parallel(layer)
        full_dim = int(feature_dim) * self.tp_size if row_parallel else int(feature_dim)
        params = resolve_stage_params(
            self.sidecar,
            spec.stages,
            prefix=self._prefix(layer),
            feature_dim=full_dim if row_parallel else int(feature_dim),
            where=where,
        )
        if row_parallel and params and "flatquant" in params:
            flat = params["flatquant"]
            left = flat["left_trans"]
            if is_tp_block_diagonal_transform(left, self.tp_size):
                # No cross-rank terms: slice the transform locally, no collective.
                rank = layer_tp_rank(layer)
                left_slice, diag_slice, left_dim = slice_flatquant_block(
                    left, flat.get("diag_scale"), self.tp_size, rank
                )
                flat = dict(flat)
                flat["left_trans"] = left_slice
                if flat.get("diag_scale") is not None:
                    flat["diag_scale"] = diag_slice
                flat["left_dim"] = left_dim
                params = dict(params)
                params["flatquant"] = flat
                setattr(layer, _TP_FULL_TRANSFORM_ATTR, False)
            else:
                setattr(layer, _TP_FULL_TRANSFORM_ATTR, True)
        return params

    @staticmethod
    def _prefix(layer: torch.nn.Module) -> str:
        return getattr(layer, "prefix", None) or type(layer).__name__
