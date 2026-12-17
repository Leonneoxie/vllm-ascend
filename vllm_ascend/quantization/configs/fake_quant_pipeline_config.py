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
"""``quant_pipeline`` quantization config (``--quantization fake_quant_pipeline``).

This is the entry point that selects the version-decoupled fake-quant pipeline:

* the ``quant_pipeline`` block is validated/parsed by the host-agnostic resolver
  in :mod:`vllm_ascend.fq.pipeline`;
* every ``LinearBase`` layer gets a :class:`FakeQuantPipelineLinearScheme` built
  from its own :class:`LayerSpec`; excluded/unmatched layers stay FLOAT
  (``AscendUnquantizedLinearMethod``, no injection);
* fused-MoE layers get a :class:`FakeQuantPipelineMoEScheme` (GMM1/GMM2 hooks),
  or ``AscendUnquantizedFusedMoEMethod`` when they resolve to FLOAT;
* embeddings and attention layers are left untouched (KV-cache injection is a
  later milestone).

``inject.mode="insert"`` (host base = the real W8A8 scheme) routes
linear layers to :class:`FakeQuantPipelineLinearScheme` with ``host="int8"``, which delegates to the
W8A8_DYNAMIC base scheme and inserts one target QDQ before the base INT8
quantization; FLOAT/excluded layers stay unquantized. Insert mode is not
implemented for fused MoE (see the get_quant_method error).

The config can be supplied either from the model's ``config.json``
(``quantization_config.quant_pipeline``) or from a standalone JSON file through
``--hf-overrides '{"quantization_config_file": "<pipeline.json>"}'``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_ascend.fq.pipeline import (
    PipelineConfig,
    parse_pipeline_config,
)
from vllm_ascend.utils import FAKE_QUANT_PIPELINE_METHOD

# Exact checkpoint shard names for known fusions when the model does not supply
# packed_modules_mapping (e.g. a pipeline nested under the native ModelSlim config).
_FUSED_HOST_SHARDS = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
}

#: (weight kind, act kind) -> host kind. This is a **table, not an if-chain**: every
#: real deployment scheme is one row, so adding W4A4 / MXFP8 / FP8 later is a data edit.
#: Kinds are format families: bf16, int8, int4, fp8, mxfp8, mxfp4, hifp*.
HOST_SCHEME_PAIRS: dict[tuple[str, str], str] = {
    ("bf16", "bf16"): "bf16",
    ("int8", "int8"): "int8",          # W8A8 / W8A8_DYNAMIC (we decode + re-encode)
    ("int8", "bf16"): "int8",          # W8A16 (bf16 compute still uses the int8 storage path)
    ("int4", "bf16"): "int4",          # W4A16: our int4 decode + bf16 compute
    ("int4", "int8"): "delegating",    # W4A8: vendor scheme owns storage + kernel
    ("fp8", "fp8"): "delegating",      # FP8 (per-tensor / block)
    ("mxfp8", "mxfp8"): "delegating",  # W8A8_MXFP8
    ("mxfp4", "mxfp4"): "delegating",  # W4A4_MXFP4
    ("int8_group", "bf16"): "int8_group",   # per-(row,group) int8 experts, our decode, vendor compute
    ("int8_group", "int8"): "int8_group",
}

#: Pairs whose compute we own: bf16 activation means "we can run our own bf16 matmul",
#: so the host kind is decided by the weight side (whatever decoder exists for it).
OWN_COMPUTE_ACTS = ("bf16",)


def _detect_stored_kind(layer) -> str | None:
    """What the layer's own tensors say it stores (independent of any config).

    Needed because some checkpoints do not declare their format at all: ``Hy3-mxfp8``
    ships ``quantization_config: null`` and only the presence of ``.weight_scale``
    reveals it is MXFP8. Without this, ``host=auto`` would quietly fall back to bf16.
    """
    weight = getattr(layer, "weight", None)
    if weight is None or not hasattr(weight, "data"):
        return None
    dtype = weight.data.dtype
    scale = None
    for name in ("weight_scale_inv", "weight_scale", "scale"):
        value = getattr(layer, name, None)
        if value is not None and hasattr(value, "data"):
            scale = value.data
            break
    fp8 = (torch.float8_e4m3fn, getattr(torch, "float8_e5m2", torch.float8_e4m3fn))
    if dtype in fp8:
        if scale is not None and scale.dtype == torch.uint8:
            return "mxfp8" if scale.dim() == 2 else "fp8_block"
        return "fp8_block"
    if dtype == torch.int8:
        if scale is not None and scale.dim() == 2 and scale.shape[-1] != 1:
            return "int8_group"
        return "int8"
    if dtype == torch.uint8:
        return "mxfp4"
    if dtype.is_floating_point:
        return "bf16"
    return None


def _host_kind_of_format(fmt) -> str:
    """Map a ``hosts`` format entry to a format kind (family + bit width)."""
    family = fmt.get("family")
    bits = fmt.get("bits")
    if family == "identity":
        return "bf16"
    if family == "delegating":
        return "delegating"
    if family == "int8_group":
        return "int8_group"
    if family in ("int", "mxfp", "hifp") and bits is not None:
        return f"{family}{int(bits)}" if family != "hifp" else f"hifp{int(bits)}"
    raise ValueError(f"[quant_pipeline] host format {dict(fmt)} is missing 'bits' for family {family!r}.")


#: Formats by hardware generation. HiFP is A6-era and deliberately reserved: it must fail
#: with a roadmap message instead of a generic "unknown host" (which reads like a typo).
RESERVED_GENERATIONS = {"hifp": "HiFP is the A6-generation format; no host profile exists yet."}


def _resolve_pair_host(weight_kind: str, act_kind: str) -> str:
    """(weight, act) -> host kind, or a fail-fast listing the supported pairs."""
    for kind in (weight_kind, act_kind):
        for prefix, reason in RESERVED_GENERATIONS.items():
            if kind.startswith(prefix):
                raise NotImplementedError(
                    f"[quant_pipeline] host pair ({weight_kind},{act_kind}): {reason} "
                    "Keep the config as-is; the profile will be added when the generation ships."
                )
    if act_kind == "delegating" or weight_kind == "delegating":
        return "delegating"
    if act_kind in OWN_COMPUTE_ACTS:
        # bf16 compute is ours: any weight format we can decode is expressible
        return "bf16" if weight_kind == "bf16" else weight_kind
    host = HOST_SCHEME_PAIRS.get((weight_kind, act_kind))
    if host is None:
        supported = ", ".join(f"({w},{a})" for w, a in sorted(HOST_SCHEME_PAIRS))
        raise ValueError(
            f"[quant_pipeline] host pair weight={weight_kind} act={act_kind} is not a scheme this "
            f"backend can run. Supported pairs: {supported}. Declare the pair in HOST_SCHEME_PAIRS "
            "only after the backend actually ships that scheme."
        )
    return host


def _check_host_supported(host: str, prefix: str) -> str:
    """Fail fast on a checkpoint format this pipeline has no decode profile for.

    A mixed checkpoint (bf16 + int8 + MXFP8 layers) is legal; what is not legal is
    decoding an MXFP8/W4A16/FP8 layer with the int8 dynamic profile, which would use the
    wrong scale layout. A loud error beats silently wrong numbers.
    """
    if not host.startswith("unsupported:"):
        return host
    quant_type = host.split(":", 1)[1]
    raise ValueError(
        f"[fake_quant_pipeline] layer {prefix!r}: checkpoint quant type {quant_type!r} has no "
        "host profile yet (supported: FLOAT, W8A8, W8A8_DYNAMIC). Either add a host profile "
        "for this format, exclude the layer, or force quant_pipeline.host explicitly after "
        "checking the decode."
    )

QUANTIZATION_METHOD = FAKE_QUANT_PIPELINE_METHOD


#: Fused projections: the description names their halves, never the fused module. A fused
#: module is a quantized point only when **every** half is, so a mixed fusion stays native.
_FUSED_HALVES = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}


@register_quantization_config(QUANTIZATION_METHOD)


class FakeQuantPipelineConfig(QuantizationConfig):
    """Quantization config for the fake-quant pipeline (error injection only)."""

    def __init__(self, raw: dict[str, Any] | None = None):
        super().__init__()
        self.pipeline: PipelineConfig = parse_pipeline_config(raw)
        self.structural_hooks = {}  # built lazily: tp_size is only known per layer
        self._tp_size: int | None = None
        # Seeded from the model class by vLLM's ``configure_quant_config``; used
        # to unpack fused projections (``qkv_proj`` -> q/k/v) for the decode.
        self.packed_modules_mapping: dict[str, list[str]] = {}
        # ``host="auto"``: lazily loaded ``module prefix -> host profile`` from the
        # checkpoint. A plain flag (not an ``object()`` sentinel) because the config
        # is pickled to the worker processes and sentinel identity does not survive.
        self._host_map: dict[str, str] | None = None

        # One-line diagnostics: which HiFP backend (amct_ops kernel vs pure torch) this
        # process would use. Cheap (import probes only) and helps separate "slow" from "wrong".
        try:
            from vllm_ascend.fq.dtypes.hifp_ops import backend_status

            logger.info("[fake_quant_pipeline] HiFP backend: %s", backend_status())
        except Exception as exc:  # pragma: no cover - diagnostics must never break startup
            logger.debug("[fake_quant_pipeline] HiFP backend status unavailable: %s", exc)
        self._host_map_loaded = False
        self._ct_config = None
        self._ct_config_loaded = False
    def __repr__(self) -> str:
        return f"FakeQuantPipelineConfig({self.pipeline.describe()})"

    @classmethod
    def get_name(cls) -> str:
        return QUANTIZATION_METHOD

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Ascend has no CUDA compute capability; mirror the modelslim config.
        raise NotImplementedError("Ascend hardware does not use CUDA compute capability.")

    @staticmethod
    def get_config_filenames() -> list[str]:
        # The pipeline config is not a modelslim checkpoint file; it comes from
        # quantization_config (config.json) or quantization_config_file.
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FakeQuantPipelineConfig:
        return cls(config)

    @classmethod
    def from_config_file(cls, path: str) -> FakeQuantPipelineConfig:
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    @property
    def tp_size(self) -> int:
        """Tensor-parallel size, for the MX/grouped block-alignment guard."""
        if self._tp_size is None:
            vllm_config = get_current_vllm_config_or_none()
            self._tp_size = int(vllm_config.parallel_config.tensor_parallel_size) if vllm_config else 1
        return self._tp_size

    def get_quant_method(self, layer: torch.nn.Module, prefix: str, tid2eid=None):
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

        from vllm_ascend.quantization.utils import is_fused_moe_layer

        if isinstance(layer, VocabParallelEmbedding):
            # Embedding injection is not part of the pipeline (it only models
            # Linear/MoE compute); leave embeddings in their float dtype.
            return None

        if isinstance(layer, LinearBase):
            if self.pipeline.scope == "checkpoint" and not self._is_quantized_point(prefix):
                # Not a point the reference scheme quantized: keep the native path untouched so
                # the comparison is at the same points and custom kernels stay valid.
                return None
            spec = self.pipeline.resolve(prefix, type(layer).__name__)
            if spec is None:
                # Fail closed on a stored low-precision layer. This config replaces the
                # checkpoint's own quantisation method, so an unselected layer would be
                # created as a float parameter while the checkpoint still feeds int8+scale
                # tensors. vLLM then dies much later, inside the native weight loader, with
                # an unrelated AttributeError that points nowhere useful.
                stored = _detect_stored_kind(layer)
                # ``_detect_stored_kind`` returns "bf16" for ordinary float layers; only a
                # genuinely stored low-precision tensor makes the float fallback wrong.
                if stored is not None and stored != "bf16":
                    raise ValueError(
                        f"[fake_quant_pipeline] {prefix}: this checkpoint stores {stored} tensors, but no "
                        "rule selects this layer. The overlay replaces the checkpoint's quantisation method, "
                        "so it cannot leave such a layer to a float fallback; the native loader will fail "
                        "later with an unrelated error. Either cover every stored layer with rules, or use "
                        "the route that preserves the native loader (runtime hook / delegating plugin)."
                    )
                from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

                logger.debug("[fake_quant_pipeline] FLOAT layer %s (excluded/no rule)", prefix)
                return AscendUnquantizedLinearMethod()
            from vllm_ascend.quantization.method_adapters import AscendLinearMethod
            from vllm_ascend.quantization.methods.fake_quant_pipeline.linear_scheme import (
                FakeQuantPipelineLinearScheme,
            )

            host = self._host_from_hosts(prefix, type(layer).__name__)
            if host is None:
                host = self.host_for(prefix)
            host = self._refine_int8_host(prefix, host)
            if host == "bf16":
                # The config says bf16 (or the checkpoint declares nothing). Trust the
                # tensors over the config: Hy3-mxfp8 ships `quantization_config: null`, and
                # treating fp8 storage as bf16 would silently drop the host quantisation.
                stored = _detect_stored_kind(layer)
                if stored is not None and stored != "bf16":
                    raise ValueError(
                        f"[fake_quant_pipeline] {prefix}: host resolved to bf16 but the layer stores "
                        f"{stored} tensors (weight={layer.weight.data.dtype}"
                        f"{', scale=' + str(getattr(layer, 'weight_scale', getattr(layer, 'scale', None)).data.dtype) if getattr(layer, 'weight_scale', getattr(layer, 'scale', None)) is not None else ''}). "
                        "The checkpoint does not declare its format, so it must be stated in "
                        "`hosts`: e.g. {\"match\": {\"glob\": \"*\"}, \"weight\": {\"family\": \"mxfp\", "
                        "\"bits\": 8}, \"act\": \"identity\"}."
                    )
            host_scheme = None
            if host.startswith("unsupported:"):
                # Phase 1 of the delegating host: the checkpoint owns the format, so let its
                # own scheme do the compute. Only the activation axis can be injected this way
                # until a layout-family weight decoder lands.
                quant_type = host.split(":", 1)[1]
                host_scheme = self._delegating_scheme(prefix, quant_type)
                if host_scheme is not None:
                    logger.info(
                        "[fake_quant_pipeline] layer %s delegates to the checkpoint's %s scheme "
                        "(activation axis only)", prefix, quant_type,
                    )
                    host = "delegating"
                else:
                    _check_host_supported(host, prefix)
            if host == "compressed-tensors":
                host_scheme = self._compressed_tensors_scheme(layer, prefix)
                if host_scheme is None:
                    logger.debug(
                        "[fake_quant_pipeline] %s: not covered by the compressed-tensors config, keeping FLOAT",
                        prefix,
                    )
                    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

                    return AscendUnquantizedLinearMethod()
            logger.debug("[fake_quant_pipeline] layer %s host=%s -> %s", prefix, host, spec.describe())
            return AscendLinearMethod(
                FakeQuantPipelineLinearScheme(
                    layer_spec=spec,
                    host=host,
                    tp_size=self.tp_size,
                    sidecar=self.pipeline.sidecar,
                    submodules=self._fused_submodules(prefix),
                    host_scheme=host_scheme,
                )
            )

        if is_fused_moe_layer(layer):
            spec = self.pipeline.resolve(prefix, type(layer).__name__)
            if spec is None:
                from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

                logger.debug("[fake_quant_pipeline] FLOAT MoE layer %s (excluded/no rule)", prefix)
                return AscendUnquantizedFusedMoEMethod(layer.moe_config)
            from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod

            host = _check_host_supported(self.host_for(prefix), prefix)
            if host == "int8_replace":
                # Replace semantics for a W8A8 MoE checkpoint: decode each expert's int8
                # weight+scale -> target weight QDQ, replace the stored INT8 parameters with
                # bf16 runtime weights, and run the plain float MoE path with target act QDQ
                # at both boundaries (native int8 GMM kernels are not called).
                from vllm_ascend.quantization.methods.fake_quant_pipeline.moe_replace_scheme import (
                    FakeQuantPipelineMoEReplaceScheme,
                )

                logger.debug(
                    "[fake_quant_pipeline] MoE layer %s host=int8_replace -> %s",
                    prefix,
                    spec.describe(),
                )
                return AscendFusedMoEMethod(
                    FakeQuantPipelineMoEReplaceScheme(
                        layer_spec=spec,
                        tp_size=self.tp_size,
                        sidecar=self.pipeline.sidecar,
                    ),
                    layer.moe_config,
                    tid2eid,
                )
            if host == "compressed-tensors":
                # Insert semantics on top of the checkpoint's own compressed-tensors MoE
                # scheme: decode the per-expert INT8 weights -> target QDQ -> re-encode,
                # and keep the host's int8 GMM kernels (same as the ModelSlim int8 host).
                from vllm_ascend.quantization.methods.fake_quant_pipeline.moe_insert_scheme import (
                    FakeQuantPipelineMoEInsertScheme,
                )

                host_scheme = self._compressed_tensors_moe_scheme(layer, prefix)
                if host_scheme is None:
                    raise NotImplementedError(
                        f"[fake_quant_pipeline] {prefix}: the compressed-tensors config does not cover this "
                        "fused-MoE layer, so host='compressed-tensors' cannot be used here. "
                        "Exclude it in quant_pipeline or use host='bf16'."
                    )
                logger.debug(
                    "[fake_quant_pipeline] MoE layer %s host=compressed-tensors (insert) -> %s",
                    prefix,
                    spec.describe(),
                )
                return AscendFusedMoEMethod(
                    FakeQuantPipelineMoEInsertScheme(
                        layer_spec=spec,
                        tp_size=self.tp_size,
                        sidecar=self.pipeline.sidecar,
                        base=host_scheme,
                    ),
                    layer.moe_config,
                    tid2eid,
                )
            if host == "int8":
                # Plan B: keep the W8A8_DYNAMIC int8 GMMs and insert the target QDQ at the two
                # activation points + transcode the expert weights. Requires the non-fused
                # swiglu path (fusion_ops_gmmswigluquant=false).
                from vllm_ascend.quantization.methods.fake_quant_pipeline.moe_insert_scheme import (
                    FakeQuantPipelineMoEInsertScheme,
                )

                logger.debug("[fake_quant_pipeline] MoE layer %s host=int8 (insert) -> %s", prefix, spec.describe())
                return AscendFusedMoEMethod(
                    FakeQuantPipelineMoEInsertScheme(
                        layer_spec=spec,
                        tp_size=self.tp_size,
                        sidecar=self.pipeline.sidecar,
                    ),
                    layer.moe_config,
                    tid2eid,
                )

            from vllm_ascend.quantization.methods.fake_quant_pipeline.moe_scheme import (
                FakeQuantPipelineMoEScheme,
            )

            logger.debug("[fake_quant_pipeline] MoE layer %s -> %s", prefix, spec.describe())
            return AscendFusedMoEMethod(
                FakeQuantPipelineMoEScheme(
                    layer_spec=spec,
                    tp_size=self.tp_size,
                    sidecar=self.pipeline.sidecar,
                ),
                layer.moe_config,
                tid2eid,
            )

        # Structural hooks live inside attention/state operators.
        # ``absorbed_weight`` can be wired (it patches the backend's own weight-processing
        # step); ``kv_cache`` still has no call site, so it fails fast instead of silently
        # dropping the point.
        if self.pipeline.structural:
            if "absorbed_weight" in self.pipeline.structural and not getattr(self, "_absorbed_hook_installed", False):
                from vllm_ascend.quantization.methods.fake_quant_pipeline.structural_hooks import (
                    build_structural_hooks,
                )

                hooks = build_structural_hooks(self.pipeline, tp_size=self.tp_size)
                installed = hooks["absorbed_weight"].install()
                self._absorbed_hook_installed = bool(installed)
                self.structural_hooks = hooks
                logger.info(
                    "[fake_quant_pipeline] absorbed_weight hook installed (%s); weight QDQ runs before "
                    "the backend absorbs the tensor", hooks["absorbed_weight"].describe(),
                )
            unwired = sorted(set(self.pipeline.structural) - {"absorbed_weight"})
            if unwired:
                raise NotImplementedError(
                    f"[fake_quant_pipeline] structural hook(s) {unwired} have no call site in this "
                    f"backend version ({prefix}); implemented: ['absorbed_weight']."
                )

        # Attention / KV-cache and everything else stays unquantized for now.
        return None

    def _quantized_points(self) -> set[str]:
        """Module prefixes the reference checkpoint declares as quantized (raw + normalized)."""
        cached = getattr(self, "_quantized_points_cache", None)
        if cached is not None:
            return cached
        from vllm_ascend.fq.description import normalize_prefix

        layout = self._load_host_map() or {}
        quantized = ("int8_dynamic", "int8_static")
        points: set[str] = set()
        for prefix, host in layout.items():
            if host not in quantized:
                continue
            # ``layer_hosts`` keys are already module prefixes (the ``.weight`` suffix is gone)
            # and it also stores a wrapper-insensitive alias, so both forms are present.
            points.add(prefix)
            points.add(normalize_prefix(prefix))
        self._quantized_points_cache = points
        return points

    def _is_quantized_point(self, prefix: str) -> bool:
        """Whether the reference checkpoint quantized this module.

        Measured on Qwen3.6-27B-w8a8:
        * a FLOAT module still has a layout entry (``bf16``), so only an int8 host counts;
        * fused projections never appear in the description by name. A fused module counts as
          quantized only when **every half** is: ``in_proj_qkvz`` = in_proj_qkv (W8A8) +
          in_proj_z (W8A8) qualifies, while ``in_proj_ba`` = in_proj_b + in_proj_a (both FLOAT)
          must stay native.
        """
        layout = self._load_host_map()
        if not layout:
            return True  # no description to align with: keep the configured scope
        from vllm_ascend.fq.description import normalize_prefix

        points = self._quantized_points()

        def declared(name: str) -> bool:
            return name in points or normalize_prefix(name) in points

        if declared(prefix):
            return True
        halves = _FUSED_HALVES.get(prefix.rsplit(".", 1)[-1])
        if not halves:
            return False
        parent = prefix.rsplit(".", 1)[0]
        return all(declared(f"{parent}.{half}") for half in halves)

    def _refine_int8_host(self, prefix: str, host: str) -> str:
        """Turn the int8 *family* pin into the concrete host the checkpoint actually uses.

        ``hosts``/``host`` can only name a format family - an int8 family node looks the
        same whether the checkpoint uses the static per-tensor activation scale or the
        dynamic per-token one. Those two are **not** interchangeable: they declare different
        parameters (static adds ``input_scale``/``deq_scale``/``quant_bias``) and run
        different kernels. The flavour is recorded in the checkpoint, so read it there
        instead of asking the user to restate something the file already says.

        A checkpoint without a description keeps the documented default (dynamic): that is
        also the only one who can be verified without one, and a static checkpoint can be
        declared explicitly with ``host: int8_static``.
        """
        if host != "int8":
            return host
        layout = self._load_host_map()
        if not layout:
            return host
        from vllm_ascend.fq.description import normalize_prefix

        detected = layout.get(prefix) or layout.get(normalize_prefix(prefix))
        return detected if detected in ("int8_dynamic", "int8_static") else host

    def host_for(self, prefix: str) -> str:
        """Host profile for one layer: explicit override, else the checkpoint's own format.

        ``host="auto"`` (default) reads the checkpoint's ``quant_model_description.json``
        once and resolves the layer's host from it: ``W8A8_DYNAMIC`` module ->
        ``"int8_dynamic"``, ``W8A8`` (static) -> ``"int8_static"``, ``FLOAT`` module ->
        ``"bf16"`` (identity host). A plain float checkpoint has no description and resolves
        uniformly to ``"bf16"``.
        """
        forced = self.pipeline.host
        if forced != "auto":
            return forced
        vllm_config = get_current_vllm_config_or_none()
        hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
        quant_config = getattr(hf_config, "quantization_config", None)
        if isinstance(quant_config, dict) and quant_config.get("quant_method") == "compressed-tensors":
            # llm-compressor checkpoints describe the host layout in config.json, not in a
            # ModelSlim quant_model_description.json.
            return "compressed-tensors"
        layout = self._load_host_map()
        if not layout:
            return "bf16"
        from vllm_ascend.fq.description import normalize_prefix

        def lookup(name: str) -> str | None:
            return layout.get(name) or layout.get(normalize_prefix(name))

        host = lookup(prefix)
        if host is not None:
            return host

        parent, separator, leaf = prefix.rpartition(".")
        if leaf == "experts":
            # ModelSlim describes Qwen MoE expert projections individually. Only
            # aggregate exact descendants of this expert group, never other layers.
            expert_root = normalize_prefix(prefix) + "."
            hosts = {
                value
                for key, value in layout.items()
                if key.startswith(expert_root)
                and (parts := key[len(expert_root):].split("."))[0].isdigit()
                and len(parts) == 2
                and parts[1] in {"gate_proj", "up_proj", "down_proj", "w1", "w2", "w3", "w13"}
            }
            if len(hosts) == 1:
                return hosts.pop()
            if len(hosts) > 1:
                raise ValueError(f"[fake_quant_pipeline] {prefix!r}: expert hosts disagree: {sorted(hosts)}.")

        shards = self._fused_submodules(prefix) or _FUSED_HOST_SHARDS.get(leaf)
        if shards:
            shard_names = [f"{parent}{separator}{shard}" for shard in shards]
            shard_hosts = [lookup(name) for name in shard_names]
            if all(host is not None for host in shard_hosts) and len(set(shard_hosts)) == 1:
                return shard_hosts[0]
            if any(host is not None for host in shard_hosts):
                raise ValueError(
                    f"[fake_quant_pipeline] {prefix!r}: fused checkpoint shards are incomplete or disagree: "
                    f"{dict(zip(shard_names, shard_hosts))}. Declare a verified host in quant_pipeline.hosts "
                    "or exclude the layer."
                )

        if all(host == "bf16" for host in layout.values()):
            return "bf16"
        raise ValueError(
            f"[fake_quant_pipeline] {prefix!r}: cannot resolve a host from the checkpoint's ModelSlim "
            "description. Declare a verified host in quant_pipeline.hosts or exclude the layer."
        )

    def _host_from_hosts(self, prefix: str, layer_type: str) -> str | None:
        """Resolve ``quant_pipeline.hosts`` for this layer into a host kind.

        ``hosts`` names the host **scheme pair** (weight format, activation format):
        W8A8 is ``(int8, int8)``, W4A16 ``(int4, bf16)``, W4A8 ``(int4, int8)``,
        W4A4 ``(mxfp4, mxfp4)``. What we inject per axis is decided separately by ``rules``.
        """
        pair = self.pipeline.resolve_host(prefix, layer_type)
        if pair is None:
            return None
        weight_fmt, act_fmt = pair
        weight_kind = _host_kind_of_format(weight_fmt) if weight_fmt else None
        act_kind = _host_kind_of_format(act_fmt) if act_fmt else None
        if weight_kind is None:
            weight_kind = act_kind if act_kind is not None else "bf16"
        if act_kind is None:
            act_kind = "bf16" if weight_kind in OWN_COMPUTE_ACTS + ("int4", "int8") else weight_kind
        return _resolve_pair_host(weight_kind, act_kind)

    def _delegating_scheme(self, prefix: str, quant_type: str):
        """The checkpoint's own scheme for one layer (phase 1 delegating host).

        Uses the vendor's ``create_scheme_for_layer`` registry, so a new quant type
        needs no table here - if the vendor knows it, we can delegate the compute;
        if it does not, the caller falls back to the fail-fast host error.
        """
        from vllm_ascend.quantization.configs.modelslim_config import create_scheme_for_layer

        try:
            return create_scheme_for_layer(quant_type, prefix, "linear")
        except Exception as exc:  # noqa: BLE001 - vendor registry owns the decision
            logger.debug("[fake_quant_pipeline] delegating scheme unavailable for %s (%s): %s", prefix, quant_type, exc)
            return None

    def _compressed_tensors_config(self):
        """Lazily build the vllm-ascend compressed-tensors config (llm-compressor host)."""
        if self._ct_config_loaded:
            return self._ct_config
        self._ct_config_loaded = True
        vllm_config = get_current_vllm_config_or_none()
        hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
        quant_config = getattr(hf_config, "quantization_config", None)
        if not isinstance(quant_config, dict):
            raise ValueError(
                "[fake_quant_pipeline] host='compressed-tensors' requires a compressed-tensors "
                "'quantization_config' in the loaded model config."
            )
        from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig

        self._ct_config = AscendCompressedTensorsConfig.from_config(quant_config)
        return self._ct_config

    def _compressed_tensors_scheme(self, layer, prefix: str):
        """Per-layer scheme from the compressed-tensors config (None = keep FLOAT)."""
        ct_config = self._compressed_tensors_config()
        if ct_config is None:
            return None
        return ct_config._get_linear_scheme(layer, prefix)

    def _compressed_tensors_moe_scheme(self, layer, prefix: str):
        """Per-layer fused-MoE scheme from the compressed-tensors config (None = not covered)."""
        ct_config = self._compressed_tensors_config()
        if ct_config is None:
            return None
        return ct_config._get_moe_scheme(layer, prefix)

    def _load_host_map(self) -> dict[str, str] | None:
        """Lazily read ``prefix -> host profile`` from the loaded checkpoint."""
        if self._host_map_loaded:
            return self._host_map
        self._host_map_loaded = True
        self._host_map = None
        vllm_config = get_current_vllm_config_or_none()
        model_dir = getattr(getattr(vllm_config, "model_config", None), "model", None)
        if isinstance(model_dir, str) and os.path.isdir(model_dir):
            from vllm_ascend.fq.description import model_host_layout

            self._host_map = model_host_layout(model_dir)
        return self._host_map

    def model_host(self) -> str:
        """Resolve ``quant_pipeline.host`` at model granularity (for diagnostics)."""
        host = self.pipeline.host
        if host != "auto":
            return host
        layout = self._load_host_map() or {}
        return "int8" if any(value == "int8" for value in layout.values()) else "bf16"
    def _fused_submodules(self, prefix: str) -> list[str] | None:
        """Checkpoint sub-modules packed into a fused projection, if any."""
        mapping = getattr(self, "packed_modules_mapping", None) or {}
        return mapping.get(prefix.rsplit(".", 1)[-1])
