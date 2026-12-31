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
"""Ascend fused-MoE scheme for the fake-quant pipeline (error injection only).

The routed-experts execution is the same plain (float) grouped-matmul path as
``AscendUnquantizedFusedMoEMethod``; this scheme only adds the fake-quant error
injection, exactly once per axis:

======================================  ===================================
insertion point                         injection
======================================  ===================================
``w13_weight`` / ``w2_weight`` after    weight AxisQuantizer, once per expert
loading (``process_weights_after_loading``)
GMM1 input (``apply_gmm1``)             activation AxisQuantizer, once
GMM2 input (``apply_act_quant``)        activation AxisQuantizer, once
======================================  ===================================

The GMM1 activation is the routed (post-dispatch) activation, so when a sidecar
provides **per-expert** parameters the activation stack runs per expert group;
without a sidecar all experts share the layer's ``params`` and one quantizer is
applied to the whole tensor. Weights are always stacked ``[experts, N, K]`` at
load time, so per-expert parameters are simply applied to each expert slice.

FLOAT layers (``LayerSpec is None``) never reach this scheme from the config
(they keep ``AscendUnquantizedFusedMoEMethod``); if constructed with an excluded
layer anyway the scheme degrades to a plain float pass-through.

"""

from __future__ import annotations

from typing import Any

import torch
import torch_npu

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list

from vllm_ascend.fq.algorithms.expert_transforms import (
    apply_per_expert_flatquant,
    row_to_expert,
    validate_expert_boundaries,
)
from vllm_ascend.fq.pipeline import (
    PipelineConfig,
    build_axis_quantizer,
    check_block_alignment,
    resolve_layer_spec,
)
from vllm_ascend.fq.sidecar import (
    SidecarSpec,
    check_stage_coverage,
    logical_expert_for_slot,
    resolve_stage_params,
)
from vllm_ascend.fq.spec import LayerSpec
from vllm_ascend.utils import maybe_trans_nz

from ..base import AscendMoEScheme, QuantType
from ..registry import register_scheme
from .linear_scheme import _fq_mark

#: Registry name shared with the linear scheme (``FAKE_QUANT_PIPELINE``).
SCHEME_NAME = "FAKE_QUANT_PIPELINE"

# Per-layer bookkeeping attributes (never parameters, so they stay out of the
# state dict and out of the checkpoint contract).
_WEIGHT_APPLIED_ATTR = "_fake_quant_weight_applied"
_ACT_QUANTIZERS_ATTR = "_fake_quant_act_quantizers"

#: MoE GEMM selectors: FC1 (gate/up, ``w13``) and FC2 (down, ``w2``).
_GEMM_FC1 = "w13"
_GEMM_FC2 = "w2"
#: Checkpoint sub-module names of the packed routed-expert projections (HF
_CKPT_GATE_PROJ = "gate_proj"
_CKPT_UP_PROJ = "up_proj"
_CKPT_DOWN_PROJ = "down_proj"


def _grouped_matmul(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | list[torch.Tensor],
    bias: torch.Tensor | None,
    group_list: torch.Tensor,
    group_list_type: int,
) -> torch.Tensor:
    """Plain float grouped matmul (the same kernel the unquantized path uses).

    Kept as a module-level function so CPU unit tests can substitute a reference
    implementation without touching the NPU operator call.
    """
    return torch_npu.npu_grouped_matmul(
        x=[hidden_states],
        weight=weight if isinstance(weight, list) else [weight],
        bias=[bias.to(dtype=torch.float32)] if bias is not None else None,
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
    )[0]


def _flatquant_tables(quantizers: list[Any]):
    """Per-expert FlatQuant tables for the vectorized path (``None`` = use the loop).

    The vectorized path is only valid when every expert has the *same* codec and
    the *same* activation stack of exactly ``Rtn + FlatQuant``: transforms such
    as RHT/LHT/OmniQuant would need per-expert application too and are left to
    the generic per-expert loop.
    """
    if not quantizers:
        return None
    codec = getattr(quantizers[0], "codec", None)
    if codec is None:
        return None
    signature = codec.describe()
    lefts, rights, diags = [], [], []
    for quantizer in quantizers:
        if getattr(quantizer, "codec", None) is None or quantizer.codec.describe() != signature:
            return None
        transforms = getattr(quantizer, "transforms", None)
        if transforms is None:
            return None
        names = [type(transform).__name__ for transform in transforms]
        if sorted(names) != ["FlatQuant", "Rtn"]:
            return None
        flat = next(transform for transform in transforms if type(transform).__name__ == "FlatQuant")
        lefts.append(flat.left_trans)
        rights.append(flat.right_trans)
        diags.append(flat.diag_scale)
    if any(diag is None for diag in diags) and any(diag is not None for diag in diags):
        return None
    try:
        left = torch.stack([t.to(torch.float32) for t in lefts])
        right = torch.stack([t.to(torch.float32) for t in rights])
        diag = None if diags[0] is None else torch.stack([t.to(torch.float32).reshape(-1) for t in diags])
    except (RuntimeError, AttributeError):
        return None
    return left, right, diag, codec


def _apply_per_expert(
    quantizers: list[Any],
    hidden_states: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    where: str,
) -> torch.Tensor:
    """Apply one activation quantizer per expert to its contiguous token rows."""
    if group_list_type == 2:
        raise NotImplementedError(
            f"[fake_quant_pipeline] {where}: per-expert activation fake-quant does not support "
            "group_list_type=2 (key-value expert ids cannot be mapped to local experts); use "
            "group_list_type 0 or 1."
        )
    rows = hidden_states.shape[0]
    if rows == 0:
        return hidden_states
    num_experts = len(quantizers)
    boundaries = cumsum_group_list(
        group_list,
        group_list_type,
        0,
        active_num=rows,
        expert_num=num_experts,
    )
    ends = validate_expert_boundaries(boundaries, num_experts, rows, where)
    tables = _flatquant_tables(quantizers)
    if tables is not None:
        # Vectorized FlatQuant: every expert's rows are transformed by that
        # expert's Kronecker factors, then one shared codec QDQ runs on all rows.
        left, right, diag, codec = tables
        expert_index = row_to_expert(boundaries, rows)
        transformed = apply_per_expert_flatquant(hidden_states, left, right, diag, expert_index)
        out = codec.fake_quant(transformed, v=0.0)
        tail_start = int(boundaries[-1]) if boundaries.numel() else 0
        if tail_start < rows:
            out[tail_start:] = hidden_states[tail_start:]
        return out
    result = torch.empty_like(hidden_states)
    start = 0
    for slot, end in enumerate(ends):
        end = int(end)
        if end < start or end > rows:
            raise ValueError(f"[fake_quant_pipeline] {where}: invalid expert token boundaries {ends}.")
        if end > start:
            result[start:end] = quantizers[slot](hidden_states[start:end], is_weight=False)
        start = end
    if start < rows:
        # Padded rows beyond the dispatched tokens are not owned by any expert.
        result[start:] = hidden_states[start:]
    return result


@register_scheme(SCHEME_NAME, "moe")
class FakeQuantPipelineMoEScheme(AscendMoEScheme):
    """Inject fake-quant error into one fused-MoE layer's weights and activations.

    Args:
        layer_spec: the layer's plan (``None`` = FLOAT layer, no injection).
    """

    # The pipeline injects error into float tensors; it is never a "quant type".
    quant_type: QuantType = QuantType.NONE
    act_quant_type: torch.dtype | None = None
    supports_eplb = False
    fused_activations = frozenset()

    def __init__(
        self,
        layer_spec: LayerSpec | None = None,
        tp_size: int = 1,
        pipeline: PipelineConfig | None = None,
        sidecar: SidecarSpec | None = None,
    ) -> None:
        self.layer_spec = layer_spec
        self.tp_size = max(int(tp_size), 1)
        self.pipeline = pipeline
        self.sidecar = sidecar

    # ------------------------------------------------------------------
    # weight creation / injection
    # ------------------------------------------------------------------
    def get_weight(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Plain float expert weights; the pipeline never stores qweights."""
        return {
            "w13_weight": torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_sizes,
                dtype=params_dtype,
            ),
            "w2_weight": torch.empty(
                num_experts,
                hidden_sizes,
                intermediate_size_per_partition,
                dtype=params_dtype,
            ),
        }

    @staticmethod
    def get_dynamic_quant_param(
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        """No dynamic quantization parameters: the pipeline stores no scales."""
        return {}

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Inject the weight error ONCE per expert, then adopt the runtime layout."""
        spec = self._spec_for(layer)
        if spec is None:  # FLOAT layer: no injection, same layout hand-off as the unquantized path
            self._adopt_runtime_layout(layer, layer.w13_weight.data, layer.w2_weight.data)
            return
        if getattr(layer, _WEIGHT_APPLIED_ATTR, False):
            raise RuntimeError(
                f"[fake_quant_pipeline] {self._prefix(layer)}: MoE weight fake-quant was already applied. "
                "The pipeline injects exactly once per axis; refusing to inject twice."
            )
        num_local = layer.w13_weight.data.shape[0]
        num_logical = self._num_logical_experts(layer, num_local)
        expert_map = getattr(layer, "ascend_expert_map", None)
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        w13 = self._quantize_weight(spec, layer, _GEMM_FC1, w13, num_local, num_logical, expert_map)
        w2 = self._quantize_weight(spec, layer, _GEMM_FC2, w2, num_local, num_logical, expert_map)

        self._adopt_runtime_layout(layer, w13, w2)
        setattr(layer, _WEIGHT_APPLIED_ATTR, True)
        prefix = self._prefix(layer)
        mark = "fq_weight_observed" if spec.weight.bits == 16 else "fq_weight_hit"
        _fq_mark(mark, f"{prefix}.w13_weight")
        _fq_mark(mark, f"{prefix}.w2_weight")

    def _adopt_runtime_layout(self, layer: torch.nn.Module, w13: torch.Tensor, w2: torch.Tensor) -> None:
        """Checkpoint layout ``[experts, N, K]`` -> runtime ``[experts, K, N]`` (+ NZ)."""
        layer.w13_weight = torch.nn.Parameter(maybe_trans_nz(w13.transpose(1, 2).contiguous()), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(maybe_trans_nz(w2.transpose(1, 2).contiguous()), requires_grad=False)

    @staticmethod

    def _mlp_prefix(self, layer: torch.nn.Module) -> str:
        """The MoE layer's checkpoint prefix (the routed-experts container)."""
        return self._prefix(layer).removesuffix(".experts")

    @staticmethod
    def _moe_shard(layer: torch.nn.Module) -> tuple[int, int]:
        """Routed-expert ``(tp_rank, tp_size)`` from the FusedMoE config."""
        moe_config = getattr(layer, "moe_config", None)
        tp_rank = getattr(moe_config, "tp_rank", None)
        tp_size = getattr(moe_config, "tp_size", None)
        if tp_rank is None:
            tp_rank = getattr(layer, "tp_rank", 0)
        if tp_size is None:
            tp_size = getattr(layer, "tp_size", 1)
        return int(tp_rank or 0), max(int(tp_size or 1), 1)

    def _quantize_weight(
        self,
        spec: LayerSpec,
        layer: torch.nn.Module,
        gemm: str,
        weight: torch.Tensor,
        num_local: int,
        num_logical: int,
        expert_map: torch.Tensor | None,
    ) -> torch.Tensor:
        where = f"{self._prefix(layer)}.{gemm}.weight"
        feature_dim = int(weight.shape[-1])
        quantized = torch.empty_like(weight)
        if self.sidecar is None:
            # Shared stack: one quantizer, applied per expert slice (the weight
            # codecs are per-output-channel over the last dim, i.e. 2-D only).
            quantizer = self._build_quantizer(spec, "weight", where, feature_dim, layer=layer, gemm=gemm)
            check_block_alignment(quantizer.codec, feature_dim, where=where)
            for slot in range(num_local):
                quantized[slot] = quantizer(weight[slot], is_weight=True).to(weight.dtype)
            return quantized
        for slot in range(num_local):
            quantizer = self._build_quantizer(
                spec,
                "weight",
                where,
                feature_dim,
                layer=layer,
                gemm=gemm,
                slot=slot,
                num_logical=num_logical,
                expert_map=expert_map,
            )
            check_block_alignment(quantizer.codec, feature_dim, where=f"{where}[{slot}]")
            quantized[slot] = quantizer(weight[slot], is_weight=True).to(weight.dtype)
        return quantized

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch through the active comm method with this scheme's GMM hooks."""
        self._reject_fused_mc2(layer)
        activation = getattr(layer, "activation", "silu")
        if getattr(layer, "swigluoai_uninterleave", False):
            activation = "swigluoai_uninterleave"
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        if moe_comm_method is None:
            raise RuntimeError("[fake_quant_pipeline] missing MoE communication context.")
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                dynamic_eplb=False,
                expert_map=getattr(layer, "ascend_expert_map", None),
                global_redundant_expert_num=getattr(layer, "global_redundant_expert_num", 0) or 0,
                mc2_mask=getattr(layer, "ascend_mc2_mask", None),
                apply_router_weight_on_input=getattr(layer, "apply_router_weight_on_input", False),
                pertoken_scale=getattr(layer, "ascend_pertoken_scale", None),
                activation=activation,
                lora_context=getattr(layer, "_ascend_moe_lora_context", None),
            ),
            quant_method=self,
        )

    # -- GMM hooks (the fake-quant insertion points) -------------------
    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        """GMM1 input injection, then the plain float gate/up projection."""
        layer = mlp_compute_input.layer
        if layer is None:
            raise RuntimeError("[fake_quant_pipeline] fake-quant MoE requires the routed-experts layer for GMM1.")
        hidden_states = mlp_compute_input.hidden_states
        if self._spec_for(layer) is not None:
            hidden_states = self._quantize_activation(mlp_compute_input, _GEMM_FC1, hidden_states)
        w1, _ = self.get_mlp_weights(layer)
        w1 = self._maybe_transpose(w1, mlp_compute_input.need_trans)
        return _grouped_matmul(
            hidden_states,
            w1,
            self._bias(layer, _GEMM_FC1),
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
        )

    def apply_act_quant(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """GMM2 input injection, then the router-weight scaling.

        The QDQ is nonlinear, so it must run *before* ``*= topk_scales`` (the
        v0.30 reference order).
        """
        layer = mlp_compute_input.layer
        if layer is not None and self._spec_for(layer) is not None:
            hidden_states = self._quantize_activation(mlp_compute_input, _GEMM_FC2, hidden_states)
        if mlp_compute_input.topk_scales is not None:
            hidden_states = hidden_states * mlp_compute_input.topk_scales
        return hidden_states, None

    def apply_gmm2(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
        act_out_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Plain float down projection (error was injected on its input)."""
        layer = mlp_compute_input.layer
        if layer is None:
            raise RuntimeError("[fake_quant_pipeline] fake-quant MoE requires the routed-experts layer for GMM2.")
        _, w2 = self.get_mlp_weights(layer)
        w2 = self._maybe_transpose(w2, mlp_compute_input.need_trans)
        return _grouped_matmul(
            hidden_states,
            w2,
            self._bias(layer, _GEMM_FC2),
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
        )

    # ------------------------------------------------------------------
    # activation quantizers
    # ------------------------------------------------------------------
    def _quantize_activation(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        gemm: str,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        layer = mlp_compute_input.layer
        spec = self._spec_for(layer)
        where = f"{self._prefix(layer)}.{gemm}.act"
        cache = getattr(layer, _ACT_QUANTIZERS_ATTR, None)
        if cache is None:
            cache = {}
            setattr(layer, _ACT_QUANTIZERS_ATTR, cache)
        quantizers = cache.get(gemm)
        if quantizers is None:
            num_local = int(self._expert_weight(layer).shape[0])
            expert_map = getattr(layer, "ascend_expert_map", None)
            if self.sidecar is None:
                quantizer = self._build_quantizer(
                    spec,
                    "act",
                    where,
                    int(hidden_states.shape[-1]),
                    layer=layer,
                    gemm=gemm,
                )
                check_block_alignment(quantizer.codec, hidden_states.shape[-1], where=where)
                quantizers = quantizer
            else:
                num_logical = self._num_logical_experts(layer, num_local)
                quantizers = []
                for slot in range(num_local):
                    slot_where = f"{where}[{slot}]"
                    quantizer = self._build_quantizer(
                        spec,
                        "act",
                        where,
                        int(hidden_states.shape[-1]),
                        layer=layer,
                        gemm=gemm,
                        slot=slot,
                        num_logical=num_logical,
                        expert_map=expert_map,
                    )
                    check_block_alignment(
                        quantizer.codec,
                        hidden_states.shape[-1],
                        where=slot_where,
                    )
                    quantizers.append(quantizer)
            cache[gemm] = quantizers
        if isinstance(quantizers, list):
            out = _apply_per_expert(
                quantizers,
                hidden_states,
                mlp_compute_input.group_list,
                mlp_compute_input.group_list_type,
                where,
            )
        else:
            out = quantizers(hidden_states, is_weight=False)
        _fq_mark("fq_activation_observed" if spec.act.bits == 16 else "fq_act_hit", where)
        return out

    def _build_quantizer(
        self,
        spec: LayerSpec,
        axis: str,
        where: str,
        feature_dim: int,
        *,
        layer: torch.nn.Module,
        gemm: str,
        slot: int | None = None,
        num_logical: int | None = None,
        expert_map: torch.Tensor | None = None,
    ):
        stage_params = None
        if self.sidecar is not None:
            check_stage_coverage(spec, self.sidecar, where)
            stage_params = resolve_stage_params(
                self.sidecar,
                spec.stages,
                prefix=self._prefix(layer),
                feature_dim=int(feature_dim),
                gemm=gemm,
                slot=slot,
                expert_map=expert_map,
                num_experts=num_logical,
                where=where,
            )
        return build_axis_quantizer(spec, axis, tp_size=self.tp_size, stage_params=stage_params)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _spec_for(self, layer: torch.nn.Module) -> LayerSpec | None:
        if self.layer_spec is not None:
            return self.layer_spec
        if self.pipeline is not None:
            return resolve_layer_spec(self.pipeline, self._prefix(layer), type(layer).__name__)
        raise RuntimeError(
            "[fake_quant_pipeline] the MoE scheme has no LayerSpec. Construct it with "
            "FakeQuantPipelineMoEScheme(spec) or FakeQuantPipelineMoEScheme(pipeline=...)."
        )

    @staticmethod
    def _expert_weight(layer: torch.nn.Module) -> torch.Tensor:
        weight_list = getattr(layer, "w13_weight_list", None)
        if isinstance(weight_list, list):
            return weight_list[0]
        return layer.w13_weight

    @staticmethod
    def _num_logical_experts(layer: torch.nn.Module, num_local: int) -> int:
        """Number of logical experts in an AMCT-exported (expert-stacked) tensor."""
        moe_config = getattr(layer, "moe_config", None)
        num_logical = getattr(moe_config, "num_logical_experts", None)
        if num_logical is not None:
            return int(num_logical)
        expert_map = getattr(layer, "ascend_expert_map", None)
        if expert_map is not None:
            return int(expert_map.numel())
        return int(num_local)

    @staticmethod
    def get_mlp_weights(layer: torch.nn.Module):
        """Weight resolution shared with the unquantized path (stacked or per-expert lists)."""
        w13_weight_list = getattr(layer, "w13_weight_list", None)
        w2_weight_list = getattr(layer, "w2_weight_list", None)
        w1 = w13_weight_list if isinstance(w13_weight_list, list) else layer.w13_weight
        w2 = w2_weight_list if isinstance(w2_weight_list, list) else layer.w2_weight
        return w1, w2

    @staticmethod
    def _maybe_transpose(weight, need_trans: bool):
        if not need_trans:
            return weight
        if isinstance(weight, list):
            return [w.transpose(1, 2) for w in weight]
        return weight.transpose(1, 2)

    @staticmethod
    def _bias(layer: torch.nn.Module, gemm: str) -> torch.Tensor | None:
        if not bool(getattr(getattr(layer, "moe_config", None), "has_bias", False)):
            return None
        return getattr(layer, "w13_bias" if gemm == _GEMM_FC1 else "w2_bias", None)

    @staticmethod
    def _reject_fused_mc2(layer: torch.nn.Module) -> None:
        moe_comm_type = None
        try:
            moe_comm_type = _EXTRA_CTX.moe_comm_type
        except (AssertionError, RuntimeError):
            return
        if moe_comm_type == MoECommType.FUSED_MC2:
            raise NotImplementedError(
                f"[fake_quant_pipeline] {getattr(layer, 'prefix', layer.__class__.__name__)}: fused MC2 "
                "is a monolithic operator with no GMM1/GMM2 insertion point, so the fake-quant error "
                "cannot be injected at the documented position. Disable fused MC2 for fake-quant runs."
            )

    def get_fused_mc2_weights(self, layer: torch.nn.Module):
        raise NotImplementedError(
            "[fake_quant_pipeline] fused MC2 is not supported by the fake-quant pipeline "
            "(no GMM1/GMM2 insertion point)."
        )

    def get_eplb_weight_views(self, layer: torch.nn.Module) -> list[torch.Tensor]:
        return []

    @staticmethod
    def _prefix(layer: torch.nn.Module) -> str:
        return getattr(layer, "prefix", "") or getattr(layer, "layer_name", "") or type(layer).__name__
