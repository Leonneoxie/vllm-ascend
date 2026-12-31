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
"""MoE insert-mode scheme: int8 host keeps the W8A8 GMMs, we inject the target QDQ.

The host (``AscendW8A8DynamicFusedMoEMethod``) owns the int8 weights and the
int8 GMM operators.  Two activation QDQ points and one per-expert weight
transcode are inserted (exactly once per axis):

======================================  ===================================
insertion point                         injection
======================================  ===================================
``apply`` entry (GMM1 input)            target act AxisQuantizer, once
``apply_act_quant`` (swiglu output)     target act AxisQuantizer, once
``w13_weight`` / ``w2_weight``          decode -> target QDQ -> int8 re-encode
======================================  ===================================

The fused ``apply_gmm1_act_quant`` path is rejected: the activation quantization
happens inside the fused operator, so the second insertion point would be lost.
Run with ``fusion_ops_gmmswigluquant=false`` (see the overlay README).
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.quantization.methods.base import QuantType
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
)

from .moe_scheme import (
    _ACT_QUANTIZERS_ATTR,
    _GEMM_FC1,
    _GEMM_FC2,
    FakeQuantPipelineMoEScheme,
)
from .linear_scheme import _fq_mark

__all__ = ["FakeQuantPipelineMoEInsertScheme", "INT8_QMAX"]

#: Symmetric INT8 qmax (mirrors the core INT codec and the linear insert host).
INT8_QMAX = 127


class FakeQuantPipelineMoEInsertScheme(FakeQuantPipelineMoEScheme):
    """int8 host MoE: two act QDQ points + per-expert weight transcode."""

    quant_type: QuantType = QuantType.W8A8
    act_quant_type: torch.dtype | None = torch.int8
    supports_eplb = getattr(AscendW8A8DynamicFusedMoEMethod, "supports_eplb", False)
    fused_activations = frozenset()

    def __init__(
        self,
        layer_spec=None,
        tp_size: int = 1,
        pipeline=None,
        sidecar=None,
        base=None,
    ) -> None:
        super().__init__(layer_spec=layer_spec, tp_size=tp_size, pipeline=pipeline, sidecar=sidecar)
        # ``base`` is injectable so CPU tests can substitute a recording host.
        self.base = base if base is not None else AscendW8A8DynamicFusedMoEMethod()

    # ------------------------------------------------------------------
    # weight creation: the host owns the int8 layout
    # ------------------------------------------------------------------
    def get_weight(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        return self.base.get_weight(num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype)

    def get_dynamic_quant_param(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        return self.base.get_dynamic_quant_param(
            num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype
        )

    def get_eplb_weight_views(self, layer: torch.nn.Module) -> list[torch.Tensor]:
        return self.base.get_eplb_weight_views(layer)

    # ------------------------------------------------------------------
    # weight: decode -> one target QDQ -> int8 re-encode, per expert
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        spec = self._spec_for(layer)
        if spec is None:  # FLOAT layer: the host still prepares the layout, no injection
            self.base.process_weights_after_loading(layer)
            return
        if getattr(layer, "_fake_quant_moe_weight_applied", False):
            raise RuntimeError(
                f"[fake_quant_pipeline] {self._prefix(layer)}: MoE insert weight fake-quant was already applied."
            )
        if spec.weight.bits == 16 and not spec.stages:
            self.base.process_weights_after_loading(layer)
            setattr(layer, "_fake_quant_moe_weight_applied", True)
            _fq_mark("fq_weight_observed", self._prefix(layer))
            return
        self._transcode_expert_weights(layer, spec, _GEMM_FC1)
        self._transcode_expert_weights(layer, spec, _GEMM_FC2)
        setattr(layer, "_fake_quant_moe_weight_applied", True)
        # the host transposes/NZ-casts and flattens the scales exactly once, after us
        self.base.process_weights_after_loading(layer)

    def _transcode_expert_weights(self, layer: torch.nn.Module, spec, gemm: str) -> None:
        from vllm_ascend.fq.host import moe_param_names

        weight_name, scale_name, zero_name = moe_param_names(layer, gemm)
        weight = getattr(layer, weight_name)
        scale = getattr(layer, scale_name)
        offset = getattr(layer, zero_name) if zero_name is not None else None
        where = f"{self._prefix(layer)}.{weight_name}"
        if weight.dtype != torch.int8:
            raise ValueError(
                f"[fake_quant_pipeline] {where}: MoE insert expects an int8 base weight, got {weight.dtype}."
            )
        if offset is not None and bool(torch.any(offset.data != 0)):
            raise ValueError(
                f"[fake_quant_pipeline] {where}: MoE insert re-encodes symmetrically, "
                f"so a non-zero {zero_name} (asymmetric source) cannot be preserved."
            )
        quantizer = self._build_quantizer(
            spec,
            "weight",
            where=where,
            feature_dim=int(weight.data.shape[-1]),
            layer=layer,
            gemm=gemm,
        )
        num_experts = int(weight.data.shape[0])
        scale_dtype = scale.data.dtype
        for expert in range(num_experts):
            qw = weight.data[expert].to(torch.float32)
            if offset is None:
                decoded = qw * scale.data[expert].to(torch.float32)
            else:
                decoded = (qw - offset.data[expert].to(torch.float32)) * scale.data[expert].to(torch.float32)
            approx = quantizer(decoded.to(torch.bfloat16), is_weight=True).to(torch.float32)
            new_scale = (approx.abs().reshape(approx.shape[0], -1).max(dim=1, keepdim=True)[0] / INT8_QMAX).clamp_min(
                1e-9
            )
            codes = torch.round(approx / new_scale).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
            weight.data[expert] = codes
            scale.data[expert] = new_scale.to(scale_dtype).reshape(scale.data[expert].shape)
            if offset is not None:
                offset.data[expert].zero_()
        _fq_mark("fq_weight_hit", where)

    # ------------------------------------------------------------------
    # activation: the two insertion points, then the host int8 path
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
        if self._spec_for(layer) is not None:
            x = self._act_qdq(layer, x, _GEMM_FC1)
        # Dispatch through this scheme, not ``self.base``: the native apply passes
        # ``quant_method=self`` (the native instance) to ``apply_moe_mlp``, which would
        # bypass our ``apply_act_quant`` override and silently drop the GMM2-input QDQ.
        lora_context = getattr(layer, "_ascend_moe_lora_context", None)
        activation = getattr(layer, "activation", "silu")
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=self.quant_type,
                dynamic_eplb=getattr(self.base, "use_expert_weight_list", False),
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=activation,
                lora_context=lora_context,
            ),
            quant_method=self,
        )

    def apply_gmm1(self, mlp_compute_input):
        """Keep the native W8A8 int8 GMM1 (target QDQ already ran on the input)."""
        return self.base.apply_gmm1(mlp_compute_input)

    def apply_act_quant(self, mlp_compute_input, hidden_states: torch.Tensor):
        layer = mlp_compute_input.layer
        if layer is not None and self._spec_for(layer) is not None:
            hidden_states = self._act_qdq(layer, hidden_states, _GEMM_FC2)
        return self.base.apply_act_quant(mlp_compute_input, hidden_states)

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        """Keep the native W8A8 int8 GMM2 (target QDQ already ran on its input)."""
        return self.base.apply_gmm2(mlp_compute_input, hidden_states, act_out_scale)

    def get_mlp_weights(self, layer: torch.nn.Module):
        return self.base.get_mlp_weights(layer)

    def apply_gmm1_act_quant(self, mlp_compute_input):
        raise RuntimeError(
            "[fake_quant_pipeline] MoE insert mode needs the non-fused swiglu path: "
            "run with ascend_fusion_config.fusion_ops_gmmswigluquant=false."
        )

    # -- act QDQ helper -------------------------------------------------
    def _act_qdq(self, layer: torch.nn.Module, hidden_states: torch.Tensor, gemm: str) -> torch.Tensor:
        spec = self._spec_for(layer)
        if spec.act.bits == 16 and not spec.stages:
            _fq_mark("fq_activation_observed", f"{self._prefix(layer)}.{gemm}.act")
            return hidden_states
        cache = getattr(layer, _ACT_QUANTIZERS_ATTR, None)
        if cache is None:
            cache = {}
            setattr(layer, _ACT_QUANTIZERS_ATTR, cache)
        quantizer = cache.get(gemm)
        if quantizer is None:
            quantizer = self._build_quantizer(
                spec,
                "act",
                where=f"{self._prefix(layer)}.{gemm}.act",
                feature_dim=int(hidden_states.shape[-1]),
                layer=layer,
                gemm=gemm,
            )
            cache[gemm] = quantizer
        quantized = quantizer(hidden_states, is_weight=False)
        _fq_mark("fq_act_hit", f"{self._prefix(layer)}.{gemm}.act")
        return quantized
