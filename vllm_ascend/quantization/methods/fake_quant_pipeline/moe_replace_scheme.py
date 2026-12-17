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
"""MoE replace-mode scheme: W8A8 checkpoint decoded to bf16, target QDQ only.

The host (``AscendW8A8DynamicFusedMoEMethod``) still declares the checkpoint's
INT8 expert weights/scales so the native loader maps the tensors.  Replace then
decodes each expert once, applies the target weight QDQ, **replaces** the INT8
parameters with the bf16 runtime weights, and runs the plain float MoE path
(``FakeQuantPipelineMoEScheme``) with target activation QDQ at the two boundaries:

* ``apply_gmm1``: target act QDQ on the GMM1 input, then float grouped matmul;
* ``apply_act_quant``: target act QDQ on the swiglu output (before topk scaling);
* weights: per-expert int8 decode -> target weight QDQ -> bf16.

The native INT8 quantiser / GMM kernels are never called (replace, not insert).
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_ascend.fq.pipeline import check_block_alignment
from vllm_ascend.quantization.methods.base import QuantType
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
)

from .linear_scheme import _fq_mark
from .moe_scheme import (
    _GEMM_FC1,
    _GEMM_FC2,
    _WEIGHT_APPLIED_ATTR,
    FakeQuantPipelineMoEScheme,
)

__all__ = ["FakeQuantPipelineMoEReplaceScheme"]


class FakeQuantPipelineMoEReplaceScheme(FakeQuantPipelineMoEScheme):
    """int8 W8A8 MoE checkpoint, replace semantics (bf16 float MoE compute)."""

    quant_type: QuantType = QuantType.NONE
    act_quant_type: torch.dtype | None = None
    supports_eplb = False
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
        self.base = base if base is not None else AscendW8A8DynamicFusedMoEMethod()

    # ------------------------------------------------------------------
    # declaration: the native W8A8 scheme owns the checkpoint parameter layout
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

    # ------------------------------------------------------------------
    # weight: int8 decode -> target QDQ -> bf16 runtime weight (INT8 freed)
    # ------------------------------------------------------------------
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        spec = self._spec_for(layer)
        if spec is None:
            # FLOAT layer: keep the native preparation/layout, no injection.
            self.base.process_weights_after_loading(layer)
            return
        if getattr(self.base, "use_expert_weight_list", False) or getattr(layer, "w13_weight_list", None) is not None:
            raise NotImplementedError(
                f"[fake_quant_pipeline] {self._prefix(layer)}: MoE replace does not support EPLB expert weight lists."
            )
        if getattr(layer, _WEIGHT_APPLIED_ATTR, False):
            raise RuntimeError(
                f"[fake_quant_pipeline] {self._prefix(layer)}: MoE replace weight fake-quant was already applied."
            )
        w13 = self._decode_target_weights(layer, spec, _GEMM_FC1)
        w2 = self._decode_target_weights(layer, spec, _GEMM_FC2)
        # Reuse the float MoE runtime layout (checkpoint [E,N,K] -> [E,K,N] + NZ).
        self._adopt_runtime_layout(layer, w13, w2)
        setattr(layer, _WEIGHT_APPLIED_ATTR, True)

    def _decode_target_weights(
        self,
        layer: torch.nn.Module,
        spec,
        gemm: str,
    ) -> torch.Tensor:
        from vllm_ascend.fq.host import moe_param_names

        weight_name, scale_name, zero_name = moe_param_names(layer, gemm)
        weight = getattr(layer, weight_name)
        scale = getattr(layer, scale_name)
        offset = getattr(layer, zero_name) if zero_name is not None else None
        where = f"{self._prefix(layer)}.{weight_name}"
        if weight.dtype != torch.int8:
            raise ValueError(
                f"[fake_quant_pipeline] {where}: MoE replace expects an int8 base weight, got {weight.dtype}."
            )
        if offset is not None and bool(torch.any(offset.data != 0)):
            raise ValueError(
                f"[fake_quant_pipeline] {where}: MoE replace decodes the symmetric W8A8_DYNAMIC layout, "
                f"so a non-zero {zero_name} cannot be preserved."
            )
        if scale.data.shape != (weight.data.shape[0], weight.data.shape[1], 1):
            raise ValueError(
                f"[fake_quant_pipeline] {where}: MoE replace expects per-output-channel scale "
                f"[E, N, 1], got {tuple(scale.data.shape)}."
            )
        num_local = int(weight.data.shape[0])
        num_logical = self._num_logical_experts(layer, num_local)
        expert_map = getattr(layer, "ascend_expert_map", None)
        feature_dim = int(weight.data.shape[-1])
        target = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
        shared = None
        if self.sidecar is None:
            shared = self._build_quantizer(
                spec, "weight", where=where, feature_dim=feature_dim, layer=layer, gemm=gemm
            )
            check_block_alignment(shared.codec, feature_dim, where=where)
        for slot in range(num_local):
            if shared is not None:
                quantizer = shared
            else:
                quantizer = self._build_quantizer(
                    spec,
                    "weight",
                    where=where,
                    feature_dim=feature_dim,
                    layer=layer,
                    gemm=gemm,
                    slot=slot,
                    num_logical=num_logical,
                    expert_map=expert_map,
                )
                check_block_alignment(quantizer.codec, feature_dim, where=f"{where}[{slot}]")
            decoded = weight.data[slot].to(torch.float32) * scale.data[slot].to(torch.float32)
            value = quantizer(decoded.to(torch.bfloat16), is_weight=True)
            if value.shape != weight.shape[1:]:
                raise RuntimeError(
                    f"[fake_quant_pipeline] {where}: MoE replace target QDQ changed shape "
                    f"{tuple(weight.shape[1:])} -> {tuple(value.shape)}."
                )
            target[slot] = value.to(torch.bfloat16)
        _fq_mark("fq_weight_hit", where)
        return target

    # ------------------------------------------------------------------
    # activation: reuse the float MoE hooks, add markers for both boundaries
    # ------------------------------------------------------------------
    def _quantize_activation(self, mlp_compute_input, gemm: str, hidden_states: torch.Tensor) -> torch.Tensor:
        value = super()._quantize_activation(mlp_compute_input, gemm, hidden_states)
        layer = mlp_compute_input.layer
        if layer is not None:
            _fq_mark("fq_act_hit", f"{self._prefix(layer)}.{gemm}.act")
        return value
