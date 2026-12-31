"""One reversible post-quant binding on the native W8A8 dynamic linear scheme."""
from __future__ import annotations

from dataclasses import replace

import torch

from . import trace
from .post_quant import Int8TokenMXFP4


def bind(model, name: str, *, enabled: bool, observe=None):
    # Only the selected vLLM worker should import vendor dependencies.
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    selected = dict(model.named_modules()).get(name)
    scheme = getattr(getattr(selected, "quant_method", None), "quant_method", None)
    if type(scheme) is not AscendW8A8DynamicLinearMethod or scheme.act_quant_type != torch.int8:
        raise ValueError(f"{name}: expected exact Ascend W8A8_DYNAMIC INT8 layer")
    if ("apply" in vars(scheme) or getattr(selected, "_fq_act_wrapped", False)
            or getattr(selected, "_fq_injected", False)):
        raise ValueError(f"{name}: existing injection or apply override")
    if selected.weight.dtype != torch.int8 or selected.weight.ndim != 2:
        raise ValueError(f"{name}: expected a prepared INT8 matrix")

    original = scheme.apply
    inject = Int8TokenMXFP4(selected.weight.device)

    def apply(layer, x, bias=None, tp_rank=0):
        if layer is not selected:  # A backend may share a scheme instance.
            return original(layer, x, bias, tp_rank)
        prepared = x
        if not isinstance(x, PreparedLinearInput):
            if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim != 2:
                raise ValueError(f"{name}: expected floating [tokens,K] or PreparedLinearInput")
            prepared = scheme.prepare_input_for_overlap(layer, x)
        if not isinstance(prepared, PreparedLinearInput):
            raise ValueError(f"{name}: native input preparation unavailable")
        codes = inject(prepared.quantized, prepared.scale, enabled=enabled)
        payload = replace(prepared, quantized=codes) if enabled else prepared
        result = original(layer, payload, bias, tp_rank)
        if observe is not None:
            observe(prepared, payload, result)
        trace.record(name + "#act", "mlp_down", "act", "mxfp4/post_quant" if enabled else "identity",
                     codes.numel() if enabled else 0, grid="on_grid")
        return result

    def remove():
        if vars(scheme).get("apply") is not apply:
            raise RuntimeError(f"{name}: binding no longer owned by this handle")
        del scheme.apply
        del selected._fq_act_wrapped

    scheme.apply = apply
    selected._fq_act_wrapped = True
    return remove
