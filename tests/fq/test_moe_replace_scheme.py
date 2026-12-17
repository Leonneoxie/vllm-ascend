"""Offline contract for the MoE replace scheme (int8 W8A8 checkpoint -> bf16 float MoE).

The scheme still declares the native INT8 parameters, decodes each expert once,
applies the target weight QDQ, replaces the stored INT8 parameters with bf16
runtime weights, and runs the float MoE hooks with target activation QDQ.  These
tests pin the decode/shape/marker contract and the fail-closed guards without a
device.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _install_stubs(monkeypatch, monitor):
    def mark(label, value):
        monitor.append(("mark", label, value))

    class FakeBase:
        use_expert_weight_list = False

        def get_weight(self, *args):
            monitor.append(("get_weight", args))
            return {"w13_weight": torch.empty(2, 3, 4, dtype=torch.int8)}

        def get_dynamic_quant_param(self, *args):
            monitor.append(("get_dynamic_quant_param", args))
            return {"w13_weight_scale": torch.empty(2, 3, 1)}

        def process_weights_after_loading(self, layer):
            monitor.append(("base_process",))

    class FakeSchemeBase:
        def __init__(self, layer_spec=None, tp_size=1, pipeline=None, sidecar=None):
            self.layer_spec = layer_spec
            self.tp_size = tp_size
            self.pipeline = pipeline
            self.sidecar = sidecar

        def _spec_for(self, layer):
            return layer.spec

        def _prefix(self, layer):
            return layer.prefix

        def _num_logical_experts(self, layer, num_local):
            return num_local

        def _build_quantizer(self, spec, axis, where, feature_dim, *, layer, gemm,
                             slot=None, num_logical=None, expert_map=None):
            monitor.append(("build_quantizer", axis, gemm, where, slot))

            def quantize(x, is_weight=False):
                monitor.append(("qdq", axis, gemm, slot))
                return (x.float() + 1.0).to(torch.bfloat16)

            quantize.codec = object()
            return quantize

        def _adopt_runtime_layout(self, layer, w13, w2):
            monitor.append(("adopt_runtime_layout", tuple(w13.shape), tuple(w2.shape)))
            layer.w13_weight = torch.nn.Parameter(w13.transpose(1, 2).contiguous(), requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(w2.transpose(1, 2).contiguous(), requires_grad=False)

        def _quantize_activation(self, mlp_compute_input, gemm, hidden_states):
            monitor.append(("super_quantize_activation", gemm))
            return hidden_states

    def moe_param_names(layer, gemm):
        zero = f"{gemm}_weight_offset" if hasattr(layer, f"{gemm}_weight_offset") else None
        return f"{gemm}_weight", f"{gemm}_weight_scale", zero

    def check_block_alignment(codec, dim, where=None):
        monitor.append(("alignment", dim, where))

    modules = {
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.fq": types.ModuleType("vllm_ascend.fq"),
        "vllm_ascend.fq.pipeline": types.ModuleType("vllm_ascend.fq.pipeline"),
        "vllm_ascend.fq.host": types.ModuleType("vllm_ascend.fq.host"),
        "vllm_ascend.quantization": types.ModuleType("vllm_ascend.quantization"),
        "vllm_ascend.quantization.methods": types.ModuleType("vllm_ascend.quantization.methods"),
        "vllm_ascend.quantization.methods.base": types.ModuleType("vllm_ascend.quantization.methods.base"),
        "vllm_ascend.quantization.methods.w8a8": types.ModuleType("vllm_ascend.quantization.methods.w8a8"),
    }
    for name, module in modules.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    modules["vllm_ascend.fq.pipeline"].check_block_alignment = check_block_alignment
    modules["vllm_ascend.fq.host"].moe_param_names = moe_param_names
    modules["vllm_ascend.quantization.methods.base"].QuantType = types.SimpleNamespace(NONE="NONE")
    w8 = types.ModuleType("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic")
    w8.AscendW8A8DynamicFusedMoEMethod = FakeBase
    monkeypatch.setitem(sys.modules, w8.__name__, w8)

    scheme_mod = types.ModuleType("vllm_ascend.quantization.methods.fake_quant_pipeline.moe_scheme")
    scheme_mod._GEMM_FC1 = "w13"
    scheme_mod._GEMM_FC2 = "w2"
    scheme_mod._WEIGHT_APPLIED_ATTR = "_fake_quant_weight_applied"
    scheme_mod.FakeQuantPipelineMoEScheme = FakeSchemeBase
    monkeypatch.setitem(sys.modules, scheme_mod.__name__, scheme_mod)
    linear_mod = types.ModuleType("vllm_ascend.quantization.methods.fake_quant_pipeline.linear_scheme")
    linear_mod._fq_mark = mark
    monkeypatch.setitem(sys.modules, linear_mod.__name__, linear_mod)
    pkg = types.ModuleType("vllm_ascend.quantization.methods.fake_quant_pipeline")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)


def _load(monkeypatch, monitor):
    _install_stubs(monkeypatch, monitor)
    name = "vllm_ascend.quantization.methods.fake_quant_pipeline.moe_replace_scheme"
    spec = importlib.util.spec_from_file_location(
        name,
        ROOT / "vllm_ascend" / "quantization" / "methods" / "fake_quant_pipeline" / "moe_replace_scheme.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Layer:
    prefix = "layers.0.mlp.experts"

    def __init__(self, spec=True):
        self.spec = object() if spec else None
        # checkpoint layout [E, N, K]
        codes13 = torch.tensor(
            [[[1, -2, 3, 4], [5, 6, -7, 8], [9, 10, 11, -12]],
             [[2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]]], dtype=torch.int8)
        scale13 = torch.tensor([[[0.5], [0.25], [0.125]], [[1.0], [0.5], [0.25]]], dtype=torch.float32)
        codes2 = torch.tensor(
            [[[1, 2], [3, 4], [-5, 6], [7, 8]],
             [[2, -2], [4, -4], [6, -6], [8, -8]]], dtype=torch.int8)
        scale2 = torch.tensor([[[0.5], [0.5], [0.5], [0.5]], [[0.25], [0.25], [0.25], [0.25]]], dtype=torch.float32)
        self.w13_weight = torch.nn.Parameter(codes13, requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(scale13, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(codes2, requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(scale2, requires_grad=False)


def test_declaration_delegates_to_native_w8a8(monkeypatch):
    monitor = []
    module = _load(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEReplaceScheme(layer_spec=object())
    w = scheme.get_weight(2, 3, 4, torch.bfloat16)
    assert w["w13_weight"].dtype == torch.int8
    scheme.get_dynamic_quant_param(2, 3, 4, torch.bfloat16)
    events = [e for e in monitor if e[0] != "mark"]
    assert events[0][0] == "get_weight" and events[1][0] == "get_dynamic_quant_param"


def test_process_decodes_to_bf16_applies_target_qdq_and_replaces_int8(monkeypatch):
    monitor = []
    module = _load(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEReplaceScheme(layer_spec=object())
    layer = _Layer()
    old13_shape = tuple(layer.w13_weight.shape)
    scale13 = layer.w13_weight_scale.clone()
    scale2 = layer.w2_weight_scale.clone()
    scheme.process_weights_after_loading(layer)

    assert isinstance(layer.w13_weight, torch.nn.Parameter)
    assert layer.w13_weight.dtype == torch.bfloat16
    assert layer.w2_weight.dtype == torch.bfloat16
    # checkpoint [E,N,K] decoded -> target QDQ (+1 in stub) -> runtime layout [E,K,N]
    assert tuple(layer.w13_weight.shape) == (old13_shape[0], old13_shape[2], old13_shape[1])
    # target QDQ ran once per expert per payload
    qdq = [e for e in monitor if e[0] == "qdq"]
    assert [(e[1], e[2]) for e in qdq] == [("weight", "w13")] * 2 + [("weight", "w2")] * 2
    assert [e[3] for e in qdq] == [None, None, None, None]
    builds = [e for e in monitor if e[0] == "build_quantizer"]
    assert [e[2] for e in builds] == ["w13", "w2"]
    marks = [(e[1], e[2]) for e in monitor if e[0] == "mark"]
    assert marks == [
        ("fq_weight_hit", "layers.0.mlp.experts.w13_weight"),
        ("fq_weight_hit", "layers.0.mlp.experts.w2_weight"),
    ]
    assert ("adopt_runtime_layout", (2, 3, 4), (2, 4, 2)) in monitor
    assert torch.equal(layer.w13_weight_scale, scale13)
    assert torch.equal(layer.w2_weight_scale, scale2)
    assert getattr(layer, "_fake_quant_weight_applied") is True


def test_activation_markers_cover_both_boundaries(monkeypatch):
    monitor = []
    module = _load(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEReplaceScheme(layer_spec=object())
    layer = _Layer()
    inp = types.SimpleNamespace(layer=layer)
    h = torch.zeros(1, 4, dtype=torch.bfloat16)
    assert scheme._quantize_activation(inp, "w13", h) is h
    assert scheme._quantize_activation(inp, "w2", h) is h
    acts = [e for e in monitor if e[0] == "mark" and e[1] == "fq_act_hit"]
    assert [e[2] for e in acts] == [
        "layers.0.mlp.experts.w13.act",
        "layers.0.mlp.experts.w2.act",
    ]


def test_fail_closed_guards(monkeypatch):
    monitor = []
    module = _load(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEReplaceScheme(layer_spec=object())

    float_layer = _Layer()
    float_layer.w13_weight = torch.zeros(2, 3, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="int8 base weight"):
        scheme.process_weights_after_loading(float_layer)

    offset_layer = _Layer()
    offset_layer.w2_weight_offset = torch.nn.Parameter(torch.ones(2, 4, 1), requires_grad=False)
    with pytest.raises(ValueError, match="non-zero w2_weight_offset"):
        scheme.process_weights_after_loading(offset_layer)

    deprecated_layer = _Layer()
    deprecated_layer.w13_weight_list = []
    with pytest.raises(NotImplementedError, match="EPLB"):
        scheme.process_weights_after_loading(deprecated_layer)


def test_float_layer_falls_back_to_native_preparation(monkeypatch):
    monitor = []
    module = _load(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEReplaceScheme(layer_spec=None)
    layer = _Layer(spec=False)
    scheme.process_weights_after_loading(layer)
    assert ("base_process",) in monitor
