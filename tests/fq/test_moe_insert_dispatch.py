"""Pin the MoE insert scheme dispatch contract without a device.

Two regressions this catches:
* ``apply`` must dispatch the native fused-experts path with ``quant_method=self``;
  delegating to ``self.base.apply`` made the native method pass itself to
  ``apply_moe_mlp`` and silently skipped the GMM2-input activation QDQ.
* the two activation QDQ points and both expert weight payloads emit the marker
  channel so a run can prove injection happened instead of passing through.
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
        quant_type = "W8A8"
        supports_eplb = True

        def get_eplb_weight_views(self, layer):
            return [layer.w13_weight, layer.w2_weight]

        def __init__(self):
            self.use_expert_weight_list = False

        def get_weight(self, *a):
            return {}

        def get_dynamic_quant_param(self, *a):
            return {}

        def process_weights_after_loading(self, layer):
            monitor.append(("base_process",))

        def apply(self, *a, **k):
            raise AssertionError("scheme must not delegate apply() to the base method")

        def apply_gmm1(self, inp):
            monitor.append(("gmm1",))
            return "gmm1_out"

        def apply_act_quant(self, inp, hidden):
            monitor.append(("base_act_quant", hidden))
            return ("int8", hidden)

        def apply_gmm2(self, inp, hidden, scale):
            monitor.append(("gmm2", hidden))
            return "moe_out"

        def get_mlp_weights(self, layer):
            monitor.append(("get_mlp_weights",))
            return "weights"

    class FakeSchemeBase:
        fused_activations = frozenset()

        def __init__(self, layer_spec=None, tp_size=1, pipeline=None, sidecar=None):
            self.layer_spec = layer_spec
            self.tp_size = tp_size

        def _spec_for(self, layer):
            return layer.spec

        def _prefix(self, layer):
            return layer.prefix

        def _build_quantizer(self, spec, axis, where, feature_dim, layer, gemm):
            def quantize(x, is_weight=False):
                monitor.append(("qdq", axis, gemm, x))
                return x

            return quantize

        def supports_fused_activation(self, activation):
            return getattr(activation, "value", activation) in self.fused_activations

    class Tok:
        shape = (1, 4)
        dtype = torch.bfloat16

        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return self.name

    class FakeAtCtx:
        def __init__(self):
            self.moe_comm_method = types.SimpleNamespace(fused_experts=self._fused_experts)

        def _fused_experts(self, fused_experts_input, quant_method):
            monitor.append(("fused_experts", quant_method, fused_experts_input.hidden_states.name))
            assert quant_method.supports_fused_activation("silu") is False
            h = quant_method.apply_gmm1(fused_experts_input)
            h = Tok(f"swiglu({h})")
            h, scale = quant_method.apply_act_quant(fused_experts_input, h)
            return quant_method.apply_gmm2(fused_experts_input, h, scale)

    ctx = FakeAtCtx()

    def build_fused_experts_input(**kwargs):
        return types.SimpleNamespace(**kwargs)

    def moe_param_names(layer, gemm):
        return (f"{gemm}_weight", f"{gemm}_weight_scale", None)

    modules = {
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.ascend_forward_context": types.ModuleType("vllm_ascend.ascend_forward_context"),
        "vllm_ascend.ops": types.ModuleType("vllm_ascend.ops"),
        "vllm_ascend.ops.fused_moe": types.ModuleType("vllm_ascend.ops.fused_moe"),
        "vllm_ascend.ops.fused_moe.dataclass": types.ModuleType("vllm_ascend.ops.fused_moe.dataclass"),
        "vllm_ascend.quantization": types.ModuleType("vllm_ascend.quantization"),
        "vllm_ascend.quantization.methods": types.ModuleType("vllm_ascend.quantization.methods"),
        "vllm_ascend.quantization.methods.base": types.ModuleType("vllm_ascend.quantization.methods.base"),
        "vllm_ascend.quantization.methods.w8a8": types.ModuleType("vllm_ascend.quantization.methods.w8a8"),
        "vllm_ascend.fq": types.ModuleType("vllm_ascend.fq"),
        "vllm_ascend.fq.host": types.ModuleType("vllm_ascend.fq.host"),
    }
    for name, module in modules.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    afc = modules["vllm_ascend.ascend_forward_context"]
    afc._EXTRA_CTX = ctx
    fed = types.ModuleType("vllm_ascend.ops.fused_moe.dataclass.fused_experts")
    fed.build_fused_experts_input = build_fused_experts_input
    monkeypatch.setitem(sys.modules, fed.__name__, fed)
    base_mod = modules["vllm_ascend.quantization.methods.base"]
    base_mod.QuantType = types.SimpleNamespace(W8A8="W8A8")
    w8 = types.ModuleType("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic")
    w8.AscendW8A8DynamicFusedMoEMethod = FakeBase
    monkeypatch.setitem(sys.modules, w8.__name__, w8)
    modules["vllm_ascend.fq.host"].moe_param_names = moe_param_names

    scheme_mod = types.ModuleType("vllm_ascend.quantization.methods.fake_quant_pipeline.moe_scheme")
    scheme_mod._ACT_QUANTIZERS_ATTR = "_fq_act_cache"
    scheme_mod._GEMM_FC1 = "w13"
    scheme_mod._GEMM_FC2 = "w2"
    scheme_mod.FakeQuantPipelineMoEScheme = FakeSchemeBase
    monkeypatch.setitem(sys.modules, scheme_mod.__name__, scheme_mod)
    linear_mod = types.ModuleType("vllm_ascend.quantization.methods.fake_quant_pipeline.linear_scheme")
    linear_mod._fq_mark = mark
    monkeypatch.setitem(sys.modules, linear_mod.__name__, linear_mod)
    pkg = types.ModuleType("vllm_ascend.quantization.methods.fake_quant_pipeline")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)


def _load_scheme(monkeypatch, monitor):
    _install_stubs(monkeypatch, monitor)
    name = "vllm_ascend.quantization.methods.fake_quant_pipeline.moe_insert_scheme"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm_ascend" / "quantization" / "methods" / "fake_quant_pipeline" / "moe_insert_scheme.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Tok:
    shape = (1, 4)
    dtype = torch.bfloat16

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


class _Layer:
    prefix = "layers.0.mlp.experts"

    def __init__(self, spec=True):
        axis = types.SimpleNamespace(bits=4)
        self.spec = types.SimpleNamespace(weight=axis, act=axis, stages=()) if spec else None
        self._ascend_moe_lora_context = None
        self.activation = "silu"
        self.ascend_expert_map = None
        self.global_redundant_expert_num = 0
        self.ascend_mc2_mask = None
        self.apply_router_weight_on_input = False
        self.ascend_pertoken_scale = None
        self.w13_weight = torch.zeros(2, 4, 4, dtype=torch.int8)
        self.w13_weight_scale = torch.ones(2, 4, 1, dtype=torch.float32)
        self.w2_weight = torch.zeros(2, 4, 4, dtype=torch.int8)
        self.w2_weight_scale = torch.ones(2, 4, 1, dtype=torch.float32)


def test_apply_dispatches_through_scheme_and_runs_both_activation_qdq(monkeypatch):
    monitor = []
    module = _load_scheme(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEInsertScheme(layer_spec=object())
    layer = _Layer()
    out = scheme.apply(layer, _Tok("x0"), "tw", "ti")
    assert out == "moe_out"
    events = [e for e in monitor if e[0] != "mark"]
    names = [(e[0], e[1]) if e[0] == "qdq" else (e[0],) for e in events]
    assert names == [
        ("qdq", "act"),
        ("fused_experts",),
        ("gmm1",),
        ("qdq", "act"),
        ("base_act_quant",),
        ("gmm2",),
    ]
    qdq = [e for e in monitor if e[0] == "qdq"]
    assert [(e[1], e[2]) for e in qdq] == [("act", "w13"), ("act", "w2")]
    assert qdq[0][3].name == "x0"
    assert qdq[1][3].name == "swiglu(gmm1_out)"
    fused = next(e for e in monitor if e[0] == "fused_experts")
    assert fused[1] is scheme, "apply_moe_mlp must receive the scheme, not the base method"
    assert fused[2] == "x0"
    marks = [(e[1], e[2]) for e in monitor if e[0] == "mark"]
    assert marks == [
        ("fq_act_hit", "layers.0.mlp.experts.w13.act"),
        ("fq_act_hit", "layers.0.mlp.experts.w2.act"),
    ]


def test_weight_transcode_emits_both_payload_markers(monkeypatch):
    monitor = []
    module = _load_scheme(monkeypatch, monitor)
    scheme = module.FakeQuantPipelineMoEInsertScheme(layer_spec=object())
    layer = _Layer()
    layer.w13_weight = torch.ones(2, 4, 4, dtype=torch.int8)
    layer.w2_weight = torch.ones(2, 4, 4, dtype=torch.int8)
    scheme.process_weights_after_loading(layer)
    marks = [(e[1], e[2]) for e in monitor if e[0] == "mark"]
    assert marks == [
        ("fq_weight_hit", "layers.0.mlp.experts.w13_weight"),
        ("fq_weight_hit", "layers.0.mlp.experts.w2_weight"),
    ]
    assert ("base_process",) in [(e[0],) for e in monitor]


def test_control_preserves_host_and_forwards_eplb_views(monkeypatch):
    monitor = []
    module = _load_scheme(monkeypatch, monitor)
    layer = _Layer()
    layer.spec.weight.bits = layer.spec.act.bits = 16
    scheme = module.FakeQuantPipelineMoEInsertScheme(layer_spec=layer.spec)
    assert scheme.supports_eplb
    scheme.process_weights_after_loading(layer)
    views = scheme.get_eplb_weight_views(layer)
    assert views[0] is layer.w13_weight and views[1] is layer.w2_weight
    assert scheme.apply(layer, _Tok("x0"), "tw", "ti") == "moe_out"
    assert monitor.count(("base_process",)) == 1
    assert not any(e[0] == "qdq" or (e[0] == "mark" and e[1].endswith("_hit")) for e in monitor)
