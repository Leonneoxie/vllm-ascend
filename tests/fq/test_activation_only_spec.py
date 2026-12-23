"""Activation-only specs must not silently become weight-injection specs.

The audit of the activation path found that an activation-only plan fell back to the
default weight codec (hifp4) because the model walk always built a weight codec.  A
spec that declares only ``act`` for an axis now skips weight injection for that axis
while still observing the axis for ``act.wrap_model``.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "vllm_ascend" / "fq" / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_weight_target_distinguishes_flat_nested_and_activation_only():
    runtime = _load("injection.py", "fq_runtime_act_only_test")
    assert runtime._weight_target({"act": {"family": "mxfp", "bits": 8}}) is None
    flat = {"family": "hifp", "bits": 4, "act": {"family": "mxfp", "bits": 8}}
    assert runtime._weight_target(flat) is flat
    nested = {"weight": {"family": "int", "bits": 4}, "act": {"family": "mxfp", "bits": 8}}
    assert runtime._weight_target(nested) is nested["weight"]


def test_config_accepts_activation_only_target():
    config = _load("config.py", "fq_config_act_only_test")
    spec = {
        "schema": "fq-config/1",
        "model_type": "qwen3",
        "only_axes": ["mlp_down"],
        "targets": {"mlp_down": {"act": {"family": "mxfp", "bits": 8}}},
    }
    assert config.validate(spec)["targets"]["mlp_down"]["act"]["bits"] == 8


def _install_stubs(monkeypatch, seen: dict):
    pkg = types.ModuleType("vllm_ascend.fq")
    pkg.__path__ = []
    adapters = types.ModuleType("vllm_ascend.fq.adapters")
    proxy = types.ModuleType("vllm_ascend.fq.proxy")
    act = types.ModuleType("vllm_ascend.fq.act")
    trace = types.ModuleType("vllm_ascend.fq.trace")

    class Adapter:
        name = "fake"
        names = {"mlp_down": ("*down_proj*",)}
        layouts = {"mlp_down": "bf16"}
        exclude = ()

    adapters.resolve_adapter = lambda *a: Adapter()

    def inject_weight(module, codec, layout, name, axis=None, grid=None):
        seen.setdefault("weights", []).append((name, axis, layout, grid))
        return True

    def wrap_model(model, spec, axes):
        seen["act_axes"] = set(axes)
        return seen.get("act_wrapped", 0)

    proxy.inject_weight = inject_weight
    act.wrap_model = wrap_model
    act._has_act_target = lambda spec, axis: True
    trace.install_hooks = lambda: None
    trace.dump = lambda: {"by_axis": {}, "total_numel": 0}
    pkg.adapters, pkg.proxy, pkg.act, pkg.trace = adapters, proxy, act, trace
    for key, value in {
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.fq": pkg,
        "vllm_ascend.fq.adapters": adapters,
        "vllm_ascend.fq.proxy": proxy,
        "vllm_ascend.fq.act": act,
        "vllm_ascend.fq.trace": trace,
    }.items():
        monkeypatch.setitem(sys.modules, key, value)


def _fake_model():
    class Linear(torch.nn.Module):
        def forward(self, x):
            return x

    model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.down_proj = Linear()
    model.layers = torch.nn.ModuleList([layer])
    return model


def test_activation_only_spec_skips_weight_injection_but_wraps_activation(monkeypatch):
    runtime = _load("injection.py", "fq_runtime_act_only_loop_test")
    seen = {"act_wrapped": 1}
    _install_stubs(monkeypatch, seen)
    monkeypatch.setattr(runtime, "_codec_for", lambda *a, **k: pytest.fail("weight codec built"))
    spec = {
        "schema": "fq-config/1",
        "model_type": "qwen3",
        "only_axes": ["mlp_down"],
        "targets": {"mlp_down": {"act": {"family": "mxfp", "bits": 8}}},
    }
    total = runtime.inject_model(_fake_model(), spec)
    assert "weights" not in seen, "activation-only spec injected a weight"
    assert seen["act_axes"] == {"mlp_down"}
    assert total == 1


def test_flat_weight_target_still_injects_weight(monkeypatch):
    runtime = _load("injection.py", "fq_runtime_weight_loop_test")
    seen = {}
    _install_stubs(monkeypatch, seen)
    monkeypatch.setattr(runtime, "_codec_for", lambda *a, **k: object())
    spec = {
        "schema": "fq-config/1",
        "model_type": "qwen3",
        "only_axes": ["mlp_down"],
        "targets": {"mlp_down": {"family": "hifp", "bits": 4}},
    }
    total = runtime.inject_model(_fake_model(), spec)
    assert len(seen["weights"]) == 1
    assert total == 1

def test_declared_axis_unobserved_fails_closed(monkeypatch):
    runtime = _load("injection.py", "fq_runtime_axis_missing_test")
    seen = {}
    _install_stubs(monkeypatch, seen)
    class Empty(torch.nn.Module):
        pass
    monkeypatch.setattr(runtime, "_codec_for", lambda *a, **k: object())
    spec = {"schema": "fq-config/1", "model_type": "qwen3", "only_axes": ["mlp_down"],
             "targets": {"mlp_down": {"weight": {"family": "hifp", "bits": 4}}}}
    with pytest.raises(RuntimeError, match="declared axes were not observed"):
        runtime.inject_model(Empty(), spec)

def test_declared_axis_with_no_consumable_weight_fails_closed(monkeypatch):
    runtime = _load("injection.py", "fq_runtime_no_consumable_test")
    seen = {}
    _install_stubs(monkeypatch, seen)
    monkeypatch.setattr(runtime, "_codec_for", lambda *a, **k: object())
    import vllm_ascend.fq.proxy as proxy
    monkeypatch.setattr(proxy, "inject_weight", lambda *a, **k: False)
    monkeypatch.setattr(runtime, "_axis_for", lambda adapter, name, extra: "mlp_down" if name else None)
    # model has a matching module but the stub inject_weight intentionally cannot consume it.
    class Empty(torch.nn.Module):
        def named_modules(self, memo=None, prefix="", remove_duplicate=True):
            yield "layer.mlp.down_proj", self
    spec = {"schema": "fq-config/1", "model_type": "qwen3", "only_axes": ["mlp_down"],
             "targets": {"mlp_down": {"weight": {"family": "hifp", "bits": 4}}}}
    with pytest.raises(RuntimeError, match="declared injection matched no consumable point"):
        runtime.inject_model(Empty(), spec)
