"""Pre-process seam (checkpoint-layout axes, V4.1 packed-fp4 experts).

950 cannot convert a FRACTAL_NZ_C0_16 expert tensor back to ND, so those axes are injected
*before* the host runs ``process_weights_after_loading`` (the host's concat/transpose/NZ/scale
reshape only rearranges bits). These tests pin the seam's contract without a device:

1. ``_pre_spec`` keeps only checkpoint-layout axes, sets ``only_axes`` (so the injector never
   falls back to an adapter's runtime layout) and returns None when there is nothing to do;
2. ``patch_pre_process`` wraps ``process_weights_after_loading`` in both the utils module and the
   name ``base_loader`` copied at import time, runs ``carry`` with the restricted spec *before*
   the host preparation, and is idempotent;
3. a missing seam is reported by returning False, not by raising.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def postload(monkeypatch):
    va = types.ModuleType("vllm_ascend")
    va.__path__ = [str(ROOT / "vllm_ascend")]
    pkg = types.ModuleType("vllm_ascend.fq")
    pkg.__path__ = [str(ROOT / "vllm_ascend" / "fq")]
    vllm_mod = types.ModuleType("vllm")
    vllm_logger = types.ModuleType("vllm.logger")
    import logging

    vllm_logger.init_logger = lambda name: logging.getLogger(name)
    monkeypatch.setitem(sys.modules, "vllm_ascend", va)
    monkeypatch.setitem(sys.modules, "vllm_ascend.fq", pkg)
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    module = importlib.import_module("vllm_ascend.fq.postload")
    yield module
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend.") or key == "vllm" or key.startswith("vllm."):
            sys.modules.pop(key, None)


def _loader_modules(monkeypatch):
    calls = []

    utils = types.ModuleType("vllm.model_executor.model_loader.utils")

    def process_weights_after_loading(model, model_config=None, target_device=None):
        calls.append(("host", model))
        return "prepared"

    utils.process_weights_after_loading = process_weights_after_loading
    base_loader = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader.process_weights_after_loading = process_weights_after_loading
    for name, mod in (("vllm", types.ModuleType("vllm")),
                      ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
                      ("vllm.model_executor.model_loader", types.ModuleType("vllm.model_executor.model_loader")),
                      ("vllm.model_executor.model_loader.utils", utils),
                      ("vllm.model_executor.model_loader.base_loader", base_loader)):
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    return calls, base_loader


SPEC = {
    "model_type": "deepseek_v41",
    "layouts": {
        "attn_q": "mxfp8_in",
        "attn_kv": "mxfp8_in",
        "attn_o": "mxfp8_in",
        "moe_shared": "mxfp8_in",
        "moe_experts": "mxfp4_packed",
    },
}


def test_pre_spec_keeps_only_checkpoint_axes_and_sets_only_axes(postload):
    pre = postload._pre_spec(SPEC)
    assert pre is not None
    assert pre["layouts"] == {"moe_experts": "mxfp4_packed"}
    # must outrank adapter.layouts in resolve_injection_layout, or the seam falls back to the
    # runtime layout (mxfp4_packed_in) and silently skips every expert module.
    assert pre["runtime_layouts"] == {"moe_experts": "mxfp4_packed"}
    assert pre["only_axes"] == ["moe_experts"]
    assert "attn_q" not in pre["layouts"]


def test_pre_spec_is_none_without_checkpoint_layouts(postload):
    runtime_only = {"layouts": {"attn_q": "mxfp8_in", "moe_experts": "mxfp4_packed_in"}}
    assert postload._pre_spec(runtime_only) is None
    assert postload._pre_spec({}) is None


def test_patch_pre_process_runs_carry_before_host_preparation(postload, monkeypatch):
    calls, base_loader = _loader_modules(monkeypatch)
    carried = []

    def fake_carry(model, spec):
        carried.append(spec)
        return 1

    monkeypatch.setattr(postload, "carry", fake_carry)
    assert postload.patch_pre_process(SPEC) is True
    assert postload.patch_pre_process(SPEC) is False  # idempotent

    model = SimpleNamespace()
    result = base_loader.process_weights_after_loading(model)
    assert getattr(model, postload._PRE_ATTR) is True
    assert result == "prepared"
    assert carried == [postload._pre_spec(SPEC)]
    assert calls == [("host", model)]


def test_patch_pre_process_returns_false_when_seam_is_missing(postload, monkeypatch):
    for key in tuple(sys.modules):
        if key.startswith("vllm.model_executor"):
            monkeypatch.delitem(sys.modules, key, raising=False)
    # make the import fail deterministically
    monkeypatch.setitem(sys.modules, "vllm.model_executor", None)
    assert postload.patch_pre_process(SPEC) is False
