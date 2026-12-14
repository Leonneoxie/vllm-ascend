"""The carrier runs once, after the host's own load, and never reorders it."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POSTLOAD = ROOT / "vllm_ascend" / "fq" / "postload.py"

if not POSTLOAD.is_file():
    import pytest

    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)


def _load():
    """Load postload.py with stubs, returning (module, calls, fresh model class)."""
    calls: list[str] = []

    class _Logger:
        def info(self, *a, **k):
            calls.append("info")

        def warning(self, *a, **k):
            calls.append("warn")

        def exception(self, *a, **k):
            calls.append("exc")

    vllm_logger = types.ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: _Logger()

    order: list[str] = []

    class FakeModel:
        def load_weights(self, *args, **kwargs):
            order.append("host")
            return "weights"

    class _Registry:
        @classmethod
        def get_supported_archs(cls):
            return ["FakeModel", "BrokenModel"]

        @classmethod
        def load_model_cls(cls, arch):
            if arch == "BrokenModel":
                raise RuntimeError("optional model is broken")
            return FakeModel

    registry_mod = types.ModuleType("vllm.model_executor.models.registry")
    registry_mod.ModelRegistry = _Registry
    sys.modules.update({
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": vllm_logger,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.models": types.ModuleType("vllm.model_executor.models"),
        "vllm.model_executor.models.registry": registry_mod,
    })

    runtime = types.ModuleType("vllm_ascend.fq.runtime")

    def inject_model(model, spec):
        calls.append(f"inject:{spec.get('tag')}")
        return 3

    runtime.inject_model = inject_model
    sys.modules.update({
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.fq": types.ModuleType("vllm_ascend.fq"),
        "vllm_ascend.fq.runtime": runtime,
    })

    spec = importlib.util.spec_from_file_location("fq_postload", POSTLOAD)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fq_postload"] = module
    spec.loader.exec_module(module)
    return module, calls, order, FakeModel


def test_carrier_runs_after_the_host_load_and_only_once():
    module, calls, order, FakeModel = _load()
    assert module.wrap_load_weights(FakeModel, {"tag": "t1"}) is True
    model = FakeModel()
    assert model.load_weights() == "weights"
    assert order == ["host"], "the host load must run first, unchanged"
    assert "inject:t1" in calls, "the carrier must run after the host load"
    model.load_weights()
    assert calls.count("inject:t1") == 1, "the carrier must not rewrite twice"


def test_second_install_is_a_no_op():
    module, _, _, FakeModel = _load()
    assert module.wrap_load_weights(FakeModel, {"tag": "x"}) is True
    assert module.wrap_load_weights(FakeModel, {"tag": "x"}) is False


def test_a_broken_carrier_does_not_break_serving():
    module, _, order, FakeModel = _load()
    sys.modules["vllm_ascend.fq.runtime"].inject_model = (
        lambda model, spec: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    module.wrap_load_weights(FakeModel, {"tag": "boom"})
    assert FakeModel().load_weights() == "weights", "the host path must survive a carrier failure"


def test_install_skips_a_broken_optional_model():
    module, _, _, _ = _load()
    assert module.install({"tag": "t2"}) >= 1
