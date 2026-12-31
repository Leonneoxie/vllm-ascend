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
        resolve_model_cls = staticmethod(lambda arch, *a, **k: FakeModel)

    registry_mod = types.ModuleType("vllm.model_executor.models.registry")
    registry_mod.ModelRegistry = _Registry
    sys.modules.update({
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": vllm_logger,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.models": types.ModuleType("vllm.model_executor.models"),
        "vllm.model_executor.models.registry": registry_mod,
    })

    runtime = types.ModuleType("vllm_ascend.fq.injection")

    def inject_model(model, spec):
        calls.append(f"inject:{spec.get('tag')}")
        return 3

    runtime.inject_model = inject_model
    fq_pkg = types.ModuleType("vllm_ascend.fq")
    api = types.ModuleType("vllm_ascend.fq.api")
    #: carry() calls the frozen api surface; resolve inject_model through the runtime
    #: module at call time so tests can still patch it there (e.g. the boom case).
    api.inject_weights = lambda model, spec=None: runtime.inject_model(
        model, spec if spec is not None else {})
    fq_pkg.api = api
    fq_pkg.runtime = runtime
    sys.modules.update({
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.fq": fq_pkg,
        "vllm_ascend.fq.injection": runtime,
        "vllm_ascend.fq.api": api,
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


def test_a_broken_carrier_fails_closed():
    module, _, order, FakeModel = _load()
    sys.modules["vllm_ascend.fq.injection"].inject_model = (
        lambda model, spec: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    module.wrap_load_weights(FakeModel, {"tag": "boom"})
    import pytest
    with pytest.raises(RuntimeError, match="required post-load carrier failed"):
        FakeModel().load_weights()
def test_worker_arm_runs_after_load_model():
    module, calls, order, FakeModel = _load()

    class Runner:
        def __init__(self):
            self.model = types.SimpleNamespace()

        def get_model(self):
            order.append("get_model")
            return self.model

    class Worker:
        def __init__(self):
            self.model_runner = Runner()

        def load_model(self):
            order.append("host-load")

    assert module.install_for_worker(Worker, {"tag": "w1"}) is True
    worker = Worker()
    worker.load_model()
    assert order == ["host-load", "get_model"], "the host load must run first, unchanged"
    worker.load_model()
    assert calls.count("inject:w1") == 1
    worker.model_runner.model = types.SimpleNamespace()
    worker.load_model()
    assert calls.count("inject:w1") == 2
    assert module.install_for_worker(Worker, {"tag": "w1"}) is False, "arming twice is a no-op"


def test_requested_worker_injection_cannot_succeed_with_zero_hits(monkeypatch):
    import pytest

    module, _, _, _ = _load()
    model = types.SimpleNamespace()
    monkeypatch.setattr(module, "carry", lambda *_: 0)

    class Worker:
        model_runner = types.SimpleNamespace(model=model)

        def load_model(self):
            pass

    assert module.install_for_worker(Worker, {"tag": "empty"})
    with pytest.raises(RuntimeError, match="rewrote zero modules"):
        Worker().load_model()
    assert not getattr(model, "_fq_postload_done", False)
