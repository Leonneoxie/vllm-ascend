"""Activation-axis injection: QDQ the tensor that enters a module's forward.

Weight-axis injection runs once after load; activation-axis injection must run on
every forward, so it is implemented as a thin wrapper around the *instance*
``forward`` (never the class, so other layers are untouched):

    original = module.forward
    module.forward = lambda *a, **k: original(qdq(a[0]), *a[1:], **k)

The wrapper is idempotent (``_fq_act_wrapped``) and records one trace entry on
first use, so "the point executed" is observable without logging every step.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


#: The boundary that matters is the *operator* that consumes the activation, not the Python module
#: that happens to wrap it. A fused operation may internally call another wrapped operation, and a
#: model-level forward would double-count both, so only these classes are wrapped.
OPERATOR_SUFFIXES: tuple[str, ...] = (
    "ColumnParallelLinear", "RowParallelLinear", "QKVParallelLinear",
    "MergedColumnParallelLinear", "ReplicatedLinear", "Linear",
    "VocabParallelEmbedding", "FusedMoE", "MoE",
)

_MARK = "_fq_act_done"


def is_operator_module(module: Any) -> bool:
    """True for the layer classes that sit on the activation path."""
    name = type(module).__name__
    return any(name.endswith(suffix) for suffix in OPERATOR_SUFFIXES)


def _already_done(tensor: torch.Tensor, prefix: str) -> bool:
    """One QDQ per tensor per boundary: a fused op calling a wrapped sub-op must not re-quantise."""
    try:
        done = getattr(tensor, _MARK, None)
    except Exception:  # noqa: BLE001 - exotic tensor types may refuse attributes
        return False
    return done == prefix


def _mark_done(tensor: torch.Tensor, prefix: str) -> None:
    try:
        setattr(tensor, _MARK, prefix)
    except Exception:  # noqa: BLE001
        pass


def _trace_module():
    """``trace`` whether or not this module was imported as part of the package."""
    try:
        from . import trace

        return trace
    except ImportError:  # loaded standalone (by path) in tests and in the runtime hook
        import importlib.util as _ilu
        from pathlib import Path

        path = Path(__file__).with_name("trace.py")
        spec = _ilu.spec_from_file_location("fq_trace_standalone", str(path))
        module = _ilu.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def wrap_module(module: torch.nn.Module, codec: Any, prefix: str, axis: str | None = None) -> bool:
    """Wrap ``module.forward`` so its first positional tensor is QDQ'd. Idempotent."""
    if getattr(module, "_fq_act_wrapped", False):
        return False
    original = module.forward

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        trace = _trace_module()

        tensor = args[0] if args and isinstance(args[0], torch.Tensor) else None
        key = "args0"
        if tensor is None and isinstance(kwargs.get("hidden_states"), torch.Tensor):
            tensor, key = kwargs["hidden_states"], "hidden_states"
        if tensor is not None and not _already_done(tensor, prefix):
            quantized = codec.fake_quant(tensor)
            _mark_done(quantized, prefix)
            if key == "args0":
                args = (quantized, *args[1:])
            else:
                kwargs["hidden_states"] = quantized
            trace.record(f"{prefix}#act", axis, "act",
                         getattr(codec, "describe", lambda: "?")(), quantized.numel())
        return original(*args, **kwargs)

    module.forward = wrapped
    module._fq_act_wrapped = True
    logger.info("[fq] wrapped activation point %s (axis=%s)", prefix, axis)
    return True


def wrap_model(model: torch.nn.Module, spec: dict[str, Any], axes: dict[str, Any]) -> int:
    """Wrap the *operator* instances whose prefix matches an axis with an act target.

    Non-operator modules (attention blocks, norms) are skipped on purpose: wrapping them would
    quantise the same tensor twice whenever a fused operator calls into them.
    """
    from .runtime import _axis_for, _codec_for
    from .adapters import resolve_adapter

    adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
    extra_exclude = tuple(spec.get("exclude") or ())
    act_axes = {axis for axis in axes if _has_act_target(spec, axis)}
    if not act_axes:
        return 0
    wrapped = 0
    skipped = 0
    for name, module in model.named_modules():
        if not name:
            continue
        axis = _axis_for(adapter, name, extra_exclude)
        if axis not in act_axes:
            continue
        if not is_operator_module(module):
            skipped += 1
            continue
        codec = _codec_for(spec, axis, kind="act")
        if wrap_module(module, codec, name, axis):
            wrapped += 1
    if skipped:
        logger.info(
            "[fq] %d matching module(s) are not operators and were left alone (their inputs are "
            "quantised at the operator that consumes them)", skipped)
    return wrapped


class QDQMethodProxy:
    """Quantise the activation at the operator boundary, then run the native method.

    This is the operator-level equivalent of what a fused kernel does internally: the format is
    applied exactly where the GEMM consumes the tensor, once. No kernel is involved — the QDQ is
    elementwise maths — and the native compute path stays in charge afterwards.
    """

    def __init__(self, inner: Any, codec: Any, prefix: str, axis: str | None = None) -> None:
        self.inner = inner
        self.codec = codec
        self.prefix = prefix
        self.axis = axis

    def apply(self, layer: torch.nn.Module, x: Any, *args: Any, **kwargs: Any) -> Any:
        trace = _trace_module()

        if isinstance(x, torch.Tensor) and not _already_done(x, self.prefix):
            quantized = self.codec.fake_quant(x)
            _mark_done(quantized, self.prefix)
            trace.record(f"{self.prefix}#act", self.axis, "act",
                         getattr(self.codec, "describe", lambda: "?")(), quantized.numel())
            x = quantized
        return self.inner.apply(layer, x, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _has_act_target(spec: dict[str, Any], axis: str) -> bool:
    targets = spec.get("targets") or {}
    entry = targets.get(axis) if isinstance(targets.get(axis), dict) else None
    if entry and entry.get("act"):
        return True
    default = targets.get("default")
    return bool(isinstance(default, dict) and default.get("act"))


def _mark_enabled() -> bool:
    import os

    return os.environ.get("FQ_MARK", "").strip() not in ("", "0", "false")


def _emit_mark(label: str, prefix: str) -> None:
    import sys
    import time

    print(f"[{label}] {prefix} {time.time():.3f}", file=sys.stderr, flush=True)


def observe_model(model: torch.nn.Module, spec: dict[str, Any], *, axis_for=None) -> int:
    """Record *execution* of points whose activation axis is deliberately not wrapped.

    A forward hook that returns ``None`` changes no tensor, so this is pure observation:
    it proves the module runs on the native path. Without it a weight-only run says
    nothing about the activation axis, and the verifier correctly refuses to pass that
    axis instead of assuming it. Emits ``[fq_activation_observed] <module> <epoch>`` once
    per module, in the same channel the overlay uses.
    """
    if not _mark_enabled():
        return 0
    if axis_for is None:
        from .adapters import resolve_adapter
        from .runtime import _axis_for

        adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
        extra_exclude = tuple(spec.get("exclude") or ())
        axis_for = lambda name: _axis_for(adapter, name, extra_exclude)  # noqa: E731

    scope = spec.get("scope")
    only_axes = {scope} if isinstance(scope, str) and scope else set(spec.get("only_axes") or ())

    observed = 0
    for name, module in model.named_modules():
        if not name or getattr(module, "_fq_observed", False):
            continue
        axis = axis_for(name)
        if axis is None:
            continue
        if only_axes and axis not in only_axes:
            continue
        if _has_act_target(spec, axis):
            continue  # wrapped for real -> the hit markers already cover it
        module.register_forward_hook(_observed_hook(name))
        module._fq_observed = True
        observed += 1
    return observed


def _observed_hook(prefix: str, clock=None, *, max_marks: int = 3, min_gap: float = 1.0):
    """Emit at most ``max_marks`` times, spaced by ``min_gap`` seconds.

    Emitting exactly once is wrong: the startup profiling run executes these modules
    before the server is ready, so a single mark lands in ``before_ready`` and a real
    request afterwards has nothing left to show. A per-step log would be worse, so we
    keep a small, time-spaced budget: a warmup burst collapses to one line, and the
    first real request adds another.
    """
    import time as _time

    now = clock or _time.time
    state = {"n": 0, "last": 0.0}

    def hook(module, args, output):
        if state["n"] >= max_marks:
            return None
        current = now()
        if state["n"] and current - state["last"] < min_gap:
            return None
        state["n"] += 1
        state["last"] = current
        _emit_mark("fq_activation_observed", prefix)
        return None

    return hook
