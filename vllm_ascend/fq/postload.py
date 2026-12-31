"""Post-load carrier: run the weight QDQ once, after the host finished loading.

Semantics
---------
We are a **format carrier**: read the host's stored weight, decode to fp32, inject the target
format's error, encode back into the *same* host format. The host's quantization implementation
(declaration, `process_weights_after_loading`, kernels) is never replaced or re-ordered — that
is why this lives at the end of loading instead of inside a quantization method.

The version-specific worker adapter calls :func:`carry` after native ``load_model`` returns.
Wrapping the checkpoint reader alone does not guarantee that native preparation has finished.

The spec comes from ``FQ_SPEC`` (a JSON file) and is validated by ``fq.config``.
"""
from __future__ import annotations

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_INSTALLED_ATTR = "_fq_postload_installed"
_DONE_ATTR = "_fq_postload_done"
_PRE_ATTR = "_fq_checkpoint_applied"


def carry(model: object, spec: dict) -> int:
    """Apply the spec to an already-loaded model in place. Returns modules touched."""
    if os.environ.get("FQ_DEBUG") == "1":
        # Which tensors do the fused-MoE modules actually expose once the host has prepared them?
        # A vendor MoE may replace ``w13_weight`` with a per-expert list, and then the carrier
        # finds nothing to read - silently. A diagnostic must never take a served model down.
        import sys

        try:
            seen = 0
            for name, module in model.named_modules():  # type: ignore[attr-defined]
                if "experts" not in name or "shared" in name:
                    continue
                attrs = [(n, tuple(t.shape), str(t.dtype)) for n, t in module.named_parameters(recurse=False)]
                attrs += [(f"{n} (buf)", tuple(t.shape), str(t.dtype))
                          for n, t in module.named_buffers(recurse=False)]
                print(f"[fq] expert probe {name} ({type(module).__name__}): {attrs[:6]}",
                      file=sys.stderr, flush=True)
                seen += 1
                if seen >= 3:
                    break
        except Exception:  # noqa: BLE001 - diagnostics never break a served model
            print("[fq] expert probe failed", file=sys.stderr, flush=True)

    # Go through the frozen API surface: api.py is the single contract a carrier
    # or an invasive patch may call (see its module docstring); bypassing it
    # here would make the contract a lie.
    from vllm_ascend.fq import api

    touched = api.inject_weights(model, spec)
    logger.info("[fq] carrier: %d module(s) rewritten in place (host quant unchanged)", touched)
    return touched


def wrap_load_weights(cls: type, spec: dict) -> bool:
    """Make ``cls.load_weights`` run :func:`carry` once, after the original returns.

    Use only when this model's ``load_weights`` also completes native preparation.
    The R2 carrier instead uses :func:`install_for_worker`, which wraps the full load.
    """
    if getattr(cls, _INSTALLED_ATTR, False):
        return False
    original = getattr(cls, "load_weights", None)
    if original is None:
        logger.warning("[fq] %s has no load_weights; cannot install the carrier", cls.__name__)
        return False

    @functools.wraps(original)
    def patched(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not getattr(self, _DONE_ATTR, False):
            try:
                count = carry(self, spec)
            except RuntimeError as exc:
                raise RuntimeError(f"[fq] required post-load carrier failed: {exc}") from exc
            if count == 0:
                raise RuntimeError("[fq] required post-load carrier matched no modules")
            setattr(self, _DONE_ATTR, True)
        return result

    setattr(cls, "load_weights", patched)
    setattr(cls, _INSTALLED_ATTR, True)
    return True


#: Layouts whose tensors exist *before* the host prepares the runtime layout. V4.1 experts are
#: packed fp4 with a row-style e8m0 scale at checkpoint; the host then concats/transposes/NZ-casts
#: them into the runtime form. Injecting before that preparation keeps the error in the values
#: (the host transformation only rearranges bits) and avoids reading FRACTAL_NZ_C0_16 tensors,
#: which 950 cannot convert back to ND (npu_format_cast faults with an aicpu exception).
_CHECKPOINT_LAYOUTS = frozenset({"mxfp4_packed"})


def _pre_spec(spec: dict):
    """Spec restricted to checkpoint-layout axes, or None when there are none."""
    layouts = spec.get("layouts") or {}
    selected = {spec["scope"]} if spec.get("scope") else set(spec.get("only_axes") or ())
    pre = {axis: layout for axis, layout in layouts.items()
           if layout in _CHECKPOINT_LAYOUTS and (not selected or axis in selected)}
    if not pre:
        return None
    out = dict(spec)
    out["layouts"] = pre
    # ``resolve_injection_layout`` prefers runtime_layouts > adapter.layouts > spec.layouts
    # (the adapter describes the post-load form). At this seam the tensors are still in the
    # checkpoint form, so pin runtime_layouts to the checkpoint layout for these axes.
    out["runtime_layouts"] = dict(pre)
    out["only_axes"] = sorted(pre)
    module_layouts = spec.get("module_layouts")
    if isinstance(module_layouts, dict):
        out["module_layouts"] = {k: v for k, v in module_layouts.items() if v in _CHECKPOINT_LAYOUTS}
    return out


def patch_pre_process(spec: dict) -> bool:
    """Run checkpoint-layout axes before ``process_weights_after_loading``.

    Wraps the vLLM loader callable (``utils.process_weights_after_loading`` and the copied name in
    ``base_loader``). Everything else (runtime-layout axes) still goes through the post-load
    carrier. Returns False when the spec has no checkpoint-layout axis.
    """
    pre = _pre_spec(spec)
    if pre is None:
        return False
    try:
        import vllm.model_executor.model_loader.base_loader as base_loader
        import vllm.model_executor.model_loader.utils as loader_utils
    except Exception as exc:  # noqa: BLE001 - seam not present in this vLLM build
        logger.warning("[fq] pre-process seam unavailable; checkpoint-layout axes cannot be injected")
        if os.environ.get("FQ_DEBUG") == "1":
            import sys

            print(f"[fq] pre-process seam unavailable: {exc}", file=sys.stderr, flush=True)
        return False
    original = getattr(loader_utils, "process_weights_after_loading", None)
    if original is None or getattr(original, "_fq_pre_patched", False):
        return False

    if os.environ.get("FQ_DEBUG") == "1":
        import sys

        print(f"[fq] pre-process seam armed: axes={pre['only_axes']}", file=sys.stderr, flush=True)

    @functools.wraps(original)
    def patched(model, *args, **kwargs):
        if os.environ.get("FQ_DEBUG") == "1":
            import sys

            print(f"[fq] pre-process seam called: {type(model).__name__}", file=sys.stderr, flush=True)
        # A failed rewrite can leave partially modified tensors. Abort this load.
        selected = {spec["scope"]} if spec.get("scope") else set(spec.get("only_axes") or ())
        checkpoint_only = bool(selected) and selected == set(pre["only_axes"])
        touched = carry(model, pre)
        if not touched:
            raise RuntimeError("[fq] checkpoint carrier rewrote zero modules")
        result = original(model, *args, **kwargs)
        setattr(model, _PRE_ATTR, True)
        # Explicit checkpoint-only plans have no runtime axes left to rewrite.
        if checkpoint_only:
            setattr(model, _DONE_ATTR, True)
        return result

    patched._fq_pre_patched = True
    loader_utils.process_weights_after_loading = patched
    if hasattr(base_loader, "process_weights_after_loading"):
        base_loader.process_weights_after_loading = patched
    logger.info("[fq] pre-process carrier armed on process_weights_after_loading (axes=%s)",
                pre["only_axes"])
    return True


_WORKER_HOOK_ATTR = "_fq_carrier_armed"


def install_for_worker(worker_cls: type, spec: dict) -> bool:
    """Wrap ``worker_cls.load_model`` so the carrier runs right after the model is built.

    Packed checkpoint axes must run before the host prepares its weights.
    Verify that hook on this model before processing any remaining runtime axes.
    """
    if getattr(worker_cls, _WORKER_HOOK_ATTR, False):
        return False
    original = getattr(worker_cls, "load_model", None)
    if original is None:
        logger.warning("[fq] %s has no load_model; carrier not armed", worker_cls.__name__)
        return False

    pre = _pre_spec(spec)
    runtime = spec
    if pre:
        if not patch_pre_process(spec):
            raise RuntimeError("[fq] required checkpoint seam unavailable")
        if not spec.get("scope") and spec.get("only_axes"):
            remaining = set(spec["only_axes"]) - set(pre["only_axes"])
            if remaining:
                runtime = dict(spec, only_axes=sorted(remaining))

    @functools.wraps(original)
    def patched(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        model = None
        runner = getattr(self, "model_runner", None)
        if runner is not None:
            getter = getattr(runner, "get_model", None)
            model = getter() if callable(getter) else getattr(runner, "model", None)
        if model is None:
            raise RuntimeError("[fq] worker returned without a model for the requested carrier")
        if pre and not getattr(model, _PRE_ATTR, False):
            raise RuntimeError("[fq] checkpoint seam did not run on the loaded model")
        if not getattr(model, _DONE_ATTR, False):
            if carry(model, runtime) == 0:
                raise RuntimeError("[fq] requested carrier rewrote zero modules")
            setattr(model, _DONE_ATTR, True)
        return result

    setattr(worker_cls, "load_model", patched)
    setattr(worker_cls, _WORKER_HOOK_ATTR, True)
    logger.info("[fq] carrier armed on %s.load_model", worker_cls.__name__)
    return True


def install_from_env(worker_cls: type | None = None) -> bool:
    """Load the spec and (when a worker class is given) arm the carrier on it.

    Called from worker.py at import time with the worker class, or standalone to validate a
    spec. With no worker class it only validates the spec and returns whether it is usable.
    """
    path = os.environ.get("FQ_SPEC")
    if not path:
        return False
    from vllm_ascend.fq import config as fq_config

    spec = fq_config.load(path)
    if not spec:
        logger.warning("[fq] FQ_SPEC=%s is empty; carrier not armed", path)
        return False
    if worker_cls is None:
        logger.info("[fq] spec %s is valid; arming is left to the worker import", path)
        return True
    return install_for_worker(worker_cls, spec)
