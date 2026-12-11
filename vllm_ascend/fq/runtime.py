"""Runtime (P3) injection path: patch the model hook, no quant-method registration.

Why this exists
---------------
Registering a new ``QuantizationConfig`` (the P2 path) needs the method name to be
in vLLM's ``QUANTIZATION_METHODS`` *before* ``ModelConfig`` validates it, and that
window is inside vLLM's own bootstrap — fragile across versions.  This module
takes the other route: keep whatever quantization the model ships with, and wrap
the one method that finishes weight loading, injecting there.

Enabled purely by the environment, so a run is reproducible from its spec file::

    FQ_SPEC=/path/spec.json vllm serve <model> ...        # no --quantization change

Spec format (see ``adapters/schema.py`` for the model part)::

    {
      "model_type": "deepseek_v41",
      "architectures": ["DeepseekV41ForCausalLM"],
      "targets": {"default": {"family": "hifp", "bits": 4}},
      "exclude": ["*ffn.experts.*", "*indexer*"],
      "log_level": "INFO"
    }
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

import torch

try:  # vllm wires its own handlers; a bare getLogger() swallows INFO in workers
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:  # noqa: BLE001 - standalone use (tests, tooling)
    logger = logging.getLogger(__name__)

_ENV_SPEC = "FQ_SPEC"


def _axis_for(adapter, prefix: str, extra_exclude: tuple[str, ...] = ()) -> str | None:
    from fnmatch import fnmatchcase

    for pattern in (*adapter.exclude, *extra_exclude):
        if fnmatchcase(prefix, f"*{pattern}*"):
            return None
    for axis, patterns in adapter.names.items():
        for pattern in patterns:
            if fnmatchcase(prefix, pattern):
                return axis
    return None


SCOPE_OF_AXIS_PREFIX: tuple[tuple[str, str], ...] = (
    ("linear_attn_", "linear_attn"),
    ("attn_", "attn"),
    ("moe_", "moe"),
    ("mlp_", "mlp"),
)


def scope_of(axis: str) -> str | None:
    """``attn_q`` -> ``attn``; ``moe_experts`` -> ``moe``; unknown -> None."""
    for prefix, scope in SCOPE_OF_AXIS_PREFIX:
        if axis.startswith(prefix):
            return scope
    return None


def resolve_target(spec: dict[str, Any], axis: str, module: str | None = None) -> dict:
    """Target for an axis, with the precedence the configuration documents.

    ``module_targets[module]`` > ``targets[axis]`` > ``scopes[scope(axis)]`` > ``targets.default``

    The last two exist because a run rarely wants one format everywhere: "experts in 4 bit, the
    attention projections in 8" is a scope-level statement, while a single odd tensor is a
    module-level one. Explicit beats general, and a missing level just falls through.
    """
    targets = spec.get("targets")
    if targets is None:
        targets = {k: v for k, v in spec.items() if isinstance(v, dict)}
    if module:
        override = (spec.get("module_targets") or {}).get(module)
        if isinstance(override, dict):
            return override
    entry = targets.get(axis)
    if isinstance(entry, dict):
        return entry
    scope = scope_of(axis)
    scoped = (spec.get("scopes") or {}).get(scope) if scope else None
    if isinstance(scoped, dict):
        return scoped
    return targets.get("default") or {"family": "hifp", "bits": 4}


def _codec_for(spec: dict[str, Any], axis: str, kind: str = "weight",
               module: str | None = None):
    """Build the target codec for ``axis``; ``kind="act"`` reads the act target."""
    from vllm_ascend.fq.dtypes import DTYPE_REGISTRY, register_dtypes

    register_dtypes()
    # Accept both shapes: spec files use {"targets": {...}}, FQ_PIPELINE uses {"default": {...}}.
    targets = spec.get("targets")
    if targets is None:
        targets = {k: v for k, v in spec.items() if isinstance(v, dict)}
    target = resolve_target(spec, axis, module)
    if kind == "act" and isinstance(target, dict):
        target = target.get("act") or spec.get("act") or target
    if not isinstance(target, dict):
        target = {"family": "hifp", "bits": 4}
    # reject an unsupported family/width here, before a load spends a machine window on it
    from .dtypes.targets import validate_target

    family, bits = validate_target(target.get("family", "hifp"), target.get("bits"))
    target = {**target, "family": family, "bits": bits}
    kwargs = {key: value for key, value in target.items() if key not in ("family", "bits", "act")}
    return DTYPE_REGISTRY.get(str(target.get("family", "hifp")))(
        bits=int(target.get("bits", 4)), **kwargs
    )


def resolve_injection_layout(spec: dict[str, Any], adapter: Any, axis: str,
                             name: str) -> str | None:
    """Which layout the *model-level* path must decode with.

    ``spec["layouts"]`` comes from the checkpoint (what the file stores); ``adapter.layouts``
    is the runtime form (what the module holds once the native post-load pass has expanded a
    32x32 block-FP8 weight and re-quantised it to 1x32). ``inject_model`` runs after that pass,
    so the adapter wins - using the checkpoint layout there decodes the wrong thing.
    """
    return ((spec.get("module_layouts") or {}).get(name)
            or (spec.get("runtime_layouts") or {}).get(axis)
            or adapter.layouts.get(axis)
            or (spec.get("layouts") or {}).get(axis))


def inject_model(model: Any, spec: dict[str, Any]) -> int:
    """Walk the built model and inject per declared axis. Returns modules touched."""
    from vllm_ascend.fq.adapters import resolve_adapter
    from vllm_ascend.fq.proxy import inject_weight

    adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
    extra_exclude = tuple(spec.get("exclude") or ())
    # scope lets a run touch one axis only (e.g. only the expert weights), which keeps
    # load time down when the caller does not need the attention/shared points.
    scope = spec.get("scope")
    only_axes = {scope} if isinstance(scope, str) and scope else set(spec.get("only_axes") or ())
    codecs: dict[str, Any] = {}
    touched = 0
    skipped: dict[str, int] = {}
    for name, module in model.named_modules():
        axis = _axis_for(adapter, name, extra_exclude)
        if axis is None:
            continue
        if only_axes and axis not in only_axes:
            continue
        # a per-module override wins: real checkpoints mix hosts *inside* one axis (dense guard
        # layers stay bf16 while the rest are int8), and one axis-level layout cannot express that
        layout = resolve_injection_layout(spec, adapter, axis, name)
        if layout is None:
            skipped[f"{name} (no layout for {axis})"] = 1
            continue
        codec = codecs.get(axis) or _codec_for(spec, axis)
        codecs[axis] = codec
        if inject_weight(module, codec, layout, name, axis):
            touched += 1
    from vllm_ascend.fq import act, trace

    trace.install_hooks()
    act_wrapped = act.wrap_model(model, spec, codecs)
    if act_wrapped:
        logger.info("[fq] wrapped %d activation points", act_wrapped)
    stats = trace.dump()
    logger.info(
        "[fq] injected %d modules (adapter=%s, axes=%s, by_axis=%s, bytes=%d)",
        touched,
        adapter.name,
        sorted(adapter.names),
        stats["by_axis"],
        stats["total_numel"],
    )
    if touched == 0:
        sample = [name for name, _ in list(model.named_modules())[:1] if name] or []
        all_names = [name for name, _ in model.named_modules()]
        names = [name for name in all_names if any(k in name for k in ("expert", "moe", "mlp"))][:12]
        logger.warning(
            "[fq] nothing matched — adapter=%s axes=%s sample_modules=%s skipped=%s",
            adapter.name,
            sorted(adapter.names),
            names,
            skipped,
        )
    return touched


def install_hook(spec: dict[str, Any]) -> None:
    """Wrap the adapter's declared after-load hook once, injecting after it."""
    from vllm_ascend.fq.adapters import resolve_adapter
    from vllm_ascend.fq.compat import resolve_hook

    adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
    hook_specs = tuple(spec.get("hooks") or ()) or adapter.hooks or ((spec.get("hook") or ""),)
    hook_specs = tuple(h for h in hook_specs if h)
    if not hook_specs:
        raise RuntimeError(
            f"[fq] adapter {adapter.name!r} declares no hook; cannot use the runtime path"
        )
    from vllm_ascend.fq.compat import module_available

    from vllm_ascend.fq.compat import probe_module

    installed = 0
    absent: list[str] = []
    not_ready: list[str] = []
    for hook_spec in hook_specs:
        module_path = hook_spec.split(":", 1)[0]
        state, detail = probe_module(module_path)
        if state == "absent":
            absent.append(module_path)
            logger.info("[fq] hook module not in this tree, skipped: %s", module_path)
            continue
        if state == "error":
            not_ready.append(f"{module_path} ({detail})")
            logger.warning("[fq] hook module not usable yet: %s (%s)", module_path, detail)
            continue
        try:
            _install_one(hook_spec, spec, adapter, pre=bool(spec.get("pre_after_load")))
            installed += 1
        except Exception:  # noqa: BLE001 - a missing hook in this version is expected
            logger.warning("[fq] hook unavailable in this tree: %s", hook_spec, exc_info=True)
    # Method-level pre-hooks: run *before* the target method, so tensors are still ND.
    for hook_spec in tuple(spec.get("pre_hooks") or ()):
        module_path = hook_spec.split(":", 1)[0]
        if not module_available(module_path):
            logger.info("[fq] pre-hook module not in this tree, skipped: %s", module_path)
            continue
        try:
            _install_one(hook_spec, spec, adapter, pre=True)
            installed += 1
        except Exception:  # noqa: BLE001
            logger.warning("[fq] pre-hook unavailable in this tree: %s", hook_spec, exc_info=True)
    if not installed:
        # Distinguish "this tree really has no such module" from "not importable yet".
        # Collapsing both into one message is what made a successful injection look broken.
        if not_ready:
            raise HooksNotReady(not_ready)
        raise RuntimeError("[fq] none of the declared hooks exists in this tree: "
                           + ", ".join(absent or ["<no hook declared>"]))


def _wrap_method(cls: type, method_name: str, original: Any, spec: dict[str, Any],
                 pre: bool = False) -> None:
    """Wrap one class method so inject_model runs around the original call."""

    def _target(self, args):  # noqa: ANN001 - hook the layer a method receives, when there is one
        if args and isinstance(args[0], torch.nn.Module):
            return args[0]
        return self

    def wrapped(self, *args, **kwargs):  # noqa: ANN001 - signature mirrors the original
        if pre:
            try:
                inject_model(_target(self, args), spec)
            except Exception:  # noqa: BLE001 - never break the model load
                logger.exception("[fq] pre-injection failed; continuing un-injected")
        result = original(self, *args, **kwargs)
        if not pre:
            try:
                inject_model(self, spec)
            except Exception:  # noqa: BLE001 - never break the model load on injection errors
                logger.exception("[fq] injection failed; the model runs un-injected")
        return result

    wrapped._fq_wrapped = True  # type: ignore[attr-defined]
    wrapped.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(cls, method_name, wrapped)
    logger.info("[fq] hooked %s.%s", cls.__name__, method_name)


def _install_one(hook_spec: str, spec: dict[str, Any], adapter: Any, pre: bool = False) -> None:
    from vllm_ascend.fq.compat import resolve_hook

    cls, method_name = resolve_hook(hook_spec)
    original = getattr(cls, method_name, None)
    if original is None:
        raise AttributeError(f"[fq] hook {hook_spec} not found")
    if getattr(original, "_fq_wrapped", False):
        logger.info("[fq] hook already wrapped: %s", hook_spec)
        return

    # Inject *before* the method when it casts weights into a device-internal format
    # (Ascend FRACTAL_NZ): rewriting an internal-format tensor is rejected at runtime.
    pre = pre or bool(spec.get("pre_after_load")) or os.environ.get("FQ_PRE") == "1"
    _wrap_method(cls, method_name, original, spec, pre)


def _parse_hook_spec(hook_spec: str) -> tuple[str, str, str]:
    """Split a hook spec without importing anything: (module, class, method)."""
    module_path, _, tail = hook_spec.partition(":")
    if not tail:
        module_path, _, tail = module_path.rpartition(".")
    class_name, _, method = tail.rpartition(".")
    return module_path, class_name, method


def _install_passive(spec: dict[str, Any], adapter: Any) -> int:
    """Install hooks only for model modules the host has ALREADY imported.

    Never imports anything itself. A background thread that imports vLLM model
    modules races with the host's own import chain: both threads end up inside
    transformers' partially-initialised package and the main thread dies on
    'cannot import name PretrainedConfig' (observed on vllm 0.30.0, twice: once
    from the synchronous bootstrap probe, once from the deferred retry thread).
    vLLM imports the model module itself inside get_model(); this function only
    watches sys.modules and wraps the class once it is complete.
    """
    import sys as _sys

    hook_specs = tuple(spec.get("hooks") or ()) or adapter.hooks or ((spec.get("hook") or ""),)
    hook_specs = tuple(h for h in hook_specs if h)
    pre = bool(spec.get("pre_after_load")) or os.environ.get("FQ_PRE") == "1"
    installed = 0
    for hook_spec in hook_specs:
        module_path, class_name, method_name = _parse_hook_spec(hook_spec)
        module = _sys.modules.get(module_path)
        if module is None:
            continue  # the host has not imported it (yet, or ever in this process)
        cls = getattr(module, class_name, None)
        if not isinstance(cls, type):
            continue  # module object exists but is still executing; wait
        original = getattr(cls, method_name, None)
        if original is None:
            continue
        if getattr(original, "_fq_wrapped", False):
            installed += 1
            continue
        _wrap_method(cls, method_name, original, spec, pre)
        installed += 1
    return installed


class HooksNotReady(RuntimeError):
    """Hook modules exist but cannot be imported yet; a later call can succeed."""


_deferred_started = False

def _host_ready() -> bool:
    """Side-effect-free check: has vLLM finished its own import chain?

    Probing model modules *inside* vLLM's import window poisons the host process:
    the failed import chain leaves transformers half-initialised in sys.modules and
    the vllm CLI then dies on 'cannot import name PretrainedConfig' (observed on
    vllm 0.30.0). So never probe before this gate passes.
    """
    import sys as _sys

    torch_utils = _sys.modules.get("vllm.utils.torch_utils")
    if torch_utils is not None:
        return hasattr(torch_utils, "direct_register_custom_op")
    arg_utils = _sys.modules.get("vllm.engine.arg_utils")
    if arg_utils is not None:
        return hasattr(arg_utils, "EngineArgs")
    return False



def _schedule_deferred_install(spec, interval=0.2, attempts=1500):
    """Retry the hook install on a daemon thread until vLLM finishes initialising.

    vllm_ascend/__init__ runs while vLLM is only partially imported (the platform
    plugin is loaded from inside vLLM's own bootstrap), so importing a model module
    there hits a circular import ('partially initialized module
    vllm.utils.torch_utils' on vllm 0.30.0). Model weights are loaded seconds
    later - long after vLLM is ready - so a short polling window reliably lands the
    hook before load_weights runs.
    """
    global _deferred_started
    if _deferred_started or os.environ.get("FQ_NO_DEFERRED") == "1":
        return
    _deferred_started = True

    def _loop():
        import time

        from vllm_ascend.fq.adapters import resolve_adapter

        try:
            adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
        except Exception:  # noqa: BLE001
            logger.exception("[fq] deferred install: adapter resolution failed")
            return
        for _ in range(attempts):
            time.sleep(interval)
            try:
                if _install_passive(spec, adapter) > 0:
                    logger.info("[fq] deferred hook install succeeded (passive, zero imports)")
                    return
            except Exception:  # noqa: BLE001 - report and stop; never break serving
                logger.exception("[fq] deferred hook install failed; model runs UN-INJECTED")
                return
        logger.warning("[fq] deferred install observed no complete model-module import in "
                       "this process within %.0fs (an API-server process never loads the "
                       "model; an engine process at this point runs UN-INJECTED)",
                       interval * attempts)

    threading.Thread(target=_loop, daemon=True, name="fq-hook-install").start()
    logger.info("[fq] hook modules not ready yet; deferred install thread started")


def install_from_env() -> bool:
    """Entry point called from the vllm-ascend plugin bootstrap (no-op when unset)."""
    path = os.environ.get(_ENV_SPEC)
    if not path:
        return False
    try:
        # one archived document per run: unknown keys and unsupported targets fail here,
        # before a single weight is touched (older documents still accepted). Tools/tests
        # load this module by path (no package context), so fall back to raw json there.
        try:
            from . import config as fq_config

            spec = fq_config.load(path)
        except ImportError:
            with open(path, encoding="utf-8") as stream:
                spec = json.load(stream)
        try:
            if not _host_ready():
                raise HooksNotReady(
                    "vLLM is still initialising (platform-plugin bootstrap window)")
            install_hook(spec)
        except HooksNotReady as exc:
            # Import timing, not absence: this bootstrap runs inside vLLM's own import
            # (circular-import window). Do not break the load, do not lie, and retry
            # from a daemon thread once the host is ready.
            logger.info("[fq] injection hooks not importable yet (%s); deferring", exc)
            _schedule_deferred_install(spec)
            return False
        except Exception:  # noqa: BLE001
            # A spec that only asks for the loader hook must not fail just because the
            # model-level anchors are absent from this tree (e.g. DeepSeek anchors on V2-Lite).
            if not spec.get("loader_hook"):
                logger.error("[fq] injection hooks unusable; the model will run UN-INJECTED")
                return False
            logger.warning("[fq] model-level hooks unavailable in this tree; continuing with the loader hook")
        if spec.get("loader_hook"):
            # Expert weights are still ND only inside the loader (they become
            # FRACTAL_NZ afterwards), so that is where the QDQ has to happen.
            # Guarded: the import touches vLLM's own fused-MoE modules, and a failure
            # here must never stall model construction.
            try:
                from . import loaderhook  # noqa: PLC0415 - optional compiler path

                logger.info("[fq] calling loaderhook.install()")
                loaderhook.install(spec)
            except Exception:  # noqa: BLE001
                logger.warning("[fq] loader hook unavailable; experts stay untouched", exc_info=True)
        return True
    except Exception:  # noqa: BLE001 - a broken spec must not break serving
        logger.exception("[fq] failed to install from %s", path)
        return False
