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
    import os

    probe = os.environ.get("FQ_DEBUG") == "1" and "experts" in prefix
    for pattern in (*adapter.exclude, *extra_exclude):
        if fnmatchcase(prefix, f"*{pattern}*"):
            if probe:
                print(f"[fq] axis probe {prefix} -> None (excluded by {pattern!r})",
                      file=__import__("sys").stderr, flush=True)
            return None
    for axis, patterns in adapter.names.items():
        for pattern in patterns:
            if fnmatchcase(prefix, pattern):
                if probe:
                    print(f"[fq] axis probe {prefix} -> {axis} (matched {pattern!r})",
                          file=__import__("sys").stderr, flush=True)
                return axis
    if probe:
        print(f"[fq] axis probe {prefix} -> None (no rule matched)",
              file=__import__("sys").stderr, flush=True)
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


def _weight_target(entry: Any) -> dict | None:
    """The weight part of a resolved target entry, or None for an activation-only entry.

    Two declaration shapes are accepted: the flat weight target
    ``{"family": ..., "bits": ..., "act": {...}}`` and the nested
    ``{"weight": {...}, "act": {...}}``.  An entry that carries only an ``act`` target
    has no weight target and must not fall back to the default weight codec (that
    silently injected a weight format nobody asked for).
    """
    if not isinstance(entry, dict):
        return None
    nested = entry.get("weight")
    if isinstance(nested, dict):
        return nested
    if "family" in entry or "bits" in entry:
        return entry
    return None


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
    elif isinstance(target, dict):
        nested = target.get("weight")
        if isinstance(nested, dict):
            target = nested
    if not isinstance(target, dict):
        target = {"family": "hifp", "bits": 4}
    # reject an unsupported family/width here, before a load spends a machine window on it
    from .dtypes.targets import validate_target

    family, bits = validate_target(target.get("family", "hifp"), target.get("bits"))
    target = {**target, "family": family, "bits": bits}
    kwargs = {key: value for key, value in target.items() if key not in ("family", "bits", "act")}
    return DTYPE_REGISTRY.get(str(target.get("family", "hifp")))(
        bits=int(target.get("bits", 4)), is_act=(kind == "act"), **kwargs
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


def _inject_descend(module, codec: Any, layout: Any, name: str, axis: str,
                    grid: str | None = None) -> bool:
    """Inject into a container module's children when the tensors live one level down.

    A fused-MoE runner holds no tensors itself: ``...mlp.experts`` is the runner and
    ``...mlp.experts.routed_experts`` owns ``w13_weight`` / ``w13_weight_scale``. The axis pattern
    matches both names, but ``_pick`` only looks at the module it is handed, so the parent used to
    be skipped and the child never reached. Descend exactly one level - deeper nesting is not
    something the adapters describe, and silently walking further would inject through containers
    nobody declared.
    """
    from vllm_ascend.fq.proxy import inject_weight

    hit = False
    for child_name, child in module.named_children():
        # The runner also owns the router. Only descend into its expert storage.
        if axis == "moe_experts" and hasattr(module, "routed_experts") and child_name != "routed_experts":
            continue
        if not any(True for _ in child.parameters(recurse=False)):
            continue
        if inject_weight(child, codec, layout, f"{name}.{child_name}", axis, grid=grid):
            hit = True
    return hit


def resolve_grid(spec: dict[str, Any], axis: str, name: str) -> str | None:
    """Declared int8 re-encode grid for one module: ``module_grids[name] -> grids[axis] -> None``.

    ``None`` keeps each layout's implicit default inside :func:`proxy.inject_weight`
    (runtime shapes -> on_grid, checkpoint shapes -> fresh), so declaration-free specs
    behave exactly as before. Values are validated at parse time (``config._GRID_VALUES``);
    for MoE descent the parent module name is the declaration key.
    """
    return ((spec.get("module_grids") or {}).get(name)
            or (spec.get("grids") or {}).get(axis))


def inject_model(model: Any, spec: dict[str, Any]) -> int:
    """Walk the built model and inject per declared axis. Returns modules touched."""
    # An exact post-quant selection must never enter the legacy default weight walk.
    if "post_quant" in spec:
        from .api import bind_post_quant

        bind_post_quant(model, spec)
        return 1

    from vllm_ascend.fq.adapters import resolve_adapter
    from vllm_ascend.fq.proxy import inject_weight

    adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
    extra_exclude = tuple(spec.get("exclude") or ())
    # scope lets a run touch one axis only (e.g. only the expert weights), which keeps
    # load time down when the caller does not need the attention/shared points.
    scope = spec.get("scope")
    only_axes = {scope} if isinstance(scope, str) and scope else set(spec.get("only_axes") or ())
    codecs: dict[str, Any] = {}
    observed_axes: set[str] = set()
    touched = 0
    skipped: dict[str, int] = {}
    probe = os.environ.get("FQ_DEBUG") == "1"
    if probe:
        print(f"[fq] loop start: runtime={__file__}", file=__import__("sys").stderr, flush=True)
    for name, module in model.named_modules():
        if probe and "experts" in name:
            # Does the walk itself see the MoE module? A zero here means the filter is upstream
            # of _axis_for. print(stderr) on purpose: logger.info from a worker process never
            # reaches the serve log, which is how a silent zero stayed unexplained for 3 runs.
            print(f"[fq] loop sees {name} ({type(module).__name__})",
                  file=__import__("sys").stderr, flush=True)
        axis = _axis_for(adapter, name, extra_exclude)
        if axis is None:
            continue
        if only_axes and axis not in only_axes:
            continue
        observed_axes.add(axis)
        if _weight_target(resolve_target(spec, axis, name)) is None:
            # activation-only axis: no weight target was declared, so skip weight injection
            # (falling back to the default weight codec here would silently inject a weight
            # format nobody asked for). The axis is still observed for activation wrapping.
            continue
        # a per-module override wins: real checkpoints mix hosts *inside* one axis (dense guard
        # layers stay bf16 while the rest are int8), and one axis-level layout cannot express that
        layout = resolve_injection_layout(spec, adapter, axis, name)
        if layout is None:
            if probe:
                print(f"[fq] skip {name}: no layout for axis {axis}",
                      file=__import__("sys").stderr, flush=True)
            logger.info("[fq] skip %s: no layout for axis %s", name, axis)
            skipped[f"{name} (no layout for {axis})"] = 1
            continue
        if name in (spec.get("module_targets") or {}):
            codec = _codec_for(spec, axis, module=name)
        else:
            codec = codecs.get(axis) or _codec_for(spec, axis)
            codecs[axis] = codec
        grid = resolve_grid(spec, axis, name)
        if inject_weight(module, codec, layout, name, axis, grid=grid):
            touched += 1
        elif _inject_descend(module, codec, layout, name, axis, grid=grid):
            touched += 1
        else:
            # A silent skip is how the expert axis stayed at zero for three runs: the tensors
            # were there, the layout was not, and nothing in the log said so.
            if probe:
                reason = ("already injected" if getattr(module, "_fq_injected", False)
                          else "no weight/scale matched")
                params = [n for n, _ in module.named_parameters(recurse=False)][:4]
                print(f"[fq] skip {name}: axis={axis} layout={layout} reason={reason} "
                      f"own_params={params}",
                      file=__import__("sys").stderr, flush=True)
            logger.info("[fq] skip %s: axis=%s layout=%s (weight/scale not found or already done)",
                        name, axis, layout)
    from vllm_ascend.fq import act, trace

    trace.install_hooks()
    act_wrapped = act.wrap_model(model, spec, observed_axes)
    if act_wrapped:
        logger.info("[fq] wrapped %d activation points", act_wrapped)
    stats = trace.dump()
    logger.info(
        "[fq] matched %d weight modules (including controls), wrapped %d activation points "
        "(adapter=%s, axes=%s, by_axis=%s, bytes=%d)",
        touched,
        act_wrapped,
        adapter.name,
        sorted(adapter.names),
        stats["by_axis"],
        stats["total_numel"],
    )
    # Adapter vocabulary includes optional projections. Only explicit axes
    # are mandatory, including when a family has fused projections.
    missing = only_axes - observed_axes
    if missing:
        raise RuntimeError(f"[fq] declared axes were not observed: {sorted(missing)}")
    if touched == 0 and act_wrapped == 0:
        raise RuntimeError(
            f"[fq] declared injection matched no consumable point: adapter={adapter.name} "
            f"axes={sorted(only_axes or observed_axes)} skipped={list(skipped)[:12]}"
        )
    return touched + act_wrapped

