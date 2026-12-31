"""One archived configuration per run instead of a handful of environment variables.

Environment variables are a poor carrier for anything that decides *what* gets injected: they are
invisible in the repo, easy to half-set, and the evidence records could only quote a command line.
This module defines the ``fq-config/1`` document that carries every semantic knob, plus a small
number of environment variables that stay in the environment on purpose:

======================  ==========================================================
``FQ_CONFIG`` / ``FQ_SPEC``  *which* configuration to load (a selector, not semantics)
``FQ_TRACE`` / ``FQ_MARK``   where evidence lands (cannot change what is injected)
``FQ_MAX_MODULES``          a rollout limit
``FQ_DEBUG``                diagnostics
======================  ==========================================================

Legacy semantic variables (``FQ_LAYOUTS``, ``FQ_PIPELINE``, ``FQ_EXCLUDE``, ``FQ_MODEL_TYPE``) are
still read, but only when the configuration does not define that key — and the caller is told, so it
can record the downgrade instead of silently honouring it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "fq-config/1"

#: keys a configuration document may carry (anything else is a typo, and a typo must fail)
ALLOWED_KEYS = frozenset({
    "schema", "version", "notes",
    "model_type", "adapter", "layouts", "module_layouts", "targets", "module_targets",
    "scopes", "exclude", "runtime_layouts", "loader_hook", "moe_layout", "moe_boundary", "fused", "fused_basis", "scope", "only_axes",
    "act", "route", "grids", "module_grids", "post_quant",
})

#: The two legal int8 re-encode grids, same value domain as ``pipeline._GRID_VALUES``
#: (declared here too because config.py must stay importable standalone - see
#: ``_validate_target``). ``fresh`` derives a new symmetric grid (amax/127);
#: ``on_grid`` reuses the host calibration grid (offset-aware). Absent declaration
#: keeps every executor on its current implicit default.
_GRID_VALUES = ("fresh", "on_grid")

#: legacy variable -> configuration key it used to feed
LEGACY_ENV: dict[str, str] = {
    "FQ_LAYOUTS": "layouts",
    "FQ_PIPELINE": "targets",
    "FQ_EXCLUDE": "exclude",
    "FQ_MODEL_TYPE": "model_type",
}

_DICT_KEYS = ("layouts", "module_layouts", "runtime_layouts", "targets", "module_targets", "scopes", "fused",
              "grids", "module_grids")
_LIST_KEYS = ("exclude", "only_axes")


def _check_keys(document: Mapping[str, Any]) -> None:
    unknown = sorted(set(document) - ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"unknown configuration key(s) {unknown}; allowed: {sorted(ALLOWED_KEYS)}")


def _validate_target(family: str, bits: Any) -> None:
    """The supported-matrix check, usable whether or not this module was imported as a package."""
    try:
        from .dtypes.targets import validate_target
    except ImportError:  # loaded standalone (by path) in tests and in the runtime hook
        import importlib.util as _ilu

        path = Path(__file__).with_name("dtypes") / "targets.py"
        spec = _ilu.spec_from_file_location("fq_targets_standalone", str(path))
        module = _ilu.module_from_spec(spec)
        spec.loader.exec_module(module)
        validate_target = module.validate_target
    validate_target(family, bits)


def validate(document: Mapping[str, Any]) -> dict:
    """Validate a parsed configuration; returns it unchanged (a dict)."""
    if not isinstance(document, Mapping):
        raise ValueError(f"configuration must be an object, got {type(document).__name__}")
    schema = document.get("schema")
    if schema is not None and schema != SCHEMA:
        raise ValueError(f"unsupported schema {schema!r}; this build understands {SCHEMA!r}")
    _check_keys(document)
    if "post_quant" in document:
        point = document["post_quant"]
        if set(document) - {"schema", "notes", "model_type", "post_quant"}:
            raise ValueError("post_quant requires a standalone activation-only recipe")
        if (not isinstance(point, Mapping) or set(point) != {"module", "family", "bits", "enabled"}
                or not isinstance(point.get("module"), str) or not point["module"].endswith(".mlp.down_proj")
                or point["family"] != "mxfp" or type(point["bits"]) is not int or point["bits"] != 4
                or type(point["enabled"]) is not bool):
            raise ValueError("post_quant requires one exact mlp.down_proj, mxfp 4 and a boolean enabled")
    for key in _DICT_KEYS:
        value = document.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f"{key} must be an object, got {type(value).__name__}")
    for key in _LIST_KEYS:
        value = document.get(key)
        if value is not None and not isinstance(value, list):
            raise ValueError(f"{key} must be a list, got {type(value).__name__}")
    hook = document.get("loader_hook")
    if hook not in (None, True, False, "per_expert", "stacked"):
        raise ValueError(
            f"loader_hook must be true/false/'per_expert'/'stacked', got {hook!r}")
    moe = document.get("moe_layout")
    if moe == "grouped_masked":
        # declared in the schema but no codec/loader branch implements it; accept-and-ignore would
        # be the silent "configured but nothing happened" failure this project refuses
        raise ValueError(
            "moe_layout 'grouped_masked' is declared but not implemented; only 'per_expert' "
            "(per-expert loader hook) and 'stacked' (whole fused module) are available")
    if moe not in (None, False, "per_expert", "stacked"):
        raise ValueError(
            "moe_layout must be one of 'per_expert'/'stacked', got {moe!r}")
    boundary = document.get("moe_boundary")
    if boundary not in (None, "sorted_ids", "expert_offsets", "valid_counts"):
        raise ValueError(
            f"moe_boundary must name the routing tensor the operator consumes, got {boundary!r}")
    if boundary and moe not in ("indexed", "grouped_masked", None):
        # only these two consume routing data at the boundary; the others read contiguous ranges
        pass
    for source in ("targets", "module_targets", "scopes"):
        entries = document.get(source) or {}
        for name, target in entries.items():
            if name == "act":
                continue
            if not isinstance(target, Mapping):
                raise ValueError(
                    f"{source}.{name} must be an object, got {type(target).__name__}")
            family = target.get("family")
            if family is not None:
                _validate_target(family, target.get("bits"))  # raises with the matrix
    for source in ("grids", "module_grids"):
        entries = document.get(source) or {}
        for name, grid in entries.items():
            if grid is not None and grid not in _GRID_VALUES:
                raise ValueError(
                    f"{source}.{name} must be one of {list(_GRID_VALUES)} (the two int8 "
                    f"re-encode grids); got {grid!r}")
    unknown_scope = sorted(set(document.get("scopes") or {})
                           - {"attn", "linear_attn", "moe", "mlp", "dense"})
    if unknown_scope:
        raise ValueError(
            f"unknown scope(s) {unknown_scope}; a scope is derived from the axis name "
            "(attn_*/linear_attn_*/moe_*/mlp_*)")
    return dict(document)


def load(path: str | os.PathLike) -> dict:
    """Read and validate a configuration document."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate(document)


def legacy_from_env(env: Mapping[str, str] | None = None) -> dict:
    """Collect the legacy semantic variables into configuration form."""
    env = os.environ if env is None else env
    collected: dict[str, Any] = {}
    for name, key in LEGACY_ENV.items():
        raw = env.get(name)
        if raw is None or raw == "":
            continue
        try:
            collected[key] = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON: {exc}") from None
    return collected


def merge(document: Mapping[str, Any], legacy: Mapping[str, Any]) -> tuple[dict, list[str]]:
    """Configuration wins; a legacy variable that *contradicts* it is an error.

    Returns ``(merged, downgraded)`` where ``downgraded`` names the variables that were honoured
    because the configuration did not define that key — the caller records them, so a run can never
    silently depend on a leftover export.
    """
    merged = dict(document)
    downgraded: list[str] = []
    for name, key in LEGACY_ENV.items():
        if key not in legacy:
            continue
        incoming = legacy[key]
        if key in merged:
            if merged[key] != incoming:
                raise ValueError(
                    f"{name} contradicts the configuration ({key}: {incoming!r} vs "
                    f"{merged[key]!r}); remove the variable or fix the file")
            continue
        merged[key] = incoming
        downgraded.append(name)
    if downgraded:
        merged.setdefault("notes", "")
        merged["_legacy_env"] = downgraded
    return merged, downgraded
