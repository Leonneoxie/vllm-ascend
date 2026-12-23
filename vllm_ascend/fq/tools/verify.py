"""Static scope check: is this model + spec ready to inject? (no weights loaded)

    python -m vllm_ascend.fq.tools.verify --spec spec.json --model /path/ckpt [--out plan.json]

Prints an axis-level plan and exits non-zero if anything is missing:

* spec parses and every axis/target is known,
* the model adapter resolves (model_type / architectures),
* the declared hook is importable in *this* tree,
* every declared layout has a decode/encode pair,
* what will be excluded and what will be injected.

This is the cheap gate that must pass before spending GPU minutes on a serve.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _load_spec(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _read_config(model_dir: str) -> dict[str, Any]:
    with open(f"{model_dir.rstrip('/')}/config.json", encoding="utf-8") as stream:
        return json.load(stream)


#: runtime fuses these projections, so checkpoint keys are the un-fused names.
FUSION_GROUPS = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "kv_proj": ("k_proj", "v_proj"),
}


def _expand(patterns: tuple[str, ...]) -> tuple[str, ...]:
    expanded = list(patterns)
    for pattern in patterns:
        for fused, parts in FUSION_GROUPS.items():
            if fused in pattern:
                expanded.extend(pattern.replace(fused, part) for part in parts)
    return tuple(expanded)


def key_coverage(model_dir: str, adapter: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """Cross-check adapter globs against the checkpoint's *real* key patterns."""
    import os
    from fnmatch import fnmatchcase

    index_path = os.path.join(model_dir.rstrip("/"), "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return {"available": False, "reason": "no model.safetensors.index.json"}
    with open(index_path, encoding="utf-8") as stream:
        weight_map = json.load(stream).get("weight_map") or {}
    extra_exclude = tuple(spec.get("exclude") or ())
    counts: dict[str, int] = {}
    excluded_axes: set[str] = set()
    samples: dict[str, str] = {}
    for key in weight_map:
        if not key.endswith((".weight", ".scale", ".weight_scale")):
            continue
        module = key.rsplit(".", 1)[0]
        spec_excluded = any(fnmatchcase(module, f"*{p}*") for p in extra_exclude)
        if spec_excluded:
            for axis, patterns in adapter.names.items():
                if any(fnmatchcase(module, pat) for pat in patterns):
                    excluded_axes.add(axis)
                    break
            continue
        if any(fnmatchcase(module, f"*{p}*") for p in adapter.exclude):
            continue
        for axis, patterns in adapter.names.items():
            if any(fnmatchcase(module, pat) for pat in patterns):
                counts[axis] = counts.get(axis, 0) + 1
                samples.setdefault(axis, module)
                break
    return {
        "available": True,
        "counts": counts,
        "samples": samples,
        "excluded_axes": sorted(excluded_axes),
    }


def plan(model_dir: str, spec: dict[str, Any], include_keys: bool = False) -> dict[str, Any]:
    from vllm_ascend.fq.adapters import resolve_adapter
    from vllm_ascend.fq.compat import resolve_hook
    from vllm_ascend.fq.proxy import build_layout

    config = _read_config(model_dir)
    text = config.get("text_config") or {}
    model_type = config.get("model_type") or text.get("model_type")
    archs = tuple(config.get("architectures") or text.get("architectures") or ())
    out: dict[str, Any] = {
        "model_dir": model_dir,
        "model_type": model_type,
        "architectures": list(archs),
        "checkpoint_quant": config.get("quantization_config")
        or text.get("quantization_config"),
        "targets": spec.get("targets") or {"default": "hifp4"},
        "problems": [],
    }
    try:
        adapter = resolve_adapter(model_type, archs)
    except LookupError as exc:
        out["problems"].append(str(exc))
        return out

    out["adapter"] = adapter.name
    out["cache_hook"] = adapter.cache_hook
    out["exclude"] = list(adapter.exclude) + list(spec.get("exclude") or ())
    out["spec_layouts"] = dict(spec.get("layouts") or {})
    out["spec_targets"] = spec.get("targets") or {}

    hook_specs = tuple(spec.get("hooks") or ()) or adapter.hooks or ((spec.get("hook") or ""),)
    hook_specs = tuple(h for h in hook_specs if h)
    hooks = []
    for hook_spec in hook_specs:
        entry = {"spec": hook_spec, "resolvable": None, "error": None}
        try:
            cls, method = resolve_hook(hook_spec)
            entry["resolvable"] = True
            entry["class"] = f"{cls.__module__}.{cls.__qualname__}"
            entry["method"] = method
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            entry["resolvable"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        hooks.append(entry)
    out["hooks"] = hooks
    out["hook"] = next((h for h in hooks if h["resolvable"]), hooks[0] if hooks else {"spec": None})
    if not hook_specs:
        out["problems"].append("adapter declares no hook (runtime path unavailable)")
    elif not any(h["resolvable"] for h in hooks):
        out["problems"].append(
            "no declared hook resolves in this tree: "
            + "; ".join(str(h["error"]) for h in hooks)
        )

    axes: dict[str, Any] = {}
    for axis, patterns in adapter.names.items():
        layout = (spec.get("layouts") or {}).get(axis) or adapter.layouts.get(axis)
        entry: dict[str, Any] = {"patterns": list(patterns), "layout": layout}
        if layout is None:
            entry["supported"] = False
            out["problems"].append(f"axis {axis}: adapter declares no layout")
        else:
            try:
                build_layout(layout)
                entry["supported"] = True
            except Exception as exc:  # noqa: BLE001
                entry["supported"] = False
                entry["error"] = str(exc)
                out["problems"].append(f"axis {axis}: layout {layout} unsupported ({exc})")
        axes[axis] = entry
    out["axes"] = axes
    if include_keys:
        coverage = key_coverage(model_dir, adapter, spec)
        out["key_coverage"] = coverage
        if coverage.get("available"):
            warnings = []
            excluded = set(coverage.get("excluded_axes") or ())
            for axis in axes:
                if coverage["counts"].get(axis, 0):
                    continue
                if axis in excluded:
                    out.setdefault("key_info", []).append(
                        f"axis {axis}: excluded by spec (as intended)"
                    )
                    continue
                patterns = tuple(axes[axis]["patterns"])
                fused = [pat for pat in _expand(patterns) if pat not in patterns]
                if fused:
                    warnings.append(
                        f"axis {axis}: 0 keys under its own globs, but {fused} exist "
                        "-> fused at runtime; confirm with trace"
                    )
                else:
                    warnings.append(f"axis {axis}: 0 real checkpoint keys matched")
            out["key_warn"] = warnings
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static fake-quant scope check.")
    parser.add_argument("--spec", required=True, help="injection spec JSON (FQ_SPEC format)")
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--out", help="write the plan JSON here")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--keys", action="store_true", help="cross-check globs against real keys")
    args = parser.parse_args(argv)

    spec = _load_spec(args.spec)
    result = plan(args.model, spec, include_keys=args.keys)

    # scale-suffix pre-check: catches the P2 class (KeyError: ...wkv.weight_scale) offline
    if args.keys:
        try:
            from .precheck_keys import check_spec, scan  # noqa: PLC0415 - optional path

            suffix_check = check_spec(scan(args.model), args.spec)
            result["scale_suffix_check"] = suffix_check
            if suffix_check["verdict"] != "ok":
                result.setdefault("problems", []).append(
                    f"scale suffix mismatch: {suffix_check['verdict']}"
                )
        except Exception as exc:  # noqa: BLE001 - the check must never break verify
            result["scale_suffix_check"] = {"verdict": f"skipped: {exc!r}"}
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"model    : {result['model_dir']}  ({result['model_type']})")
        print(f"adapter  : {result.get('adapter')}")
        print(f"hook     : {result['hook']['spec']} -> resolvable={result['hook']['resolvable']}")
        print(f"cache    : {result.get('cache_hook')}")
        print(f"exclude  : {result['exclude']}")
        if result.get("spec_layouts"):
            print(f"spec     : layouts={result['spec_layouts']} targets={result['spec_targets']}")
        for axis, entry in (result.get("axes") or {}).items():
            state = "ok" if entry.get("supported") else "MISSING"
            print(f"  axis {axis:12s} layout={entry.get('layout'):16s} {state}")
        coverage = result.get("key_coverage") or {}
        if coverage.get("available"):
            print(f"key cover : {coverage['counts']}")
        for info in result.get("key_info") or []:
            print(f"key info  : {info}")
        suffix = result.get("scale_suffix_check") or {}
        if suffix:
            print(f"scale     : {suffix.get('verdict')}")
        for warning in result.get("key_warn") or []:
            print(f"key warn  : {warning}")
        print("problems :" if result["problems"] else "problems : none")
        for problem in result["problems"]:
            print(f"  - {problem}")
    return 1 if result["problems"] else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
