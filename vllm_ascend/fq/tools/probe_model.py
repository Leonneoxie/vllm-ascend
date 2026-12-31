"""Static model probe: everything the framework needs to know before injecting.

Usage::

    python -m vllm_ascend.fq.tools.probe_model \
        --model /path/to/checkpoint [--check] [--json]

It prints (and optionally validates):

* which built-in adapter matches the checkpoint,
* whether the declared hook class/method exists in *this* vllm-ascend tree,
* which layouts the adapter declares and whether a decode/encode pair exists,
* the exclusion list and the derived-weight list that must be rewritten last.

No weights are loaded, so it is safe (and fast) to run on every model before
attempting a serving run — this is the step that lets an AI add a new model
without guessing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .precheck_keys import read_header
from ..adapters import BUILTIN_ADAPTERS, ModelAdapter, resolve_adapter
from ..compat import resolve_hook, vllm_ascend_version


def _read_config(model_dir: str) -> dict[str, Any]:
    with open(f"{model_dir.rstrip('/')}/config.json", encoding="utf-8") as stream:
        return json.load(stream)


def _hf_meta(config: dict[str, Any]) -> tuple[str | None, tuple[str, ...]]:
    text = config.get("text_config") or {}
    model_type = config.get("model_type") or text.get("model_type")
    architectures = tuple(config.get("architectures") or text.get("architectures") or ())
    return model_type, architectures


def keys_report(model_dir: str) -> dict[str, Any]:
    """Real key patterns from ``model.safetensors.index.json`` (config is not truth)."""
    import os as _os
    from collections import Counter

    index_path = _os.path.join(model_dir.rstrip("/"), "model.safetensors.index.json")
    if not _os.path.isfile(index_path):
        return {"available": False, "reason": "no model.safetensors.index.json"}
    with open(index_path, encoding="utf-8") as stream:
        index = json.load(stream)
    keys = list((index.get("weight_map") or {}).keys())
    patterns: Counter[str] = Counter()
    layers: set[str] = set()
    for key in keys:
        parts = key.split(".")
        patterns[".".join(parts[:2]) if len(parts) > 2 else key] += 1
        for part in parts:
            if part.isdigit():
                layers.add(part)
                break
    return {
        "available": True,
        "n_keys": len(keys),
        "layer_ids": sorted(int(x) for x in layers),
        "top_patterns": patterns.most_common(12),
        "samples": keys[:5],
    }


def probe(model_dir: str) -> dict[str, Any]:
    config = _read_config(model_dir)
    model_type, architectures = _hf_meta(config)
    report: dict[str, Any] = {
        "model_dir": model_dir,
        "vllm_ascend": vllm_ascend_version(),
        "model_type": model_type,
        "architectures": list(architectures),
        "quantization_config": config.get("quantization_config")
        or (config.get("text_config") or {}).get("quantization_config"),
    }
    try:
        adapter = resolve_adapter(model_type, architectures)
    except LookupError as exc:
        report["adapter"] = None
        report["error"] = str(exc)
        return report

    report["adapter"] = adapter.name
    report["axes"] = sorted(adapter.names)
    report["layouts"] = adapter.layouts
    report["exclude"] = list(adapter.exclude)
    report["derived_weights"] = list(adapter.derived_weights)
    report["cache_family"] = adapter.cache_family

    hook = {"spec": adapter.hook, "resolvable": None, "error": None}
    if adapter.hook:
        try:
            cls, method = resolve_hook(adapter.hook)
            hook["resolvable"] = True
            hook["class"] = f"{cls.__module__}.{cls.__qualname__}"
            hook["method"] = method
        except Exception as exc:  # noqa: BLE001 - report instead of crashing
            hook["resolvable"] = False
            hook["error"] = f"{type(exc).__name__}: {exc}"
    report["hook"] = hook

    layout_status = {}
    for axis, layout in adapter.layouts.items():
        try:
            from ..proxy import build_layout

            build_layout(layout)
            layout_status[axis] = {"layout": layout, "supported": True}
        except Exception as exc:  # noqa: BLE001
            layout_status[axis] = {"layout": layout, "supported": False, "error": str(exc)}
    report["layout_status"] = layout_status
    return report


def check(report: dict[str, Any]) -> list[str]:
    """Return a list of human/AI actionable problems (empty == ready to inject)."""
    problems: list[str] = []
    if not report.get("adapter"):
        problems.append(report.get("error", "no adapter matched"))
        return problems
    hook = report.get("hook") or {}
    if hook.get("spec") and hook.get("resolvable") is False:
        problems.append(f"hook not resolvable: {hook.get('error')}")
    for axis, status in (report.get("layout_status") or {}).items():
        if not status.get("supported"):
            problems.append(f"axis {axis}: layout {status.get('layout')} unsupported ({status.get('error')})")
    return problems


# --------------------------------------------------------------------------- #
# structure fingerprint: "is this checkpoint the official one, or re-exported?" #
# --------------------------------------------------------------------------- #
_MODELSLIM_MARKERS = ("deq_scale", "quant_bias", "weight_offset_", "quant_model_description")


def layer_shapes(model_dir: str, layer: int) -> dict[str, dict[str, Any]]:
    """Inspect physical checkpoint tensors, without predicting post-load layouts."""
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    shards = {p.name: p for p in root.glob("*.safetensors")}
    marker = f".layers.{layer}."
    expected = {}
    if index.is_file():
        weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        expected = {key: name for key, name in weights.items() if marker in "." + key}
        if not expected or set(expected.values()) - shards.keys():
            raise ValueError(f"missing index entries or shards for layer {layer}")
    rows = {}
    for name in sorted(set(expected.values()) or shards):
        for key, meta in read_header(shards[name]).items():
            if marker not in "." + key or (expected and expected.get(key) != name):
                continue
            if key in rows:
                raise ValueError(f"duplicate tensor: {key}")
            rows[key] = {"shape": meta["shape"], "dtype": meta["dtype"]}
    if not rows or expected.keys() - rows.keys():
        raise ValueError(f"missing tensors for layer {layer}")
    return rows


def fingerprint(model_dir: str) -> dict[str, Any]:
    """Cheap, torch-free identity card of a checkpoint (config + index + dtypes)."""
    import glob
    import os

    root = model_dir.rstrip("/")
    out: dict[str, Any] = {"model_dir": root}
    try:
        config = _read_config(root)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"config.json: {exc}"
        return out

    text = config.get("text_config") or {}
    out["model_type"] = config.get("model_type") or text.get("model_type")
    out["architectures"] = config.get("architectures") or text.get("architectures")
    for key in ("hidden_size", "num_hidden_layers", "n_routed_experts", "n_shared_experts",
                "moe_intermediate_size", "vocab_size", "max_position_embeddings"):
        if key in text:
            out[key] = text[key]
    out["quantization_config"] = config.get("quantization_config") or {}
    out["dspark"] = {k: v for k, v in text.items() if k.startswith("dspark_")}
    out["has_jinja_chat_template"] = os.path.exists(os.path.join(root, "chat_template.jinja")) or bool(
        config.get("chat_template")
    )
    out["has_encoding_reference"] = os.path.isdir(os.path.join(root, "encoding"))
    out["has_inference_reference"] = os.path.isdir(os.path.join(root, "inference"))

    index = os.path.join(root, "model.safetensors.index.json")
    dtypes: dict[str, int] = {}
    if os.path.exists(index):
        weight_map = json.load(open(index, encoding="utf-8"))["weight_map"]
        out["keys_total"] = len(weight_map)
        routed = [k for k in weight_map if ".experts." in k and ".shared_experts." not in k]
        layers = sorted({k.split(".experts.")[0] for k in routed})
        out["expert_groups"] = len(layers)
        out["expert_keys"] = len(routed)
        per_layer: dict[str, int] = {}
        for key in routed:
            group = key.split(".experts.")[0]
            per_layer[group] = per_layer.get(group, 0) + 1
        main = [g for g in layers if g.startswith("layers.")]
        mtp = [g for g in layers if g.startswith("mtp.")]
        out["routed_layers"] = len(main)
        out["mtp_layers"] = len(mtp)
        if main:
            out["keys_per_routed_layer"] = per_layer[main[0]]
        if mtp:
            out["keys_per_mtp_layer"] = per_layer[mtp[0]]
        out["modelslim_markers"] = sorted(
            {m for m in _MODELSLIM_MARKERS if any(m in k for k in weight_map)}
        )
        shards = sorted(glob.glob(os.path.join(root, "*.safetensors")))
        # sample several shards: a single shard is not representative (e.g. shard 0 may be all BF16)
        for shard in dict.fromkeys(shards[:1] + shards[len(shards) // 2:][:1] + shards[-1:]):
            try:
                header = read_header(shard)
            except Exception as exc:  # noqa: BLE001
                out["dtype_error"] = str(exc)[:120]
                continue
            for meta in header.values():
                dtype = meta.get("dtype", "?")
                dtypes[dtype] = dtypes.get(dtype, 0) + 1
    out["dtype_histogram_sample"] = dtypes

    quant = out.get("quantization_config") or {}
    native_like = quant.get("quant_method") in {"fp8", "mxfp8", "compressed-tensors"} and not out["modelslim_markers"]
    out["verdict"] = (
        "native/official-style (no modelslim markers)"
        if native_like
        else "converted or modelslim-style (markers present, or unknown quant_method)"
    )
    return out


def _print_fingerprint(info: dict[str, Any]) -> None:
    print(f"model_dir        : {info.get('model_dir')}")
    print(f"model_type/arch  : {info.get('model_type')} / {info.get('architectures')}")
    dims = {k: info[k] for k in ("hidden_size", "num_hidden_layers", "n_routed_experts",
                                 "n_shared_experts", "moe_intermediate_size", "vocab_size") if k in info}
    print(f"dims             : {dims}")
    print(f"quantization     : {info.get('quantization_config')}")
    print(f"dspark           : {info.get('dspark') or '{}'}")
    print(f"keys / groups    : {info.get('keys_total')} keys, {info.get('expert_groups')} expert groups "
          f"(routed layers {info.get('routed_layers')}, mtp {info.get('mtp_layers')})")
    print(f"keys per layer    : routed {info.get('keys_per_routed_layer')}, mtp {info.get('keys_per_mtp_layer')}")
    print(f"dtypes (sample) : {info.get('dtype_histogram_sample')}")
    print(f"modelslim markers: {info.get('modelslim_markers') or 'none'}")
    print(f"jinja template   : {info.get('has_jinja_chat_template')}"
          f"   encoding/ {info.get('has_encoding_reference')}   inference/ {info.get('has_inference_reference')}")
    print(f"VERDICT          : {info.get('verdict')}")


# --------------------------------------------------------------------------- #
# runtime module prefixes: what will get_quant_method actually see as prefix?   #
# --------------------------------------------------------------------------- #
def _module_attr_chains(root: str, max_files: int = 400) -> list[str]:
    """Heuristically derive attribute chains like ``mlp.experts`` from model sources.

    Scans ``*.py`` under ``root`` for ``self.<attr> = <Class>(`` assignments, then
    links one level of nesting (a class that itself assigns ``self.<inner> = ...``).
    This is a *sanity* heuristic, not a parser: it exists to catch naming-space
    mistakes (checkpoint ``ffn.experts`` vs runtime ``mlp.experts``) before a GPU run.
    """
    import glob
    import os
    import re

    assign_re = re.compile(
        r"self\.([A-Za-z_][A-Za-z0-9_]*)\s*(?:,\s*self\.[A-Za-z_][A-Za-z0-9_]*\s*)*=\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\("
    )
    class_re = re.compile(r"^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)
    foreign: dict[str, str] = {}
    attrs: dict[str, list[tuple[str, str]]] = {}
    for path in glob.glob(os.path.join(root, "**", "*.py"), recursive=True)[:max_files]:
        try:
            with open(path, encoding="utf-8") as stream:
                src = stream.read()
        except Exception:  # noqa: BLE001
            continue
        bounds = [(m.group(1), m.start()) for m in class_re.finditer(src)]
        for i, (cls, start) in enumerate(bounds):
            end = bounds[i + 1][1] if i + 1 < len(bounds) else len(src)
            body = src[start:end]
            for m in assign_re.finditer(body):
                attr, target = m.group(1), m.group(2).split(".")[-1]
                attrs.setdefault(cls, []).append((attr, target))
                foreign.setdefault(target, cls)
    chains: list[str] = []
    for cls, pairs in attrs.items():
        for attr, target in pairs:
            chains.append(attr)
            inner = attrs.get(target, [])
            for inner_attr, _ in inner:
                chains.append(f"{attr}.{inner_attr}")
    return sorted(set(chains))


def runtime_prefix_report(model_dir: str, root: str) -> dict[str, Any]:
    """Which adapter axes would match a realistic runtime prefix?"""
    import os
    from fnmatch import fnmatchcase

    config = _read_config(model_dir)
    model_type, archs = _hf_meta(config)
    adapter = resolve_adapter(model_type, archs)
    chains = _module_attr_chains(root) if os.path.isdir(root) else []
    prefixes = [f"language_model.model.layers.0.{c}" for c in chains] + [f"model.layers.0.{c}" for c in chains]
    out: dict[str, Any] = {"adapter": adapter.name if adapter else None, "chains": chains[:40]}
    matched: dict[str, list[str]] = {}
    if adapter:
        for axis, patterns in adapter.names.items():
            pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
            hits = [p for p in prefixes if any(fnmatchcase(p, pat) for pat in pats)]
            matched[axis] = hits[:3]
    out["axis_matches"] = matched
    out["axes_without_runtime_match"] = [a for a, hits in matched.items() if not hits]
    return out


def _print_runtime(report: dict[str, Any]) -> None:
    print(f"adapter        : {report.get('adapter')}")
    print(f"attr chains (heuristic, 2 levels): {report.get('chains')}")
    for axis, hits in (report.get("axis_matches") or {}).items():
        print(f"  axis {axis:14s} runtime_match={hits if hits else 'NONE'}")
    matched_axes = [a for a, hits in (report.get("axis_matches") or {}).items() if hits]
    missing = report.get("axes_without_runtime_match") or []
    if not matched_axes:
        verdict = "NO axis matched a derived runtime prefix — check the naming space"
    elif missing:
        verdict = f"advisory: {', '.join(missing)} not reproduced by the scan (heuristic may miss nested attrs)"
    else:
        verdict = "all axes matched a derived runtime prefix"
    print(f"verdict        : {verdict}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe a checkpoint for fake-quant injection readiness.")
    parser.add_argument("--model", help="checkpoint directory (needs config.json)")
    parser.add_argument("--check", action="store_true", help="exit non-zero if not ready")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument("--list", action="store_true", help="list built-in adapters")
    parser.add_argument("--layer", type=int, help="inspect stored tensor shapes and dtypes for one zero-based layer")
    parser.add_argument("--keys", action="store_true", help="dump real checkpoint key patterns")
    parser.add_argument("--fingerprint", action="store_true",
                        help="structure fingerprint: dims/experts/MTP/dtypes/modelslim markers")
    parser.add_argument("--runtime", metavar="WS_ROOT",
                        help="check adapter patterns against runtime module prefixes derived from WS_ROOT sources")
    args = parser.parse_args(argv)

    if args.layer is not None:
        if args.layer < 0 or not args.model or args.check or args.keys or args.runtime or args.fingerprint or args.list:
            parser.error("--layer requires --model and a nonnegative layer number, optionally --json")
        try:
            rows = layer_shapes(args.model, args.layer)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(rows, sort_keys=True))
        else:
            for key, row in sorted(rows.items()):
                print(key, row["shape"], row["dtype"])
        return 0

    if args.list:
        for adapter in BUILTIN_ADAPTERS:
            print(f"{adapter.name:20s} model_types={adapter.model_types} cache={adapter.cache_family}")
        return 0
    if not args.model:
        parser.print_help()
        return 2

    if args.runtime:
        report = runtime_prefix_report(args.model, args.runtime)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            _print_runtime(report)
        return 0
    if args.fingerprint:
        info = fingerprint(args.model)
        if args.json:
            print(json.dumps(info, indent=2, ensure_ascii=False))
        else:
            _print_fingerprint(info)
        return 0
    if args.keys:
        print(json.dumps(keys_report(args.model), indent=2, ensure_ascii=False))
        return 0

    report = probe(args.model)
    problems = check(report)
    if args.json:
        print(json.dumps({**report, "problems": problems}, indent=2, ensure_ascii=False))
    else:
        print(f"checkpoint : {report['model_dir']}")
        print(f"vllm-ascend: {report['vllm_ascend']}")
        print(f"model_type : {report['model_type']}  architectures={report['architectures']}")
        print(f"quant cfg  : {report['quantization_config']}")
        print(f"adapter    : {report.get('adapter')}")
        if report.get("adapter"):
            print(f"axes       : {report['axes']}")
            print(f"layouts    : {report['layouts']}")
            print(f"exclude    : {report['exclude']}")
            print(f"derived    : {report['derived_weights']}")
            print(f"cache      : {report['cache_family']}")
            hook = report["hook"]
            print(f"hook       : {hook['spec']} -> resolvable={hook['resolvable']} {hook.get('error') or ''}")
        print("problems   :" if problems else "problems   : none")
        for problem in problems:
            print(f"  - {problem}")
    return 1 if (args.check and problems) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
