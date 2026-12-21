"""Injection counters: facts only, no status machine.

Rationale: the question "did the injection really happen?" has exactly two
mechanical answers — *how many modules were rewritten* and *which ones*.  We
record those at the injection site, print a one-line summary at the end of model
loading, and dump JSON on request (`FQ_TRACE=<path>`).  Everything else
(counterfactual, gate, accuracy) is a separate command that reads this file.
"""

from __future__ import annotations

import json
import os
from typing import Any

_RECORDS: dict[str, dict[str, Any]] = {}
_TIMING: list[dict[str, Any]] = []
_EARLY_FLUSH = 400


def trace_path() -> str | None:
    return os.environ.get("FQ_TRACE") or None


#: Unified marker channel (opt-in, mirrors the overlay emitter in
#: ``quantization/methods/fake_quant_pipeline/linear_scheme.py``).  Without this the
#: overlay and the hook published evidence in two unrelated formats, so no single
#: verifier could compare the routes.  ``FQ_MARK`` makes both print the bracketed
#: lines that ``scripts/verify_runtime_markers.py`` already parses.
def _emit_mark(label: str, prefix: str) -> None:
    if os.environ.get("FQ_MARK", "").strip() in ("", "0", "false"):
        return
    import sys
    import time

    print(f"[{label}] {prefix} {time.time():.3f}", file=sys.stderr, flush=True)


def record(prefix: str, axis: str | None, layout: str, codec: str, numel: int,
           grid: str | None = None) -> None:
    """Record one injection; flush while the set is small so runs stay observable.

    ``grid`` is the int8 re-encode grid actually in effect (``"fresh"`` / ``"on_grid"``),
    or None when the layout carries no re-encode semantics (bf16 host, identity codec).
    """
    prev = _RECORDS.get(prefix)
    if prev is not None and prev.get("axis") == axis and prev.get("layout") == layout:
        # a module may expose several weight/scale pairs (MoE w13 + w2): the same prefix is
        # recorded once per pair, so the module's numel is the sum of its injected weights.
        prev["numel"] = int(prev["numel"]) + int(numel)
        prev["codec"] = codec
        prev["grid"] = grid
    else:
        _RECORDS[prefix] = {
            "axis": axis,
            "layout": layout,
            "codec": codec,
            "numel": int(numel),
            "grid": grid,
        }
    is_act = prefix.endswith("#act") or layout == "act"
    _emit_mark("fq_act_hit" if is_act else "fq_weight_hit", prefix)
    if trace_path() is not None:
        # flush early and often: a watcher must be able to tell "slow" from "stuck" while the load
        # is still running, and a 400-record cut-off made large models look frozen
        every = int(os.environ.get("FQ_TRACE_EVERY", "25") or 25)
        if len(_RECORDS) <= _EARLY_FLUSH or len(_RECORDS) % every == 0:
            dump()


def record_timing(prefix: str, axis: str | None, layout: str, numel: int, seconds: float,
                  path: str = "cpu") -> None:
    """Record how long one tensor's QDQ took (feeds the fused-operator request).

    ``path`` is ``cpu`` (host reference) or ``device`` (reserved NPU path). The per-tensor rows
    let us rank layouts by elements/second instead of guessing which one dominates a load.
    """
    _TIMING.append({
        "prefix": prefix,
        "axis": str(axis),
        "layout": str(layout),
        "numel": int(numel),
        "seconds": float(seconds),
        "path": path,
    })
    if os.environ.get("FQ_QDQ_TIMING") == "1":
        from vllm.logger import init_logger

        init_logger(__name__).info("[fq] qdq-timing %s layout=%s numel=%d %.3fs (%s)",
                                   prefix, layout, int(numel), float(seconds), path)


def timing_summary() -> dict[str, Any]:
    """Aggregate per-layout and per-axis throughput: the evidence a fused op request needs."""
    total = sum(item["seconds"] for item in _TIMING)
    numel = sum(item["numel"] for item in _TIMING)
    by_layout: dict[str, dict[str, float]] = {}
    by_axis: dict[str, dict[str, float]] = {}
    by_path: dict[str, dict[str, float]] = {}
    for item in _TIMING:
        for bucket, key in ((by_layout, item["layout"]), (by_axis, item["axis"]),
                            (by_path, item["path"])):
            slot = bucket.setdefault(key, {"count": 0, "numel": 0, "seconds": 0.0})
            slot["count"] += 1
            slot["numel"] += item["numel"]
            slot["seconds"] = round(slot["seconds"] + item["seconds"], 4)
    for bucket in (by_layout, by_axis, by_path):
        for slot in bucket.values():
            slot["elem_per_s"] = int(slot["numel"] / slot["seconds"]) if slot["seconds"] else None
    return {
        "count": len(_TIMING),
        "numel": numel,
        "seconds": round(total, 4),
        "elem_per_s": int(numel / total) if total else None,
        "by_layout": by_layout,
        "by_axis": by_axis,
        "by_path": by_path,
        "rows": _TIMING[:2000],
    }


def summary() -> dict[str, Any]:
    """Count weights and activation points separately (they mean different things)."""
    by_axis: dict[str, int] = {}
    by_axis_act: dict[str, int] = {}
    weights = acts = 0
    for key, item in _RECORDS.items():
        bucket = by_axis_act if key.endswith("#act") else by_axis
        bucket[str(item["axis"])] = bucket.get(str(item["axis"]), 0) + 1
        if key.endswith("#act"):
            acts += 1
        else:
            weights += 1
    return {
        "modules": len(_RECORDS),
        "weights": weights,
        "acts": acts,
        "total_numel": sum(item["numel"] for item in _RECORDS.values()),
        "by_axis": by_axis,
        "by_axis_act": by_axis_act,
        "details": dict(sorted(_RECORDS.items())),
        "timing": timing_summary() if _TIMING else None,
    }


def install_hooks() -> None:
    """Dump on process exit and on ``SIGUSR1`` (so post-request counters are observable)."""
    import atexit
    import signal

    if trace_path() is None or getattr(install_hooks, "_installed", False):
        return
    atexit.register(dump)
    try:
        signal.signal(signal.SIGUSR1, lambda *_a: dump())
    except (ValueError, OSError):  # not the main thread / unsupported platform
        pass
    install_hooks._installed = True  # type: ignore[attr-defined]


def dump(path: str | None = None) -> dict[str, Any]:
    data = summary()
    target = path or trace_path()
    if target:
        with open(target, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
    return data


def reset() -> None:
    _RECORDS.clear()
