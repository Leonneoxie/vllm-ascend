"""Timing aggregation is CPU-only: prove it before any device path exists."""
from __future__ import annotations

import importlib.util
import os
import sys

# load ``trace.py`` by path: importing the package would pull in vllm (absent on a CPU box)
_HERE = os.path.dirname(os.path.abspath(__file__))
_TRACE = os.path.join(os.path.dirname(_HERE), "trace.py")
_spec = importlib.util.spec_from_file_location("fq_trace_under_test", _TRACE)
trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace)


def main() -> int:
    trace.record_timing("model.layers.0.mlp.down_proj", "mlp_down", "int8_per_channel", 1_000_000, 0.5, "cpu")
    trace.record_timing("model.layers.1.mlp.down_proj", "mlp_down", "int8_per_channel", 1_000_000, 0.5, "cpu")
    trace.record_timing("model.layers.0.attn.q_proj", "attn_q", "bf16", 250_000, 1.0, "cpu")
    summary = trace.timing_summary()
    total = summary["numel"] / summary["seconds"]
    checks = [
        ("rows recorded", summary["count"] == 3),
        ("total numel", summary["numel"] == 2_250_000),
        ("total seconds", abs(summary["seconds"] - 2.0) < 1e-6),
        ("aggregate throughput", summary["elem_per_s"] == int(total)),
        ("mlp_down has two rows", summary["by_layout"]["int8_per_channel"]["count"] == 2),
        ("per-layout elem/s", summary["by_layout"]["int8_per_channel"]["elem_per_s"] == 2_000_000),
        ("bf16 slower per element", summary["by_layout"]["bf16"]["elem_per_s"] == 250_000),
        ("by_axis split", set(summary["by_axis"]) == {"mlp_down", "attn_q"}),
        ("by_path", summary["by_path"]["cpu"]["count"] == 3),
    ]
    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("OK   " if ok else "FAIL ") + name)
    print("QDQ-TIMING-OK" if not bad else "QDQ-TIMING-FAILED: " + ", ".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
