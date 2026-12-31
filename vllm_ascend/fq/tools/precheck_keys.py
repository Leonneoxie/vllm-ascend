"""Static pre-check: does the checkpoint provide the scale tensors the inner method creates?

The failure this prevents (P2, 2026-12-03): the checkpoint ships
``model.layers.N.self_attn.wkv.weight_scale`` while the overlay's inner method
(``fp8``) only creates ``...wkv.weight`` (+ ``weight_scale_inv``). Serving then dies with
``KeyError: model.layers.0.self_attn.wkv.weight_scale`` -- after a ten-minute load.

Usage::

    python -m vllm_ascend.fq.tools.precheck_keys --checkpoint DIR [--inner-method fp8] [--json OUT]

Only reads safetensors headers, so it costs no device memory and a few seconds of CPU.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import struct
from typing import Any

# which scale-key suffix each inner quant method creates for a linear weight
INNER_SUFFIX: dict[str, str] = {
    "fp8": "weight_scale_inv",
    "deepseek_v4_fp8": "weight_scale",
    "ascend": "weight_scale",
    "w8a8": "weight_scale",
    "int8": "weight_scale",
}

HEADER_LIMIT = 1 << 22  # 4 MiB of JSON header is plenty for one shard


def _names_from_file(path: str) -> list[str]:
    with open(path, "rb") as stream:
        (nbytes,) = struct.unpack("<Q", stream.read(8))
        blob = stream.read(min(nbytes, HEADER_LIMIT))
    try:
        header = json.loads(blob.decode("utf-8", "ignore"))
    except Exception:  # noqa: BLE001 - truncated header: fall back to regex scan
        text = blob.decode("utf-8", "ignore")
        return [seg.split('"')[0] for seg in text.split('":{')[0:-1]]
    return [k for k in header if k != "__metadata__"]


def scan(checkpoint: str) -> dict[str, Any]:
    files = sorted(f for f in os.listdir(checkpoint) if f.endswith(".safetensors"))
    names: list[str] = []
    for name in files:
        names.extend(_names_from_file(os.path.join(checkpoint, name)))

    suffixes = collections.Counter()
    weights: dict[str, int] = {}
    for name in names:
        if name.endswith(".weight"):
            weights[name[: -len(".weight")]] = 1
        else:
            if "." not in name.strip("."):
                suffixes[name] += 1
                continue
            stem, suffix = name.rsplit(".", 1)
            suffixes[suffix] += 1
            weights.setdefault(stem, 2)

    return {"checkpoint": checkpoint, "files": len(files), "tensors": len(names),
            "scale_suffixes": dict(suffixes.most_common()), "weight_stems": len(weights)}


def report(scan_result: dict[str, Any], inner_method: str) -> dict[str, Any]:
    expected = INNER_SUFFIX.get(inner_method, "weight_scale")
    seen = scan_result["scale_suffixes"]
    plain = {k: v for k, v in seen.items() if not k.startswith("weight_")}
    verdict = "ok"
    if seen and expected not in seen:
        verdict = f"mismatch: inner method {inner_method!r} creates {expected!r}, checkpoint has {sorted(seen)}"
    return {"inner_method": inner_method, "expected_suffix": expected,
            "checkpoint_suffixes": seen, "weights_without_scale": plain, "verdict": verdict}


#: layout id -> the scale-key suffix the *checkpoint* must expose for that layout
LAYOUT_SCALE_SUFFIX: dict[str, str] = {
    "mxfp4_packed": "weight_scale",
    "mxfp4_packed_w2": "w2_weight_scale",
    "mxfp8": "weight_scale",
    "fp8_block32": "weight_scale_inv",
    "int8_per_channel": "weight_scale",
    "int8_per_channel_asym": "weight_scale",
}


def check_spec(scan_result: dict[str, Any], spec_path: str) -> dict[str, Any]:
    """Verify the spec's declared layouts can actually be satisfied by this checkpoint."""
    with open(spec_path, encoding="utf-8") as stream:
        spec = json.load(stream)
    seen = scan_result["scale_suffixes"]
    layouts = spec.get("layouts") or {}
    rows = {}
    bad = []
    for axis, layout in layouts.items():
        expected = LAYOUT_SCALE_SUFFIX.get(layout)
        if expected is None:
            rows[axis] = {"layout": layout, "expected_suffix": None,
                          "verdict": "not a quantised layout (identity/bf16) - nothing to fetch"}
            continue
        ok = expected in seen
        rows[axis] = {"layout": layout, "expected_suffix": expected,
                      "present": bool(ok), "count": seen.get(expected, 0)}
        if not ok:
            bad.append(f"{axis}:{layout} needs {expected}")
    return {"spec": spec_path, "axes": rows, "verdict": "ok" if not bad else "missing: " + "; ".join(bad)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inner-method", default="fp8")
    ap.add_argument("--spec", help="fake-quant spec json: verify the declared layouts against the checkpoint")
    ap.add_argument("--json")
    args = ap.parse_args()

    scan_result = scan(args.checkpoint)
    out = {"scan": scan_result, "check": report(scan_result, args.inner_method)}
    if args.spec:
        out["spec_check"] = check_spec(scan_result, args.spec)
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as stream:
            stream.write(text)
    print(text)
    return 0 if out["check"]["verdict"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
