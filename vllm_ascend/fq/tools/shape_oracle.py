"""Offline shape oracle: what will the runtime actually hand to the proxy?

Two facts are cheap to obtain without a machine window:

1. **checkpoint shapes** — read straight from the safetensors headers;
2. **post-load form** — derived from vllm-ascend's documented transformations.

Usage::

    python -m vllm_ascend.fq.tools.shape_oracle --model /path/to/ckpt --layer 0

The output is a table of ``module -> checkpoint (out, in) / scale`` plus the
expected runtime form and whether the built-in codecs can express it. Families
whose post-load layout is model-specific are marked ``needs-source`` (read the
quant scheme before injecting, not the checkpoint).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
from typing import Any

#: checkpoint key pattern -> (module family, expected post-load form)
FAMILIES = {
    "attn.wq_a": ("attn_q", "mxfp8 (1x32 along the reduction axis of the transposed weight)"),
    "attn.wq_b": ("attn_q", "mxfp8"),
    "attn.wkv": ("attn_kv", "mxfp8"),
    "attn.wo_a": ("attn_o", "needs-source: grouped/absorbed projection"),
    "attn.wo_b": ("attn_o", "mxfp8"),
    "ffn.shared_experts": ("moe_shared", "mxfp8"),
    "ffn.experts": ("moe_experts", "mxfp4_packed (I8 container, E8M0 32-block scale)"),
}


def read_header(path: str) -> dict[str, Any]:
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(header_len))


def collect(model_dir: str, layer: int) -> dict[str, dict[str, Any]]:
    index_path = next(iter(glob.glob(os.path.join(model_dir, "*index.json"))), None)
    if index_path is None:
        raise SystemExit(f"no *.index.json under {model_dir}")
    with open(index_path, encoding="utf-8") as stream:
        weight_map = json.load(stream)["weight_map"]
    wanted = {k: v for k, v in weight_map.items() if f"layers.{layer}." in k}
    by_shard: dict[str, list[str]] = {}
    for key, shard in wanted.items():
        by_shard.setdefault(shard, []).append(key)
    out: dict[str, dict[str, Any]] = {}
    for shard, keys in by_shard.items():
        header = read_header(os.path.join(model_dir, shard))
        for key in keys:
            meta = header.get(key)
            if meta is None:
                continue
            out[key] = {"shape": meta["shape"], "dtype": meta["dtype"]}
    return out


def report(model_dir: str, layer: int) -> list[str]:
    tensors = collect(model_dir, layer)
    lines = [f"{'key':52s} {'shape':24s} {'dtype':12s} family / expected post-load form"]
    seen_family: set[str] = set()
    for key in sorted(tensors):
        info = tensors[key]
        family, form = "-", "-"
        for pattern, spec in FAMILIES.items():
            if pattern in key:
                family, form = spec
                break
        note = ""
        if family != "-" and family not in seen_family:
            seen_family.add(family)
            note = f"{family} -> {form}"
        lines.append(
            f"{key:52s} {str(info['shape']):24s} {info['dtype']:12s} {note}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    lines = report(args.model, args.layer)
    if args.json:
        print(json.dumps(lines, indent=2, ensure_ascii=False))
    else:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
