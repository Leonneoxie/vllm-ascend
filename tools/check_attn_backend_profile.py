#!/usr/bin/env python3
"""Check that FA / QFA dispatch covers every attention layer, from a profiler dump.

torch_npu profiler (vllm-ascend: --profiler-config.profiler=torch
--profiler-config.torch_profiler_dir=DIR) writes Text exports; the operator
statistics land in <DIR>/PROF_*/mindstudio_profiler_output/op_statistic.csv.
"""
import argparse
import csv
import glob
import os
import re
import sys

OPS = {
    "fa": re.compile(r"flash_attn|FlashAttention", re.I),
    "qfa": re.compile(r"quant_flash_attn|QuantFlashAttention", re.I),
    "fia": re.compile(r"FusedInferAttentionScore", re.I),
}


def find_csv(root):
    patterns = [
        "**/op_statistic.csv",
        "**/kernel_details.csv",
    ]
    for pattern in patterns:
        hits = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
        if hits:
            return hits[0]
    return None


def load_counts(path):
    """Return {op_name: executed_count} from an msprof statistics CSV."""
    with open(path, newline='', encoding='utf-8', errors='ignore') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        return {}
    headers = list(rows[0].keys())

    def pick(*needles, default=None):
        for header in headers:
            lowered = header.lower()
            if all(needle in lowered for needle in needles):
                return header
        return default

    name_key = pick("op", "type") or headers[0]
    count_key = pick("count") or pick("total")
    counts = {}
    for row in rows:
        name = (row.get(name_key) or '').strip()
        if not name:
            continue
        raw = (row.get(count_key) or '1') if count_key else '1'
        try:
            value = int(float(raw))
        except (TypeError, ValueError):
            value = 1
        counts[name] = counts.get(name, 0) + value
    return counts


def count_for(counts, kind):
    return sum(n for op, n in counts.items() if OPS[kind].search(op))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", help="directory given to torch_profiler_dir")
    parser.add_argument("--backend", choices=["fa", "qfa"], required=True,
                        help="which operator must cover every layer")
    parser.add_argument("--layers", type=int, required=True,
                        help="number of attention layers in the model")
    parser.add_argument("--steps", type=int, default=1,
                        help="number of profiled forward steps (decode steps or one prefill)")
    parser.add_argument("--allow-extra", action="store_true",
                        help="allow other attention operators (e.g. FIA) to appear")
    args = parser.parse_args()

    path = find_csv(args.profile_dir)
    if path is None:
        print(f'no op_statistic.csv / kernel_details.csv under {args.profile_dir}', file=sys.stderr)
        return 2
    counts = load_counts(path)
    if not counts:
        print(f'{path}: no operator rows', file=sys.stderr)
        return 2

    expected = args.layers * args.steps
    got = count_for(counts, args.backend)
    other = [kind for kind in ('fa', 'qfa', 'fia') if kind != args.backend and count_for(counts, kind)]

    print(f'statistics: {path}')
    print(f'{args.backend}: {got} calls, expected {expected} ({args.layers} layers x {args.steps} steps)')
    for kind in ('fa', 'qfa', 'fia'):
        n = count_for(counts, kind)
        if n:
            print(f'  {kind}: {n}')

    attention_ops = sorted(op for op in counts if any(p.search(op) for p in OPS.values()))
    print('attention operators seen:')
    for op in attention_ops:
        print(f'  {op}: {counts[op]}')

    ok = True
    if got < expected:
        print(f'FAIL: coverage {got}/{expected}', file=sys.stderr)
        ok = False
    if other and not args.allow-extra:
        print(f'FAIL: unexpected attention operator(s) {other}; pass --allow-extra to ignore',
              file=sys.stderr)
        ok = False
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())