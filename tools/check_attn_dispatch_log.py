#!/usr/bin/env python3
"""Verify attention backend coverage from a server log (no profiler needed).

Start the server with VLLM_ASCEND_ATTN_DEBUG=1 and send one request: every
attention layer logs exactly one line the first time it runs::

    [attn-dispatch] backend=fa layer=model.layers.0.self_attn.attn

Then:

    python tools/check_attn_dispatch_log.py server.log --backend fa --layers 94
"""
import argparse
import re
import sys

LINE = re.compile(r'\[attn-dispatch\] backend=(\w+) layer=(\S+)')


def collect(path):
    """Return {backend: set(layer_name)} parsed from the log."""
    seen: dict[str, set[str]] = {}
    with open(path, errors='ignore') as handle:
        for line in handle:
            match = LINE.search(line)
            if match is None:
                continue
            backend, layer = match.group(1), match.group(2)
            seen.setdefault(backend, set()).add(layer)
    return seen


def main():
    parser = argparse.ArgumentParser(description="Check attention dispatch coverage from a log.")
    parser.add_argument("log", help="server log file (stdout of vllm serve)")
    parser.add_argument("--backend", choices=["fa", "qfa"], required=True,
                        help="backend that must cover every layer")
    parser.add_argument("--layers", type=int, required=True, help="attention layer count")
    parser.add_argument("--allow-other", action="store_true",
                        help="ignore other backends appearing in the log")
    args = parser.parse_args()

    seen = collect(args.log)
    if not seen:
        print('no [attn-dispatch] lines found; was VLLM_ASCEND_ATTN_DEBUG=1 set?', file=sys.stderr)
        return 2

    ok = True
    for backend, layers in sorted(seen.items()):
        print(f'{backend}: {len(layers)} distinct layers')
        if len(layers) > 12:
            sample = sorted(layers)[:3] + ['...'] + sorted(layers)[-3:]
        else:
            sample = sorted(layers)
        print(f'  {sample}')

    own = seen.get(args.backend, set())
    unknown = '<unknown>' in own
    covered = len(own) - (1 if unknown else 0)
    print(f'\n{args.backend} coverage: {covered}/{args.layers}')
    if covered < args.layers:
        print(f'FAIL: {args.layers - covered} layer(s) never reached {args.backend}', file=sys.stderr)
        ok = False
    if unknown:
        print('FAIL: some layers logged no layer_name (kv-sharing or naming gap)', file=sys.stderr)
        ok = False
    others = [backend for backend in seen if backend != args.backend]
    if others and not args.allow-other:
        print(f'FAIL: other backends dispatched: {others}', file=sys.stderr)
        ok = False
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())