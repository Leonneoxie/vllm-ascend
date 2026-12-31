"""Third evidence layer: counterfactual probe (identity target vs a real target).

Rationale: a `trace` proves *where* we injected and *how many* modules; it cannot
prove the numbers changed.  Serving the same model twice — once with the
``identity`` codec (no-op) and once with a real target — and comparing the same
prompt isolates the numeric effect of the injection.

Usage::

    # capture (against a running serve)
    python -m vllm_ascend.fq.tools.counterfactual capture \
        --port 8012 --model qwen8b --tag identity --out /tmp/cf_identity.json

    # compare two captures
    python -m vllm_ascend.fq.tools.counterfactual compare \
        --baseline /tmp/cf_identity.json --target /tmp/cf_hifp4.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

DEFAULT_PROMPTS = [
    "17*23 = ?",
    "What is 2**10?",
    "sqrt(144) = ?",
    "1000-357 = ?",
]


def _post(port: int, path: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def capture(port: int, model: str, tag: str, out: str, prompts: list[str]) -> dict:
    rows = []
    for prompt in prompts:
        body = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0.0, "logprobs": 5}
        choice = _post(port, "/v1/completions", body)["choices"][0]
        rows.append(
            {
                "prompt": prompt,
                "token": choice["text"],
                "logprob": (choice.get("logprobs") or {}).get("token_logprobs", [None])[0],
                "top5": (choice.get("logprobs") or {}).get("top_logprobs", [None])[0],
            }
        )
    result = {"tag": tag, "port": port, "model": model, "rows": rows}
    with open(out, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=1, ensure_ascii=False)
    for row in rows:
        print(f"{tag} {row['prompt'][:20]:22s} token={row['token']!r} logprob={row['logprob']}")
    return result


def compare(baseline: str, target: str) -> int:
    base = json.load(open(baseline, encoding="utf-8"))
    targ = json.load(open(target, encoding="utf-8"))
    changed = 0
    deltas = []
    print(f"{'prompt':22s} {'baseline':>18s} {'target':>18s}  delta")
    for a, b in zip(base["rows"], targ["rows"]):
        delta = (b["logprob"] or 0.0) - (a["logprob"] or 0.0)
        deltas.append(abs(delta))
        same = a["token"] == b["token"]
        changed += 0 if same else 1
        flag = "" if same else "  (token changed)"
        print(
            f"{a['prompt'][:20]:22s} {a['token']!r:>6s}{a['logprob']:+8.4f} "
            f"{b['token']!r:>6s}{b['logprob']:+8.4f} {delta:+.4f}{flag}"
        )
    mean = sum(deltas) / len(deltas) if deltas else 0.0
    print(f"\nchanged tokens: {changed}/{len(base['rows'])} | mean |delta logprob| = {mean:.4f}")
    verdict = changed > 0 or mean > 1e-3
    print("VERDICT:", "injection changes the output (counterfactual holds)" if verdict else "NO measurable change")
    return 0 if verdict else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="counterfactual probe for fake-quant injection")
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture")
    cap.add_argument("--port", type=int, required=True)
    cap.add_argument("--model", required=True)
    cap.add_argument("--tag", required=True)
    cap.add_argument("--out", required=True)
    cap.add_argument("--prompts", help="JSON file with a list of prompts")

    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--baseline", required=True)
    cmp_.add_argument("--target", required=True)

    args = parser.parse_args(argv)
    if args.command == "capture":
        prompts = DEFAULT_PROMPTS
        if args.prompts:
            prompts = json.load(open(args.prompts, encoding="utf-8"))
        capture(args.port, args.model, args.tag, args.out, prompts)
        return 0
    return compare(args.baseline, args.target)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
