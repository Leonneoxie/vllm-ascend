"""Check checkpoint scale keys and loader requirements using safetensors headers only."""
from __future__ import annotations

import argparse
import collections
import json
import os
from typing import Any

# which scale-key suffix each inner quant method creates for a linear weight
INNER_SUFFIX: dict[str, str] = {
    "fp8": "weight_scale_inv",
    "deepseek_v4_fp8": "weight_scale",
    "ascend": "weight_scale",
    "w8a8": "weight_scale",
    "int8": "weight_scale",
}

HEADER_LIMIT = 100_000_000


def read_header(path: str) -> dict[str, Any]:
    """Read exactly one safetensors header. Never infer names from partial JSON."""
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < size <= HEADER_LIMIT or size > os.fstat(stream.fileno()).st_size - 8:
            raise ValueError(f"invalid safetensors header length: {path}")
        header = json.loads(stream.read(size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header: {path}")
    header.pop("__metadata__", None)
    return header


def _names_from_file(path: str) -> list[str]:
    return list(read_header(path))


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

    experts = [n for n in names if ".experts." in n or n.startswith("experts.")]
    return {"checkpoint": checkpoint, "files": len(files), "tensors": len(names),
            "scale_suffixes": dict(suffixes.most_common()), "weight_stems": len(weights),
            "expert_tensors": len(experts)}


def report(scan_result: dict[str, Any], inner_method: str) -> dict[str, Any]:
    expected = INNER_SUFFIX.get(inner_method, "weight_scale")
    seen = scan_result["scale_suffixes"]
    plain = {k: v for k, v in seen.items() if not k.startswith("weight_")}
    verdict = "ok"
    if seen and expected not in seen:
        verdict = f"mismatch: inner method {inner_method!r} creates {expected!r}, checkpoint has {sorted(seen)}"
    elif not seen:
        # a checkpoint with *no* scale tensor at all cannot be loaded by a quantised method: saying
        # "ok" here would be a vacuous pass (it used to be, until this branch was added)
        verdict = (f"missing: inner method {inner_method!r} needs {expected!r} "
                   f"but the checkpoint exposes no scale tensors")
    return {"inner_method": inner_method, "expected_suffix": expected,
            "checkpoint_suffixes": seen, "weights_without_scale": plain, "verdict": verdict}


#: layout id -> the scale-key suffix the *checkpoint* must expose for that layout
LAYOUT_SCALE_SUFFIX: dict[str, tuple[str, ...]] = {
    "mxfp4_packed": ("weight_scale", "scale"),
    "mxfp4_packed_w2": ("w2_weight_scale", "scale"),
    "mxfp8": ("weight_scale", "scale"),
    "fp8_block32": ("weight_scale_inv", "scale"),
    "int8_per_channel": ("weight_scale", "scale"),
    "int8_per_group": ("weight_scale", "scale"),
    "int8_per_channel_asym": ("weight_scale", "scale"),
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
        found = next((suffix for suffix in expected if suffix in seen), None)
        rows[axis] = {"layout": layout, "expected_suffix": list(expected), "matched": found,
                      "present": found is not None, "count": seen.get(found, 0) if found else 0}
        if found is None:
            bad.append(f"{axis}:{layout} needs one of {list(expected)}")

    # A dense model never instantiates RoutedExperts.weight_loader.
    hook = spec.get("loader_hook")
    hooks = {"loader_hook": hook}
    if hook:
        expert_tensors = int(scan_result.get("expert_tensors") or 0)
        hooks["expert_tensors"] = expert_tensors
        if expert_tensors == 0:
            bad.append("loader_hook=true but this checkpoint has no expert tensors "
                       f"(searched *.experts.*): remove loader_hook or point at a MoE model")
    return {"spec": spec_path, "axes": rows, "hook": hooks,
            "verdict": "ok" if not bad else "missing: " + "; ".join(bad)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inner-method", default="fp8")
    ap.add_argument("--spec", help="fake-quant spec json: verify the declared layouts against the checkpoint")
    ap.add_argument("--route", choices=("runtime", "plugin"), default="plugin",
                    help="runtime: no inner native config is built, so the inner-method check is skipped")
    ap.add_argument("--json")
    args = ap.parse_args()

    scan_result = scan(args.checkpoint)
    out = {"scan": scan_result, "check": report(scan_result, args.inner_method)}
    if args.route == "runtime":
        # the runtime hook decodes/re-encodes with its own codecs; it never builds a native config,
        # so a checkpoint whose scales are named differently is not a mismatch for this route.
        out["check"]["verdict_before_route"] = out["check"]["verdict"]
        out["check"]["verdict"] = "ok" if scan_result["tensors"] else "missing: no checkpoint tensors"
        out["check"]["route"] = "runtime"
        out["check"]["note"] = "runtime route: inner-config compatibility check skipped"
    if args.spec:
        out["spec_check"] = check_spec(scan_result, args.spec)
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as stream:
            stream.write(text)
    print(text)
    ok = out["check"]["verdict"] == "ok" and out.get("spec_check", {}).get("verdict", "ok") == "ok"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
