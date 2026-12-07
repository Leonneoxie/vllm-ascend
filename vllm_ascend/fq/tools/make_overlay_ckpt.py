"""Materialise an overlay checkpoint: symlink weights, replace ``config.json``.

Why: vLLM resolves the quantization method from *both* ``--quantization`` and the
checkpoint's ``quantization_config``; when they disagree the checkpoint wins and
the overlay never runs.  Declaring our method inside a config copy removes that
fight without copying hundreds of gigabytes: every weight shard is a symlink.

Usage::

    python -m vllm_ascend.fq.tools.make_overlay_ckpt \
        --src /models/DeepSeek-V4.1-Flash --dst /models/DeepSeek-V4.1-Flash-fq \
        --pipeline '{"default": {"weight": {"family": "hifp", "bits": 4}}}' \
        [--method fake_quant_overlay] [--exclude '*experts*']
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

#: files that describe the checkpoint layout and must be *copied*, not symlinked.
_REWRITTEN = ("config.json",)
#: big artefacts we never copy (they are symlinked like the rest).
_WEIGHT_GLOBS = (".safetensors", ".bin", ".pt", ".pth")


def _quant_config(
    pipeline: dict,
    method: str,
    exclude: list[str],
    extra: dict | None,
    native: dict | None = None,
) -> dict:
    # Inherit the checkpoint's native recipe (activation_scheme / weight_block_size /
    # expert_dtype / scale_fmt ...): the overlay must look like the native config to
    # vLLM, with only the method name and our pipeline block replaced.
    quant = dict(native or {})
    native_method = (native or {}).get("quant_method")
    if native_method:
        # keep the native method so the overlay can delegate to it at runtime
        quant["fq_inner_method"] = native_method
    quant["quant_method"] = method
    if extra:
        quant.update(extra)
    inner = dict(pipeline or {})
    if exclude:
        inner.setdefault("exclude", [])
        inner["exclude"] = list(inner["exclude"]) + [{"glob": pattern} for pattern in exclude]
    quant["quant_pipeline"] = inner
    return quant


def build_overlay_ckpt(
    src: str,
    dst: str,
    pipeline: dict,
    method: str = "fake_quant_overlay",
    exclude: list[str] | None = None,
    extra_quant: dict | None = None,
    force: bool = False,
) -> dict:
    src = os.path.abspath(src)
    dst = os.path.abspath(dst)
    if src == dst:
        raise ValueError("source and destination must differ")
    if os.path.exists(dst):
        if not force:
            raise FileExistsError(f"{dst} exists (pass --force to rebuild)")
        shutil.rmtree(dst)
    os.makedirs(dst)

    linked, copied = 0, []
    for name in sorted(os.listdir(src)):
        source = os.path.join(src, name)
        if os.path.isdir(source):
            continue  # subdirectories are not needed for weight loading
        if name in _REWRITTEN:
            continue
        os.symlink(source, os.path.join(dst, name))
        linked += 1

    with open(os.path.join(src, "config.json"), encoding="utf-8") as stream:
        config = json.load(stream)
    native_quant = config.get("quantization_config") or (
        (config.get("text_config") or {}).get("quantization_config") or {}
    )
    config["quantization_config"] = _quant_config(
        pipeline, method, exclude or [], extra_quant, native=dict(native_quant)
    )
    target = os.path.join(dst, "config.json")
    with open(target, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
    copied.append(target)
    return {"dst": dst, "linked": linked, "copied": copied, "quantization_config": config["quantization_config"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create an overlay checkpoint directory (symlinked weights).")
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--pipeline", required=True, help="JSON string or @file for quant_pipeline")
    parser.add_argument("--method", default="fake_quant_overlay")
    parser.add_argument("--exclude", action="append", default=[], help="glob to exclude (repeatable)")
    parser.add_argument("--extra-quant", default="{}", help="extra keys for quantization_config (JSON)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    pipeline_text = args.pipeline
    if pipeline_text.startswith("@"):
        with open(pipeline_text[1:], encoding="utf-8") as stream:
            pipeline = json.load(stream)
    else:
        pipeline = json.loads(pipeline_text)

    info = build_overlay_ckpt(
        args.src,
        args.dst,
        pipeline,
        method=args.method,
        exclude=args.exclude,
        extra_quant=json.loads(args.extra_quant),
        force=args.force,
    )
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
