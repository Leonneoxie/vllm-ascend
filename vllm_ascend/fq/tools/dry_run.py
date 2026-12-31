"""Offline dry run: exercise the injector against synthetic post-load tensors.

Every failure mode we hit on the machine (transposed weights, packed E8M0 scales,
grouped/absorbed projections, fp4 expert containers) is reproduced here with
small CPU tensors, so a layout or codec mistake shows up **without a GPU window**.

Usage::

    python -m vllm_ascend.fq.tools.dry_run
"""
from __future__ import annotations

import argparse

import torch

from vllm_ascend.fq.proxy import inject_weight
from vllm_ascend.fq.injection import _codec_for

#: (name, axis, layout, weight shape, scale shape) in *post-load* form
#: shapes measured on the real runtime (V4.1, 2026-12-02), scaled down:
#:   weight (in, out)  scale (in // 64, out, 2)
CASES = [
    ("layer.self_attn.wq_a", "attn_q", "mxfp8_in", (256, 128), (4, 128, 2)),
    ("layer.self_attn.wkv", "attn_kv", "mxfp8_in", (256, 64), (4, 64, 2)),
    ("layer.self_attn.wo_b", "attn_o", "mxfp8_in", (512, 256), (8, 256, 2)),
    ("layer.self_attn.wo_a", "attn_o", "mxfp8_in", (8, 256, 128), (8, 4, 128, 2)),
    ("layer.mlp.shared_experts.down_proj", "moe_shared", "mxfp8_in", (256, 128), (4, 128, 2)),
    # the old (wrong) assumption must be rejected, not silently reshaped:
    ("layer.self_attn.wq_a", "attn_q", "mxfp8", (256, 128), (4, 128, 2)),
]


class _Fake(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        if scale is not None:
            self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)


def _make(weight_shape, scale_shape) -> _Fake:
    weight = (torch.randn(*weight_shape) * 0.05).to(torch.float8_e4m3fn)
    scale = None
    if scale_shape is not None:
        scale = torch.randint(120, 128, scale_shape, dtype=torch.uint8)
    return _Fake(weight, scale)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="hifp")
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args(argv)

    spec = {"targets": {"default": {"family": args.family, "bits": args.bits}}}
    codec = _codec_for(spec, "default")
    failures = 0
    for name, axis, layout, weight_shape, scale_shape in CASES:
        module = _make(weight_shape, scale_shape)
        before = module.weight.detach().float().clone()
        before_scale = None if scale_shape is None else getattr(module, "weight_scale").detach().clone()
        ok = inject_weight(module, codec, layout, name, axis)
        after = module.weight.detach().float()
        changed = not torch.equal(before, after)
        scale_changed = (
            before_scale is None
            or not torch.equal(before_scale, getattr(module, "weight_scale").detach())
        )
        status = "injected" if ok else "skipped"
        consistent = ok == changed
        if not consistent:
            failures += 1
        print(
            f"{name:36s} {layout:14s} w={str(tuple(weight_shape)):18s} "
            f"s={str(scale_shape):16s} {status:8s} changed={changed} scale_changed={scale_changed}"
            + ("" if consistent else "   <-- INCONSISTENT")
        )
    print(f"DRY-RUN {'OK' if failures == 0 else f'{failures} inconsistent case(s)'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
