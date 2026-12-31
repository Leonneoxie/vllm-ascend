#!/usr/bin/env python3
"""Micro-benchmark and accuracy check for the C8-MXFP (QFA) attention path.

Compares, on synthetic tensors shaped like a decoder's attention layer:

* FIA   -- torch_npu.npu_fused_infer_attention_score (BF16, dense KV)
* FA    -- cann_ops_transformer flash_attn (BF16, paged KV)
* QFA   -- cann_ops_transformer quant_flash_attn (mxfp8, PA_NZ paged KV)

QFA quantizes Q/K at runtime and uses a neutral static V scale, which is what
VLLM_ASCEND_BF16_QFA wires up for unquantized checkpoints. Run this on an A5
(950PR/950DT) host; MXFP8 has no fp8 MMA on 910 (A2/A3).

Example:
    python benchmarks/bench_c8_mxfp_qfa.py --num-heads 64 --num-kv-heads 4 \
        --head-dim 128 --cases 2048:2048,512:4096
"""
import argparse
import time

import torch
import torch_npu
from cann_ops_transformer.ops import (
    flash_attn,
    flash_attn_metadata,
    quant_flash_attn,
    quant_flash_attn_metadata,
)

from vllm_ascend.attention.attention_c8_mxfp import (
    fill_mxfp_v_scale_cache,
    mxfp_k_scale_slot_index,
    mxfp_packet_size_bytes,
    mxfp_paged_cache_views,
    scatter_mxfp_k_scale_cache,
    scatter_mxfp_pa_nz_kv_cache,
)

DEV = "npu"
MASK_SIZE = 2048

# (num_heads, num_kv_heads, head_dim) of the attention layers users validate.
# Keep in sync with docs/source/user_guide/feature_guide/c8_mxfp_qfa_shapes.md
PRESETS = {
    "qwen3-235b": (64, 4, 128),
    "hy3": (64, 8, 128),
    "qwen3-8b": (32, 8, 128),
}


def parse_case(text: str) -> tuple[int, int]:
    q_str, kv_str = text.split(":")
    return int(q_str), int(kv_str)


def build(shape, q_s, kv_s, block_size, kv_dtype=torch.bfloat16):
    num_heads, num_kv_heads, head_dim = shape
    q = torch.randn(q_s, num_heads, head_dim, dtype=torch.bfloat16, device=DEV) * 0.2
    k = torch.randn(kv_s, num_kv_heads, head_dim, dtype=torch.bfloat16, device=DEV) * 0.2
    v = torch.randn(kv_s, num_kv_heads, head_dim, dtype=torch.bfloat16, device=DEV) * 0.2
    return q, k, v


def reference(q, k, v, q_s, kv_s, scale):
    num_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    qf = q.float()
    kf = k.float().repeat_interleave(num_heads // num_kv_heads, dim=1)
    vf = v.float().repeat_interleave(num_heads // num_kv_heads, dim=1)
    scores = torch.einsum("qnd,knd->nqk", qf, kf) * scale
    qi = torch.arange(q_s, device=DEV).view(1, -1, 1)
    kj = torch.arange(kv_s, device=DEV).view(1, 1, -1)
    scores = scores.masked_fill(kj > qi + (kv_s - q_s), float("-inf"))
    return torch.einsum("nqk,knd->qnd", torch.softmax(scores, dim=-1), vf)


def bench(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def error(out, ref):
    diff = (out.float() - ref).abs()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0)
    return diff.max().item(), diff.mean().item(), cos.item()


def run_case(args, q_s, kv_s):
    shape = (args.num_heads, args.num_kv_heads, args.head_dim)
    num_heads, num_kv_heads, head_dim = shape
    block_size = args.block_size
    scale = head_dim ** -0.5
    mask = torch.triu(
        torch.ones(MASK_SIZE, MASK_SIZE, dtype=torch.int8, device=DEV), diagonal=1)
    # A single query row cannot see the future: the C8 backend drops the mask
    # entirely (NO_MASK) at max_seqlen_q == 1, so mirror that here.
    mask_mode = 0 if q_s == 1 else 3
    attn_mask = None if mask_mode == 0 else mask

    q, k, v = build(shape, q_s, kv_s, block_size)
    num_blocks = (kv_s + block_size - 1) // block_size

    # BF16 paged cache for FA.
    k_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim,
                          dtype=torch.bfloat16, device=DEV)
    v_cache = torch.zeros_like(k_cache)
    k_cache.view(-1, num_kv_heads, head_dim)[:kv_s] = k
    v_cache.view(-1, num_kv_heads, head_dim)[:kv_s] = v
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=DEV).reshape(1, num_blocks)
    cu_q = torch.tensor([0, q_s], dtype=torch.int32, device=DEV)
    seq_kv = torch.tensor([kv_s], dtype=torch.int32, device=DEV)

    def run_fia():
        return torch_npu.npu_fused_infer_attention_score(
            query=q, key=k, value=v, atten_mask=attn_mask, input_layout="TND",
            actual_seq_lengths=[q_s], actual_seq_lengths_kv=[kv_s],
            num_heads=num_heads, num_key_value_heads=num_kv_heads,
            scale=scale, sparse_mode=mask_mode)[0]

    fa_meta = flash_attn_metadata(
        num_heads, num_kv_heads, head_dim, cu_seqlens_q=cu_q, seqused_kv=seq_kv,
        max_seqlen_q=q_s, max_seqlen_kv=kv_s, mask_mode=mask_mode,
        layout_q="TND", layout_kv="PA_BBND", layout_out="TND")

    def run_fa():
        return flash_attn(
            q, k_cache, v_cache, block_table=block_table, cu_seqlens_q=cu_q,
            seqused_kv=seq_kv, attn_mask=attn_mask, metadata=fa_meta, softmax_scale=scale,
            mask_mode=mask_mode, max_seqlen_q=q_s, max_seqlen_kv=kv_s,
            layout_q="TND", layout_kv="PA_BBND", layout_out="TND",
            return_softmax_lse=False)[0]

    # QFA: runtime-quantized Q/K plus a neutral (127 -> 1.0) static V scale.
    q_fp8, q_scale = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch.float8_e4m3fn)
    k_fp8, k_scale = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
    raw = torch.zeros(
        num_blocks * mxfp_packet_size_bytes(num_kv_heads, block_size, head_dim, head_dim),
        dtype=torch.int8, device=DEV)
    qfa_k, qfa_v, qfa_ks, qfa_vs = mxfp_paged_cache_views(
        raw, num_blocks, num_kv_heads, head_dim, head_dim, block_size)
    v_scale_bytes = torch.full((num_kv_heads * head_dim,), 127, dtype=torch.uint8, device=DEV)
    v_recip = torch.ones(num_kv_heads * head_dim, dtype=torch.bfloat16, device=DEV)
    v_fp8 = torch_npu.npu_quantize(
        v.view(kv_s, -1), v_recip, None, torch.float8_e4m3fn, -1, False
    ).view(kv_s, num_kv_heads, head_dim)
    slots = torch.arange(kv_s, dtype=torch.int32, device=DEV)
    scatter_mxfp_pa_nz_kv_cache(k_fp8, v_fp8, qfa_k, qfa_v, slots)
    scatter_mxfp_k_scale_cache(
        k_scale.view(torch.uint8), qfa_ks, mxfp_k_scale_slot_index(slots, block_size))
    fill_mxfp_v_scale_cache(v_scale_bytes, qfa_vs)

    qfa_meta = quant_flash_attn_metadata(
        num_heads, num_kv_heads, head_dim, 1, cu_seqlens_q=cu_q, cu_seqlens_kv=None,
        seqused_q=None, seqused_kv=seq_kv, max_seqlen_q=q_s, max_seqlen_kv=-1,
        mask_mode=mask_mode, win_left=-1, win_right=-1,
        layout_q="TND", layout_q_descale="TND", layout_kv="PA_NZ", layout_out="TND")
    qs = q_scale.view(torch.float8_e8m0fnu)
    ks = qfa_ks.view(torch.float8_e8m0fnu)
    vs = qfa_vs.view(torch.float8_e8m0fnu)

    def run_qfa():
        return quant_flash_attn(
            q_fp8, qfa_k, qfa_v, qs, ks, vs, 1, block_table=block_table, p_scale=None,
            cu_seqlens_q=cu_q, cu_seqlens_kv=None, seqused_q=None, seqused_kv=seq_kv,
            sinks=None, attn_mask=attn_mask, metadata=qfa_meta, softmax_scale=scale,
            mask_mode=mask_mode, win_left=-1, win_right=-1, max_seqlen_q=q_s, max_seqlen_kv=-1,
            layout_q="TND", layout_q_descale="TND", layout_kv="PA_NZ", layout_out="TND",
            return_softmax_lse=False)

    ref = reference(q, k, v, q_s, kv_s, scale) if args.check else None

    out_fia = run_fia()
    out_fa = run_fa()
    out_qfa = run_qfa()
    out_qfa = out_qfa[0] if isinstance(out_qfa, tuple) else out_qfa
    out_qfa = out_qfa.view(q_s, num_heads, head_dim)

    t_fia = bench(run_fia, args.iters, args.warmup)
    t_fa = bench(run_fa, args.iters, args.warmup)
    t_qfa = bench(run_qfa, args.iters, args.warmup)

    print(f"[Q={q_s} KV={kv_s}] FIA={t_fia:.2f}ms  FA={t_fa:.2f}ms  "
          f"QFA={t_qfa:.2f}ms  (QFA vs FIA {100 * (t_fia - t_qfa) / t_fia:+.1f}%)")
    if ref is not None:
        for name, out in (("FIA", out_fia), ("FA", out_fa), ("QFA", out_qfa)):
            mx, mean, cos = error(out, ref)
            print(f"    {name}: max={mx:.3e} mean={mean:.3e} cos={cos:.8f}")

    del q, k, v, k_cache, v_cache, raw, qfa_k, qfa_v, qfa_ks, qfa_vs, q_fp8
    torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None,
                        help="use a known model's attention shape")
    parser.add_argument("--tp", type=int, default=1,
                        help="tensor-parallel size; heads are divided per rank")
    parser.add_argument("--num-heads", type=int, default=64)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--cases", default="2048:2048,512:4096",
                        help="comma separated Q_S:KV_S pairs")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--no-check", dest="check", action="store_false",
                        help="skip the fp32 accuracy comparison")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    if args.preset:
        heads, kv_heads, head_dim = PRESETS[args.preset]
        if args.tp <= 0 or heads % args.tp:
            raise SystemExit("--tp must divide the preset's head count")
        args.num_heads = heads // args.tp
        args.num_kv_heads = max(1, kv_heads // args.tp)
        args.head_dim = head_dim
    if args.num_heads % args.num_kv_heads:
        raise SystemExit("num_heads must be a multiple of num_kv_heads (GQA grouping)")

    torch.npu.set_device(args.device)
    torch.manual_seed(0)
    if args.head_dim % 64:
        raise SystemExit("head_dim must be divisible by 64 (K scale group size)")
    if args.block_size % 512:
        raise SystemExit("C8-MXFP advertises only 512-token kernel blocks")
    for case in args.cases.split(","):
        run_case(args, *parse_case(case))


if __name__ == "__main__":
    main()
