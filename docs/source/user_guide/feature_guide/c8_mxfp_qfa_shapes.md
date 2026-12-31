# C8-MXFP (QFA) call shapes for validated models

For the Qwen3-235B-A22B memory budget and the end-to-end deploy/eval recipe see
[qwen3_235b_a22b_deploy.md](qwen3_235b_a22b_deploy.md).

Reference geometry for the QFA call on the models validated with
`benchmarks/bench_c8_mxfp_qfa.py`. Use it to re-check a kernel/interface change
without re-deriving the shapes.

## Attention parameters

| Model | Layers | Q heads | KV heads | head_dim | GQA group (G) |
|---|---|---|---|---|---|
| Qwen3-235B-A22B (Qwen3Moe) | 94 | 64 | 4 | 128 | 16 |
| Hy3 (HYV3) | 80 (+1 MTP) | 64 | 8 | 128 | 8 |
| Qwen3-8B (Qwen3ForCausalLM) | 36 | 32 | 8 | 128 | 4 |

`G = query_heads_per_rank / kv_heads_per_rank` after tensor parallelism:
heads divide by TP, KV heads divide by TP but never below 1 (replicated).

| Model | TP=1 (Q/KV, G) | TP=8 (Q/KV, G) |
|---|---|---|
| Qwen3-235B-A22B | 64/4, G=16 | 8/1, G=8 |
| Hy3 | 64/8, G=8 | 8/1, G=8 |
| Qwen3-8B | 32/8, G=4 | 4/1, G=4 |

## QFA call contract

```
quant_flash_attn(
    q_fp8,            # (Q_T, Q_N, D)          e4m3
    k_cache,          # (nb, KV_N, D//32, 512, 32)   PA_NZ packet view
    v_cache,          # (nb, KV_N, D//32, 512, 32)
    q_descale,        # TND or N2TGD, E8M0 (see below)
    k_descale,        # (nb, KV_N, 32, D//64, 16, 2)
    v_descale,        # (nb, KV_N, D//16, 8, 16, 2)
    quant_mode=1, block_table=(batch, nb) int32,   # 1 default, or 3 via VLLM_ASCEND_QFA_QUANT_MODE
    cu_seqlens_q=(batch+1,) int32, seqused_kv=(batch,) int32,
    attn_mask=(int8 2048x2048 causal, or None), metadata=...,
    layout_q='TND', layout_kv='PA_NZ', layout_out='TND')
```

### q descale layout

Mode 1: chosen from `G * max_seqlen_q` against `QFA_QSCALE_N2TGD_MAX_G_TIMES_QS = 80`
(`_qfa_query_scale_for_layout`); mode 3 always uses TND:

| Condition | Layout | Shape | Typical step |
|---|---|---|---|
| `G * max_seqlen_q > 80` | TND | `(Q_T, Q_N, D//64, 2)` | prefill / chunked prefill |
| `G * max_seqlen_q <= 80` | N2TGD | `(KV_N, Q_T, G, D//64, 2)` | decode (`Q_S=1`), MTP verify |

With D=128, `D//64 = 2`, so the last two axes are `(2, 2)`.

`VLLM_ASCEND_QFA_QUANT_MODE` selects the QFA quant mode passed to the metadata
and main operators: `1` (default) = MxFP8 with softmax FP32, `3` = MxFP8 with
softmax FP16. Mode 3 always uses the TND q descale layout
(`_qfa_query_scale_for_layout` returns TND directly), because that delivery has
no N2TGD template.

### mask mode

| Condition | mask_mode | attn_mask |
|---|---|---|
| `max_seqlen_q == 1` | 0 (NO_MASK) | None |
| otherwise | 3 (CAUSAL) | int8 2048x2048 upper-triangular (nonzero = masked, triu diagonal=1) |

## Per-model shapes

Concrete values per rank for D=128, block size 512 (`nb` = KV blocks, `T` = tokens in the batch).

Mode 1 shapes (mode 3 uses the TND prefill layout for both rows):

| Model (TP) | q fp8 | q descale (prefill) | q descale (decode) | k/v cache |
|---|---|---|---|---|
| 235B (TP1) | (T, 64, 128) | (T, 64, 2, 2) | (4, 1, 16, 2, 2) | (nb, 4, 4, 512, 32) |
| 235B (TP8) | (T, 8, 128) | (T, 8, 2, 2) | (1, 1, 8, 2, 2) | (nb, 1, 4, 512, 32) |
| Hy3 (TP1) | (T, 64, 128) | (T, 64, 2, 2) | (8, 1, 8, 2, 2) | (nb, 8, 4, 512, 32) |
| Hy3 (TP8) | (T, 8, 128) | (T, 8, 2, 2) | (1, 1, 8, 2, 2) | (nb, 1, 4, 512, 32) |
| 8B (TP1) | (T, 32, 128) | (T, 32, 2, 2) | (8, 1, 4, 2, 2) | (nb, 8, 4, 512, 32) |
| 8B (TP8) | (T, 4, 128) | (T, 4, 2, 2) | (1, 1, 4, 2, 2) | (nb, 1, 4, 512, 32) |

Scale caches (all models, per rank): `k_descale (nb, KV_N, 32, 2, 16, 2)`,
`v_descale (nb, KV_N, 8, 8, 16, 2)`.

KV bytes per 512-token block per layer per rank (K + V + both scales):

| Model | TP=1 | TP=8 |
|---|---|---|
| Qwen3-235B-A22B | 528 KiB | 136 KiB |
| Hy3 | 1056 KiB | 136 KiB |
| Qwen3-8B | 1056 KiB | 136 KiB |

Per token that is 1056 B (235B TP1), 2112 B (Hy3 / 8B TP1) and 272 B (TP8),
versus 2048 / 4096 / 512 B for BF16 -- roughly half, as expected.

## Measured reference points

Single layer, causal, fp32 reference (A5, kernel time only):

| Shape | Case | FIA | FA | QFA | QFA max err | cos |
|---|---|---|---|---|---|---|
| 64/4/128 TP1 | 2048 / 2048 | 0.24 ms | 0.25 ms | 0.17 ms | 5.47e-02 | 0.99928 |
| 64/8/128 TP1 | 2048 / 2048 | 0.25 ms | 0.25 ms | 0.18 ms | 5.47e-02 | 0.99932 |
| 64/8/128 TP1 | 512 / 4096 | 0.21 ms | 0.21 ms | 0.13 ms | 6.94e-04 | 0.99934 |
| 32/8/128 TP1 | 2048 / 2048 | 0.14 ms | 0.15 ms | 0.10 ms | 5.86e-02 | 0.99930 |
| 32/8/128 TP1 | 512 / 4096 | 0.12 ms | 0.12 ms | 0.08 ms | 6.21e-04 | 0.99932 |
| 64/8/128 TP1 | 1 / 4096 (decode) | 0.06 ms | 0.05 ms | 0.06 ms | 4.12e-04 | 0.99935 |
| 32/8/128 TP8 | 2048 / 2048 | 0.06 ms | 0.07 ms | 0.07 ms | 6.25e-02 | 0.99930 |

QFA wins only while the kernel is long enough to amortize the runtime
quantization: at prefill with a full per-rank head budget it is 25-38% faster,
while single-token decode and 4-head-per-rank prefill are launch-bound and QFA
comes out slightly slower (~10%). Judge end-to-end benefit per workload.

## Reproduce

```bash
# prefill, TP=1
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-235b --cases 2048:2048,512:4096
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-8b

# per-rank shapes and decode
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --tp 8 --cases 2048:2048
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --cases 1:4096
```
