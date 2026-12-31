# BF16 QFA (C8-MXFP KV cache) on Ascend A5

Let an **unquantized BF16** checkpoint use the quantized-flash-attention (QFA)
path, without an AMCT/ModelSlim recipe. QFA derives Q/K scales at runtime, so
the only thing a BF16 checkpoint misses is the mxfp8 paged cache and the
static V scale; this switch fills both with neutral defaults.

## When to use it

- You run a BF16 checkpoint on Ascend 950PR/950DT (A5) and want the fp8
  attention kernel plus a halved KV cache, without quantizing weights.
- Model has plain causal full attention (MHA/GQA).

Do **not** use it for MLA models (DeepSeek family), sparse/compress attention,
sliding-window attention, or PCP/DCP setups -- the C8-MXFP backend rejects
those configurations.

## How to enable

```bash
export VLLM_ASCEND_BF16_QFA=1

vllm serve <bf16-model> \
  --kv-cache-dtype mxfp8 \
  --block-size 512
```

Requirements:

| Item | Value |
|---|---|
| Hardware | Ascend 950PR / 950DT (A5) -- MXFP8 needs fp8 MMA |
| KV cache dtype | `mxfp8` (the switch only acts on this dtype) |
| Block size | `512` (only kernel block size the backend advertises) |
| Head dim | divisible by 64 (K scale groups) |
| Attention | causal full attention; no sliding window, no sparse/compress, no PCP/DCP |
| KV transfer | only MooncakeConnectorV1 (it moves all four cache tensors) |

Unset the variable (default `0`) to fall back to the standard backend.

## What it changes

| Layer | Change |
|---|---|
| Backend selection | `AscendC8MXFPAttentionBackend` instead of `AscendAttentionBackend` when the flag is on and the cache dtype is mxfp8 |
| KV cache | 4 tensors per layer: fp8 K, fp8 V, E8M0 K-scale, E8M0 V-scale (PA_NZ packet layout) |
| V scale | neutral byte 127 (exponent 0 -> scale 1.0); a ModelSlim checkpoint would supply a calibrated per-channel value |
| Q/K scales | derived at runtime by `npu_dynamic_mx_quant` |

## Accuracy

Measured on the Qwen3-235B attention shape (64 Q heads / 4 KV heads /
head_dim 128, causal, 2048 int8 mask), single-layer, vs an fp32 reference:

| Path | max abs err | mean abs err | cos |
|---|---|---|---|
| FIA (BF16) | 1.42e-03 | 1.88e-05 | 0.99999821 |
| FA (BF16) | 1.42e-03 | 1.88e-05 | 0.99999821 |
| QFA (mxfp8) | 5.47e-02 | 3.65e-04 | 0.99927926 |

The QFA error is the expected 8-bit attention quantization error; validate on
your own model/dataset before relying on it.

## Performance (attention kernel only, A5)

| Workload | FIA (BF16) | FA (BF16) | QFA (mxfp8) |
|---|---|---|---|
| prefill Q=2048, KV=2048 | 0.24 ms | 0.25 ms | **0.17 ms** |
| prefill Q=512, KV=4096 | 0.20 ms | 0.20 ms | **0.13 ms** |

QFA is ~30-35% faster than BF16 attention at the kernel level. End-to-end gain
depends on the attention share of step time. KV cache memory drops by roughly
half (1 byte/element plus 1/64 scale overhead, versus 2 bytes for BF16), which
also allows more KV blocks for the same HBM budget.

## Graph mode

Supported:

- **PIECEWISE**: QFA runs outside the compiled region as a plain call.
- **FULL / FULL_DECODE_ONLY**: the ACL graph (via `npugraph_ex` where enabled,
  default ACL graph otherwise) captures the allocating QFA wrapper and the
  in-graph metadata op; replay correctness comes from the model runner's
  persistent `query_start_loc_gpu` / `seq_lens_gpu` buffers, so each replay
  re-reads the current step's lengths.

## Notes

- Only the `mxfp8` cache dtype is gated; `auto`/`fp8`/`bf16` keep the previous
  behaviour, so the flag is safe to leave exported.
- `VLLM_ASCEND_QFA_QUANT_MODE` selects the QFA quant mode: `1` (default,
  MxFP8 + softmax FP32) follows the G*Q_S layout heuristic; `3` (MxFP8 +
  softmax FP16) always uses the TND q descale layout (details in
  [c8_mxfp_qfa_shapes.md](c8_mxfp_qfa_shapes.md)).
- The flag is registered in `vllm_ascend/envs.py` (`VLLM_ASCEND_BF16_QFA`,
  default `0`, values `0`/`1`, not sensitive).

## Architecture constraints

The backend only accepts full (causal) attention layers whose KV cache is a
`FullAttentionSpec`; everything else falls back to the generic backend:

| Constraint | Value / reason |
|---|---|
| Attention type | causal full attention only (no sliding window) |
| Attention variant | no sparse / hamming / compress / indexer paths |
| Parallelism | no PCP / DCP (metadata builder raises) |
| KV cache class | `FullAttentionSpec` only -- hybrid linear-attention models keep their own layout |
| Kernel block size | 512 (the only size advertised); `--block-size` must be a multiple |
| head_dim | divisible by 64 (K scale group) |
| KV transfer | MooncakeConnectorV1 only (it moves all four cache tensors) |

## Model support

`--kv-cache-dtype mxfp8` + `VLLM_ASCEND_BF16_QFA=1` is model-agnostic: it keys
on the cache dtype and the layer's spec, not on the architecture name. The
table tracks what has actually been checked:

| Model | Attention shape | Status (attention shape checked with the benchmark) |
|---|---|---|
| Qwen3-235B-A22B (Qwen3Moe) | 64 Q / 4 KV / D=128 | **validated** (FA and QFA vs fp32 reference) |
| Hy3 (Hunyuan) | 64 Q / 8 KV / D=128 | **validated** (FA bit-identical to FIA; QFA cos 0.9993) |
| Qwen3-8B (Qwen3ForCausalLM) | 32 Q / 8 KV / D=128 | **validated** (FA bit-identical to FIA; QFA cos 0.9993) |
| Qwen3.6-27B / Qwen3.5-27B | 24 Q / 4 KV / D=256, 3 linear : 1 full | **not supported** -- hybrid linear attention |
| DeepSeek family (MLA) | -- | **not supported** -- MLA backend |

Requests for another architecture only need `head_dim % 64 == 0` and pure
causal full attention; add the model to this table once its attention shape is
validated with the benchmark below.

## Validation must-knows

End-to-end validation (including quant mode 3 with its TND-only q descale layout): follow
[qfa_tnd_adaptation_guide.md](qfa_tnd_adaptation_guide.md).

The BF16-only operator swap lives in
[fa_ops_transformer_backend.md](fa_ops_transformer_backend.md) (`VLLM_ASCEND_ATTN_BACKEND=OPS_FA`);
it wins over this QFA opt-in when both are set.

Per-model QFA call shapes (layouts, descale geometry, cache sizes, tensor-parallel
split) are tabulated in
[c8_mxfp_qfa_shapes.md](c8_mxfp_qfa_shapes.md). Re-check them after any kernel or
interface change, and refresh the table below once a new attention shape is
validated:

~~~bash
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-235b --cases 2048:2048,512:4096
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --tp 8 --cases 2048:2048
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --cases 1:4096
~~~

Note the kernel is only faster while it has enough work: single-token decode and
small per-rank head counts are launch-bound, and QFA can come out ~10% slower
there (see the measured table in the shapes document).

## Benchmark / validation tool

`benchmarks/bench_c8_mxfp_qfa.py` measures FIA (BF16 dense), FA (BF16 paged) and
QFA (mxfp8) on synthetic tensors shaped like one attention layer, and (by
default) compares each against an fp32 reference:

```bash
python benchmarks/bench_c8_mxfp_qfa.py --num-heads 64 --num-kv-heads 4 \
  --head-dim 128 --cases 2048:2048,512:4096
```

Use it to check a new model's attention shape before enabling the flag.

## Measured results by shape

All rows: single attention layer, causal, 2048 int8 mask, fp32 reference.
Latency = attention kernel only (A5).

| Shape (Q/KV/D) | Case | FIA | FA | QFA | QFA max err | cos |
|---|---|---|---|---|---|---|
| 64/4/128 (Qwen3-235B) | 2048 / 2048 | 0.24 ms | 0.25 ms | 0.17 ms | 5.47e-02 | 0.99928 |
| 64/4/128 | 512 / 4096 | 0.20 ms | 0.20 ms | 0.13 ms | -- | -- |
| 64/8/128 (Hy3) | 2048 / 2048 | 0.25 ms | 0.25 ms | 0.18 ms | 5.47e-02 | 0.99932 |
| 64/8/128 (Hy3) | 512 / 4096 | 0.21 ms | 0.21 ms | 0.13 ms | 6.94e-04 | 0.99934 |
| 32/8/128 (Qwen3-8B) | 2048 / 2048 | 0.14 ms | 0.15 ms | 0.10 ms | 5.86e-02 | 0.99930 |
| 32/8/128 (Qwen3-8B) | 512 / 4096 | 0.12 ms | 0.12 ms | 0.08 ms | 6.21e-04 | 0.99932 |

FA reports the same max/mean error against the fp32 reference as FIA in every
row (at full-model level two kernels can still differ in last-bit rounding);
QFA trades 8-bit attention precision for 25-38% kernel speedup and a halved KV
cache.
