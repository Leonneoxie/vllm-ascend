# ops-transformer flash_attn backend (FA) on Ascend A5

Dense causal attention can be routed to `cann_ops_transformer.ops.flash_attn`
instead of the default FIA path (`torch_npu.npu_fused_infer_attention_score`).
FA works on BF16 checkpoints as-is: no quantization, no extra checkpoint.

## When to use it

- Ascend 950PR/950DT (A5) with a BF16 (or otherwise non-quantized) decoder.
- Plain causal full attention: no MLA, no sparse/compress attention.
- You want to compare FA against FIA, or need the operator's explicit int8
  causal mask semantics.

## How to enable

```bash
export VLLM_ASCEND_ATTN_BACKEND=OPS_FA   # case-insensitive; unset = default FIA
vllm serve <model_path> --tensor-parallel-size <tp> ...
```

`VLLM_ASCEND_ATTN_BACKEND` is registered in `vllm_ascend/envs.py`, defaults to
empty and is not sensitive. When both FA and the BF16 QFA opt-in are configured,
FA wins (it is the more explicit choice); leave one of them unset.

## Implementation

The FA backend mirrors the C8-MXFP (QFA) backend architecture:

- One uniform `TND` q/out + `PA_BBND` paged KV path covers fresh prefill,
  prefix-cache hit, chunked prefill and decode: the base `forward` already calls
  `reshape_and_cache` before `forward_impl`, so the paged cache always holds
  this step's K/V. No state branching and no FIA fallback.
- `cu_seqlens_q` / `seqused_kv` are derived on device from the runner's
  persistent `query_start_loc_gpu` / `seq_lens_gpu` buffers
  (`clamp(0,T).cummax`, `clamp(min=1)`; int32, contiguous, leading 0, last
  entry == T, `len(seqused_kv) == len(cu_seqlens_q) - 1`), so the same code is
  safe under graph capture/replay.
- `flash_attn_metadata` and `flash_attn` are called once per step with
  `max_seqlen_q` and `max_seqlen_kv=-1` (the operator derives the max KV
  length from `seqused_kv`), `block_table` int32 contiguous, and a per-step
  plan cached on `AscendMetadata.fa_metadata_cache`.
- Graph support is declared on `AscendOpsFAMetadataBuilder`
  (`UNIFORM_BATCH` for piecewise-only configurations, `ALWAYS` for FULL /
  FULL_DECODE_ONLY capture).
- Unsupported configurations raise explicitly: non-causal attention, non-decoder
  attention types, sliding window, PCP, and non-|PA_BBND| (BNSD) KV cache layouts.

## Operator contract

| Item | Value |
|---|---|
| q / out layout | TND, `(Q_T, Q_N, D)` |
| KV cache layout | `PA_BBND`, `(num_blocks, block_size, KV_N, D)` |
| Kernel block size | 128 |
| `mask_mode=3` (CAUSAL) | requires an int8 `(2048, 2048)` upper-triangular mask (nonzero = masked, `triu(..., diagonal=1)`), matching the shared Ascend mask and FIA `sparse_mode=3`; non-int8 masks are normalized via `(mask != 0).to(int8)` |
| `mask_mode=0` (NO_MASK) | requires `attn_mask=None` (single-query decode) |
| Graph capture | supported: PIECEWISE runs FA outside the compiled region; FULL captures the in-graph length derivation, metadata op and `flash_attn` |
| Sinks | passed through to `flash_attn` |
| Sliding window | not supported |

## Validation

`benchmarks/bench_c8_mxfp_qfa.py` prints an FA column next to FIA and QFA; on
the benchmark shapes FA has the same numerical error against the fp32
reference as FIA (different kernels can still differ in last-bit rounding at
full-model level):

```bash
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-235b --cases 2048:2048
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --cases 512:4096
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-8b --cases 2048:2048
```

Measured on A5 with those shapes: FA and FIA report identical max/mean error
against the fp32 reference, while the FA kernel timing is on par with FIA.
End-to-end on Qwen3-0.6B (A5): FA eager greedy text matched FIA on all four
validation prompts and on a 3001-token prompt; FULL graph capture also matches
FA eager on the long prompt (one short prompt flipped a near-tie greedy token
with ~0.06 token-logprob difference before the flip).

## Related

- BF16 opt-in QFA path: [c8_mxfp_bf16_qfa.md](c8_mxfp_bf16_qfa.md)
- Per-model attention shapes: [c8_mxfp_qfa_shapes.md](c8_mxfp_qfa_shapes.md)
