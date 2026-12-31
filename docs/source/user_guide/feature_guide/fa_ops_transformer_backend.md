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

## Operator contract

| Item | Value |
|---|---|
| q / out layout | TND, `(Q_T, Q_N, D)` |
| KV cache layout | `PA_BBND`, `(num_blocks, block_size, KV_N, D)` |
| Kernel block size | 128 |
| `mask_mode=3` (CAUSAL) | requires an int8 `(2048, 2048)` lower-triangular mask, diagonal 0, right-down aligned |
| `mask_mode=0` (NO_MASK) | requires `attn_mask=None` (single-query decode) |
| Graph capture | disabled for this backend (`CUDAGraphMode.NONE`) until verified on device |
| Sliding window | not supported |

## Validation

`benchmarks/bench_c8_mxfp_qfa.py` prints an FA column next to FIA and QFA; FA must
match FIA bit-for-bit on the same inputs:

```bash
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-235b --cases 2048:2048
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --cases 512:4096
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-8b --cases 2048:2048
```

Measured on A5 with those shapes: FA and FIA agree exactly (max error identical
to the fp32 reference), while the FA kernel timing is on par with FIA.

## Related

- BF16 opt-in QFA path: [c8_mxfp_bf16_qfa.md](c8_mxfp_bf16_qfa.md)
- Per-model attention shapes: [c8_mxfp_qfa_shapes.md](c8_mxfp_qfa_shapes.md)
