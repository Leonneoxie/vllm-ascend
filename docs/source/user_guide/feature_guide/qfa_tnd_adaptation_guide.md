# QFA TND adaptation and evaluation guide

A step-by-step recipe for validating the BF16 -> QFA path (and the TND-only
operator delivery) on Ascend A5. Written so another agent can follow it without
re-deriving the context: every step has a command, an expected result and a
pass/fail rule.

## 0. When this applies

- Ascend 950PR/950DT (A5), vllm-ascend branch with the BF16 QFA opt-in.
- Dense causal attention only: no MLA, no sparse/compress, no sliding window,
  no PCP/DCP.
- `head_dim % 64 == 0`; `--block-size` a multiple of 512; `num_heads` divisible
  by `num_kv_heads`.
- Two scenarios:
  - the operator ships both q-descaled layouts -> leave `auto`;
  - the operator ships **only TND** -> set `VLLM_ASCEND_QFA_QSCALE_LAYOUT=tnd`.

## 1. Pre-flight: prove the operator accepts the shapes

```bash
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-235b --cases 2048:2048,512:4096
python benchmarks/bench_c8_mxfp_qfa.py --preset hy3 --cases 1:4096
```

Pass rules:

- FA column matches FIA bit-for-bit (max error identical to the fp32 reference);
- QFA max error about 5e-2 at 2048 tokens, cos >= 0.999;
- no exception from `quant_flash_attn` (this exercises the same packet-packed
  PA_NZ views the runtime uses).

## 2. Choose the q descale layout

| Setting | Behaviour |
|---|---|
| `VLLM_ASCEND_QFA_QSCALE_LAYOUT=auto` (default) | `G*Q_S > 80` -> TND (prefill), else N2TGD (decode, MTP verify) |
| `...=tnd` | always TND; use when the delivery only implements the prefill template |
| `...=n2tgd` | always N2TGD where whole GQA groups exist; falls back to TND otherwise |

Both layouts carry identical scales, so this switch changes kernel selection,
not numerics.

## 3. Minimal single-card end-to-end run

Use a small dense model first; it needs about 8 GiB and a few minutes.

```bash
export VLLM_ASCEND_BF16_QFA=1
export VLLM_ASCEND_QFA_QSCALE_LAYOUT=tnd   # only for a TND-only delivery
export VLLM_ASCEND_ATTN_DEBUG=1            # per-layer dispatch log
vllm serve <small_model> \
  --max-model-len 512 --gpu-memory-utilization 0.11 \
  --kv-cache-dtype mxfp8 --block-size 512 --enforce-eager --port 8123
```

Then:

```bash
curl -s localhost:8123/health                       # expect 200
curl -s localhost:8123/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"<name>","prompt":"Count from 1 to 10:","max_tokens":24,"temperature":0}'
python tools/check_attn_dispatch_log.py <server.log> --backend qfa --layers <N>
```

Pass rules:

- engine starts with `--kv-cache-dtype mxfp8` and reports a positive
  `NPU KV cache size`;
- the dispatch checker prints `PASS` with `N/N` layers and `backend=qfa` only;
- the completion returns tokens (content may differ from the BF16 baseline after
  a few tokens -- that is 8-bit attention, not a bug).

Reference measurement (Qwen3-0.6B, 28 layers, one shared card): 27,648 KV tokens,
28/28 layers dispatched to QFA, identical greedy output on the counting prompt.

## 4. Graph mode

Drop `--enforce-eager`. The default `FULL_AND_PIECEWISE` path captures full
decode graphs with QFA inside them.

```bash
vllm serve <small_model> \
  --max-model-len 512 --gpu-memory-utilization 0.10 \
  --kv-cache-dtype mxfp8 --block-size 512 --port 8123
```

Reference measurement (same model): capture finished in 124 s over 35 decode
shapes, 88,576 KV tokens, output identical to eager mode, 28/28 layers, no
errors. Budget roughly 2 GiB extra for graph capture when sizing
`--gpu-memory-utilization`; with 13 GiB free on the card, 0.10 worked and 0.12
failed the free-memory check.

Pass rules:

- log contains `Capturing CUDA graphs (decode, FULL): 35/35` (or your shape count);
- `Graph capturing finished` appears without error;
- the same request returns the same text as in eager mode;
- dispatch lines equal the layer count (they are emitted at capture time; graph
  replay does not call Python, which is expected).

## 5. Coverage verification

Two equivalent gates -- run at least one:

| Gate | Command | Pass |
|---|---|---|
| Dispatch log | `python tools/check_attn_dispatch_log.py <log> --backend qfa --layers N` | `PASS`, N/N |
| Profiler | `python tools/check_attn_backend_profile.py <prof_dir> --backend qfa --layers N --steps S` | count >= N*S, no FIA leakage |

## 6. Evaluation protocol

Run the same prompts and sampling parameters through four configurations and
record one table:

| # | Setup | Purpose |
|---|---|---|
| 1 | BF16 KV, default FIA backend | accuracy/latency reference |
| 2 | BF16 KV, `VLLM_ASCEND_ATTN_BACKEND=OPS_FA` | operator swap is free (must equal 1) |
| 3 | mxfp8 KV, QFA with `auto` | production candidate |
| 4 | mxfp8 KV, QFA with `tnd` | TND-only delivery candidate |

Record per row: output tokens/s at concurrency 1/8/32/64, TTFT and TPOT
p50/p99, largest concurrency inside the latency SLO, allocated KV tokens, and
task accuracy. For accuracy use logprobs or a scored dataset -- greedy strings
diverge quickly under 8-bit attention.

## 7. Pass/fail summary

- [ ] `bench_c8_mxfp_qfa.py` preset runs clean; FA == FIA, QFA cos >= 0.999.
- [ ] Eager server starts with mxfp8 KV and serves a completion.
- [ ] Dispatch coverage is N/N with no other backend.
- [ ] Graph mode captures and returns the same text as eager.
- [ ] Nothing in the log reports OOM, `EZ` error codes or a traceback.

## 8. Pitfalls

- Tight cards: the BF16/FIA baseline needs more memory than mxfp8/QFA; if the
  baseline OOMs during warm-up, lower `--max-model-len` before blaming QFA.
- `--gpu-memory-utilization` below the free memory: vLLM refuses to start when
  requested memory exceeds free memory, so compute it from `npu-smi`.
- Graph capture adds ~2 GiB; a value that works eager may fail in graph mode.
- QFA is faster only while the kernel has work: single-token decode and small
  per-rank head counts can be ~10% slower than FIA.
- Hybrid linear-attention models are out of scope (block size 512 is forced).
