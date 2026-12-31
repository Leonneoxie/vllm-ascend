# Deploying and evaluating Qwen3-235B-A22B on Ascend A5

Resource planning and an end-to-end deployment / evaluation recipe for
Qwen3-235B-A22B (Qwen3Moe) on Ascend 950PR/950DT. Figures come from the model
config and the `--kv-cache-dtype mxfp8` (QFA) path described in
[c8_mxfp_bf16_qfa.md](c8_mxfp_bf16_qfa.md); throughput numbers are estimates
until measured on your hardware.

## 1. Model profile

| Item | Value |
|---|---|
| Layers | 94 |
| Hidden size | 4096 |
| Attention | 64 Q / 4 KV heads, head_dim 128 (GQA, G=16) |
| MoE | 128 experts, top-8, moe_intermediate 1536, MoE on every layer |
| Vocab | 151936 (untied embeddings) |
| Max positions | 40960 (no rope scaling configured) |
| Total / active parameters | 235.1B / ~22B (experts are 96.6% of the weights) |

## 2. Weight and disk footprint

| Format | Size | Notes |
|---|---|---|
| BF16 | **438 GiB** | 235.1B x 2 bytes; the reference checkpoint |
| W8A8 MXFP8 | ~235 GiB + scales | AMCT output; not loadable by this branch for MoE models |

Minimum cards for weights alone is `438 / 96 ~= 4.6`, i.e. at least 5 -- with no
KV cache headroom. Eight cards is the practical target.

## 3. KV cache

| Metric | BF16 KV | mxfp8 KV |
|---|---|---|
| Per token (all 94 layers) | 188.0 KiB | 96.9 KiB |
| 8K context | 1.47 GiB | 0.76 GiB |
| 32K context | 5.88 GiB | 3.03 GiB |
| 40K context (model limit) | **7.34 GiB** | **3.79 GiB** |

One full-context (40K) request costs 7.34 GiB of BF16 KV cache -- this, not the
weights, is what sets concurrency.

## 4. Memory budget on 8 x 96 GiB (TP=8)

Assuming 6 GiB per card is reserved for activations, graph capture and framework
overhead:

| Weights | KV dtype | Weights / card | KV budget (8 cards) | 32K concurrency | 40K concurrency |
|---|---|---|---|---|---|
| BF16 | BF16 | 54.7 GiB | 282 GiB | ~48 | ~38 |
| BF16 | mxfp8 (QFA) | 54.7 GiB | 282 GiB | ~93 | ~74 |

Keeping BF16 weights while switching the KV cache to mxfp8 roughly doubles
concurrency -- usually a bigger end-to-end win than the ~25-38% attention kernel
speedup.

## 5. Serving configurations

### 5.0 Choosing the attention backend

| Backend | Enable with | KV cache | Weights | Status |
|---|---|---|---|---|
| FIA (default) | -- | BF16 | BF16 | validated |
| FA (ops-transformer flash_attn) | `VLLM_ASCEND_ATTN_BACKEND=OPS_FA` | BF16 | BF16 | validated (kernel-level parity; e2e greedy text matches FIA) |
| QFA (C8-MXFP) | `VLLM_ASCEND_BF16_QFA=1` + `--kv-cache-dtype mxfp8 --block-size 512` | mxfp8 (4-tuple) | BF16 | validated |


FA wins when both FA and QFA are configured; leave only one set. Details:
[fa_ops_transformer_backend.md](fa_ops_transformer_backend.md),
[c8_mxfp_bf16_qfa.md](c8_mxfp_bf16_qfa.md).

### 5.1 BF16 weights, BF16 KV, default FIA

```bash
vllm serve <model_path> \
  --served-model-name qwen3-235b-a22b \
  --tensor-parallel-size 8 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9
```

### 5.2 BF16 weights, BF16 KV, FA backend

```bash
export VLLM_ASCEND_ATTN_BACKEND=OPS_FA
vllm serve <model_path> \
  --served-model-name qwen3-235b-a22b \
  --tensor-parallel-size 8 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9
```

### 5.3 BF16 weights, mxfp8 KV (QFA opt-in)

```bash
export VLLM_ASCEND_BF16_QFA=1
vllm serve <model_path> \
  --served-model-name qwen3-235b-a22b \
  --tensor-parallel-size 8 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype mxfp8 --block-size 512
```

## 6. Weight acquisition

Use the ModelScope API listing plus parallel `curl` when the CLI stalls; always
compare every shard against the API-reported size before serving:

```bash
BASE=https://modelscope.cn/models/<org>/<model>/resolve/master
curl -s 'https://modelscope.cn/api/v1/models/<org>/<model>/repo/files?Revision=master&Root=' \
 | python3 -c "import sys,json;[print(f['Name']) for f in json.load(sys.stdin)['Data']['Files'] if f['Type']=='blob']" > files.txt
cat files.txt | xargs -P 4 -I{} bash -c 'curl -sL -C - --retry 5 -o "{}" "'$BASE'/{}'"
```

## 7. Validation before serving

Re-check the attention shape and the QFA path on synthetic tensors first:

```bash
python benchmarks/bench_c8_mxfp_qfa.py --preset qwen3-235b --cases 2048:2048,512:4096
```

Expected: FA has the same numerical error vs fp32 as FIA (full-model greedy text may differ at near ties), QFA within ~5e-2 max error and cos >= 0.999.

## 7.5 Profiling: prove FA / QFA actually covers every layer

Numerical checks prove the operator is correct; they do not prove every layer
dispatches to it. Collect one profiled run and count operators:

```bash
vllm serve <model_path> ... \
  --profiler-config.profiler=torch \
  --profiler-config.torch_profiler_dir=/tmp/attn-prof
```

Send exactly one request, let it finish, stop the server, then check coverage:

```bash
# FA run: every attention layer must show up, and no FIA operator may appear
python tools/check_attn_backend_profile.py /tmp/attn-prof \
  --backend fa --layers 94 --steps 1

# QFA run (mxfp8 KV): same expectation for the quantized operator
python tools/check_attn_backend_profile.py /tmp/attn-prof \
  --backend qfa --layers 94 --steps 1
```

The checker reads `op_statistic.csv` from the profiler dump, counts the
FA/QFA/FIA operators, and fails when coverage is below `layers x steps` or when
another attention operator leaks in (`--allow-extra` relaxes that). For a
multi-step run set `--steps` to the number of profiled forward steps.

What "full coverage" means here:

- every attention layer dispatches to the configured backend at least once;
- no FIA (`aclnnFusedInferAttentionScore*`) call remains in an FA/QFA run;
- for QFA, the count matches on decode as well as prefill steps.

## 7.6 Log-based coverage (no profiler)

A profiler dump is not required to prove coverage. Set the debug flag, send one
request, and count the log lines:

```bash
export VLLM_ASCEND_ATTN_DEBUG=1
vllm serve <model_path> ...
# (one request, then stop the server)
python tools/check_attn_dispatch_log.py server.log --backend qfa --layers 94
```

Each attention layer logs one line the first time it dispatches:

```
[attn-dispatch] backend=qfa layer=model.layers.0.self_attn.attn
```

The checker fails when fewer than `--layers` distinct layers are covered, when a
layer logs without a name, or when a different backend dispatches
(`--allow-other` relaxes the last rule). This works for FA
(`--backend fa`) and QFA (`--backend qfa`) alike, costs one log line per layer
and needs no profiler directory.

## 7.7 Minimal single-card end-to-end validation

Before reserving the whole node for a 235B run, prove the path end to end on a
small dense model: one card, a few GiB, a couple of minutes.

Reference run (A5, one 950DT card shared with other workloads, 12.5 GiB free):
Qwen3-0.6B, 28 layers, 16 Q heads / 8 KV heads / head_dim 128.

```bash
export VLLM_ASCEND_BF16_QFA=1
export VLLM_ASCEND_QFA_QUANT_MODE=1            # optional: 1=softmax FP32 (default), 3=FP16
export VLLM_ASCEND_ATTN_DEBUG=1               # per-layer dispatch log
vllm serve <small_model> --max-model-len 512 --gpu-memory-utilization 0.11 \
  --kv-cache-dtype mxfp8 --block-size 512 --enforce-eager --port 8123
```

Measured:

| Check | Result |
|---|---|
| Engine start with mxfp8 KV | OK, 27,648 KV tokens at about 6 GiB |
| Dispatch coverage | 28/28 layers, all `backend=qfa` |
| Greedy output, prompt A | baseline FIA: " Paris. The capital of France is also the capital of the Republic of France." <br> QFA: " Paris. The capital of Italy is Rome. The capital of Spain is Madrid." |
| Greedy output, prompt B | identical (" 1, 2, 3, 4, 5, 6, 7, 8,") |

Reading the results:

- Coverage and startup are the real gates; both pass.
- Greedy text may diverge after a few tokens because attention runs at 8 bits.
  Compare logprobs or a scored dataset rather than raw strings when you need an
  accuracy number.
- On the same tight card the BF16/FIA configuration needed more memory than the
  mxfp8/QFA one (the FIA warm-up allocation ran out at 11.9 GiB while QFA fit in
  about 8 GiB), which is the KV-budget advantage in practice.

Graph mode was validated on the same setup by dropping `--enforce-eager`:

| Check | Result |
|---|---|
| Default `FULL_AND_PIECEWISE` | full decode graphs captured, 35/35 shapes |
| Capture time | 124 s |
| KV tokens at `--gpu-memory-utilization 0.10` | 88,576 |
| Output vs eager | identical |
| Dispatch coverage | 28/28 layers (emitted at capture time) |
| Errors | none |

Budget about 2 GiB extra for capture: at 13 GiB free, 0.10 started and 0.12
failed the free-memory check. The full procedure is in
[qfa_tnd_adaptation_guide.md](qfa_tnd_adaptation_guide.md).

## 8. Serving smoke test

```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-235b-a22b","messages":[{"role":"user","content":"hi"}],"max_tokens":32}'
```

## 9. Benchmarking

Measure TTFT, TPOT and throughput at several concurrency levels; sweep both KV
dtypes to quantify the concurrency gain:

```bash
vllm bench serve \
  --model qwen3-235b-a22b \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --dataset-name random --random-input-len 4096 --random-output-len 256 \
  --num-prompts 200 --max-concurrency 1,8,32,64
```

Record per configuration: output tokens/s, TTFT p50/p99, TPOT p50/p99, and the
largest concurrency that stays within your latency SLO.

## 9.5 Evaluation matrix

Run the three configurations below with identical prompts, seeds and sampling
parameters so that only the attention/KV format changes:

| # | Weights | KV | Attention | Expected trade-off |
|---|---|---|---|---|
| 1 | BF16 | BF16 | FIA (default) | Reference accuracy and latency |
| 2 | BF16 | BF16 | FA | Same numerical class as 1 (kernel-level parity; token logprobs can differ by ~1e-2); confirms the operator swap is free |
| 3 | BF16 | mxfp8 | QFA | ~2x concurrency, 25-38% faster prefill kernel, slightly slower single-token decode, ~5e-2 max error |

For each row record:

- output tokens/s at concurrency 1 / 8 / 32 / 64,
- TTFT p50/p99 and TPOT p50/p99,
- the largest concurrency that holds your latency SLO,
- the KV budget actually allocated (compare against section 4),
- task accuracy (section 10) with the same limit and few-shot settings.

Two caveats learned from the kernel-level measurements:

- QFA is only faster while the kernel has enough work. Single-token decode and
  small per-rank head counts are launch-bound and can be ~10% slower; judge
  end-to-end, not per-op.
- FA at the same shapes is numerically identical to FIA, so any accuracy
  difference in row 2 is a configuration error, not an operator difference.

## 10. Accuracy evaluation

Point evalscope at the OpenAI-compatible endpoint; clear dead proxies first, use a
large batch and streaming, and disable thinking for throughput-sensitive runs:

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
  evalscope eval --model qwen3-235b-a22b \
  --api-url http://127.0.0.1:8000/v1 --api-key EMPTY \
  --datasets gsm8k,math_500 --limit 200 --batch-size 32 --stream
```

Suggested order: run the BF16/FA baseline first, then BF16/mxfp8-KV, then MXFP8
weights. Keep the same prompts, seeds and sampling parameters across runs so the
only variable is the KV/weight format.

## 11. Acceptance checklist

- [ ] All shards match the ModelScope-reported sizes.
- [ ] `bench_c8_mxfp_qfa.py --preset qwen3-235b` reproduces the expected errors.
- [ ] `/v1/models` lists the served name; a 32-token chat completion returns.
- [ ] KV budget per the table above is met at the target context length.
- [ ] Accuracy delta between BF16 and mxfp8 KV is inside the agreed budget.
- [ ] No co-tenant workload shares the node during the measurement.
