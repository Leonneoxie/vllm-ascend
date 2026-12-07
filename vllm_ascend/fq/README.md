# `vllm_ascend.fq` — version-decoupled fake-quant injection

Four layers, one config, three ways to reach the injection point.

```
config (spec)          who/what/where: axes, layouts, targets, excludes
  └─ adapters/         per-model facts: hook, module-name globs, host layouts, excludes
  └─ codecs.py         per-format math: decode/encode pairs for every host layout
  └─ dtypes/           per-target math: hifp4 / hifp8 / mxfp8 / int (fake-quant)
  └─ proxy.py          the only injector: decode -> QDQ -> encode, once per module
  └─ act.py            activation axis: QDQ on every forward (idempotent)
  └─ runtime.py        route C: patch the model's after-load hook (FQ_SPEC)
  └─ trace.py          facts: weights/acts counts, by_axis, JSON dump
```

`vllm_ascend_fq/` (separate package) is route A: a `vllm.general_plugins` entry point
that registers `fake_quant_overlay`; route B is an overlay checkpoint whose
`config.json` declares that method.

## Add a model
1. `python -m vllm_ascend.fq.tools.probe_model --model <ckpt> --keys` (real key patterns);
2. dump `named_modules()` once; write the three tables (hook / names / layouts)
   into `adapters/builtin.py`;
3. `python -m vllm_ascend.fq.tools.verify --spec <spec> --model <ckpt>` → `problems: none`;
4. `python -m vllm_ascend.fq.tools.selftest` → all scenarios pass.

## Add a format
One entry in `codecs.LAYOUTS` (decode, encode, weight params, scale params, block)
plus a round-trip case in `selftest`. Never add a second injection convention.

## Measure
`FQ_TRACE=/path/trace.json vllm serve ...` then one gate request;
`trace.weights == layers × axes` is the pass criterion — "the service started"
never is.

## Tools (all runnable before spending GPU time)

| tool | what it answers | fails loudly when |
|---|---|---|
| `probe_model --fingerprint` | is this the official checkpoint or a re-export? dims / experts / MTP / dtype histogram / modelslim markers | — |
| `probe_model --keys` | what are the real key patterns in the checkpoint? | — |
| `verify --spec ... --keys` | does the adapter cover hook + layouts + real keys? | `problems` non-empty |
| `selftest` | codec round-trips + fake-model injection + act axis + asymmetric int8 | any assertion |
| `counterfactual capture/compare` | did the numbers actually change? (identity vs real target) | `mean |Δlogprob|` ≤ 1e-3 |
| `make_overlay_ckpt` | build route-B overlay (symlinked weights, rewritten config, keeps `fq_inner_method`) | source config unreadable |

## Two rules that cost real debugging time

1. **Two naming spaces.** Adapter globs are matched twice: against *checkpoint keys*
   (`verify --keys`) and against *runtime module prefixes* (`get_quant_method(prefix)`).
   They differ: V4.1 checkpoints say `layers.6.ffn.experts.0.w1.weight` while the runtime
   module is `language_model.model.layers.6.mlp.experts`. Cover both, and when nothing
   injects, walk `registered → adapter → gqm entry → wrap → trace.weights`.
2. **`inner=None` looks healthy.** A delegating overlay whose inner config failed to build
   makes every linear "unquantized": the service starts, KV is computed, nothing is quantized.
   Always check the mark for `inner <method> -> <NativeConfig>` before trusting a run.

## Invariants worth asserting in CI

- route A/B (plugin) and route C (runtime hook) produce **bit-identical logprobs** for the same
  target (measured < 1e-9 on Qwen3-8B);
- `trace.weights == layers × axes` for the spec's axes, and activation points appear only after
  the first forward;
- asymmetric int8 (`weight_offset ≠ 0`) uses `int8_per_channel_asym`; the symmetric layout must
  refuse it rather than silently compute the wrong numbers.
