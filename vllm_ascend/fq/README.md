# `vllm_ascend.fq` — version-decoupled fake-quant injection

Four layers, one config, three ways to reach the injection point.

```
config (spec)          who/what/where: axes, layouts, targets, excludes
  └─ adapters/         per-model facts: hook, module-name globs, host layouts, excludes
  └─ codecs.py         per-format math: decode/encode pairs for every host layout
  └─ dtypes/           per-target math: hifp4 / hifp8 / mxfp8 / int (fake-quant)
  └─ proxy.py          the only injector: decode -> QDQ -> encode, once per module
  └─ act.py            activation axis: QDQ on every forward (idempotent)
  └─ injection.py        route C: patch the model's after-load hook (FQ_SPEC)
  └─ trace.py          facts: weights/acts counts, by_axis, JSON dump
```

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

- the two live entry points agree numerically: the post-load carrier and the registered scheme
  (post-prepare) land on **bit-identical tensors** for the same target under the same explicit
  ``grid`` declaration (shared encoder functions; pinned by ``test_grid_wiring`` /
  ``test_grid_scheme_side``, and on rc2 hardware by the entry-by-entry matching traces of
  ``qwen36-27b-rc2-carrier-int4`` vs ``…-scheme-post-prepare-int4``). The historical
  plugin/runtime-hook routes were retired (D19); their bit-identity claim (< 1e-9 on Qwen3-8B)
  lives in the decision log, not here;
- `trace.weights == layers × axes` for the spec's axes, and activation points appear only after
  the first forward;
- asymmetric int8 (`weight_offset ≠ 0`) uses `int8_per_channel_asym`; the symmetric layout must
  refuse it rather than silently compute the wrong numbers.
