"""CPU self-test: framework imports, codecs round-trip, injection across model families.

Runs in seconds and *must* run before any GPU serve: it catches broken relative
imports, unsupported layouts, adapter globs that miss the real module names
(vllm-ascend fuses ``q/k/v -> qkv_proj``) and host-layout decode/encode paths.

    python -m vllm_ascend.fq.tools.selftest
"""

from __future__ import annotations

import sys

import torch


def _dense() -> torch.nn.Module:
    """Qwen-style: fused ``qkv_proj`` / ``o_proj`` / ``gate_up_proj`` / ``down_proj``."""

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.qkv_proj = torch.nn.Linear(64, 192, bias=False)
            self.self_attn.o_proj = torch.nn.Linear(64, 64, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.gate_up_proj = torch.nn.Linear(64, 128, bias=False)
            self.mlp.down_proj = torch.nn.Linear(128, 64, bias=False)

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer()])
            self.lm_head = torch.nn.Linear(64, 32, bias=False)

    return Tiny()


def _mla() -> torch.nn.Module:
    """DeepSeek MLA-style names: ``wq_a`` / ``wkv`` / ``wo_b``."""

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.wq_a = torch.nn.Linear(64, 128, bias=False)
            self.self_attn.wkv = torch.nn.Linear(64, 96, bias=False)
            self.self_attn.wo_b = torch.nn.Linear(128, 64, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.gate_up_proj = torch.nn.Linear(64, 128, bias=False)
            self.mlp.down_proj = torch.nn.Linear(128, 64, bias=False)

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer()])

    return Tiny()


def _moe() -> torch.nn.Module:
    """Qwen-MoE-style: routed experts with per-expert ``gate_proj``/``up_proj``."""

    class Expert(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(64, 64, bias=False)
            self.up_proj = torch.nn.Linear(64, 64, bias=False)
            self.down_proj = torch.nn.Linear(64, 64, bias=False)

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.qkv_proj = torch.nn.Linear(64, 192, bias=False)
            self.self_attn.o_proj = torch.nn.Linear(64, 64, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.experts = torch.nn.ModuleList([Expert(), Expert()])
            self.mlp.shared_expert = Expert()

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer()])

    return Tiny()


def _codec(family: str, bits: int):
    from vllm_ascend.fq.dtypes import DTYPE_REGISTRY, register_dtypes

    register_dtypes()
    return DTYPE_REGISTRY.get(family)(bits=bits)


def _check_codecs() -> None:
    from vllm_ascend.fq.codecs import LAYOUTS

    x = (torch.randn(128, 256) * 0.02).to(torch.bfloat16)
    for name, (decode, encode, _w, _s, block) in LAYOUTS.items():
        if name in ("bf16", "int8_per_channel_asym"):
            continue  # identity / covered by their dedicated scenarios
        q, s = encode(x, block)
        back = decode(q, s, block)
        rel = float((back.float() - x.float()).norm() / x.float().norm())
        assert rel < 0.35, f"{name}: round-trip error too high ({rel})"
        print(f"  codec {name:18s} rel_err={rel:.5f}")


def _bf16_spec(model_type: str, archs: list[str], axes: list[str]) -> dict:
    return {
        "model_type": model_type,
        "architectures": archs,
        "layouts": {axis: "bf16" for axis in axes},
        "targets": {"default": {"family": "hifp", "bits": 4}},
        "exclude": ["*lm_head*", "*embed*"],
    }


def _scenario(name: str, model: torch.nn.Module, spec: dict, expect: int) -> int:
    from vllm_ascend.fq import trace
    from vllm_ascend.fq.injection import inject_model

    trace.reset()
    touched = inject_model(model, spec)
    stats = trace.summary()
    flagged = sum(1 for _n, m in model.named_modules() if getattr(m, "_fq_injected", False))
    again = inject_model(model, spec)
    print(
        f"  {name:10s} injected={touched:3d} expected={expect:3d} by_axis={stats['by_axis']} "
        f"flagged={flagged:3d} second_pass={again}"
    )
    assert touched == expect, f"{name}: expected {expect} modules, got {touched}"
    assert stats["modules"] == expect, f"{name}: trace recorded {stats['modules']}"
    assert flagged == expect, f"{name}: {flagged} modules flagged"
    assert again == 0, f"{name}: second pass must be a no-op, got {again}"
    return touched


def _scenario_act() -> None:
    """Weight + activation injection: output must change, wrapper must be idempotent."""
    from vllm_ascend.fq import trace
    from vllm_ascend.fq.injection import inject_model

    torch.manual_seed(0)
    model = _dense()
    x = torch.randn(4, 64, dtype=torch.float32)
    before = model.model.layers[0].mlp.gate_up_proj(x).clone()

    spec = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "layouts": {axis: "bf16" for axis in ("attn_q", "attn_o", "mlp_gate_up", "mlp_down")},
        "targets": {"default": {"family": "hifp", "bits": 4, "act": {"family": "mxfp", "bits": 8}}},
        "exclude": ["*lm_head*", "*embed*"],
    }
    trace.reset()
    weights = inject_model(model, spec)
    stats = trace.summary()
    act_points = [key for key in stats["details"] if key.endswith("#act")]
    after = model.model.layers[0].mlp.gate_up_proj(x)
    print(
        f"  act        weights={weights} act_points_declared={len(act_points)} "
        f"output_changed={not torch.equal(before, after)}"
    )
    assert weights == 8, f"expected 8 weight modules, got {weights}"
    assert len(act_points) == 0, "act trace must appear on first forward, not at load"
    assert not torch.equal(before, after), "activation injection did not change the output"
    # Every wrapped module records on its own forward; touch them all once.
    for name, module in model.named_modules():
        if getattr(module, "_fq_act_wrapped", False):
            weight = getattr(module, "weight", None)
            if weight is not None:
                module(torch.randn(2, weight.shape[1], dtype=torch.float32))
    stats2 = trace.summary()
    act_points = [key for key in stats2["details"] if key.endswith("#act")]
    print(f"             act_points_after_forward={len(act_points)} (expect 8)")
    assert len(act_points) == 8, f"expected 8 act points, got {len(act_points)}"
    again = inject_model(model, spec)
    assert again == 0, f"second pass must be a no-op, got {again}"


def _scenario_asym_int8() -> None:
    """Asymmetric int8 host: offset honoured by the asym codec, rejected by the symmetric one."""
    import torch

    from vllm_ascend.fq import trace
    from vllm_ascend.fq.proxy import inject_weight

    torch.manual_seed(0)
    weight = torch.randint(-127, 127, (64, 128), dtype=torch.int8)
    scale = (torch.rand(64, 1) * 0.01 + 0.001)
    offset = (torch.rand(64, 1) - 0.5) * 20.0  # deliberately non-zero
    offset_orig = offset.clone()  # injection mutates in place; keep a pristine copy

    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    module.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    module.weight_offset = torch.nn.Parameter(offset, requires_grad=False)

    from vllm_ascend.fq.codecs import decode_int8_asym

    before = decode_int8_asym(weight, scale, offset, 1)
    trace.reset()
    ok = inject_weight(module, _codec("hifp", 4), "int8_per_channel_asym", "layer.asym", "moe_experts")
    after = decode_int8_asym(module.weight.data, module.weight_scale.data, module.weight_offset.data, 1)
    rel = float((after.float() - before.float()).norm() / before.float().norm())
    assert ok, "asym int8 injection did not run"
    assert bool(module.weight_offset.data.abs().max() == 0), "asym re-encode should zero the offset"
    print(f"  asym-int8  injected=True rel_err={rel:.4f} offset_zeroed=True")

    # the symmetric layout must still refuse a non-zero offset
    module2 = torch.nn.Module()
    module2.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    module2.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    module2.weight_offset = torch.nn.Parameter(offset_orig.clone(), requires_grad=False)
    try:
        inject_weight(module2, _codec("hifp", 4), "int8_per_channel", "layer.sym", "moe_experts")
        raise AssertionError("symmetric layout must reject a non-zero offset")
    except NotImplementedError:
        print("  asym-int8  symmetric layout rejects non-zero offset (fail-fast OK)")



def _scenario_e8m0_bitcast() -> None:
    """E8M0 scales must be written as *bits*; a value cast silently zeroes them."""
    import torch

    from vllm_ascend.fq.codecs import decode_mxfp8_in
    from vllm_ascend.fq.proxy import inject_weight
    from vllm_ascend.fq.injection import _codec_for

    in_dim, out_dim, block = 256, 128, 32
    weight = (torch.randn(in_dim, out_dim) * 0.05).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 128, (in_dim // (2 * block), out_dim, 2), dtype=torch.uint8)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    module.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)

    codec = _codec_for({"targets": {"default": {"family": "hifp", "bits": 4}}}, "default")
    target = decode_mxfp8_in(weight, scale, block)
    ok = inject_weight(module, codec, "mxfp8_in", "layer.self_attn.wq_a", "attn_q")
    assert ok, "e8m0-bitcast: injection was skipped"

    new_scale = module.weight_scale.detach()
    assert new_scale.dtype == torch.uint8, f"scale dtype changed to {new_scale.dtype}"
    values = set(int(v) for v in new_scale.unique().tolist())
    assert not values <= {0, 1}, f"scale bytes look value-cast, unique={sorted(values)[:6]}"

    back = decode_mxfp8_in(module.weight.detach(), new_scale, block)
    rel = float((target.float() - back.float()).abs().mean() / target.float().abs().mean())
    assert rel < 0.2, f"round-trip rel={rel:.3f} — the written triple does not decode to the target"
    print(f"  e8m0-bitcast  rel={rel:.4f} unique_scales={len(values)} (bitcast, not value-cast)")



def _scenario_staged_cap() -> None:
    """``FQ_MAX_MODULES`` must gate injection via ``_limit_reached``."""
    import os

    from vllm_ascend.fq import proxy as proxy_mod

    proxy_mod._FQ_INJECTED_COUNT = 0
    os.environ["FQ_MAX_MODULES"] = "2"
    try:
        assert not proxy_mod._limit_reached(), "cap should not trigger before any injection"
        proxy_mod._FQ_INJECTED_COUNT = 1
        assert not proxy_mod._limit_reached(), "cap triggered one module too early"
        proxy_mod._FQ_INJECTED_COUNT = 2
        assert proxy_mod._limit_reached(), "cap did not trigger at the limit"
    finally:
        os.environ.pop("FQ_MAX_MODULES", None)
        proxy_mod._FQ_INJECTED_COUNT = 0
    print("  staged-cap  limit=2 honoured (0/1 pass, 2 blocked)")


def _check_adapter_vocabulary() -> int:
    """The adapter table is the single source of axis names; a gap here silently skips layers.

    A real 27B Qwen3.5 checkpoint left 301 modules unclassified because ``v_proj`` and the
    ``linear_attn.*`` projections were absent from this table - the derive step then refused
    (correctly), but nobody could inject those layers at all.
    """
    from vllm_ascend.fq.adapters import adapter_names
    from vllm_ascend.fq.adapters.builtin import BUILTIN_ADAPTERS

    failures = 0
    cases = [
        ("qwen_dense", "model.layers.0.self_attn.v_proj", "attn_kv"),
        ("qwen_dense", "model.layers.0.mlp.gate_proj", "mlp_gate_up"),
        ("qwen_dense", "model.layers.0.mlp.up_proj", "mlp_gate_up"),
        ("qwen_dense", "model.layers.0.linear_attn.in_proj_qkv", "linear_attn_qkv"),
        ("qwen_dense", "model.layers.0.linear_attn.in_proj_z", "linear_attn_z"),
        ("qwen_dense", "model.layers.0.linear_attn.in_proj_a", "linear_attn_a"),
        ("qwen_dense", "model.layers.0.linear_attn.in_proj_b", "linear_attn_b"),
        ("qwen_dense", "model.layers.0.linear_attn.out_proj", "linear_attn_o"),
        ("qwen_dense", "model.layers.0.self_attn.qkv_proj", "attn_q"),
        ("qwen_dense", "model.layers.0.mlp.down_proj", "mlp_down"),
    ]
    for adapter_name, module, want in cases:
        adapter = next(a for a in BUILTIN_ADAPTERS if a.name == adapter_name)
        got = None
        for axis, patterns in adapter.names.items():
            if any(pattern.strip("*") in module for pattern in patterns):
                got = axis
                break
        ok = got == want
        failures += 0 if ok else 1
        print(f"  {'OK  ' if ok else 'FAIL'} {adapter_name} {module:44s} -> {got} (want {want})")
    print(f"  adapters known: {sorted(adapter_names())}")
    return failures


def main() -> int:
    print("[1] framework import ... ok")
    print("[2] codec round-trips:")
    _check_codecs()
    print("[3] injection scenarios:")
    _scenario(
        "dense",
        _dense(),
        _bf16_spec("qwen3", ["Qwen3ForCausalLM"], ["attn_q", "attn_o", "mlp_gate_up", "mlp_down"]),
        8,
    )
    _scenario(
        "mla",
        _mla(),
        _bf16_spec(
            "deepseek_v2",
            ["DeepseekV2ForCausalLM"],
            ["attn_q", "attn_kv", "attn_o", "mlp_gate_up", "mlp_down"],
        ),
        10,
    )
    _scenario(
        "moe",
        _moe(),
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "layouts": {axis: "bf16" for axis in ("attn_q", "attn_o", "moe_experts", "moe_shared")},
            "targets": {"default": {"family": "hifp", "bits": 4}},
            "exclude": ["*lm_head*", "*embed*"],
        },
        22,
    )
    _scenario_act()
    _scenario_asym_int8()
    _scenario_e8m0_bitcast()
    _scenario_staged_cap()
    print("[4] adapter vocabulary:")
    if _check_adapter_vocabulary():
        print("SELFTEST FAILED: adapter vocabulary gaps")
        return 1
    print("SELFTEST OK")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
