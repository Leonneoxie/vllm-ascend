"""CPU regression for synthetic model injection, post-load layouts and timing."""
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch


@pytest.fixture(autouse=True)
def isolated_fq(monkeypatch):
    monkeypatch.delenv("FQ_TRACE", raising=False)
    monkeypatch.delenv("FQ_MAX_MODULES", raising=False)
    package = ModuleType("vllm_ascend")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "vllm_ascend")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    prefix = "vllm_ascend.fq"
    for key in list(sys.modules):
        if key == prefix or key.startswith(prefix + "."):
            monkeypatch.delitem(sys.modules, key)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        try:
            yield
        finally:
            for key in list(sys.modules):
                if key == prefix or key.startswith(prefix + "."):
                    del sys.modules[key]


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


def test_codecs() -> None:
    from vllm_ascend.fq.codecs import LAYOUTS

    x = (torch.randn(128, 256) * 0.02).to(torch.bfloat16)
    for name, (decode, encode, _w, _s, block) in LAYOUTS.items():
        if name in ("bf16", "int8_per_channel_asym"):
            continue  # identity / covered by their dedicated scenarios
        q, s = encode(x, block)
        back = decode(q, s, block)
        rel = float((back.float() - x.float()).norm() / x.float().norm())
        assert rel < 0.35, f"{name}: round-trip error too high ({rel})"


def _bf16_spec(model_type: str, archs: list[str], axes: list[str]) -> dict:
    return {
        "model_type": model_type,
        "architectures": archs,
        "runtime_layouts": {axis: "bf16" for axis in axes},
        "targets": {"default": {"family": "hifp", "bits": 4}},
        "exclude": ["*lm_head*", "*embed*"],
    }


def _scenario(name: str, model: torch.nn.Module, spec: dict, expect: int, *, bindings=None) -> None:
    from vllm_ascend.fq import trace
    from vllm_ascend.fq.injection import inject_model

    trace.reset()
    touched = inject_model(model, spec)
    stats = trace.summary()
    flagged = sum(1 for _n, m in model.named_modules() if getattr(m, "_fq_injected", False))
    assert touched == (bindings if bindings is not None else expect)
    assert stats["modules"] == expect, f"{name}: trace recorded {stats['modules']}"
    assert flagged == expect, f"{name}: {flagged} modules flagged"
    with pytest.raises(RuntimeError, match="no consumable point"):
        inject_model(model, spec)


def test_act() -> None:
    """Weight + activation injection: output must change, trace must follow forward calls."""
    from vllm_ascend.fq import trace
    from vllm_ascend.fq.injection import inject_model

    torch.manual_seed(0)
    model = _dense()
    x = torch.randn(4, 64, dtype=torch.float32)
    before = model.model.layers[0].mlp.gate_up_proj(x).clone()

    spec = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "runtime_layouts": {axis: "bf16" for axis in ("attn_q", "attn_o", "mlp_gate_up", "mlp_down")},
        "targets": {"default": {"family": "hifp", "bits": 4, "act": {"family": "mxfp", "bits": 8}}},
        "exclude": ["*lm_head*", "*embed*"],
    }
    trace.reset()
    bindings = inject_model(model, spec)
    stats = trace.summary()
    act_points = [key for key in stats["details"] if key.endswith("#act")]
    after = model.model.layers[0].mlp.gate_up_proj(x)
    assert bindings == 16  # Eight weights and eight pre-forward bindings.
    assert stats["modules"] == 8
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
    assert len(act_points) == 8, f"expected 8 act points, got {len(act_points)}"


def test_e8m0_bitcast() -> None:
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
    assert rel < 0.2, f"round-trip rel={rel:.3f} - the written triple does not decode to the target"



def test_staged_cap() -> None:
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


def test_adapter_vocabulary():
    from vllm_ascend.fq.injection import _axis_for
    from vllm_ascend.fq.adapters.builtin import BUILTIN_ADAPTERS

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
        assert _axis_for(adapter, module) == want


def test_models():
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
            "runtime_layouts": {axis: "bf16" for axis in ("attn_q", "attn_o", "moe_experts", "moe_shared")},
            "targets": {"default": {"family": "hifp", "bits": 4}},
            "exclude": ["*lm_head*", "*embed*"],
        },
        22, bindings=10,  # Per layer: two projections and three containers with three weights each.
    )


CASES = [
    ("layer.self_attn.wq_a", "attn_q", "mxfp8_in", (256, 128), (4, 128, 2)),
    ("layer.self_attn.wkv", "attn_kv", "mxfp8_in", (256, 64), (4, 64, 2)),
    ("layer.self_attn.wo_b", "attn_o", "mxfp8_in", (512, 256), (8, 256, 2)),
    ("layer.self_attn.wo_a", "attn_o", "mxfp8_in", (8, 256, 128), (8, 4, 128, 2)),
    ("layer.mlp.shared_experts.down_proj", "moe_shared", "mxfp8_in", (256, 128), (4, 128, 2)),
    # the old (wrong) assumption must be rejected, not silently reshaped:
    ("layer.self_attn.wq_a", "attn_q", "mxfp8", (256, 128), (4, 128, 2)),
]


class _Fake(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        if scale is not None:
            self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)


def _make(weight_shape, scale_shape) -> _Fake:
    weight = (torch.randn(*weight_shape) * 0.05).to(torch.float8_e4m3fn)
    scale = None
    if scale_shape is not None:
        scale = torch.randint(120, 128, scale_shape, dtype=torch.uint8)
    return _Fake(weight, scale)


@pytest.mark.parametrize("name,axis,layout,weight_shape,scale_shape", CASES)
def test_postload_grid(name, axis, layout, weight_shape, scale_shape):
    from vllm_ascend.fq.proxy import inject_weight

    module = _make(weight_shape, scale_shape)
    before = module.weight.detach().float().clone()
    scale = module.weight_scale.detach().clone()
    expected = layout == "mxfp8_in"
    assert inject_weight(module, _codec("hifp", 4), layout, name, axis) == expected
    assert torch.equal(before, module.weight.detach().float()) != expected
    assert torch.equal(scale, module.weight_scale) != expected


def test_timing():
    from vllm_ascend.fq import trace

    for i in range(2):
        trace.record_timing(f"layers.{i}.down", "mlp_down", "int8_per_channel", 1_000_000, 0.5, "cpu")
    trace.record_timing("layers.0.q", "attn_q", "bf16", 250_000, 1.0, "cpu")
    stats = trace.timing_summary()
    assert (stats["count"], stats["numel"], stats["seconds"], stats["elem_per_s"]) == (3, 2250000, 2, 1125000)
    assert stats["by_layout"]["int8_per_channel"]["count"] == 2
    assert stats["by_layout"]["int8_per_channel"]["elem_per_s"] == 2000000
    assert stats["by_layout"]["bf16"]["elem_per_s"] == 250000
    assert set(stats["by_axis"]) == {"mlp_down", "attn_q"}
    assert stats["by_path"]["cpu"]["count"] == 3


def test_checkpoint_probe(tmp_path, capsys):
    import json
    from vllm_ascend.fq.tools import probe_model, precheck_keys

    key = "model.layers.1.attn.wkv.weight"
    meta = {"shape": [8, 4], "dtype": "BF16"}
    tensors = {key: meta, "layers.10.w": meta, "otherlayers.1.w": meta}
    header = json.dumps(dict(tensors, __metadata__={"source": "test"})).encode()
    shard = tmp_path / "test.safetensors"
    shard.write_bytes(len(header).to_bytes(8, "little") + header)
    assert probe_model.layer_shapes(str(tmp_path), 1) == {key: meta}
    (tmp_path / "config.json").write_text("{}")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard.name)}))
    assert probe_model.main(["--model", str(tmp_path), "--layer", "1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {key: meta}
    assert probe_model.fingerprint(str(tmp_path))["dtype_histogram_sample"] == {"BF16": 3}
    index.write_text(json.dumps({"weight_map": {key: "../test.safetensors"}}))
    with pytest.raises(ValueError, match="missing index"):
        probe_model.layer_shapes(str(tmp_path), 1)
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError, match="header length"):
        precheck_keys.scan(str(tmp_path))
