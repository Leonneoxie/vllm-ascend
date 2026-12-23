"""Activation offline closure: the five assertions before any machine time.

Plan step 2 (work-36 / master plan): BF16 dense, eager-equivalent pure python, TP1, one
explicit Linear input point. Proves, offline:

1. only the selected operator modules are wrapped (axis-scoped, operators only);
2. the activation path never writes weights or scales;
3. disabled (no act target) is a full bit-exact passthrough; bits=16 passthrough likewise;
4. each fresh request quantises exactly once; nested boundaries do not re-quantise;
5. the native consumer receives exactly the target-format QDQ of its input.

Uses the real adapter/runtime/dtypes chain (qwen3 vocabulary, mxfp8 act codec) - only the
operator modules are fakes. No vllm import: the package roots are injected with empty
__init__ modules pointing at the real directories.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def act(monkeypatch):
    va = types.ModuleType("vllm_ascend")
    va.__path__ = [str(ROOT / "vllm_ascend")]
    pkg = types.ModuleType("vllm_ascend.fq")
    pkg.__path__ = [str(ROOT / "vllm_ascend" / "fq")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", va)
    monkeypatch.setitem(sys.modules, "vllm_ascend.fq", pkg)
    yield importlib.import_module("vllm_ascend.fq.act")
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


class FakeLinear(torch.nn.Module):
    """Operator-boundary stand-in: class name ends with Linear, real matmul consumer."""

    def __init__(self, out: int = 8, inp: int = 32):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(out, inp, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x):
        return x @ self.weight.t()


class AttentionBlock(torch.nn.Module):
    """Model-level module: must never be wrapped."""

    def forward(self, x):
        return x


def build_model():
    model = torch.nn.Module()
    layer = torch.nn.Module()
    attn = AttentionBlock()
    attn.q_proj = FakeLinear()
    mlp = torch.nn.Module()
    mlp.down_proj = FakeLinear()
    layer.self_attn = attn
    layer.mlp = mlp
    layer.input_layernorm = torch.nn.LayerNorm(32)
    model.layers = torch.nn.ModuleList([layer])
    return model


BASE = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
W = {"family": "hifp", "bits": 4}


def spec_with(act_target):
    targets = {"default": {"weight": W}, "mlp_down": {"weight": W}}
    if act_target is not None:
        targets["mlp_down"]["act"] = act_target
    return {**BASE, "targets": targets}


AXES = {"mlp_down": None, "attn_q": None}


# ---- 1. precise hit: only the selected operator module -----------------------
def test_only_the_selected_operator_module_is_wrapped(act):
    model = build_model()
    wrapped = act.wrap_model(model, spec_with({"family": "mxfp", "bits": 8}), AXES)
    assert wrapped == 1
    down = model.layers[0].mlp.down_proj
    q = model.layers[0].self_attn.q_proj
    norm = model.layers[0].input_layernorm
    assert getattr(down, "_fq_act_wrapped", False) is True
    assert not getattr(q, "_fq_act_wrapped", False), "axis without act target must stay native"
    assert not getattr(norm, "_fq_act_wrapped", False), "non-operator modules must never wrap"


# ---- 2. the activation path never touches weights ----------------------------
def test_activation_wrapper_never_writes_weights_or_scales(act):
    model = build_model()
    down = model.layers[0].mlp.down_proj
    act.wrap_model(model, spec_with({"family": "mxfp", "bits": 8}), AXES)
    before = down.weight.detach().clone()
    ptr = down.weight.data_ptr()
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    down(x)
    down(x)
    assert torch.equal(down.weight.detach(), before), "activation QDQ must not write weights"
    assert down.weight.data_ptr() == ptr, "weight storage must not be replaced"
    assert not getattr(down, "_fq_injected", False), "no weight-injection marker on act path"


# ---- 3. disabled = bit-exact passthrough --------------------------------------
def test_no_act_target_is_full_passthrough(act):
    model = build_model()
    assert act.wrap_model(model, spec_with(None), AXES) == 0
    down = model.layers[0].mlp.down_proj
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    assert torch.equal(down(x), x @ down.weight.t())


def test_bits16_act_target_is_bit_exact_passthrough(act):
    model = build_model()
    act.wrap_model(model, spec_with({"family": "mxfp", "bits": 16}), AXES)
    down = model.layers[0].mlp.down_proj
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    assert torch.equal(down(x), x @ down.weight.t()), "bits=16 must passthrough bit-exactly"


# ---- 4. exactly once per request, nested boundaries do not repeat --------------
def test_each_request_quantises_exactly_once(act):
    class Counting:
        def __init__(self):
            self.calls = 0
        def fake_quant(self, t):
            self.calls += 1
            return t
        def describe(self):
            return "count"

    codec = Counting()
    module = FakeLinear(out=8, inp=32)
    act.wrap_module(module, codec, "layers.0.mlp.down_proj", "mlp_down")
    for _ in range(3):                      # three "requests", fresh tensors
        module(torch.randn(2, 32, dtype=torch.bfloat16))
    assert codec.calls == 3, "exactly one QDQ per request at a single boundary"


def test_same_tensor_through_nested_boundaries_quantises_once(act):
    class Counting:
        def __init__(self):
            self.calls = 0
        def fake_quant(self, t):
            self.calls += 1
            return t
        def describe(self):
            return "count"

    class Identity(torch.nn.Module):        # passes the same tensor object through
        def forward(self, x):
            return x

    codec = Counting()
    inner = Identity()
    outer = Identity()
    act.wrap_module(inner, codec, "layers.0.mlp.down_proj", "mlp_down")
    act.wrap_module(outer, codec, "layers.0.mlp.down_proj", "mlp_down")
    outer(inner(torch.randn(2, 32, dtype=torch.bfloat16)))
    assert codec.calls == 1, "the same tensor object must not be re-quantised downstream"


def test_a_computed_output_is_requantised_at_the_next_boundary(act):
    # Semantics pin (not a bug): once an operator COMPUTES a new tensor, that tensor has
    # not been quantised at the next boundary, so the next boundary must quantise it.
    # _fq_act_done only guards the same tensor object flowing through untouched.
    class Counting:
        def __init__(self):
            self.calls = 0
        def fake_quant(self, t):
            self.calls += 1
            return t
        def describe(self):
            return "count"

    codec = Counting()
    inner = FakeLinear(out=8, inp=32)       # real matmul -> new tensor
    outer = FakeLinear(out=4, inp=8)
    act.wrap_module(inner, codec, "layers.0.mlp.down_proj", "mlp_down")
    act.wrap_module(outer, codec, "layers.0.mlp.down_proj", "mlp_down")
    outer(inner(torch.randn(2, 32, dtype=torch.bfloat16)))
    assert codec.calls == 2, "each computed tensor is quantised once at its own boundary"


# ---- 5. the native consumer receives exactly the target QDQ --------------------
def test_activation_codec_is_explicitly_activation_mode(act):
    runtime = importlib.import_module("vllm_ascend.fq.injection")
    codec = runtime._codec_for(spec_with({"family": "mxfp", "bits": 8}), "mlp_down", kind="act")
    assert codec.is_act is True


def test_activation_only_does_not_require_weight_layout(act):
    model = build_model()
    spec = {**BASE, "targets": {"mlp_down": {"act": {"family": "mxfp", "bits": 8}}}}
    assert act.wrap_model(model, spec, AXES) == 1


def test_consumer_receives_exact_target_qdq(act):
    runtime = importlib.import_module("vllm_ascend.fq.injection")
    model = build_model()
    spec = spec_with({"family": "mxfp", "bits": 8})
    act.wrap_model(model, spec, AXES)
    down = model.layers[0].mlp.down_proj
    reference = runtime._codec_for(spec, "mlp_down", kind="act")
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    out = down(x)
    expected = reference.fake_quant(x) @ down.weight.t()
    assert torch.equal(out, expected), "consumer must see exactly the target-format QDQ"
