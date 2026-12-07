"""Activation injection belongs at the operator boundary, once.

Two failure modes this file pins down:

1. wrapping a *model-level* module (an attention block, a norm) instead of the operator that
   consumes the activation double-counts as soon as a fused operator calls into it;
2. QDQ'ing the same tensor twice is not a small error — it quantises an already quantised value,
   which changes the very error the experiment is supposed to measure.

The reference behaviour — a fused kernel quantises activations inside the operator, once — is
emulated here without any kernel: elementwise QDQ at the entry of the operator, then the native
compute path runs untouched.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]  # repository root

sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "fq_act_under_test", str(ROOT / "vllm_ascend" / "fq" / "act.py"))
act = importlib.util.module_from_spec(_spec)
sys.modules["fq_act_under_test"] = act
_spec.loader.exec_module(act)


class _CountingCodec:
    """Records how many times it quantised, and by how much."""

    def __init__(self) -> None:
        self.calls = 0

    def fake_quant(self, tensor: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return tensor * 0.5

    def describe(self) -> str:
        return "half"


class _Linear(torch.nn.Module):
    def forward(self, x):
        return x


class AscendRowParallelLinear(torch.nn.Module):
    def forward(self, x):
        return x


class DeepseekV2Attention(torch.nn.Module):
    def forward(self, x):
        return x


def test_only_operator_classes_are_activation_boundaries():
    assert act.is_operator_module(_Linear())
    assert act.is_operator_module(AscendRowParallelLinear())
    assert act.is_operator_module(type("FusedMoE", (torch.nn.Module,), {})())
    assert not act.is_operator_module(DeepseekV2Attention())
    assert not act.is_operator_module(torch.nn.LayerNorm(4))


def test_wrapping_quantises_exactly_once_per_tensor():
    codec = _CountingCodec()
    module = _Linear()
    assert act.wrap_module(module, codec, "layers.0.q_proj", "attn_q")
    x = torch.ones(4)
    out = module(x)
    assert codec.calls == 1
    assert torch.allclose(out, torch.full((4,), 0.5))


def test_a_fused_operator_calling_the_same_operator_does_not_requantise():
    codec = _CountingCodec()
    module = _Linear()
    act.wrap_module(module, codec, "layers.0.q_proj", "attn_q")
    fused = AscendRowParallelLinear()
    act.wrap_module(fused, codec, "layers.0.q_proj", "attn_q")

    x = torch.ones(4)
    inner = module(x)          # 0.5
    outer = fused(inner)       # the same values, second boundary
    assert codec.calls == 1, "the tensor was already quantised at this boundary"
    assert torch.allclose(outer, torch.full((4,), 0.5))


def test_two_different_tensors_are_each_quantised():
    codec = _CountingCodec()
    module = _Linear()
    act.wrap_module(module, codec, "layers.0.q_proj", "attn_q")
    module(torch.ones(2))
    module(torch.ones(2))
    assert codec.calls == 2


def test_wrapping_is_idempotent():
    codec = _CountingCodec()
    module = _Linear()
    assert act.wrap_module(module, codec, "layers.0.q_proj", "attn_q") is True
    assert act.wrap_module(module, codec, "layers.0.q_proj", "attn_q") is False


def test_the_method_proxy_quantises_at_the_apply_boundary():
    codec = _CountingCodec()

    class NativeMethod:
        def __init__(self) -> None:
            self.seen = None

        def apply(self, layer, x, *args, **kwargs):
            self.seen = x
            return x

    native = NativeMethod()
    proxy = act.QDQMethodProxy(native, codec, "layers.1.o_proj", "attn_o")
    out = proxy.apply(_Linear(), torch.ones(3))
    assert codec.calls == 1
    assert torch.allclose(out, torch.full((3,), 0.5))
    assert native.seen is not None and torch.allclose(native.seen, out)


def test_the_proxy_passes_other_attributes_through():
    codec = _CountingCodec()

    class NativeMethod:
        flavour = "native"

        def apply(self, layer, x, *args, **kwargs):
            return x

    proxy = act.QDQMethodProxy(NativeMethod(), codec, "p", "attn_q")
    assert proxy.flavour == "native"


def test_non_tensor_first_argument_is_left_alone():
    codec = _CountingCodec()

    class NativeMethod:
        def apply(self, layer, x, *args, **kwargs):
            return x

    proxy = act.QDQMethodProxy(NativeMethod(), codec, "p", "attn_q")
    assert proxy.apply(_Linear(), None) is None
    assert codec.calls == 0
