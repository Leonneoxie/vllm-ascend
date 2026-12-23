"""W8A8 activation insert order: target QDQ runs *before* the native INT8 dynamic quantizer.

The C7 carrier is a format carrier (insert semantics): it injects target error in front of the
host's own quantizer/consumer; it does not replace the native kernel.  On a W8A8 host the
runtime activation therefore passes target QDQ first and the native per-token INT8 activation
quantization second.  These tests pin that order and make the resulting double quantization
explicit, so nobody mistakes it for a replace-mode measurement.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "fq_act_w8_order", str(ROOT / "vllm_ascend" / "fq" / "act.py"))
act = importlib.util.module_from_spec(_spec)
sys.modules["fq_act_w8_order"] = act
_spec.loader.exec_module(act)


class _TargetCodec:
    def __init__(self, quant):
        self.quant = quant
        self.calls = 0

    def fake_quant(self, tensor):
        self.calls += 1
        return self.quant(tensor)

    def describe(self):
        return "target"


class _NativeW8A8Linear(torch.nn.Module):
    """Stand-in for AscendRowParallelLinear.forward -> W8A8Dynamic.apply."""

    def __init__(self, native_quant):
        super().__init__()
        self.native_quant = native_quant
        self.events: list[str] = []
        self.seen_input = None

    def forward(self, x):
        self.events.append("native")
        self.seen_input = x
        return self.native_quant(x)


def _target_qdq(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x * 2.0) / 2.0


def _native_int8_qdq(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x * 4.0) / 4.0


def test_target_qdq_precedes_native_w8a8_activation_quantizer():
    module = _NativeW8A8Linear(_native_int8_qdq)
    codec = _TargetCodec(_target_qdq)
    assert act.wrap_module(module, codec, "layers.0.mlp.down_proj", "mlp_down") is True

    x = torch.tensor([0.3, 0.7, -0.4], dtype=torch.float32)
    out = module(x)

    assert module.events == ["native"]
    assert codec.calls == 1
    expected_input = _target_qdq(x)
    assert torch.equal(module.seen_input, expected_input)
    assert torch.equal(out, _native_int8_qdq(expected_input))


def test_insert_order_is_double_quantization_not_replace():
    # A value where round(target) then native quant differs from native-only quant.
    x = torch.tensor([0.3], dtype=torch.float32)
    target = _target_qdq(x)
    double = _native_int8_qdq(target)
    native_only = _native_int8_qdq(x)
    assert not torch.equal(double, native_only)
    assert torch.equal(double, torch.tensor([0.5]))
    assert torch.equal(native_only, torch.tensor([0.25]))


def test_identity_target_leaves_native_w8a8_quantization_unchanged():
    module = _NativeW8A8Linear(_native_int8_qdq)
    codec = _TargetCodec(lambda tensor: tensor)  # bits=16 passthrough identity
    act.wrap_module(module, codec, "layers.0.mlp.down_proj", "mlp_down")

    x = torch.tensor([0.3, 0.7, -0.4], dtype=torch.float32)
    out = module(x)
    assert codec.calls == 1
    assert torch.equal(out, _native_int8_qdq(x))
