"""mxfp8_in hosts store the E8M0 scale as ``uint8`` *bytes*.

``encode_e8m0`` returns a ``float8_e8m0fnu`` tensor when torch has that dtype; assigning
``new_scale.to(torch.uint8)`` numerically turns 2**e into 0/1/2/4... (2**-7 -> 0), i.e. it
silently zeroes the scale.  That broke the V4.1 attn/shared mxfp8_in carrier injection
(gate 0/4 gibberish).  The write-back has to view the bytes, never cast them numerically.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def fq(monkeypatch):
    va = types.ModuleType("vllm_ascend")
    va.__path__ = [str(ROOT / "vllm_ascend")]
    pkg = types.ModuleType("vllm_ascend.fq")
    pkg.__path__ = [str(ROOT / "vllm_ascend" / "fq")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", va)
    monkeypatch.setitem(sys.modules, "vllm_ascend.fq", pkg)
    mods = SimpleNamespace(
        proxy=importlib.import_module("vllm_ascend.fq.proxy"),
        codecs=importlib.import_module("vllm_ascend.fq.codecs"),
    )
    yield mods
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


class _PassCodec:
    """No-op target QDQ: the test is about the scale bytes surviving the write-back."""

    is_identity = False

    def fake_quant(self, x):
        return x

    def describe(self):
        return "pass"


def _mxfp8_module(in_dim=64, out_dim=8):
    torch.manual_seed(3)
    groups = in_dim // 64
    m = SimpleNamespace()
    m.weight = torch.nn.Parameter((torch.randn(in_dim, out_dim) * 0.05).to(torch.float8_e4m3fn), requires_grad=False)
    # e8m0 byte 127 == 2**0 == 1.0: the runtime form produced by npu_dynamic_mx_quant.
    m.weight_scale = torch.nn.Parameter(
        torch.full((groups, out_dim, 2), 127, dtype=torch.uint8), requires_grad=False)
    return m


def test_mxfp8_in_uint8_scale_survives_writeback(fq):
    m = _mxfp8_module()
    w0, s0 = m.weight.detach().clone(), m.weight_scale.detach().clone()
    assert fq.proxy.inject_weight(m, _PassCodec(), "mxfp8_in", "t.wq", "attn_q") is True
    assert m.weight_scale.dtype == torch.uint8
    back = fq.codecs.decode_mxfp8_in(m.weight.detach(), m.weight_scale.detach())
    orig = fq.codecs.decode_mxfp8_in(w0, s0)
    # The pre-fix numeric cast stored 0 bytes -> every weight came back ~1e-37 (all zero).
    assert float(back.float().abs().mean()) > 0.5 * float(orig.float().abs().mean())
    exp_w, exp_s = fq.codecs.encode_mxfp8_in(orig.bfloat16())
    assert torch.equal(m.weight_scale.detach(),
                       exp_s.reshape(m.weight_scale.shape).contiguous().view(torch.uint8))
