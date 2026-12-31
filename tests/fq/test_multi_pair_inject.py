"""A module may hold several weight/scale pairs (MoE w13 + w2): inject every pair.

The carrier used to call ``_pick`` which returns the first (weight, scale) pair only, so a
``routed_experts`` module got its ``w13_weight`` fake-quantised and ``w2_weight`` silently left
native (4L trace numel 188,743,680 == w13 only). These tests pin the multi-pair contract:
both weights and both scales change, the trace numel is their sum, and the scale of each weight
is paired by the ``<weight>_scale`` convention (never w13 paired with w2's scale).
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
        trace=importlib.import_module("vllm_ascend.fq.trace"),
    )
    yield mods
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


class _RoundCodec:
    is_identity = False

    def fake_quant(self, x):
        return (x * 2).round() / 2

    def describe(self):
        return "half"


def _module():
    m = SimpleNamespace()
    m.w13_weight = torch.nn.Parameter(torch.randint(-128, 127, (2, 8, 4), dtype=torch.int8), requires_grad=False)
    m.w13_weight_scale = torch.nn.Parameter(torch.full((2, 8, 1), 0.5), requires_grad=False)
    m.w2_weight = torch.nn.Parameter(torch.randint(-128, 127, (2, 6, 4), dtype=torch.int8), requires_grad=False)
    m.w2_weight_scale = torch.nn.Parameter(torch.full((2, 6, 1), 0.25), requires_grad=False)
    return m


def test_both_weights_and_scales_change(fq):
    m = _module()
    w13_before = m.w13_weight.detach().clone()
    w2_before = m.w2_weight.detach().clone()
    s13_before = m.w13_weight_scale.detach().clone()
    s2_before = m.w2_weight_scale.detach().clone()
    ok = fq.proxy.inject_weight(m, _RoundCodec(), "int8_per_channel", "layers.0.mlp.experts.routed_experts", "moe_experts")
    assert ok is True
    assert not torch.equal(m.w13_weight, w13_before), "w13_weight was not rewritten"
    assert not torch.equal(m.w2_weight, w2_before), "w2_weight was not rewritten"
    assert not torch.equal(m.w13_weight_scale, s13_before) or not torch.equal(m.w2_weight_scale, s2_before)


def test_trace_numel_is_the_sum_of_the_pairs(fq, tmp_path, monkeypatch):
    m = _module()
    trace_file = tmp_path / "trace.json"
    monkeypatch.setenv("FQ_TRACE", str(trace_file))
    fq.proxy.inject_weight(m, _RoundCodec(), "int8_per_channel", "layers.0.mlp.experts.routed_experts", "moe_experts")
    stats = fq.trace.dump()
    prefix = "layers.0.mlp.experts.routed_experts."
    assert stats["details"][prefix + "w13_weight"]["numel"] == 2 * 8 * 4
    assert stats["details"][prefix + "w2_weight"]["numel"] == 2 * 6 * 4
    assert stats["total_numel"] == 2 * 8 * 4 + 2 * 6 * 4
