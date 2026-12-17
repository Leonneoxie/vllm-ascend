"""Replace semantics on a W8A8_DYNAMIC checkpoint (dense linear host).

Insert keeps the native INT8 dynamic quantiser/kernel and stacks the target QDQ before
it.  Replace decodes the stored INT8 weight once, applies the target weight QDQ and
computes ``F.linear`` on the bf16 result; activations receive the target QDQ once and
the native INT8 quantiser/matmul is not called.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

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
        pipeline=importlib.import_module("vllm_ascend.fq.pipeline"),
        host=importlib.import_module("vllm_ascend.fq.host"),
    )
    yield mods
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


class _Base:
    def __init__(self):
        self.prepared = 0
        self.applied = 0

    def process_weights_after_loading(self, layer):
        self.prepared += 1

    def apply(self, layer, x, bias=None):
        self.applied += 1
        return "native"


def _layer():
    return SimpleNamespace(
        weight=torch.tensor([[2, -3], [4, 5]], dtype=torch.int8),
        weight_scale=torch.tensor([[0.5], [0.25]], dtype=torch.float32),
    )


def test_replace_profile_decodes_int8_to_bf16_and_does_not_write_back(fq):
    profile = fq.host.Int8ReplaceHostProfile(base=_Base())
    assert profile.name == "int8_replace" and profile.is_identity is False
    layer = _layer()
    decoded = profile.decode_weight(layer)
    assert decoded.dtype == torch.bfloat16
    torch.testing.assert_close(
        decoded.float(), torch.tensor([[1.0, -1.5], [1.0, 1.25]])
    )

    target = torch.tensor([[1.0, -2.0], [0.5, 1.5]], dtype=torch.bfloat16)
    original_scale = layer.weight_scale.clone()
    profile.encode_weight(layer, target)
    assert isinstance(layer.weight, torch.nn.Parameter)
    assert layer.weight.dtype == torch.bfloat16
    assert torch.equal(layer.weight, target)
    assert not hasattr(layer, "_fq_replace_weight"), "replace must not shadow the stored parameter"
    assert torch.equal(layer.weight_scale, original_scale), "replace must not rewrite host scales"


def test_replace_apply_uses_bf16_linear_and_never_calls_the_native_kernel(fq):
    base = _Base()
    profile = fq.host.Int8ReplaceHostProfile(base=base)
    layer = _layer()
    target = torch.tensor([[1.0, -2.0], [0.5, 1.5]], dtype=torch.bfloat16)
    profile.encode_weight(layer, target)
    x = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    bias = torch.tensor([0.25, -0.5], dtype=torch.bfloat16)
    out = profile.apply(layer, x, bias)
    expected = F.linear(x, target, bias)
    assert torch.equal(out, expected)
    assert base.applied == 0

    # A layer without a replace weight keeps the native path (host-only layer).
    native_layer = _layer()
    assert profile.apply(native_layer, x, bias) == "native"
    assert base.applied == 1


def test_replace_profile_prepares_the_native_layout_once(fq):
    base = _Base()
    profile = fq.host.Int8ReplaceHostProfile(base=base)
    # An untouched INT8 layer still uses the native preparation once (host-only path).
    native_layer = _layer()
    profile.prepare_weights_after_loading(native_layer, None)
    profile.prepare_weights_after_loading(native_layer, None)
    assert base.prepared == 1

    # A replaced layer holds bf16 weights and must skip native INT8 preparation.
    replaced = _layer()
    profile.encode_weight(replaced, torch.ones(2, 2, dtype=torch.bfloat16))
    profile.prepare_weights_after_loading(replaced, None)
    assert base.prepared == 1


def test_pipeline_accepts_int8_replace_host(fq):
    cfg = fq.pipeline.parse_pipeline_config({
        "host": "int8_replace",
        "rules": [{
            "match": {"glob": "*.mlp.down_proj"},
            "weight": {"family": "int", "bits": 4},
            "act": {"family": "mxfp", "bits": 8},
        }],
    })
    assert cfg.host == "int8_replace"
    spec = cfg.resolve("language_model.model.layers.0.mlp.down_proj", None)
    assert spec is not None
    assert (spec.weight.family, spec.weight.bits) == ("int", 4)
    assert (spec.act.family, spec.act.bits) == ("mxfp", 8)
    assert cfg.resolve("language_model.model.layers.0.mlp.down_proj.x", None) is None
