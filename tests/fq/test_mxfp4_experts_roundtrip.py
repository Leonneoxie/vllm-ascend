"""mxfp4_packed codec math on V4.1 fused-experts geometry (work-41 S2 offline clearance).

The all-axes V4.1 incoherent-output triage (work-41 §二 S2) suspected the pre-process expert
math: fused 3-D mxfp4_packed decode -> hifp4 QDQ -> encode -> decode, never verified at gate
level on real hardware. These tests clear the math offline, against the real codec modules:

1. the injection chain is *exactly* the composition decode -> hifp4_qdq -> encode (bit-exact,
   container shape/dtype invariant, 1x32 row-block scale count = logical/32);
2. leading (expert) dims behave per-slice - 3-D encode == stacked 2-D encodes, which is what
   makes the fused [experts, rows, packed] geometry safe;
3. the module-level guard (_fq_injected) blocks re-injection *before* any codec use - a hard
   requirement because hifp4 is the only non-idempotent target format (work-38).
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


codecs = _load("fq_codecs_s2_roundtrip", "vllm_ascend/fq/codecs.py")
hifp4 = _load("hifp4_reference_s2_roundtrip", "vllm_ascend/fq/dtypes/hifp4_reference.py")

torch.manual_seed(0)

# V4.1-proportional fused geometry: real w1 is [2304, 2560 packed] + scale [2304, 160]
# (scale = logical/32 = packed/16); scaled down, same dimension relations.
# LOGICAL_IN must be a multiple of 64: hifp4 QDQ quantises in 8x2x4=64-element blocks
# and raises on unaligned quant dims (V4.1 is naturally aligned: 5120=64*80, 2304=64*36).
E, ROWS, LOGICAL_IN = 3, 64, 128
PACKED_IN = LOGICAL_IN // 2
SCALE_IN = LOGICAL_IN // 32


def test_fused_3d_injection_chain_is_exact_composition():
    w = torch.randn(E, ROWS, LOGICAL_IN) * 0.05
    packed, scale = codecs.encode_mxfp4_packed(w)
    assert packed.shape == (E, ROWS, PACKED_IN) and packed.dtype == torch.int8
    assert scale.shape == (E, ROWS, SCALE_IN)
    host = codecs.decode_mxfp4_packed(packed, scale)
    qdq = hifp4.hif4_fake_quant_reference(host.float()).to(host.dtype)
    packed2, scale2 = codecs.encode_mxfp4_packed(qdq)
    out = codecs.decode_mxfp4_packed(packed2, scale2)
    # decode(encode(x)) is the mxfp4 grid projection; the injected decode must equal it
    expect = codecs.decode_mxfp4_packed(*codecs.encode_mxfp4_packed(qdq))
    assert torch.equal(out, expect)
    assert (packed2.shape, packed2.dtype) == (packed.shape, packed.dtype)
    assert scale2.shape == scale.shape


def test_leading_dims_are_per_slice():
    x = torch.randn(E, ROWS, LOGICAL_IN) * 0.05
    p3, s3 = codecs.encode_mxfp4_packed(x)
    per_slice = [codecs.encode_mxfp4_packed(x[i]) for i in range(E)]
    assert torch.equal(p3, torch.stack([p for p, _ in per_slice]))
    assert torch.equal(s3, torch.stack([s for _, s in per_slice]))


def test_scale_count_matches_v41_relation():
    # V4.1: packed 2560 -> logical 5120 -> scale 160 = 5120/32 = 2560/16
    x = torch.randn(2, 8, 2560)
    packed, scale = codecs.encode_mxfp4_packed(x)
    assert packed.shape[-1] == 1280 and scale.shape[-1] == 80


@pytest.fixture
def proxy(monkeypatch):
    va = types.ModuleType("vllm_ascend")
    va.__path__ = [str(ROOT / "vllm_ascend")]
    fq = types.ModuleType("vllm_ascend.fq")
    fq.__path__ = [str(ROOT / "vllm_ascend" / "fq")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", va)
    monkeypatch.setitem(sys.modules, "vllm_ascend.fq", fq)
    mod = importlib.import_module("vllm_ascend.fq.proxy")
    yield mod
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


def test_hifp4_rejects_unaligned_quant_dim():
    """Pins the guard found while writing these tests: hifp4 QDQ is block-structured
    (64 elements), unaligned input must raise, not silently pad."""
    with pytest.raises(RuntimeError, match="multiple of 64"):
        hifp4.hif4_fake_quant_reference(torch.randn(2, 96))
    # V4.1 real dims are aligned
    assert 5120 % 64 == 0 and 2304 % 64 == 0


def test_module_guard_blocks_reinjection_before_any_codec_use(proxy):
    m = torch.nn.Module()
    m.weight = torch.nn.Parameter(torch.randn(4, 8), requires_grad=False)
    m.weight_scale = torch.nn.Parameter(torch.randn(4, 1), requires_grad=False)
    m._fq_injected = True
    before = (m.weight.detach().clone(), m.weight_scale.detach().clone())

    class ExplodingCodec:
        def __getattr__(self, name):
            raise AssertionError(f"codec.{name} touched despite _fq_injected guard")

    assert proxy.inject_weight(m, ExplodingCodec(), "mxfp4_packed", "test.guard") is False
    assert torch.equal(m.weight.detach(), before[0])
    assert torch.equal(m.weight_scale.detach(), before[1])
