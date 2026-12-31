"""grid declaration wiring (work-34 M2, carrier side): the grid is data, not a layout name.

Before M2 the re-encode grid was hard-coded by layout name (``int8_per_channel_rt`` ->
``encode_int8_runtime_on_grid``, checkpoint shapes -> fresh). These tests pin the new contract:

1. ``resolve_grid``: module_grids[name] -> grids[axis] -> None;
2. ``None`` keeps every layout's implicit default bit-exactly (zero-break migration);
3. an explicit declaration cross-switches both layouts (ckpt+on_grid, rt+fresh);
4. the M2 acceptance core: with the same explicit grid, the carrier executor lands on the
   very same codes/scale as the scheme-side reference math (``encode_int8_on_grid`` -
   the function host.py Int8Dynamic uses), bit for bit;
5. fail-fast: bf16 layout + grid declaration, fresh + nonzero offset, unknown grid value;
6. trace records the grid actually in effect.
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
        runtime=importlib.import_module("vllm_ascend.fq.injection"),
        proxy=importlib.import_module("vllm_ascend.fq.proxy"),
        codecs=importlib.import_module("vllm_ascend.fq.codecs"),
        trace=importlib.import_module("vllm_ascend.fq.trace"),
    )
    yield mods
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


class _QuarterCodec:
    """Deterministic target codec: round to the 0.25 grid."""

    is_identity = False

    def fake_quant(self, x):
        return (x * 4).round() / 4

    def describe(self):
        return "quarter"


def _int8_ckpt_module(out=4, inp=8, offset=None):
    torch.manual_seed(7)
    m = SimpleNamespace()
    m.weight = torch.nn.Parameter(torch.randint(-127, 128, (out, inp), dtype=torch.int8).to(torch.int8), requires_grad=False)
    m.weight_scale = torch.nn.Parameter(torch.rand(out, 1, dtype=torch.float32) * 0.02 + 0.005, requires_grad=False)
    if offset is not None:
        m.weight_offset = torch.nn.Parameter(offset, requires_grad=False)
    return m


def _int8_rt_module(out=4, inp=8):
    torch.manual_seed(7)
    m = SimpleNamespace()
    m.weight = torch.nn.Parameter(torch.randint(-127, 128, (inp, out), dtype=torch.int8).to(torch.int8), requires_grad=False)
    m.weight_scale = torch.nn.Parameter(torch.rand(out, dtype=torch.float32) * 0.02 + 0.005, requires_grad=False)
    return m


# ---- 1. resolve_grid precedence ---------------------------------------------
def test_resolve_grid_precedence(fq):
    spec = {"grids": {"mlp_down": "fresh"}, "module_grids": {"model.layers.0.mlp.down_proj": "on_grid"}}
    r = fq.runtime.resolve_grid
    assert r(spec, "mlp_down", "model.layers.0.mlp.down_proj") == "on_grid"
    assert r(spec, "mlp_down", "model.layers.9.mlp.down_proj") == "fresh"
    assert r(spec, "attn_q", "model.layers.0.self_attn.q_proj") is None
    assert r({}, "mlp_down", "x") is None


# ---- 2. undeclared default is bit-exact regression ---------------------------
def test_ckpt_default_stays_fresh(fq):
    m = _int8_ckpt_module()
    w, s = m.weight.detach().clone(), m.weight_scale.detach().clone()
    assert fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel", "l0.down") is True
    ref = fq.codecs.encode_int8_fresh(_QuarterCodec().fake_quant(fq.codecs.decode_int8_per_channel(w, s)))
    assert torch.equal(m.weight.detach(), ref[0])
    assert torch.equal(m.weight_scale.detach(), ref[1].reshape(s.shape).to(s.dtype))


def test_rt_default_stays_on_grid(fq):
    m = _int8_rt_module()
    w, s = m.weight.detach().clone(), m.weight_scale.detach().clone()
    assert fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel_rt", "l0.down") is True
    decoded = fq.codecs.decode_int8_per_channel_rt(w, s)
    target = _QuarterCodec().fake_quant(decoded.t().contiguous()).t().contiguous()
    ref = fq.codecs.encode_int8_runtime_on_grid(target, s)
    assert torch.equal(m.weight.detach(), ref[0])
    assert torch.equal(m.weight_scale.detach(), ref[1].reshape(s.shape).to(s.dtype))


# ---- 3+4. explicit declarations cross-switch, and land on the scheme-side math --
def test_ckpt_on_grid_matches_scheme_side_reference_bit_for_bit(fq):
    """M2 acceptance core: the carrier executor with grid=on_grid produces exactly what
    the scheme-side host profile math (encode_int8_on_grid) produces - one mechanism.
    """
    m = _int8_ckpt_module()
    w, s = m.weight.detach().clone(), m.weight_scale.detach().clone()
    ok = fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel", "l0.down", grid="on_grid")
    assert ok is True
    decoded = fq.codecs.decode_int8_per_channel(w, s)
    target = _QuarterCodec().fake_quant(decoded)
    ref = fq.codecs.encode_int8_on_grid(target, s, torch.zeros_like(s))
    assert torch.equal(m.weight.detach(), ref[0])
    assert torch.equal(m.weight_scale.detach(), ref[1].reshape(s.shape).to(s.dtype))
    # and it is NOT the fresh grid anymore (the declaration changed the numbers)
    fresh = fq.codecs.encode_int8_fresh(target)
    assert not torch.equal(m.weight.detach(), fresh[0]) or not torch.equal(m.weight_scale.detach(), fresh[1].reshape(s.shape).to(s.dtype))


def test_rt_fresh_cross_switch(fq):
    m = _int8_rt_module()
    w, s = m.weight.detach().clone(), m.weight_scale.detach().clone()
    assert fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel_rt", "l0.down", grid="fresh") is True
    decoded = fq.codecs.decode_int8_per_channel_rt(w, s)
    # fresh derives its scale per LOGICAL row: encode logically, transpose codes back
    ref = fq.codecs.encode_int8_fresh(_QuarterCodec().fake_quant(decoded.t().contiguous()))
    assert torch.equal(m.weight.detach(), ref[0].t().contiguous())
    assert torch.equal(m.weight_scale.detach(), ref[1].reshape(s.shape).to(s.dtype))


# ---- 5. fail-fast -------------------------------------------------------------
def test_bf16_layout_rejects_a_grid_declaration(fq):
    m = SimpleNamespace(weight=torch.nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16), requires_grad=False))
    with pytest.raises(ValueError, match="no int8 re-encode grid"):
        fq.proxy.inject_weight(m, _QuarterCodec(), "bf16", "l0.down", grid="on_grid")


def test_fresh_with_nonzero_offset_is_refused(fq):
    # the asym layout carries offset_params, so _check_offset does not fire first;
    # the grid-level refusal is what protects the zero point here.
    m = _int8_ckpt_module(offset=torch.tensor([[5.0], [0.0], [0.0], [0.0]]))
    with pytest.raises(ValueError, match="asymmetric zero point"):
        fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel_asym", "l0.down", grid="fresh")


def test_symmetric_layout_with_offset_still_hits_the_older_guard(fq):
    # regression pin: on a layout without offset_params the pre-existing _check_offset
    # guard fires before any grid logic (NotImplementedError), unchanged by M2.
    m = _int8_ckpt_module(offset=torch.tensor([[5.0], [0.0], [0.0], [0.0]]))
    with pytest.raises(NotImplementedError):
        fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel", "l0.down")


def test_unknown_grid_value_is_refused(fq):
    m = _int8_ckpt_module()
    with pytest.raises(ValueError, match="grid must be"):
        fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel", "l0.down", grid="hybrid")


def test_grid_on_a_non_int8_layout_is_refused(fq):
    # the grid encoders are int8-specific; declaring one for e.g. fp8_block32 would
    # silently misapply int8 math - refuse instead (M3 closure of an M2 edge).
    m = SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(4, 8).to(torch.float8_e4m3fn), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.rand(1, dtype=torch.float32), requires_grad=False),
    )
    with pytest.raises(ValueError, match="no int8 re-encode grid"):
        fq.proxy.inject_weight(m, _QuarterCodec(), "fp8_block32", "l0.down", grid="on_grid")


# ---- 6. trace records the effective grid --------------------------------------
def test_trace_records_the_effective_grid(fq):
    m = _int8_ckpt_module()
    fq.proxy.inject_weight(m, _QuarterCodec(), "int8_per_channel", "gridtrace.ckpt", grid="on_grid")
    m2 = _int8_rt_module()
    fq.proxy.inject_weight(m2, _QuarterCodec(), "int8_per_channel_rt", "gridtrace.rt")
    m3 = SimpleNamespace(weight=torch.nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16), requires_grad=False))
    fq.proxy.inject_weight(m3, _QuarterCodec(), "bf16", "gridtrace.bf16")
    assert fq.trace._RECORDS["gridtrace.ckpt"]["grid"] == "on_grid"
    assert fq.trace._RECORDS["gridtrace.rt"]["grid"] == "on_grid"   # rt implicit default
    assert fq.trace._RECORDS["gridtrace.bf16"]["grid"] is None      # no re-encode semantics
