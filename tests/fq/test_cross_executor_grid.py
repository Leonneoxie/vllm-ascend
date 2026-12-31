"""Cross-executor grid semantics: pin the DECLARED fresh/on-grid divergence (work-29 T1-T6).

Migrated from the agent-side skill repo (tests/test_cross_executor_grid.py) per work-34 M2:
the contract lives with the implementation. The agent-side original was removed in the
same change so there is exactly one copy to maintain.


The two weight executors are a deliberate split (strategy D8 v2 / D19):

* registered scheme   -> ``HostProfile`` + ``AxisQuantizer``, int8 re-encode = ``encode_int8_on_grid``
  (reuse the host calibration grid; the Ascend kernel dequantises ``(code - offset) * scale``);
* host-inline         -> ``api.inject_weights`` -> ``proxy.inject_weight``, int8 re-encode =
  ``encode_int8_fresh`` (new symmetric grid ``amax/127``; asymmetric checkpoints are refused
  up front by ``proxy._check_offset``).

These tests do NOT assert the two agree -- they assert the divergence is declared, bounded,
and stable, so neither implementation can drift silently. After the S5 acceptance section was
removed (e61fb8c) nothing else covered this. CPU-only, zero device time.

Deliberately exercises ``codecs``/``proxy``/``quantizers`` directly (not ``host.py`` profiles)
so the contract stays testable while the MoE host work is in flight.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

FQ_SOURCE = Path(__file__).resolve().parents[2] / "vllm_ascend" / "fq"


@pytest.fixture
def load_fq(monkeypatch):
    root = "_test_xgrid_fq"
    package = ModuleType(root)
    package.__path__ = [str(FQ_SOURCE)]
    monkeypatch.setitem(sys.modules, root, package)

    def load(name: str):
        return importlib.import_module(f"{root}.{name}")

    yield load
    for key in tuple(sys.modules):
        if key.startswith(root):
            sys.modules.pop(key, None)


X = torch.tensor([[0.10, -0.50, 0.25, 1.00],
                  [2.00, -1.00, 0.00, 0.50]], dtype=torch.float32)


# -- T2: fresh grid semantics -------------------------------------------------
def test_encode_int8_fresh_grid_is_amax_over_127(load_fq):
    codecs = load_fq("codecs")
    codes, scale = codecs.encode_int8_fresh(X)
    amax = X.abs().amax(dim=-1)
    assert torch.allclose(scale, amax / 127.0, rtol=0, atol=1e-6)
    assert codes.dtype == torch.int8
    assert int(codes.min()) >= -127 and int(codes.max()) <= 127
    # round trip approximates the source within one grid step per row
    deq = codes.float() * scale.reshape(-1, 1)
    assert (deq - X).abs().max().item() <= (amax / 127.0).max().item() + 1e-6


# -- T3: on-grid semantics ----------------------------------------------------
def test_encode_int8_on_grid_reuses_host_scale_when_it_fits(load_fq):
    codecs = load_fq("codecs")
    host_scale = torch.tensor([[0.01], [0.005]], dtype=torch.float32)
    offset = torch.zeros(2, 1, dtype=torch.float32)  # (out,1): the shape host.py passes
    codes, scale = codecs.encode_int8_on_grid(X, host_scale, offset)
    # row 0 fits (+-127*0.01 = +-1.27 covers [-0.5, 1.0]) -> grid reused, codes exact
    assert scale[0].item() == pytest.approx(0.01, rel=1e-6)
    assert codes[0].tolist() == [10, -50, 25, 100]
    # row 1 does not fit (2.0 > 127*0.005) -> widened to exactly what is required
    assert scale[1].item() == pytest.approx(2.0 / 127.0, rel=1e-3)
    assert int(codes.min()) >= -128 and int(codes.max()) <= 127


def test_encode_int8_on_grid_offset_shifts_the_window(load_fq):
    codecs = load_fq("codecs")
    host_scale = torch.tensor([[0.01], [0.01]], dtype=torch.float32)
    offset = torch.tensor([[5.0], [0.0]])
    codes, scale = codecs.encode_int8_on_grid(X, host_scale, offset)
    # row 0 still fits the SHIFTED window: +122*0.01=1.22 >= 1.0, -133*0.01=-1.33 <= -0.5
    assert scale[0].item() == pytest.approx(0.01, rel=1e-6)
    assert codes[0].tolist() == [15, -45, 30, 105]  # round(w/s) + offset
    # kernel-effective decode must reconstruct the source: (code - offset) * scale
    deq = (codes[0].float() - offset[0].item()) * scale[0]
    assert torch.allclose(deq, X[0], atol=0.0051)


# -- T4: the divergence is declared, bounded and stable ------------------------
def test_fresh_and_on_grid_diverge_in_a_bounded_way(load_fq):
    codecs = load_fq("codecs")
    host_scale = torch.tensor([[0.02], [0.02]], dtype=torch.float32)  # fits both rows
    offset = torch.zeros(2, 1)
    q_f, s_f = codecs.encode_int8_fresh(X)
    q_g, s_g = codecs.encode_int8_on_grid(X, host_scale, offset)
    deq_f = q_f.float() * s_f.reshape(-1, 1)
    deq_g = (q_g.float() - offset.reshape(-1, 1)) * s_g.reshape(-1, 1)
    # 1) they really differ (on-grid keeps the host grid; fresh re-derives it)
    assert not torch.allclose(deq_f, deq_g), "grid semantics collapsed into one another"
    # 2) on-grid output lives on the host grid for fitting channels
    ratios = deq_g / 0.02
    assert torch.allclose(ratios, ratios.round(), atol=1e-3)
    # 3) bounded: both approximate X, so their difference stays within ~2 grid steps
    rel = (deq_f - deq_g).abs().mean() / X.abs().mean()
    assert rel < 0.10, f"cross-executor divergence out of band: {rel:.4f}"


# -- T6: sensitivity -- a silent swap/merge of the two encoders must fail ------
def test_the_two_encoders_are_not_interchangeable(load_fq):
    codecs = load_fq("codecs")
    host_scale = torch.full((2, 1), 0.02)
    offset = torch.zeros(2, 1)
    _, s_f = codecs.encode_int8_fresh(X)
    _, s_g = codecs.encode_int8_on_grid(X, host_scale, offset)
    assert not torch.allclose(s_f, s_g), "fresh must re-derive the grid, on-grid must reuse it"


# -- T1: bf16 host -- both executor cores are bit-identical --------------------
def test_bf16_host_both_executor_paths_are_bit_identical(load_fq):
    pipeline = load_fq("pipeline")
    spec = load_fq("spec")
    axis_mod = load_fq("quantizers.axis")
    proxy = load_fq("proxy")
    codec = pipeline.build_codec(spec.CodecSpec(family="mxfp", bits=8), is_act=False)
    x = torch.randn(8, 32, dtype=torch.bfloat16)

    # scheme-side semantics: identity decode -> AxisQuantizer -> identity encode
    quantizer = axis_mod.AxisQuantizer(codec, transforms=(), params={})
    expected = quantizer(x.clone(), is_weight=True)

    # inline-side: inject_weight on a bf16 layout (no scale params -> direct QDQ path)
    module = SimpleNamespace(weight=torch.nn.Parameter(x.clone(), requires_grad=False))
    assert proxy.inject_weight(module, codec, "bf16", "t.bf16") is True
    assert torch.equal(module.weight.data.to(expected.dtype), expected.to(module.weight.data.dtype))


def test_runtime_carrier_matches_logical_on_grid_reference(load_fq, monkeypatch):
    codecs = load_fq("codecs")
    proxy = load_fq("proxy")
    pipeline = load_fq("pipeline")
    spec = load_fq("spec")
    axis_mod = load_fq("quantizers.axis")
    codec = pipeline.build_codec(spec.CodecSpec(family="int", bits=4), is_act=False)
    quantizer = axis_mod.AxisQuantizer(codec, transforms=(), params={})
    codes = torch.tensor([[127, -29, 41, -17], [-128, 19, 83, 31]], dtype=torch.int8)
    scale = torch.tensor([0.015625, 0.03125], dtype=torch.bfloat16)
    logical = codes.float() * scale.float()[:, None]
    target = quantizer(logical, is_weight=True)
    expected, expected_scale = codecs.encode_int8_on_grid(
        target, scale.float()[:, None], torch.zeros(2, 1)
    )
    module = SimpleNamespace(
        weight=torch.nn.Parameter(codes.t().contiguous(), requires_grad=False),
        weight_scale=torch.nn.Parameter(scale.clone(), requires_grad=False),
        weight_scale_fp32=scale.float(),
    )
    monkeypatch.delenv("FQ_MAX_MODULES", raising=False)
    monkeypatch.delenv("FQ_SHAPES_ONLY", raising=False)
    assert proxy.inject_weight(module, codec, "int8_per_channel_rt", "t.int8")
    assert not torch.equal(module.weight, codes.t())
    assert torch.equal(module.weight, expected.t())
    assert torch.equal(module.weight_scale, expected_scale.flatten().to(scale.dtype))
    assert torch.equal(module.weight_scale_fp32, module.weight_scale.float())


# -- T5: asym guard welded to the fresh encoder --------------------------------
def test_fresh_path_refuses_asymmetric_checkpoints(load_fq):
    proxy = load_fq("proxy")
    nonzero = SimpleNamespace(weight_offset=torch.tensor([1.0, 0.0]))
    with pytest.raises(NotImplementedError):
        proxy._check_offset(nonzero, "t.asym")
    zeros = SimpleNamespace(weight_offset=torch.zeros(2))
    proxy._check_offset(zeros, "t.sym")  # all-zero offset is symmetric: no raise
    none = SimpleNamespace()
    proxy._check_offset(none, "t.none")  # no offset param at all: no raise
