"""grid declaration wiring, scheme side (work-34 M2 second half).

The scheme executor's int8 re-encode has always been on-grid (host calibration scale is
the kernel dequant contract). These tests pin:

1. ``hosts`` grid reaches LayerSpec through ``PipelineConfig.resolve``;
2. ``resolve_host_grid`` parallels ``resolve_host`` without touching its signature;
3. Int8DynamicHostProfile default encode is bit-exactly the on-grid reference (zero-break);
4. grid="fresh" switches to the same encode_int8_fresh math the carrier executor uses -
   the M2 acceptance: one declaration, one numeric semantics, both entry points;
5. fail-fast: fresh + nonzero offset, invalid grid value.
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
        pipeline=importlib.import_module("vllm_ascend.fq.pipeline"),
        host=importlib.import_module("vllm_ascend.fq.host"),
        codecs=importlib.import_module("vllm_ascend.fq.codecs"),
        axis=importlib.import_module("vllm_ascend.fq.quantizers.axis"),
    )
    yield mods
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


W = {"family": "int", "bits": 8}


def _cfg(pipeline, hosts_entry):
    return pipeline.parse_pipeline_config({
        "default": {"weight": {"family": "int", "bits": 4}},
        "hosts": [hosts_entry],
    })


# ---- 1+2. declaration reaches LayerSpec --------------------------------------
def test_hosts_grid_reaches_layer_spec(fq):
    cfg = _cfg(fq.pipeline, {"match": {"glob": "*down_proj*"}, "weight": W, "grid": "fresh"})
    assert cfg.resolve_host_grid("model.layers.0.mlp.down_proj", None) == "fresh"
    spec = cfg.resolve("model.layers.0.mlp.down_proj", None)
    assert spec is not None and spec.grid == "fresh"


def test_undeclared_grid_stays_none(fq):
    cfg = _cfg(fq.pipeline, {"match": {"glob": "*down_proj*"}, "weight": W})
    assert cfg.resolve_host_grid("model.layers.0.mlp.down_proj", None) is None
    spec = cfg.resolve("model.layers.0.mlp.down_proj", None)
    assert spec is not None and spec.grid is None


def test_more_specific_rule_wins(fq):
    cfg = fq.pipeline.parse_pipeline_config({
        "default": {"weight": {"family": "int", "bits": 4}},
        "hosts": [
            {"match": {"glob": "*mlp*"}, "weight": W, "grid": "on_grid"},
            {"match": {"glob": "*mlp.down_proj"}, "weight": W, "grid": "fresh"},
        ],
    })
    assert cfg.resolve_host_grid("model.layers.0.mlp.down_proj", None) == "fresh"
    assert cfg.resolve_host_grid("model.layers.0.mlp.gate_proj", None) == "on_grid"


# ---- 3+4. encode_weight grids --------------------------------------------------
def _int8_layer(out=4, inp=8, offset=None):
    torch.manual_seed(11)
    layer = SimpleNamespace()
    layer.weight = SimpleNamespace(data=torch.randint(-127, 128, (out, inp)).to(torch.int8))
    layer.weight_scale = SimpleNamespace(data=torch.rand(out, 1, dtype=torch.float32) * 0.02 + 0.005)
    if offset is not None:
        layer.weight_offset = SimpleNamespace(data=offset)
    return layer


def _profile(fq, grid=None):
    return fq.host.Int8DynamicHostProfile(base=object(), grid=grid)


def test_default_encode_is_bit_exactly_on_grid(fq):
    weight = torch.randn(4, 8) * 0.5
    layer = _int8_layer()
    host_scale = layer.weight_scale.data.clone()
    _profile(fq).encode_weight(layer, weight.clone())
    ref = fq.axis.encode_int8_channel_weights(weight, host_scale, torch.zeros(4, 1))
    assert torch.equal(layer.weight.data, ref[0].reshape(4, 8))
    assert torch.equal(layer.weight_scale.data, ref[1].to(host_scale.dtype).reshape(host_scale.shape))


def test_declared_fresh_switches_to_the_carrier_math(fq):
    """M2 acceptance (scheme half): grid=fresh lands on encode_int8_fresh - the very
    function the carrier executor uses for the same declaration."""
    weight = torch.randn(4, 8) * 0.5
    layer = _int8_layer()
    _profile(fq, grid="fresh").encode_weight(layer, weight.clone())
    ref = fq.codecs.encode_int8_fresh(weight)
    assert torch.equal(layer.weight.data, ref[0].reshape(4, 8))
    assert torch.equal(layer.weight_scale.data, ref[1].to(torch.float32).reshape(4, 1))


# ---- 5. fail-fast ----------------------------------------------------------------
def test_dynamic_host_has_no_offset_by_contract(fq):
    # W8A8 dynamic: the stored weight_offset is a symmetric placeholder, NOT part of the
    # decode contract (host.py pins this with kernel-signature / producer-doc / tree-grep
    # evidence). _offset_float returns zeros even when a nonzero offset is stored, so on
    # this host grid="fresh" cannot drop a real zero point - the encode branch stays
    # defensive. The fresh + nonzero-offset REFUSAL is pinned where offsets are real:
    # the carrier side, asym layout (test_grid_wiring.py).
    layer = _int8_layer(offset=torch.tensor([[5.0], [0.0], [0.0], [0.0]]))
    profile = _profile(fq, grid="fresh")
    off = profile._offset_float(layer)
    assert off is None or not bool(off.any()), "dynamic host must ignore the stored offset"
    profile.encode_weight(layer, torch.randn(4, 8))   # must not raise


@pytest.mark.parametrize("bad", ["hybrid", "", 3])
def test_invalid_grid_value_is_refused_at_construction(fq, bad):
    with pytest.raises(ValueError, match="grid must be"):
        _profile(fq, grid=bad)


def test_static_profile_accepts_the_grid_kwarg(fq):
    # regression pin: linear_scheme passes grid to Int8StaticHostProfile too; its own
    # __init__ must forward it (a TypeError here broke the agent-side dispatch test).
    profile = fq.host.Int8StaticHostProfile(base=object(), grid="on_grid")
    assert profile._grid == "on_grid"
    with pytest.raises(ValueError, match="grid must be"):
        fq.host.Int8StaticHostProfile(base=object(), grid="hybrid")
