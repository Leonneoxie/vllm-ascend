"""Pin _STRICT_FORMAT_LAYOUTS membership (work-41 §十九 hardening).

The ND fallback in _write_back is legal for some layouts and silent corruption for
others; the strict set is the policy line. Membership is pinned here so both directions
of a wrong edit fail: adding mxfp8_in would risk the verified V4.1 fast20 20/20 route,
removing mxfp4_packed_in would re-open the 950 NZ_C0_16 silent-corruption door.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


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


def test_strict_set_membership_exact(proxy):
    assert proxy._STRICT_FORMAT_LAYOUTS == frozenset({"int8_per_channel_rt", "mxfp4_packed_in"})


def test_mxfp8_in_deliberately_not_strict(proxy):
    """V4.1 all-axes fast20 20/20 parity ran through the mxfp8_in fallback-capable path;
    tightening it without device evidence would break a verified route."""
    assert "mxfp8_in" not in proxy._STRICT_FORMAT_LAYOUTS


def test_checkpoint_2d_layout_not_strict(proxy):
    """Pre-process checkpoint layouts write plain ND tensors (no device format to preserve)."""
    assert "mxfp4_packed" not in proxy._STRICT_FORMAT_LAYOUTS
