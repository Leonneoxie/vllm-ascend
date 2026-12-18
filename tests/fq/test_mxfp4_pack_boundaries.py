"""``pack_fp4`` must stay bit-identical to the 16-way LUT ``argmin`` it replaced.

The fast path decides the nearest E2M1 code from midpoint thresholds instead of materialising
``values[..., None] - MXFP4_LUT`` (16x the tensor; it dominated ``encode_mxfp4_packed`` on MoE
weights). Ties and signed zero are where a shortcut usually diverges from ``argmin``, which
returns the first minimum: ``0.25`` -> code 0, ``2.5`` -> code 4 (+2.0), ``-0.25`` -> code 0,
``-0.75`` -> code 9 (-0.5).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "fq_codecs_pack_under_test", str(ROOT / "vllm_ascend" / "fq" / "codecs.py"))
codecs = importlib.util.module_from_spec(_spec)
sys.modules["fq_codecs_pack_under_test"] = codecs
_spec.loader.exec_module(codecs)


def _lut_argmin(values: torch.Tensor) -> torch.Tensor:
    lut = codecs.MXFP4_LUT.to(torch.float32)
    codes = (values.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    pairs = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8).view(torch.int8)


def _pairs(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(-1, 2)


def test_tie_points_resolve_to_the_lower_code():
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    values = _pairs(torch.cat([ties, -ties, ties + 1e-6, -ties - 1e-6]))
    assert torch.equal(codecs.pack_fp4(values.clone()), _lut_argmin(values))


def test_signed_zero_and_lut_entries_match_argmin():
    values = _pairs(torch.cat([codecs.MXFP4_LUT, -codecs.MXFP4_LUT,
                               torch.tensor([0.0, -0.0, 1e-8, -1e-8, 0.3, -0.3, 6.001, -6.001])]))
    assert torch.equal(codecs.pack_fp4(values.clone()), _lut_argmin(values))


def test_random_values_match_argmin():
    generator = torch.Generator().manual_seed(7)
    values = torch.randn(4096, 512, generator=generator) * 3.0
    assert torch.equal(codecs.pack_fp4(values.clone()), _lut_argmin(values))


def test_extreme_magnitudes_clamp_to_max_code_not_argmin_tie():
    # Beyond the float32 resolution of ``(value - LUT).abs()``, every LUT distance is
    # identical and the reference argmin ties to code 0 - a silently wrong encode that
    # the threshold form must NOT inherit (the exhaustive audit of e2551a5be found this
    # as the single behavioural difference: +-1e30 -> old code 0, new (correct) code 7).
    # Pinned here as intended clamp-to-max semantics, not as argmin parity.
    values = _pairs(torch.tensor([1e30, -1e30, 3.4e38, -3.4e38, 5.99e4, -7.0, 7.0, 0.0]))
    unpacked = codecs.unpack_fp4(codecs.pack_fp4(values.clone())).flatten()
    expect = torch.tensor([6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0, 0.0])
    assert torch.equal(unpacked, expect)

