"""ModelSlim w8a8_dynamic scales along the input dimension in groups of 128.

Getting this wrong is silent: a per-channel codec on a per-group checkpoint dequantises every
column with the wrong scale and the service still answers.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
if not (ROOT / "vllm_ascend" / "fq" / "codecs.py").is_file():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fq_codecs_under_test", str(ROOT / "vllm_ascend" / "fq" / "codecs.py"))
codecs = importlib.util.module_from_spec(_spec)
sys.modules["fq_codecs_under_test"] = codecs
_spec.loader.exec_module(codecs)


def test_round_trip_keeps_the_scale_shape():
    rows, cols, group = 4, 256, 128
    weight = (torch.rand(rows, cols) * 4 - 2).to(torch.bfloat16)
    decoded = weight.float()
    q, scale = codecs.encode_int8_per_group(decoded, group)
    assert q.shape == (rows, cols) and q.dtype == torch.int8
    assert scale.shape == (rows, cols // group)
    back = codecs.decode_int8_per_group(q, scale, group)
    assert back.shape == (rows, cols)
    # one scale per group: the quantisation step is within 1/127 of the group amax
    error = (back.float() - decoded).abs().max().item()
    assert error < 0.05, error


def test_decode_rejects_a_scale_that_does_not_cover_the_columns():
    # two groups of 128 cannot cover 512 columns: that is a real spec/checkpoint mismatch, and the
    # codec must refuse rather than dequantise the tail with the wrong scale
    q = torch.zeros(2, 512, dtype=torch.int8)
    with pytest.raises(ValueError, match="group"):
        codecs.decode_int8_per_group(q, torch.ones(2, 2), 128)


def test_per_group_is_registered_and_needs_a_block():
    assert "int8_per_group" in codecs.LAYOUTS
    with pytest.raises(ValueError):
        codecs.decode_int8_per_group(torch.zeros(1, 128, dtype=torch.int8), torch.ones(1, 1), 0)

def test_one_scale_per_row_is_treated_as_per_channel():
    """compressed-tensors declares group_size but some experts store one scale per row."""
    rows, cols = 3, 4096
    q = torch.ones(rows, cols, dtype=torch.int8)
    scale = torch.full((rows, 1), 0.5)
    out = codecs.decode_int8_per_group(q, scale, 128)
    assert out.shape == (rows, cols)
    assert torch.allclose(out.float(), torch.full((rows, cols), 0.5), atol=1e-3)
