"""The host-side INT8 re-encode has exactly two modes, and they are not interchangeable.

Why this file exists: the overlay route and the runtime-hook route each grew their own INT8
encoder, in different files, with different semantics. Two implementations of "put the weight
back into INT8" is how a cross-route comparison silently stops meaning anything - the routes
would disagree for a reason nobody wrote down.

Both modes now live side by side in ``codecs.py``. This file pins:

1. what each mode actually does (fresh symmetric grid vs. reuse of the calibrated grid);
2. that they genuinely differ, so nobody "simplifies" one into the other by accident;
3. that the overlay path imports the shared function instead of keeping a private copy.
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
    "fq_codecs_modes", str(ROOT / "vllm_ascend" / "fq" / "codecs.py"))
codecs = importlib.util.module_from_spec(_spec)
sys.modules["fq_codecs_modes"] = codecs
_spec.loader.exec_module(codecs)


def test_runtime_layout_decodes_columns_into_fp32():
    codes = torch.tensor([[127, -128], [9, 31], [-5, 111]], dtype=torch.int8)
    scale = torch.tensor([0.013, 0.007], dtype=torch.bfloat16)
    decoded = codecs.decode_int8_per_channel_rt(codes, scale)
    assert decoded.dtype == torch.float32
    torch.testing.assert_close(decoded, codes.float() * scale.float(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="flat floating"):
        codecs.decode_int8_per_channel_rt(codes, scale[:, None])
    with pytest.raises(ValueError, match="positive"):
        codecs.decode_int8_per_channel_rt(codes, torch.zeros_like(scale))


def test_runtime_on_grid_preserves_codes_and_scale_without_target_error():
    codes = torch.tensor([[127, -128], [9, 31], [-5, 111]], dtype=torch.int8)
    scale = torch.tensor([0.013, 0.007], dtype=torch.bfloat16)
    decoded = codecs.decode_int8_per_channel_rt(codes, scale)
    written_codes, written_scale = codecs.encode_int8_runtime_on_grid(decoded, scale)
    assert written_codes.dtype == torch.int8 and torch.equal(written_codes, codes)
    assert written_scale.shape == scale.shape and torch.equal(written_scale, scale.float())
    _, fresh_scale = codecs.encode_int8_per_channel_rt(decoded)
    assert not torch.equal(fresh_scale, written_scale)


def test_fresh_mode_derives_a_symmetric_grid():
    # amax 3.0 -> scale 3/127; the extreme value must land on +/-127, never -128
    x = torch.tensor([[1.0, -3.0, 2.0, 0.5]], dtype=torch.bfloat16)
    codes, scale = codecs.encode_int8_fresh(x)
    assert scale.shape == (1,)
    assert float(scale[0]) == pytest.approx(3.0 / 127.0, rel=1e-2)
    assert int(codes[0, 1]) == -127
    assert int(codes.max()) <= 127 and int(codes.min()) >= -127


def test_fresh_mode_has_no_zero_point():
    # symmetric by construction: an all-positive row still gets a grid centred on zero
    x = torch.tensor([[10.0, 10.1, 9.9, 10.0]], dtype=torch.bfloat16)
    codes, scale = codecs.encode_int8_fresh(x)
    assert int(codes.max()) == 127
    assert float(scale[0]) == pytest.approx(10.1 / 127.0, rel=1e-2)


def test_on_grid_mode_reuses_the_host_scale_when_the_values_fit():
    host_scale = torch.tensor([[0.1]], dtype=torch.float32)
    offset = torch.zeros(1, 1, dtype=torch.float32)
    x = torch.tensor([[0.5, -0.7, 1.1]], dtype=torch.bfloat16)  # needs 1.1/127 << 0.1
    codes, scale = codecs.encode_int8_on_grid(x, host_scale, offset)
    assert float(scale[0, 0]) == pytest.approx(0.1, rel=1e-6)
    assert int(codes[0, 2]) == 11  # round(1.1 / 0.1)


def test_on_grid_mode_widens_only_the_channels_that_overflow():
    host_scale = torch.tensor([[0.01], [0.01]], dtype=torch.float32)
    offset = torch.zeros(2, 1, dtype=torch.float32)
    x = torch.tensor([[0.05, -0.09], [5.0, -4.0]], dtype=torch.bfloat16)
    codes, scale = codecs.encode_int8_on_grid(x, host_scale, offset)
    assert float(scale[0, 0]) == pytest.approx(0.01, rel=1e-6)   # row 0 fits -> kept
    assert float(scale[1, 0]) > 0.01                             # row 1 overflowed -> widened
    assert int(codes[1, 0]) == 127                               # widened exactly to the max


def test_on_grid_mode_shifts_the_window_by_the_offset():
    # q = round(w / scale) + offset, so the offset moves the whole code window
    host_scale = torch.tensor([[0.1]], dtype=torch.float32)
    offset = torch.tensor([[5.0]], dtype=torch.float32)
    x = torch.tensor([[0.0, 0.3]], dtype=torch.bfloat16)
    codes, _ = codecs.encode_int8_on_grid(x, host_scale, offset)
    assert int(codes[0, 0]) == 5   # round(0/0.1) + 5
    assert int(codes[0, 1]) == 8   # round(3) + 5


def test_the_two_modes_genuinely_differ():
    """The guard against 'simplifying' one mode into the other.

    Same input, same host scale: fresh re-derives the grid, on-grid keeps it. If these ever
    return the same codes the distinction has been lost and cross-route comparisons are moot.
    """
    host_scale = torch.tensor([[0.1]], dtype=torch.float32)
    offset = torch.zeros(1, 1, dtype=torch.float32)
    x = torch.tensor([[0.5, -0.7, 1.1]], dtype=torch.bfloat16)
    fresh_codes, fresh_scale = codecs.encode_int8_fresh(x)
    grid_codes, grid_scale = codecs.encode_int8_on_grid(x, host_scale, offset)
    assert float(fresh_scale[0]) != pytest.approx(float(grid_scale[0, 0]), rel=1e-2)
    assert not torch.equal(fresh_codes, grid_codes)


def test_both_modes_round_trip_through_the_host_decoder():
    """Whichever grid is chosen, decode(encode(x)) must land back on x."""
    host_scale = torch.tensor([[0.05]], dtype=torch.float32)
    offset = torch.zeros(1, 1, dtype=torch.float32)
    x = torch.tensor([[0.4, -0.55, 1.3, 0.0]], dtype=torch.bfloat16)

    codes, scale = codecs.encode_int8_fresh(x)
    back = codecs.decode_int8_per_channel(codes, scale)
    assert torch.allclose(back.float(), x.float(), atol=float(scale[0]) * 0.6)

    codes, scale = codecs.encode_int8_on_grid(x, host_scale, offset)
    back = codecs.decode_int8_asym(codes, scale.reshape(1), offset.reshape(1))
    assert torch.allclose(back.float(), x.float(), atol=0.05 * 0.6)


def test_the_overlay_path_imports_the_shared_encoder():
    """One implementation, not a private copy.

    The overlay imports ``encode_int8_channel_weights`` from ``quantizers.axis``; that name must
    be the shared ``codecs.encode_int8_on_grid`` rather than a second body of maths. Checked on
    the source text because importing ``quantizers.axis`` pulls in the package-relative tree.
    """
    axis = (ROOT / "vllm_ascend" / "fq" / "quantizers" / "axis.py").read_text(encoding="utf-8")
    assert "from ..codecs import encode_int8_on_grid as encode_int8_channel_weights" in axis
    assert "def encode_int8_channel_weights" not in axis, "a private copy of the maths is back"
