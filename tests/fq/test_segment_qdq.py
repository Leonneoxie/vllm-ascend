"""Fused (merged) linears: the runtime has one weight, so a spec must speak in segments.

This is the mechanism the DeepSeek/27B runs exposed: ``in_proj_qkv`` + ``in_proj_z`` arrive as one
``in_proj_qkvz`` weight, ``in_proj_b`` + ``in_proj_a`` as ``in_proj_ba``, and ``q_proj``/``k_proj``/
``v_proj`` as ``qkv_proj``. Injecting one codec over the fused weight is only correct when every
part shares the same host layout; otherwise the run must refuse loudly.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# layout: <repo>/tests/fq/this_file.py
ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
if not ROOT.exists():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)

# load segments.py by path: ``vllm_ascend.fq`` itself imports vllm, which these tests do not need
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fq_segments_under_test", str(ROOT / "vllm_ascend" / "fq" / "segments.py"))
segments = importlib.util.module_from_spec(_spec)
sys.modules["fq_segments_under_test"] = segments  # dataclasses needs the module registered
_spec.loader.exec_module(segments)


def _module(rows: list[int], dtype=torch.float32):
    fused = SimpleNamespace(weight=torch.zeros(sum(rows), 8, dtype=dtype), output_sizes=rows)
    return fused


def test_segments_are_located_from_output_sizes():
    module = _module([12, 4])
    planned = segments.segment_rows(module, {"segments": [{"label": "qkv", "layout": "int8_per_channel"},
                                                         {"label": "z", "layout": "int8_per_channel"}]})
    assert [(seg.label, seg.rows) for seg in planned] == [("qkv", 12), ("z", 4)]
    assert segments.single_layout(planned) == "int8_per_channel"


def test_mixed_layouts_are_detected_not_smoothed_over():
    module = _module([12, 4])
    planned = segments.segment_rows(module, {"segments": [{"label": "qkv", "layout": "int8_per_channel"},
                                                         {"label": "z", "layout": "bf16"}]})
    assert segments.single_layout(planned) is None
    assert "qkv=int8_per_channel(12)" in segments.describe(planned)


def test_partition_sizes_are_accepted_as_well():
    module = SimpleNamespace(weight=torch.zeros(16, 8), output_partition_sizes=[8, 8])
    planned = segments.segment_rows(module, {"segments": [{"label": "b", "layout": "bf16"},
                                                         {"label": "a", "layout": "bf16"}]})
    assert [seg.rows for seg in planned] == [8, 8]


def test_part_count_mismatch_fails_loudly():
    module = _module([12, 4])
    with pytest.raises(ValueError, match="fused part"):
        segments.segment_rows(module, {"segments": [{"label": "qkv", "layout": "int8_per_channel"}]})


def test_weight_size_mismatch_fails_loudly():
    module = SimpleNamespace(weight=torch.zeros(12, 8), output_sizes=[16])
    with pytest.raises(ValueError, match="cover 16 row"):
        segments.segment_rows(module, {"segments": [{"label": "qkv", "layout": "int8_per_channel"}]})


def test_unfused_module_cannot_satisfy_a_segment_spec():
    module = SimpleNamespace(weight=torch.zeros(16, 8))
    with pytest.raises(ValueError, match="output_sizes"):
        segments.segment_rows(module, {"segments": [{"label": "qkv", "layout": "int8_per_channel"}]})


def test_a_plain_layout_string_is_not_a_segment_spec():
    assert segments.declares_segments("int8_per_channel") is False
    assert segments.declares_segments({"segments": []}) is False
    assert segments.declares_segments({"segments": [{"layout": "bf16"}]}) is True

def test_row_ranges_cover_every_row_exactly_once():
    planned = [segments.Segment("qkv", "int8_per_channel", 12),
               segments.Segment("z", "bf16", 4)]
    ranges = segments.row_ranges(planned)
    assert ranges == [(0, 12, 0, 12), (12, 16, 12, 16)]


def test_row_ranges_map_blocked_scales_to_blocks():
    planned = [segments.Segment("q", "mxfp8_in", 64),
               segments.Segment("kv", "mxfp8_in", 32)]
    ranges = segments.row_ranges(planned, block_size=32)
    assert ranges == [(0, 64, 0, 2), (64, 96, 2, 3)]


def test_row_ranges_refuse_a_segment_that_splits_a_block():
    planned = [segments.Segment("q", "mxfp8_in", 16),
               segments.Segment("kv", "mxfp8_in", 32)]
    with pytest.raises(ValueError, match="not a multiple of the block size"):
        segments.row_ranges(planned, block_size=32)


def test_mixed_layouts_need_per_segment_qdq():
    mixed = [segments.Segment("qkv", "int8_per_channel", 12), segments.Segment("z", "bf16", 4)]
    same = [segments.Segment("q", "int8_per_channel", 12), segments.Segment("kv", "int8_per_channel", 4)]
    assert segments.needs_per_segment_qdq(mixed) is True
    assert segments.needs_per_segment_qdq(same) is False

class _Layout:
    """Stand-in for a codec pair: records which layout touched which rows."""

    def __init__(self, name, seen):
        self.name = name
        self.seen = seen

    def decode(self, weight, scale=None, block_size=0):
        self.seen.append((self.name, "decode", int(weight.shape[0])))
        return weight


class _Codec:
    def __init__(self, name, seen):
        self.name = name
        self.seen = seen

    def fake_quant(self, weight):
        return weight

    def encode(self, weight, scale=None, block_size=0):
        self.seen.append((self.name, "encode", int(weight.shape[0])))
        return weight + 1  # distinguishable so the test can see the slice was written


def test_apply_segments_uses_each_parts_own_codec():
    seen: list = []
    planned = [segments.Segment("qkv", "int8", 12), segments.Segment("z", "bf16", 4)]
    weight = torch.zeros(16, 2, dtype=torch.float32)
    layouts = {"int8": _Layout("int8", seen), "bf16": _Layout("bf16", seen)}
    codecs = {"int8": _Codec("int8", seen), "bf16": _Codec("bf16", seen)}

    out = segments.apply_segments(weight, None, planned, layouts, codecs)

    assert [(seg.label, rows) for seg, _, rows in out] == [("qkv", (0, 12)), ("z", (12, 16))]
    assert [seen[i][0] for i in range(len(seen))] == ["int8", "int8", "bf16", "bf16"]
    assert out[0][1].shape[0] == 12 and out[1][1].shape[0] == 4


def test_apply_segments_refuses_a_missing_codec():
    planned = [segments.Segment("qkv", "int8", 12), segments.Segment("z", "bf16", 4)]
    weight = torch.zeros(16, 2)
    with pytest.raises(KeyError):
        segments.apply_segments(weight, None, planned, {"int8": _Layout("int8", [])},
                                {"int8": _Codec("int8", [])})
