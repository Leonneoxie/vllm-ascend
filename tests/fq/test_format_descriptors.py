"""Every preset must be describable, and impossible combinations must not be expressible.

The functions in ``codecs.py`` are the implementation. This layer states *what* each layout is —
kind, widths, scale representation, granularity — so a combination can be rejected up front instead
of being discovered halfway through a load. The two must stay in step, and the byte-level behaviour
is unchanged by construction (the descriptor points at the same function).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # repository root

_spec = importlib.util.spec_from_file_location(
    "fq_codecs_formats", str(ROOT / "vllm_ascend" / "fq" / "codecs.py"))
codecs = importlib.util.module_from_spec(_spec)
sys.modules["fq_codecs_formats"] = codecs
_spec.loader.exec_module(codecs)


def test_every_layout_has_a_description_and_vice_versa():
    assert sorted(codecs.LAYOUTS) == sorted(codecs.FORMATS)
    codecs.check_presets()  # raises if block sizes disagree


def test_descriptions_match_the_implementations_metadata():
    for name, entry in codecs.LAYOUTS.items():
        described = codecs.format_of(name)
        assert described.block == entry[4], name
        assert described.name == name


def test_the_eight_real_hosts_are_described_correctly():
    expect = {
        "bf16": ("identity", 16, None),
        "int8_per_channel": ("int", 8, "fp32"),
        "int8_per_channel_asym": ("int", 8, "fp32"),
        "int8_per_group": ("int", 8, "fp32"),
        "fp8_block32": ("fp", 8, "e8m0"),
        "mxfp8": ("fp", 8, "e8m0"),
        "mxfp8_in": ("fp", 8, "e8m0"),
        "mxfp4_packed": ("fp", 4, "e8m0"),
    }
    for name, (kind, bits, scale) in expect.items():
        described = codecs.format_of(name)
        assert (described.kind, described.bits, described.scale_dtype) == (kind, bits, scale), name


def test_fp_widths_must_add_up():
    bad = codecs.Format("bad", "fp", 8, exp=4, man=4)  # 4+4+1 = 9 != 8
    with pytest.raises(ValueError, match="!= bits"):
        bad.validate()


def test_int_formats_cannot_carry_exponent_fields():
    with pytest.raises(ValueError, match="no exp/man"):
        codecs.Format("bad", "int", 8, exp=2, man=1).validate()


def test_e8m0_requires_a_grouped_granularity():
    with pytest.raises(ValueError, match="e8m0"):
        codecs.Format("bad", "fp", 8, exp=4, man=3, scale_dtype="e8m0",
                      granularity="channel", block=1).validate()


def test_group_granularity_requires_a_block():
    with pytest.raises(ValueError, match="block size"):
        codecs.Format("bad", "fp", 8, exp=4, man=3, scale_dtype="e8m0",
                      granularity="group", block=0).validate()


def test_packing_only_below_eight_bits():
    with pytest.raises(ValueError, match="packing"):
        codecs.Format("bad", "int", 8, scale_dtype="fp32", granularity="channel",
                      block=1, packed=True).validate()


def test_symmetric_and_zero_point_are_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        codecs.Format("bad", "int", 8, scale_dtype="fp32", granularity="channel",
                      block=1, symmetric=True, zero_point=True).validate()


def test_identity_layouts_carry_no_scale():
    with pytest.raises(ValueError, match="no scale"):
        codecs.Format("bad", "identity", 16, scale_dtype="fp32", granularity="channel",
                      block=1).validate()


def test_unknown_layout_is_reported_with_the_known_list():
    with pytest.raises(KeyError, match="unknown layout"):
        codecs.format_of("nvfp4")
