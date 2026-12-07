"""The target matrix is deliberately short: hifp, mxfp, int — nothing else.

An unsupported target must fail at configuration time. A wrong family that reaches the load path
produces numbers in a format nobody asked for, and the run still "works": exactly the failure class
this project refuses.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # repository root

_spec = importlib.util.spec_from_file_location(
    "fq_targets_under_test", str(ROOT / "vllm_ascend" / "fq" / "dtypes" / "targets.py"))
targets = importlib.util.module_from_spec(_spec)
sys.modules["fq_targets_under_test"] = targets
_spec.loader.exec_module(targets)


@pytest.mark.parametrize("spec,want", [
    ("hifp4", ("hifp", 4)),
    ("hifp8", ("hifp", 8)),
    ("mxfp4", ("mxfp", 4)),
    ("mxfp8", ("mxfp", 8)),
    ("int4", ("int", 4)),
    ("int8", ("int", 8)),
    ({"family": "mxfp", "bits": 4}, ("mxfp", 4)),
])
def test_supported_targets_parse(spec, want):
    parsed = targets.parse_target(spec)
    assert (parsed["family"], parsed["bits"]) == want


@pytest.mark.parametrize("spec", ["nvfp4", "fp8", "fp4", "int3", "hifp6", "mxfp6", "int16"])
def test_unsupported_targets_are_rejected(spec):
    with pytest.raises(ValueError, match="not supported|cannot parse"):
        targets.parse_target(spec)


def test_rejection_names_the_supported_matrix():
    with pytest.raises(ValueError) as excinfo:
        targets.validate_target("nvfp4", 4)
    message = str(excinfo.value)
    for family in ("hifp", "mxfp", "int"):
        assert family in message


def test_default_width_is_the_narrowest_supported():
    assert targets.validate_target("hifp") == ("hifp", 4)
    assert targets.validate_target("int") == ("int", 4)


def test_extra_parameters_survive_parsing():
    parsed = targets.parse_target({"family": "hifp", "bits": 4, "scale_rule": "npu_hif4"})
    assert parsed["scale_rule"] == "npu_hif4"
