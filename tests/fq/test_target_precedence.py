"""A run rarely wants one format everywhere, and "which format" must be answerable by precedence.

The reference implementation this borrows from (Humming) keeps one format per GEMM layer and covers a
mixed model by splitting it into several layers. Our injections are per point, so the same goal is
expressed with an explicit precedence instead:

    module_targets[module]  >  targets[axis]  >  scopes[scope(axis)]  >  targets.default

The tests below pin the order, because "which of the four won" must never be a guess: a spec that
silently uses the wrong level would inject a format nobody asked for and still look green.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # repository root

_rt_spec = importlib.util.spec_from_file_location(
    "fq_runtime_under_test", str(ROOT / "vllm_ascend" / "fq" / "injection.py"))
runtime = importlib.util.module_from_spec(_rt_spec)
sys.modules["fq_runtime_under_test"] = runtime
_rt_spec.loader.exec_module(runtime)

_cfg_spec = importlib.util.spec_from_file_location(
    "fq_config_targets", str(ROOT / "vllm_ascend" / "fq" / "config.py"))
config = importlib.util.module_from_spec(_cfg_spec)
sys.modules["fq_config_targets"] = config
_cfg_spec.loader.exec_module(config)


SPEC = {
    "targets": {"default": {"family": "hifp", "bits": 4},
                "attn_q": {"family": "hifp", "bits": 8}},
    "scopes": {"moe": {"family": "mxfp", "bits": 4},
               "attn": {"family": "hifp", "bits": 4}},
    "module_targets": {"model.layers.3.mlp.experts.7": {"family": "int", "bits": 8}},
}


def test_an_explicit_module_override_wins():
    got = runtime.resolve_target(SPEC, "moe_experts", "model.layers.3.mlp.experts.7")
    assert (got["family"], got["bits"]) == ("int", 8)


def test_the_axis_beats_the_scope():
    # attn_q declares 8 bit, the attn scope says 4: the axis is the more specific statement
    got = runtime.resolve_target(SPEC, "attn_q")
    assert (got["family"], got["bits"]) == ("hifp", 8)


def test_the_scope_covers_axes_that_declare_nothing():
    got = runtime.resolve_target(SPEC, "moe_experts")
    assert (got["family"], got["bits"]) == ("mxfp", 4)


def test_a_module_without_an_override_falls_through_to_its_axis():
    got = runtime.resolve_target(SPEC, "moe_experts", "model.layers.4.mlp.experts.7")
    assert (got["family"], got["bits"]) == ("mxfp", 4)


def test_the_default_is_the_last_resort():
    spec = {"targets": {"default": {"family": "int", "bits": 8}}}
    got = runtime.resolve_target(spec, "attn_o")
    assert (got["family"], got["bits"]) == ("int", 8)


def test_scopes_are_derived_from_axis_names():
    assert runtime.scope_of("attn_q") == "attn"
    assert runtime.scope_of("linear_attn_qkv") == "linear_attn"
    assert runtime.scope_of("moe_experts") == "moe"
    assert runtime.scope_of("mlp_gate_up") == "mlp"
    assert runtime.scope_of("something_else") is None


def test_an_unknown_scope_is_rejected_by_the_validator():
    with pytest.raises(ValueError, match="unknown scope"):
        config.validate({"schema": "fq-config/1", "scopes": {"expertz": {"family": "hifp", "bits": 4}}})


def test_module_targets_are_validated_like_targets():
    with pytest.raises(ValueError, match="not supported"):
        config.validate({"schema": "fq-config/1",
                         "module_targets": {"model.layers.0.q_proj": {"family": "nvfp4", "bits": 4}}})


def test_moe_layout_names_are_checked():
    for value in ("per_expert", "stacked", None, False):
        config.validate({"schema": "fq-config/1", "moe_layout": value})
    with pytest.raises(ValueError, match="moe_layout"):
        config.validate({"schema": "fq-config/1", "moe_layout": "contiguous"})
    # grouped_masked is declared-but-unimplemented: it must refuse, not pass
    with pytest.raises(ValueError, match="not implemented"):
        config.validate({"schema": "fq-config/1", "moe_layout": "grouped_masked"})


def test_the_routing_boundary_is_declared_not_guessed():
    config.validate({"schema": "fq-config/1", "moe_layout": "stacked",
                     "moe_boundary": "expert_offsets"})
    with pytest.raises(ValueError, match="moe_boundary"):
        config.validate({"schema": "fq-config/1", "moe_boundary": "just_trust_me"})
