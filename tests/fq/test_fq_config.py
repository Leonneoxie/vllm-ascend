"""A run is described by one archived configuration, not by leftover exports.

Three failure modes are possible once semantics live half in a file and half in the environment, and
each must fail or be recorded rather than pass silently:

1. an unknown key (a typo) must fail;
2. a legacy variable that *contradicts* the configuration must fail;
3. a legacy variable that the configuration does not define may still be honoured, but the run must
   be told so it can record the downgrade.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # repository root

_spec = importlib.util.spec_from_file_location(
    "fq_config_under_test", str(ROOT / "vllm_ascend" / "fq" / "config.py"))
config = importlib.util.module_from_spec(_spec)
sys.modules["fq_config_under_test"] = config
_spec.loader.exec_module(config)


def _write(tmp_path: Path, document: dict) -> Path:
    path = tmp_path / "fq-config.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_a_valid_document_loads(tmp_path):
    path = _write(tmp_path, {
        "schema": "fq-config/1",
        "model_type": "deepseek_v41",
        "adapter": "deepseek_v4_1",
        "layouts": {"attn_q": "int8_per_group"},
        "targets": {"default": {"family": "hifp", "bits": 4}},
        "exclude": ["*visual*"],
        "loader_hook": "per_expert",
    })
    loaded = config.load(path)
    assert loaded["schema"] == "fq-config/1"
    assert loaded["layouts"]["attn_q"] == "int8_per_group"


def test_unknown_keys_fail(tmp_path):
    path = _write(tmp_path, {"schema": "fq-config/1", "layout": {"attn_q": "bf16"}})
    with pytest.raises(ValueError, match="unknown configuration key"):
        config.load(path)


def test_an_unsupported_target_family_fails_at_load(tmp_path):
    path = _write(tmp_path, {"schema": "fq-config/1",
                             "targets": {"default": {"family": "nvfp4", "bits": 4}}})
    with pytest.raises(ValueError, match="not supported"):
        config.load(path)


def test_legacy_env_contradicting_the_configuration_fails():
    document = {"schema": "fq-config/1", "layouts": {"attn_q": "int8_per_group"}}
    legacy = {"layouts": {"attn_q": "bf16"}}  # e.g. FQ_LAYOUTS=... still exported by the shell
    with pytest.raises(ValueError, match="contradicts"):
        config.merge(document, legacy)


def test_legacy_env_is_honoured_only_when_the_file_is_silent_and_is_reported():
    document = {"schema": "fq-config/1"}
    legacy = config.legacy_from_env({"FQ_LAYOUTS": '{"attn_q": "int8_per_group"}',
                                     "FQ_MODEL_TYPE": '"deepseek_v41"'})
    merged, downgraded = config.merge(document, legacy)
    assert merged["layouts"] == {"attn_q": "int8_per_group"}
    assert merged["model_type"] == "deepseek_v41"
    # the caller records these, so a run can never depend on a leftover export unnoticed
    assert sorted(downgraded) == ["FQ_LAYOUTS", "FQ_MODEL_TYPE"]
    assert merged["_legacy_env"] == downgraded


def test_malformed_legacy_json_fails_loudly():
    with pytest.raises(ValueError, match="not valid JSON"):
        config.legacy_from_env({"FQ_LAYOUTS": "{not json"})


def test_wrong_types_are_rejected():
    with pytest.raises(ValueError, match="must be an object"):
        config.validate({"schema": "fq-config/1", "layouts": ["attn_q"]})
    with pytest.raises(ValueError, match="must be a list"):
        config.validate({"schema": "fq-config/1", "exclude": "*visual*"})
    with pytest.raises(ValueError, match="loader_hook"):
        config.validate({"schema": "fq-config/1", "loader_hook": "sometimes"})


def test_unknown_schema_version_is_rejected():
    with pytest.raises(ValueError, match="unsupported schema"):
        config.validate({"schema": "fq-config/2"})


def test_a_document_without_schema_is_treated_as_legacy_but_validated():
    # older spec files have no schema field; they must still pass the unknown-key check
    assert config.validate({"layouts": {"attn_q": "bf16"}})["layouts"] == {"attn_q": "bf16"}
    with pytest.raises(ValueError, match="unknown configuration key"):
        config.validate({"layouts": {"attn_q": "bf16"}, "targts": {}})


def test_derive_spec_output_keys_are_allowed():
    """`fused_basis` is emitted by derive_spec; a spec that carries it must load, not be rejected."""
    document = {"schema": "fq-config/1", "model_type": "qwen3", "adapter": "qwen_dense",
                "layouts": {"attn_q": "bf16"}, "targets": {"default": {"family": "hifp", "bits": 4}},
                "loader_hook": False, "fused": {}, "fused_basis": "observed-trace"}
    assert config.validate(document)["fused_basis"] == "observed-trace"


def test_grouped_masked_is_rejected_as_unimplemented():
    """`grouped_masked` is declared in the schema but has no codec/loader branch — it must refuse,
    not accept-and-ignore (the silent 'configured but nothing happened' failure)."""
    with pytest.raises(ValueError, match="not implemented"):
        config.validate({"schema": "fq-config/1", "moe_layout": "grouped_masked"})


def test_per_expert_and_stacked_remain_valid():
    config.validate({"schema": "fq-config/1", "moe_layout": "per_expert"})
    config.validate({"schema": "fq-config/1", "moe_layout": "stacked"})


# ---- grid declaration (work-34 M2-pre: schema acceptance on the carrier side) ----
def test_grids_declaration_loads(tmp_path):
    path = _write(tmp_path, {
        'schema': 'fq-config/1',
        'model_type': 'qwen3',
        'targets': {'default': {'family': 'int', 'bits': 4}},
        'grids': {'mlp_down': 'on_grid'},
        'module_grids': {'model.layers.0.mlp.down_proj': 'fresh'},
    })
    loaded = config.load(path)
    assert loaded['grids']['mlp_down'] == 'on_grid'
    assert loaded['module_grids']['model.layers.0.mlp.down_proj'] == 'fresh'


@pytest.mark.parametrize("bad", ["hybrid", "ON_GRID", "", 3])
def test_unknown_grid_value_fails(tmp_path, bad):
    path = _write(tmp_path, {
        'schema': 'fq-config/1',
        'model_type': 'qwen3',
        'targets': {'default': {'family': 'int', 'bits': 4}},
        'grids': {'mlp_down': bad},
    })
    with pytest.raises(ValueError, match="must be one of"):
        config.load(path)


def test_grids_must_be_an_object(tmp_path):
    path = _write(tmp_path, {
        'schema': 'fq-config/1',
        'model_type': 'qwen3',
        'targets': {'default': {'family': 'int', 'bits': 4}},
        'grids': 'on_grid',
    })
    with pytest.raises(ValueError, match="must be an object"):
        config.load(path)

