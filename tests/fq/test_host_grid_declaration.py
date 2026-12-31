"""grid enters the host declaration (work-34 M1): accepted, validated, inert.

M1 only extends the schema: a ``hosts`` entry may declare ``grid: fresh | on_grid``.
Executors keep their current implicit defaults until M2, so every declaration-free
spec must parse exactly as before, ``resolve_host`` must keep its (weight, act)
signature, and an unknown grid value must fail at parse time - earlier than the
runtime ``_check_offset`` guard it will eventually front-run for asymmetric hosts.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def pipeline(monkeypatch):
    va = types.ModuleType("vllm_ascend")
    va.__path__ = [str(ROOT / "vllm_ascend")]
    fq = types.ModuleType("vllm_ascend.fq")
    fq.__path__ = [str(ROOT / "vllm_ascend" / "fq")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", va)
    monkeypatch.setitem(sys.modules, "vllm_ascend.fq", fq)
    yield importlib.import_module("vllm_ascend.fq.pipeline")
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


def _spec(host_entry: dict) -> dict:
    return {
        "default": {"weight": {"family": "int", "bits": 8}},
        "hosts": [host_entry],
    }


ENTRY = {"match": {"glob": "*down_proj*"}, "weight": {"family": "int", "bits": 8}}


@pytest.mark.parametrize("grid", ["fresh", "on_grid"])
def test_legal_grid_values_are_accepted_and_kept(pipeline, grid):
    cfg = pipeline.parse_pipeline_config(_spec({**ENTRY, "grid": grid}))
    assert len(cfg.hosts) == 1
    assert cfg.hosts[0].grid == grid


def test_undeclared_grid_defaults_to_none(pipeline):
    cfg = pipeline.parse_pipeline_config(_spec(dict(ENTRY)))
    assert cfg.hosts[0].grid is None, "declaration-free specs must parse exactly as before"


@pytest.mark.parametrize("bad", ["hybrid", "ON_GRID", "", 123])
def test_unknown_grid_value_fails_at_parse_time(pipeline, bad):
    with pytest.raises(ValueError, match="grid must be one of"):
        pipeline.parse_pipeline_config(_spec({**ENTRY, "grid": bad}))


def test_describe_shows_the_grid_declaration(pipeline):
    cfg = pipeline.parse_pipeline_config(_spec({**ENTRY, "grid": "on_grid"}))
    assert "grid=on_grid" in cfg.hosts[0].describe()


def test_resolve_host_signature_is_unchanged_in_m1(pipeline):
    # M1 boundary pin: resolve_host still returns (weight, act) only - consumers must
    # not start reading grid until M2 wires the executors.
    cfg = pipeline.parse_pipeline_config(_spec({**ENTRY, "grid": "on_grid"}))
    resolved = cfg.resolve_host("model.layers.0.mlp.down_proj", None)
    assert resolved is not None
    weight, act = resolved          # exactly two elements, or this raises
    assert weight == {"family": "int", "bits": 8}
    assert act is None
