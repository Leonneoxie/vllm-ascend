"""Marker labels distinguish weight hits from activation hits.

The activation path records ``<prefix>#act`` with the axis name (for example
``mlp_down``), never the literal ``"activation"``.  Label selection must therefore
follow the record's identity (the ``#act`` suffix / layout), not a sentinel axis.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def trace(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "vllm_ascend_fq_trace_marker_test", ROOT / "vllm_ascend" / "fq" / "trace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("FQ_MARK", "1")
    monkeypatch.delenv("FQ_TRACE", raising=False)
    module.reset()
    yield module
    module.reset()


def test_weight_and_activation_markers_keep_their_labels(trace, capsys):
    trace.record("model.layers.0.mlp.down_proj", "mlp_down", "bf16", "hifp4/w", 128)
    trace.record("model.layers.0.mlp.down_proj#act", "mlp_down", "act", "mxfp8/act", 64)
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[")]
    assert len(lines) == 2
    assert lines[0].startswith("[fq_weight_hit] model.layers.0.mlp.down_proj ")
    assert lines[1].startswith("[fq_act_hit] model.layers.0.mlp.down_proj#act ")
    summary = trace.summary()
    assert summary["weights"] == 1
    assert summary["acts"] == 1
    assert "model.layers.0.mlp.down_proj#act" in summary["details"]
