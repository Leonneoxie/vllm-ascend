"""Draft(MTP)-layer exclude patterns for DeepSeek V4.1 (work-41 §五, T-11).

The all-axes V4.1 run injected the 3 draft layers (model.layers.40-42, continuation of
the main-layer numbering) despite the spec excluding "*mtp*": vLLM names draft layers
without any "mtp" substring, so the glob never matched. Draft layers ended up
half-injected (attn axes miss their names naturally; moe_experts hit them), and the
full-model run produced incoherent output (quality_gate 0/4).

These tests pin, against the real adapter and the real _axis_for matcher:
1. the failure: "*mtp*" alone does NOT keep draft expert layers out;
2. the spec-level fix: adding "layers.4[0-2]" excludes exactly layers 40-42;
3. zero collateral: main layers 0-39 (incl. layers.4/14/24/34/39) keep matching.

Evidence: v41-full-dp8-carrier-all-axes record + 39-host spec/config forensics
(num_hidden_layers=40, num_nextn_predict_layers=3). Long-term fix belongs in
derive_spec (read num_nextn_predict_layers, emit the exclude automatically).
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def axis_for(monkeypatch):
    va = types.ModuleType("vllm_ascend")
    va.__path__ = [str(ROOT / "vllm_ascend")]
    fq = types.ModuleType("vllm_ascend.fq")
    fq.__path__ = [str(ROOT / "vllm_ascend" / "fq")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", va)
    monkeypatch.setitem(sys.modules, "vllm_ascend.fq", fq)
    inj = importlib.import_module("vllm_ascend.fq.injection")
    adapters = importlib.import_module("vllm_ascend.fq.adapters")
    adapter = adapters.resolve_adapter("deepseek_v41", ())
    yield lambda name, exclude=(): inj._axis_for(adapter, name, tuple(exclude))
    for key in tuple(sys.modules):
        if key == "vllm_ascend" or key.startswith("vllm_ascend."):
            sys.modules.pop(key, None)


SPEC_EXCLUDE = ("*embed_tokens*", "*ffn.gate", "*lm_head*", "*mtp*", "*norm*")
FIXED_EXCLUDE = SPEC_EXCLUDE + ("layers.4[0-2]",)


def _experts(layer: int) -> str:
    return f"language_model.model.layers.{layer}.mlp.experts.routed_experts"


@pytest.mark.parametrize("layer", [40, 41, 42])
def test_mtp_glob_alone_does_not_exclude_draft_layers(axis_for, layer):
    """The failure, pinned so it cannot silently return: draft layers are named
    model.layers.40-42 (no "mtp" substring), so "*mtp*" lets them through."""
    assert axis_for(_experts(layer), SPEC_EXCLUDE) == "moe_experts"


@pytest.mark.parametrize("layer", [40, 41, 42])
def test_draft_range_pattern_excludes_exactly_the_draft_layers(axis_for, layer):
    assert axis_for(_experts(layer), FIXED_EXCLUDE) is None


@pytest.mark.parametrize("layer", [0, 4, 14, 24, 34, 39])
def test_main_layers_survive_the_draft_pattern(axis_for, layer):
    """layers.4[0-2] must not eat layers.4 / .14 / .24 / .34 (digit-class boundary)."""
    assert axis_for(_experts(layer), FIXED_EXCLUDE) == "moe_experts"


def test_draft_attention_names_never_matched(axis_for):
    """Pins the half-injection asymmetry from the all-axes record: draft attn modules
    do not match the attn vocabulary at all (by_axis attn_q=80 = 40 main layers x 2),
    which is why draft layers ran half-native half-injected - worse than either extreme."""
    for layer in (40, 41, 42):
        assert axis_for(f"language_model.model.layers.{layer}.self_attn.q_proj", SPEC_EXCLUDE) is None


# derive_spec (agent 9be6289) emits dot-suffixed per-layer patterns instead of the
# digit-class form above; both styles must behave identically through the runtime
# matcher, because spec exclude is the layer that actually guards V4.1: its checkpoint
# names draft modules mtp.0.* (never layers.40.*), so only the runtime-name exclude
# fired by the injected spec protects the draft layers.
DERIVED_EXCLUDE = SPEC_EXCLUDE + ("layers.40.", "layers.41.", "layers.42.")


@pytest.mark.parametrize("layer", [40, 41, 42])
def test_derived_dot_patterns_exclude_draft_layers(axis_for, layer):
    assert axis_for(_experts(layer), DERIVED_EXCLUDE) is None


@pytest.mark.parametrize("layer", [0, 4, 14, 24, 34, 39])
def test_derived_dot_patterns_spare_main_layers(axis_for, layer):
    """The trailing dot is what keeps layers.4. away from layers.40. patterns."""
    assert axis_for(_experts(layer), DERIVED_EXCLUDE) == "moe_experts"
