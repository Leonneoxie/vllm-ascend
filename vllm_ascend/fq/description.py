#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""One way to configure the pipeline: target + structural excludes, host="auto".

The pipeline has exactly one configuration surface, independent of whether the
loaded checkpoint is bf16 or already quantized:

======================================  ======================================
config key                              meaning
======================================  ======================================
``default`` / ``rules`` / ``exclude``   *target* format to inject, per layer
``host``                                ``"auto"`` = read the host format from
                                        the checkpoint itself (default)
======================================  ======================================

``host="auto"`` resolves the host **per layer** from the checkpoint's
``quant_model_description.json`` when it exists (quantized module -> ``int8``
host, ``FLOAT`` module -> ``bf16``/identity host) and falls back to a uniform
``bf16`` host when the checkpoint is plain float.  There is no second
"bf16 mode"/"int8 mode" configuration: the weight files decide the host format,
the config only says what to inject and where.

That mirrors the mental model: *take the existing weights, add our insertion
points.*  A layer the checkpoint quantized keeps its host quantization and gets
the target QDQ on top (insert); a layer the checkpoint left float simply gets
the target QDQ (replace) -- same config, both correct.
"""

from __future__ import annotations

import json
import os
from typing import Any

__all__ = [
    "MODELSLIM_FILENAME",
    "STRUCTURAL_EXCLUDE",
    "derive_body",
    "layer_hosts",
    "model_host_layout",
    "model_quant_layout",
    "producer_of",
    "serve_method",
    "SCALE_STYLE",
    "summarize_layout",
]

#: Filename ModelSlim (msmodelslim) writes next to the quantized weights.
MODELSLIM_FILENAME = "quant_model_description.json"

#: Config key the HF / compressed-tensors export writes instead of a description file.
#: AMCT can emit either convention: the description file (ModelSlim layout) or this key
#: (float-quantized / mxfp8 / expert_dtype fp4). Which one is present decides how the
#: runtime finds the method, so it is worth reporting rather than guessing.
HF_QUANT_CONFIG_KEY = "quantization_config"


def producer_of(model_dir: str) -> dict[str, object]:
    """Describe how this checkpoint declares its quantization.

    Returns ``{"producer": "modelslim" | "hf" | "none", "evidence": {...}}``. It never
    raises for a plain float checkpoint; it reports ``"none"``.
    """
    evidence: dict[str, object] = {}
    description = os.path.join(model_dir, MODELSLIM_FILENAME)
    evidence["description_file"] = os.path.isfile(description)
    quant_config = None
    config_path = os.path.join(model_dir, "config.json")
    try:
        with open(config_path, encoding="utf-8") as fh:
            config = json.load(fh)
        quant_config = config.get(HF_QUANT_CONFIG_KEY)
    except (OSError, ValueError):
        evidence["config_readable"] = False
    evidence["quantization_config"] = quant_config is not None
    if isinstance(quant_config, dict):
        # Keep only the fields that actually change how we treat the host.
        for key in ("quant_method", "format", "weight_block_size", "scale_fmt", "expert_dtype"):
            if key in quant_config:
                evidence[key] = quant_config[key]

    if evidence["description_file"]:
        producer = "modelslim"
    elif isinstance(quant_config, dict) and quant_config:
        producer = "hf"
    else:
        producer = "none"
    return {"producer": producer, "evidence": evidence}

#: Modules that are not part of the measured compute path; never injected.
#: (Feed-forward/attention/MoE layers are all in scope. A quantized vision tower
#: stays in scope: with per-layer host resolution its quant tensors load fine.)
STRUCTURAL_EXCLUDE = ("*embed_tokens*", "*lm_head*", "*mtp*")


#: HINTS, not an authority: which checkpoint tensor suffix a *known* ``quant_method``
#: usually carries. A method that is not listed is not thereby wrong - new methods appear
#: with new versions, and the base model plus the official source decide. The table exists
#: so the common cases can be answered offline; ``serve_method`` reports ``unverified``
#: (with a "consult the official source" instruction) rather than inventing a verdict.
#:
#: Which **checkpoint tensor suffix** each declared ``quant_method`` expects.
#:
#: Distinguish two names that are easy to conflate: the checkpoint key (what the file
#: stores) and the module parameter (what the loader builds). ``fp8`` checkpoints store
#: ``.weight_scale_inv``; the DeepSeek-V4 recipe path stores ``.scale`` while the module
#: parameter is ``weight_scale``; ModelSlim stores ``.weight_scale`` (+ ``.weight_offset``).
#:
#: ``vllm`` enforces the declared method against ``--quantization`` ("does not match the
#: quantization method specified in the `quantization` argument"), so a wrong flag fails
#: immediately; a wrong *assumption* about the tensors fails later with a missing-key error.
#: Measured shapes live in ``references/formats.md`` and ``casebook/models.md``.
SCALE_STYLE = {
    # A checkpoint key suffix is NOT the loader parameter name: ``fp8_block`` builds a
    # ``weight_scale_inv`` *parameter*, while the official DeepSeek-V4.1 checkpoint stores the
    # same scale as ``.scale`` (float8_e8m0fnu, 32x32 tiles) and lets the model loader convert
    # it. Listing only the parameter spelling reported a false "mismatch" on shipped weights.
    "fp8": (".weight_scale_inv", ".scale"),
    "deepseek_v4_fp8": (".scale", ".weight_scale", ".weight_scale_inv"),
    "ascend": (".weight_scale",),
    "mxfp8": (".scale", ".weight_scale"),
    "mxfp4": (".scale", ".weight_scale"),
}

#: every checkpoint scale suffix any known method may write
_SCALE_SUFFIXES = tuple(sorted({suffix for suffixes in SCALE_STYLE.values() for suffix in suffixes}))


def _observed_scale_suffixes(model_dir: str) -> set[str]:
    """Scale parameter suffixes present in the checkpoint index (no tensor reads)."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        with open(index, encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map") or {}
    except (OSError, ValueError):
        return set()
    found: set[str] = set()
    for name in weight_map:
        for suffix in _SCALE_SUFFIXES:
            if name.endswith(suffix):
                found.add(suffix)
    return found


def serve_method(model_dir: str) -> dict[str, object]:
    """Which ``--quantization`` value a checkpoint is self-consistent with.

    Returns the declared method, the scale suffix it must carry, the suffixes actually
    present, a verdict, and - when the declared method does not match its own tensors - the
    methods whose convention does match. This is the check that would have caught
    ``--quantization ascend`` (or no flag) on a ``.scale`` checkpoint before burning a run.
    """
    info = producer_of(model_dir)
    evidence = dict(info["evidence"])
    declared = evidence.get("quant_method")
    observed = _observed_scale_suffixes(model_dir)
    evidence["scale_suffixes"] = sorted(observed)

    expected = SCALE_STYLE.get(str(declared)) if declared else None
    if declared is None:
        verdict = "no-declared-method"
    elif not observed:
        # Nothing to compare against: the index may be missing or unsharded.
        verdict = "no-scale-tensors"
    elif expected is None:
        # Unknown method name: out of the table's knowledge, not evidence of a conflict.
        verdict = "unverified"
    elif set(expected) & observed:
        verdict = "consistent"
    else:
        verdict = "mismatch"
    matches = sorted(
        method for method, suffixes in SCALE_STYLE.items()
        if set(suffixes) & observed and method != declared
    )
    return {
        "declared_method": declared,
        "expected_scale_suffixes": list(expected or ()),
        "verdict": verdict,
        "methods_matching_observed_tensors": matches,
        "evidence": evidence,
        "hint": ("serve --quantization must equal the declared method. `mismatch` means the "
                 "checkpoint's own tensors disagree with its declared method - align them (recipe "
                 "converters rewrite quantization_config) or pick a method from "
                 "methods_matching_observed_tensors. `unverified` means the table has no row for "
                 "this method: read the official recipe / this version's registry before choosing."),
    }


def model_quant_layout(model_dir: str) -> dict[str, str]:
    """Map ``module prefix -> host quant type`` from the ModelSlim description.

    Only ``*.weight`` entries define a module's layout (scale/offset entries are
    consequences of it). Raises ``FileNotFoundError`` for a plain float
    checkpoint -- that is not an error for the pipeline, callers treat it as
    "uniform bf16 host".
    """
    path = os.path.join(model_dir, MODELSLIM_FILENAME)
    with open(path, encoding="utf-8") as fh:
        description = json.load(fh)
    layout: dict[str, str] = {}
    for name, entry in description.items():
        if not name.endswith(".weight"):
            continue
        prefix = name[: -len(".weight")]
        quant_type = entry.get("quant_type") if isinstance(entry, dict) else entry
        quant_type = str(quant_type).upper() if quant_type is not None else "FLOAT"
        previous = layout.get(prefix)
        if previous is not None and previous != quant_type:
            raise ValueError(
                f"[fake_quant_pipeline] {path}: module {prefix!r} has conflicting quant types "
                f"{previous!r} vs {quant_type!r}."
            )
        layout[prefix] = quant_type
    return layout


def model_host_layout(model_dir: str) -> dict[str, str] | None:
    """``module prefix -> host profile name`` for *model_dir*, or ``None`` (plain bf16)."""
    try:
        layout = model_quant_layout(model_dir)
    except (FileNotFoundError, OSError):
        return None
    return layer_hosts(layout)


#: ModelSlim quant types the int8 host profiles can decode -> the host that owns them.
#:
#: The mapping is deliberately **1:1**. Collapsing both onto one name is what made a static
#: ``W8A8`` checkpoint get the dynamic host's parameter declaration: static also stores a
#: per-tensor ``input_scale`` and a fused ``deq_scale``, so the two are not interchangeable
#: even though their weight layout is identical. Everything else (MXFP8 / MXFP4 / W4A16 /
#: FP8 / ...) has its own scale layout and must NOT be decoded as int8 - that silently
#: mis-scales the weights.
INT8_HOST_QUANT_TYPES = {
    "W8A8_DYNAMIC": "int8_dynamic",
    "W8A8": "int8_static",
}


#: Runtime module prefixes and checkpoint tensor names disagree on these wrappers
#: (``language_model.model.layers.0...`` vs ``model.language_model.layers.0...``), which made
#: every layer "unlisted" and pushed it onto the int8 fallback — FLOAT layers then got int8
#: zero weights. Strip the wrappers before comparing.
_WRAPPERS = ("language_model.model.", "model.language_model.", "language_model.", "model.")


def normalize_prefix(prefix: str) -> str:
    """Drop vision/language wrapper segments so checkpoint and module prefixes compare."""
    out = prefix or ""
    changed = True
    while changed:
        changed = False
        for wrapper in _WRAPPERS:
            if out.startswith(wrapper):
                out = out[len(wrapper):]
                changed = True
    return out


def layer_hosts(layout: dict[str, str]) -> dict[str, str]:
    """``module prefix -> host profile name`` from a quant-type layout (pure).

    The quant type is carried through instead of being collapsed to int8: one model may
    mix bf16, int8 and MXFP* layers, and each format needs its own decode. Types with no
    profile become ``unsupported:<TYPE>`` so the consumer fails fast instead of decoding
    them with the wrong scale layout.
    """
    hosts = {}
    for prefix, quant_type in layout.items():
        if quant_type == "FLOAT":
            host = "bf16"
        elif quant_type in INT8_HOST_QUANT_TYPES:
            host = INT8_HOST_QUANT_TYPES[quant_type]
        else:
            host = f"unsupported:{quant_type}"
        hosts[prefix] = host
        hosts.setdefault(normalize_prefix(prefix), host)   # wrapper-insensitive key
    return hosts


def summarize_layout(layout: dict[str, str]) -> dict[str, Any]:
    """Human/machine summary of the host layout (counts per quant type)."""
    counts: dict[str, int] = {}
    for quant_type in layout.values():
        counts[quant_type] = counts.get(quant_type, 0) + 1
    return {
        "modules": len(layout),
        "by_quant_type": dict(sorted(counts.items())),
        "float_modules": sorted(p for p, qt in layout.items() if qt == "FLOAT"),
        "quantized_samples": sorted(p for p, qt in layout.items() if qt != "FLOAT")[:5],
    }


def derive_body(
    *,
    weight: dict[str, Any],
    act: dict[str, Any],
    extra_exclude: list[str] | None = None,
) -> dict[str, Any]:
    """The single pipeline body: target format + structural excludes + host auto.

    Identical for bf16 and quantized checkpoints -- the host format is resolved
    per layer from the weight files at load time (``host="auto"``).
    """
    patterns = list(STRUCTURAL_EXCLUDE)
    for pattern in extra_exclude or ():
        if pattern not in patterns:
            patterns.append(pattern)
    return {
        "default": {"weight": dict(weight), "act": dict(act)},
        "exclude": [{"glob": pattern} for pattern in patterns],
        "host": "auto",
    }
