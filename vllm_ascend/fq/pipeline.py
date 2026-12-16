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
"""``quant_pipeline`` config -> per-layer :class:`LayerSpec` (host-agnostic).

This module is the single supported configuration surface of the fake-quant
pipeline. It deliberately imports neither ``vllm`` nor ``torch_npu`` so it can
be unit-tested standalone (the overlay PLAN used to call a ``core/resolve.py``; that
parallel source tree is gone and this module is authoritative).

Schema (the only supported one)::

    {
        "quant_pipeline": {
            "default": {
                "weight": {"family": "mxfp", "bits": 8},
                "act": {"family": "mxfp", "bits": 8},
                "stages": ["rtn"],
                "params": {"rht": {"matrix_size": 128, "seed": 0}},
            },
            "rules": [
                {
                    "match": {"glob": "*mlp.experts*"},
                    "weight": {"family": "int", "bits": 4},
                    "act": {"family": "int", "bits": 8},
                },
                {"match": {"regex": ".*self_attn.*"}, "act": {"family": "hifp", "bits": 8}, "stages": ["rht"]},
            ],
            "exclude": [{"glob": "*visual*"}, {"glob": "*mtp*"}],
            "inject": {"mode": "replace", "point": "before_base_quant"},
            "sidecar": {"path": "sidecar.safetensors", "stages": ["rht"]},
        }
    }

Matching precedence: explicit ``name`` > module ``type`` > ``regex``/``glob``
> ``default``. A rule's tier is the highest-precedence key in its ``match``
block; every key it names must match (AND). Every matching rule contributes and
rules are merged in precedence order (default < regex/glob < type < name), so a
more specific rule only overrides the fields it names - a name rule that sets
``weight`` keeps the ``act`` of a matching type rule. Excluded layers (and
layers with no matching rule when no ``default`` is configured) resolve to
``None`` = FLOAT: no error injection at all.

Fail-fast rules (all raise ``ValueError`` at parse or resolve time):

* unknown dtype family / algorithm stage / bits / axis or match key;
* a rule whose ``match`` block is empty or whose matcher is duplicated;
* two rules matching the same layer in the *same* tier (a conflicting
  duplicate - the config is ambiguous, so we refuse to pick one).

Merging: a rule only overrides the axes it names; ``stages`` replaces the
default stack, ``params`` is merged per top-level key (the reserved ``codec``
key is merged per axis), ``baseline`` falls back to the default then "bf16".

Reserved ``params`` keys:

* ``"codec"``: extra codec constructor kwargs per axis, e.g.
  ``{"codec": {"act": {"scale_rule": "npu_hif8"}}}`` for HiFP8;
* every other key is an algorithm stage name and holds that stage's kwargs
  (see :func:`core.algorithms.base.build_stack`).

``inject`` selects how the target error relates to the host's base format:

* ``{"mode": "replace"}`` (default, backwards compatible): the base scheme is
  replaced - the target QDQ is the only injection per axis;
* ``{"mode": "insert"}``: the host is a real W8A8 model. The base scheme
  (``W8A8_DYNAMIC``) declares the INT8 weight/scale parameters, so vLLM's
  native loader maps/slices the checkpoint; the fake-quant adapter inserts the
  target error *before* the base INT8 quantization - one target QDQ on each
  axis, then the base scheme's own INT8 path (weight re-encode with a
  **recomputed** per-output-channel scale, per-token dynamic act quant).

``inject.point`` is fixed at ``"before_base_quant"``; ``"after_base_quant"``
would need a third quantization and is rejected at parse time.

``sidecar`` (optional) names the AMCT-exported parameter file used by the
learning-based stages::

    {"path": "sidecar.safetensors", "stages": ["rht", "flatquant"]}

The loader and the tensor-naming contract live in
:mod:`fake_quant_pipeline.sidecar`; the host adapter resolves a layer's stage
kwargs and passes them to :func:`build_axis_quantizer` (``stage_params``), which
merges them over the inline ``params`` and installs preloaded transform state.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any

from .algorithms.base import build_stack
from .quantizers.axis import AxisQuantizer
from .registry import ALGO_REGISTRY, DTYPE_REGISTRY, register_dtypes
from .sidecar import SidecarSpec, apply_preloaded_transform_params
from .spec import CodecSpec, LayerSpec

__all__ = [
    "LAYER_TYPE_KEY",
    "MATCH_KEYS",
    "PipelineConfig",
    "Rule",
    "SidecarSpec",
    "build_axis_quantizer",
    "build_codec",
    "check_block_alignment",
    "merge_stage_params",
    "parse_pipeline_config",
    "parse_pipeline_file",
    "quant_pipeline_from_hf_config",
    "resolve_layer_spec",
]

#: ``type`` matchers are compared against ``type(layer).__name__``.
LAYER_TYPE_KEY = "type"
MATCH_KEYS = ("name", "type", "regex", "glob")
_BODY_KEYS = ("default", "rules", "exclude", "sidecar", "host", "hosts", "scope", "structural")
#: Removed feature; still recognised so a stale config fails with a clear reason.
_REMOVED_BODY_KEYS = ("source", "inject")
#: ``scope`` selects *which* points are injected:
#:
#: * ``"all"`` (default) - every point a rule/``default`` selects;
#: * ``"checkpoint"`` - only the points the reference checkpoint itself declares as quantized
#:   (``quant_model_description.json`` non-``FLOAT``). Use this to compare fake-quant against a
#:   real quant scheme at the same points; unquantized modules keep their native path, which is
#:   also what keeps custom kernels (e.g. the GDN projection) working.
_SCOPES = ("all", "checkpoint")

#: Keys vLLM itself requires in ``quantization_config``; they are not pipeline settings.
#: ``quant_method`` is mandatory there, so rejecting it would make the registered scheme
#: impossible to select from a checkpoint's own config.json.
_META_BODY_KEYS = ("quant_method",)
_OVERRIDE_KEYS = ("weight", "act", "stages", "params", "baseline")
_AXIS_KEYS = ("family", "bits", "block_size", "scale_dtype", "scale_rule")
_CODEC_PARAMS_KEY = "codec"

_TIER_NAME = 0
_TIER_TYPE = 1
_TIER_PATTERN = 2


# ---------------------------------------------------------------------------
# fail-fast helpers
# ---------------------------------------------------------------------------
def _codec_class(family: str) -> type:
    if not DTYPE_REGISTRY.names():
        # Dtype modules register themselves on import; do it lazily so importing
        # the host adapter does not run the overlay's "families not ported" print
        # on every server start.
        register_dtypes()
    try:
        return DTYPE_REGISTRY.get(family)
    except KeyError as exc:
        raise ValueError(
            f"[quant_pipeline] unknown dtype family {family!r}; registered families: "
            f"{DTYPE_REGISTRY.names()}. Port the family in the overlay core first."
        ) from exc


def _check_stage(name: str) -> None:
    try:
        ALGO_REGISTRY.get(name)
    except KeyError as exc:
        raise ValueError(
            f"[quant_pipeline] unknown algorithm stage {name!r}; registered stages: {ALGO_REGISTRY.names()}."
        ) from exc


def _parse_axis(raw: Any, axis: str, where: str) -> tuple[CodecSpec, dict[str, Any]]:
    """Validate one axis block; returns ``(CodecSpec, extra codec kwargs)``."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] {where}.{axis} must be an object, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - set(_AXIS_KEYS))
    if unknown:
        raise ValueError(f"[quant_pipeline] {where}.{axis} has unknown key(s) {unknown}; allowed: {list(_AXIS_KEYS)}.")
    base = CodecSpec()
    spec = CodecSpec(
        family=raw.get("family", base.family),
        bits=raw.get("bits", base.bits),
        block_size=raw.get("block_size", base.block_size),
        scale_dtype=raw.get("scale_dtype", base.scale_dtype),
    )
    extra = {key: raw[key] for key in ("scale_rule",) if key in raw}
    cls = _codec_class(spec.family)
    try:
        codec = cls(
            spec.bits,
            is_act=(axis == "act"),
            block_size=spec.block_size,
            scale_dtype=spec.scale_dtype,
            **extra,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"[quant_pipeline] invalid {where}.{axis} codec {spec.family}{spec.bits}: {exc}") from exc
    if codec.bits != spec.bits:
        raise ValueError(f"[quant_pipeline] {where}.{axis}: codec accepted bits={spec.bits} but reports {codec.bits}.")
    return spec, extra


def _parse_axis_block(raw: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Split a layer override block into codec specs plus reserved params."""
    codec_specs: dict[str, Any] = {}
    codec_extra: dict[str, dict[str, Any]] = {}
    for axis in ("weight", "act"):
        if axis not in raw:
            continue
        codec_specs[axis], extra = _parse_axis(raw[axis], axis, where)
        if extra:
            codec_extra[axis] = extra
    return {"specs": codec_specs, "codec_extra": codec_extra}


def _parse_stages(raw: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"[quant_pipeline] {where}.stages must be a list of algorithm names.")
    stages = tuple(raw)
    for name in stages:
        if not isinstance(name, str):
            raise ValueError(f"[quant_pipeline] {where}.stages entries must be strings, got {type(name).__name__}.")
        _check_stage(name)
    return stages


def _parse_params(raw: Any, where: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] {where}.params must be an object.")
    params = dict(raw)
    for key in params:
        if key == _CODEC_PARAMS_KEY:
            codec = params[key]
            if not isinstance(codec, Mapping):
                raise ValueError(f"[quant_pipeline] {where}.params.codec must be an object keyed by axis.")
            unknown_axis = sorted(set(codec) - {"weight", "act"})
            if unknown_axis:
                raise ValueError(
                    f"[quant_pipeline] {where}.params.codec has unknown axis {unknown_axis}; expected weight/act."
                )
            continue
        _check_stage(key)  # typos in per-stage params must not be silently ignored
    return params


def _merge_params(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in over.items():
        if key == _CODEC_PARAMS_KEY and isinstance(merged.get(key), Mapping) and isinstance(value, Mapping):
            codec = {axis: dict(axis_cfg) for axis, axis_cfg in merged[key].items()}
            for axis, axis_cfg in value.items():
                codec[axis] = {**codec.get(axis, {}), **dict(axis_cfg)}
            merged[key] = codec
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Matcher:
    """One ``match`` block. ``tier`` encodes the documented precedence."""

    name: str | None = None
    layer_type: str | None = None
    regex: re.Pattern[str] | None = None
    glob: str | None = None

    @property
    def tier(self) -> int:
        if self.name is not None:
            return _TIER_NAME
        if self.layer_type is not None:
            return _TIER_TYPE
        return _TIER_PATTERN

    def matches(self, prefix: str, layer_type: str | None = None) -> bool:
        if self.name is not None and prefix != self.name:
            return False
        if self.layer_type is not None and layer_type != self.layer_type:
            return False
        if self.regex is not None and self.regex.fullmatch(prefix) is None:
            return False
        return self.glob is None or fnmatchcase(prefix, self.glob)

    def describe(self) -> str:
        parts = []
        if self.name is not None:
            parts.append(f"name={self.name!r}")
        if self.layer_type is not None:
            parts.append(f"type={self.layer_type!r}")
        if self.regex is not None:
            parts.append(f"regex={self.regex.pattern!r}")
        if self.glob is not None:
            parts.append(f"glob={self.glob!r}")
        return " ".join(parts)

    def key(self) -> tuple:
        return (
            self.name,
            self.layer_type,
            self.regex.pattern if self.regex is not None else None,
            self.glob,
        )


def _matcher_specificity(matcher: Matcher) -> int:
    """How specific a matcher is (longer literal part = more specific).

    Lite configs rely on "first matching pattern wins", which allows an
    overlapping pair such as ``*self_attn*`` plus ``*self_attn.o_proj*``. The
    unified config keeps rule sets explicit instead of order-dependent, and
    resolves that overlap by picking the more specific matcher; two matchers of
    equal specificity stay a configuration error.
    """
    if matcher.name is not None:
        return len(matcher.name)
    if matcher.layer_type is not None:
        return len(matcher.layer_type)
    if matcher.regex is not None:
        return len(matcher.regex.pattern.replace("\\", "").replace(".*", ""))
    if matcher.glob is not None:
        return len(matcher.glob.replace("*", "").replace("?", "").replace("[", "").replace("]", ""))
    return 0


def _parse_matcher(raw: Any, where: str) -> Matcher:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] {where} must be an object, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - set(MATCH_KEYS))
    if unknown:
        raise ValueError(f"[quant_pipeline] {where} has unknown key(s) {unknown}; allowed: {list(MATCH_KEYS)}.")
    if not raw:
        raise ValueError(f"[quant_pipeline] {where} must name at least one of {list(MATCH_KEYS)}.")
    regex = raw.get("regex")
    if regex is not None:
        try:
            regex = re.compile(regex)
        except (re.error, TypeError) as exc:
            raise ValueError(f"[quant_pipeline] {where}.regex is not a valid regex: {exc}") from exc
    return Matcher(
        name=raw.get("name"),
        layer_type=raw.get(LAYER_TYPE_KEY),
        regex=regex,
        glob=raw.get("glob"),
    )


# ---------------------------------------------------------------------------
# defaults / overrides
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerOverrides:
    """A partial :class:`LayerSpec` (``None`` fields inherit from the default)."""

    weight: CodecSpec | None = None
    act: CodecSpec | None = None
    stages: tuple[str, ...] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    baseline: str | None = None

    def merged(self, base: LayerOverrides) -> LayerOverrides:
        return LayerOverrides(
            weight=self.weight if self.weight is not None else base.weight,
            act=self.act if self.act is not None else base.act,
            stages=self.stages if self.stages is not None else base.stages,
            params=_merge_params(base.params, self.params),
            baseline=self.baseline if self.baseline is not None else base.baseline,
        )

    def to_layer_spec(self, base: LayerOverrides | None = None) -> LayerSpec:
        merged = self.merged(base) if base is not None else self
        return LayerSpec(
            weight=merged.weight if merged.weight is not None else CodecSpec(),
            # Activation injection is opt-in: an unspecified act must stay passthrough,
            # otherwise every activation gets the target format's block quantisation on top
            # of the host's own activation quantisation.
            act=merged.act if merged.act is not None else CodecSpec(family="mxfp", bits=16),
            stages=merged.stages if merged.stages is not None else (),
            params=dict(merged.params),
            baseline=merged.baseline if merged.baseline is not None else LayerSpec().baseline,
        )


def _parse_overrides(raw: Any, where: str) -> LayerOverrides:
    if raw is None:
        return LayerOverrides()
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] {where} must be an object, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - set(_OVERRIDE_KEYS))
    if unknown:
        raise ValueError(f"[quant_pipeline] {where} has unknown key(s) {unknown}; allowed: {list(_OVERRIDE_KEYS)}.")
    parsed = _parse_axis_block(raw, where)
    params = _parse_params(raw.get("params"), where)
    if parsed["codec_extra"]:
        codec = dict(params.get(_CODEC_PARAMS_KEY, {}))
        for axis, extra in parsed["codec_extra"].items():
            codec[axis] = {**codec.get(axis, {}), **extra}
        params[_CODEC_PARAMS_KEY] = codec
    baseline = raw.get("baseline")
    if baseline is not None and not isinstance(baseline, str):
        raise ValueError(f"[quant_pipeline] {where}.baseline must be a string.")
    return LayerOverrides(
        weight=parsed["specs"].get("weight"),
        act=parsed["specs"].get("act"),
        stages=_parse_stages(raw["stages"], where) if "stages" in raw else None,
        params=params,
        baseline=baseline,
    )


HOST_MODES = ("bf16", "auto", "int8", "int8_replace", "compressed-tensors")


def _parse_host(raw: Any) -> str:
    """Resolve the host key (auto|bf16|int8|int8_replace|compressed-tensors).

    No ``inject.mode`` alias: ``int8`` is insert (native W8A8 kernel keeps running and
    the target QDQ is inserted before it) while ``int8_replace`` decodes the checkpoint
    to bf16 and computes with the target QDQ only (the native INT8 quantiser/kernel is
    replaced).  The key names the storage/quantisation route, so there is no second
    knob that could disagree with it.
    """
    host = "auto" if raw is None else raw
    if not isinstance(host, str) or host not in HOST_MODES:
        raise ValueError(f"[quant_pipeline] host must be one of {list(HOST_MODES)}, got {host!r}.")
    return host


def _parse_sidecar(raw: Any) -> SidecarSpec | None:
    """Parse the optional ``sidecar`` block (see :mod:`fake_quant_pipeline.sidecar`)."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] sidecar must be an object, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - {"path", "stages"})
    if unknown:
        raise ValueError(f"[quant_pipeline] sidecar has unknown key(s) {unknown}; allowed: path/stages.")
    if "path" not in raw:
        raise ValueError("[quant_pipeline] sidecar is missing the required 'path'.")
    stages = raw.get("stages")
    if not isinstance(stages, (list, tuple)) or not stages:
        raise ValueError(
            "[quant_pipeline] sidecar.stages must be a non-empty list naming the algorithms the file "
            'provides parameters for (e.g. ["rht"]).'
        )
    for name in stages:
        if not isinstance(name, str):
            raise ValueError(f"[quant_pipeline] sidecar.stages entries must be strings, got {type(name).__name__}.")
        _check_stage(name)  # typos must not be silently ignored
    return SidecarSpec(path=raw["path"], stages=tuple(stages))


# ---------------------------------------------------------------------------
# pipeline config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    match: Matcher
    overrides: LayerOverrides
    index: int

    def describe(self) -> str:
        return f"rules[{self.index}] ({self.match.describe()})"


#: Host formats a rule may name. ``identity`` means "no host quantisation" (bf16 compute);
#: ``delegating`` means "the checkpoint's own scheme owns the format" (compute is delegated).
HOST_FORMAT_KINDS = ("identity", "delegating", "int", "mxfp", "hifp")
_HOST_RULE_KEYS = ("match", "weight", "act", "grid")

#: The two legal int8 re-encode grids (documented side by side in codecs.py):
#: ``fresh`` derives a new symmetric grid (amax/127); ``on_grid`` reuses the host
#: calibration grid (offset-aware, and the only legal value for an asymmetric
#: checkpoint). Declaration is optional: when absent, each executor keeps its
#: current implicit default. Unknown values fail at parse time, not at load time.
_GRID_VALUES = ("fresh", "on_grid")
_HOST_AXES = ("weight", "act")


@dataclass(frozen=True)
class HostRule:
    """One ``hosts`` entry: which tensors, which axis, which host format.

    ``hosts`` exists because a single per-layer ``host`` string cannot express reality:
    a Linear can hold int4 weights with bf16 activations, a MoE layer can mix MXFP4
    experts with bf16 shared experts, and a fused projection can have per-slice scales.
    The tier/precedence mirrors :class:`Rule` so the two read the same way.
    """

    matcher: Matcher
    tier: str
    weight: Mapping[str, Any] | None = None
    act: Mapping[str, Any] | None = None
    grid: str | None = None

    def matches(self, prefix: str, layer_type: str | None) -> bool:
        return self.matcher.matches(prefix, layer_type)

    def describe(self) -> str:
        return (f"{self.matcher.describe()} weight={dict(self.weight) if self.weight else None} "
                f"act={dict(self.act) if self.act else None} grid={self.grid}")

    @property
    def specificity(self) -> int:
        return _matcher_specificity(self.matcher)


def _parse_hosts(raw: Any) -> tuple[HostRule, ...]:
    """Parse ``hosts``: ``{match, weight, act}`` describes the *host scheme pair*.

    A quantisation scheme is a pair, not two independent choices: W4A16 is "int4 weight
    storage + bf16 activation compute", W8A8 is "int8 + int8". Splitting ``axis`` per
    entry was the wrong model - what varies per axis is the *format*, while the kernel
    follows from the pair.
    """
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("[quant_pipeline] hosts must be a list of {match, axis, format} objects.")
    rules: list[HostRule] = []
    for index, item in enumerate(raw):
        where = f"hosts[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"[quant_pipeline] {where} must be an object, got {type(item).__name__}.")
        unknown = sorted(set(item) - set(_HOST_RULE_KEYS))
        if unknown:
            raise ValueError(f"[quant_pipeline] {where} has unknown key(s) {unknown}; allowed: {list(_HOST_RULE_KEYS)}.")
        if "match" not in item:
            raise ValueError(f"[quant_pipeline] {where} is missing 'match'.")
        matcher = _parse_matcher(item["match"], f"{where}.match")
        weight = _parse_host_format(item["weight"], f"{where}.weight") if "weight" in item else None
        act = _parse_host_format(item["act"], f"{where}.act") if "act" in item else None
        grid = item.get("grid")
        if grid is not None and grid not in _GRID_VALUES:
            raise ValueError(
                f"[quant_pipeline] {where} grid must be one of {list(_GRID_VALUES)} "
                f"(the two int8 re-encode grids); got {grid!r}."
            )
        if weight is None and act is None:
            raise ValueError(f"[quant_pipeline] {where} must name at least one of weight/act.")
        rules.append(
            HostRule(
                matcher=matcher,
                tier=matcher.tier,
                weight=dict(weight) if weight else None,
                act=dict(act) if act else None,
                grid=grid,
            )
        )
    return tuple(rules)


def _parse_host_format(raw: Any, where: str) -> Mapping[str, Any]:
    if isinstance(raw, str):
        raw = {"family": raw}
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] {where}.format must be an object or a family name.")
    family = raw.get("family")
    if family not in HOST_FORMAT_KINDS:
        raise ValueError(
            f"[quant_pipeline] {where}.format.family must be one of {list(HOST_FORMAT_KINDS)}, got {family!r}."
        )
    unknown = sorted(set(raw) - {"family", "bits"})
    if unknown:
        raise ValueError(f"[quant_pipeline] {where}.format has unknown key(s) {unknown}; allowed: family/bits.")
    if family in ("int", "mxfp", "hifp") and "bits" not in raw:
        raise ValueError(f"[quant_pipeline] {where}.format.bits is required for family {family!r}.")
    return dict(raw)


@dataclass(frozen=True)
class PipelineConfig:
    """Parsed ``quant_pipeline`` block; resolves one :class:`LayerSpec` per prefix."""

    default: LayerOverrides | None = None
    rules: tuple[Rule, ...] = ()
    excludes: tuple[Matcher, ...] = ()
    sidecar: SidecarSpec | None = None
    #: Host numeric format the injection chain runs on: ``bf16`` (identity host,
    #: the scheme computes in bf16), ``int8`` (the W8A8_DYNAMIC base scheme owns
    #: the int8 parameters and the int8 matmul) or ``auto`` (detected from the
    #: loaded checkpoint's quantization config). ``inject.mode`` is a deprecated
    #: alias for this key.
    host: str = "auto"
    #: Per-tensor x axis host formats (``hosts``). Resolved before ``host``: a rule that
    #: matches a (prefix, axis) wins over the single-value ``host`` / checkpoint default.
    hosts: tuple[HostRule, ...] = ()
    #: Structural insertion points (not on the Layer boundary), keyed by hook
    #: name (e.g. ``absorbed_weight``). Each value is a full :class:`LayerSpec`.
    structural: dict[str, LayerSpec] = field(default_factory=dict)
    scope: str = "all"

    def resolve_host(self, prefix: str, layer_type: str | None = None) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None] | None:
        """Host format for one (prefix, axis), most specific rule first; ``None`` = no rule.

        ``None`` means "fall through to the single-value ``host`` / the checkpoint
        description"; it does not mean bf16.
        """
        best: HostRule | None = None
        for rule in self.hosts:
            if not rule.matches(prefix, layer_type):
                continue
            if best is None or (rule.specificity, -rule.tier) > (best.specificity, -best.tier):
                best = rule
        if best is None:
            return None
        return (best.weight, best.act)

    def resolve_host_grid(self, prefix: str, layer_type: str | None = None) -> str | None:
        """Declared int8 re-encode grid of the best-matching ``hosts`` rule (work-34 M2).

        Parallel to :meth:`resolve_host` on purpose: that method's (weight, act) contract is
        pinned by tests, and grid is an optional declaration most specs never set.
        """
        best: HostRule | None = None
        for rule in self.hosts:
            if not rule.matches(prefix, layer_type):
                continue
            if best is None or (rule.specificity, -rule.tier) > (best.specificity, -best.tier):
                best = rule
        return best.grid if best is not None else None

    def resolve(self, prefix: str, layer_type: str | None = None) -> LayerSpec | None:
        """Return the layer's spec, or ``None`` when the layer must stay FLOAT.

        Excludes win over everything. Matching rules are merged in precedence
        order (default < regex/glob < type < name); two rules in the same tier
        matching the same layer is a configuration error.
        """
        if not isinstance(prefix, str):
            raise TypeError(f"[quant_pipeline] layer prefix must be a string, got {type(prefix).__name__}.")
        for matcher in self.excludes:
            if matcher.matches(prefix, layer_type):
                return None
        merged = self.default
        for tier in (_TIER_PATTERN, _TIER_TYPE, _TIER_NAME):
            hits = [rule for rule in self.rules if rule.match.tier == tier and rule.match.matches(prefix, layer_type)]
            if not hits:
                continue
            if len(hits) > 1:
                ranked = sorted(hits, key=lambda rule: _matcher_specificity(rule.match), reverse=True)
                best, runner_up = ranked[0], ranked[1]
                if _matcher_specificity(best.match) == _matcher_specificity(runner_up.match):
                    raise ValueError(
                        f"[quant_pipeline] ambiguous rules for layer {prefix!r} "
                        f"(type={layer_type!r}): " + ", ".join(rule.describe() for rule in hits) + ". "
                        "Two matchers of equal specificity match; make them distinct "
                        "(e.g. a longer glob) or drop one rule."
                    )
                hits = [best]
            merged = hits[0].overrides if merged is None else hits[0].overrides.merged(merged)
        if merged is None:
            return None
        spec = merged.to_layer_spec(None)
        grid = self.resolve_host_grid(prefix, layer_type)
        if grid is not None:
            from dataclasses import replace as _dc_replace

            spec = _dc_replace(spec, grid=grid)
        return spec

    def describe(self) -> str:
        return (
            f"host={self.host} "
            f"default={'yes' if self.default is not None else 'no'} "
            f"rules={len(self.rules)} excludes={len(self.excludes)} "
            f"sidecar={'yes' if self.sidecar is not None else 'no'} "
            f"structural={sorted(self.structural) or 'none'}"
        )


def _parse_rules(raw: Any) -> tuple[Rule, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("[quant_pipeline] rules must be a list.")
    rules: list[Rule] = []
    seen: dict[tuple, int] = {}
    for index, item in enumerate(raw):
        where = f"rules[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"[quant_pipeline] {where} must be an object, got {type(item).__name__}.")
        unknown = sorted(set(item) - {"match", *_OVERRIDE_KEYS})
        if unknown:
            raise ValueError(f"[quant_pipeline] {where} has unknown key(s) {unknown}.")
        if "match" not in item:
            raise ValueError(f"[quant_pipeline] {where} is missing the required 'match' block.")
        matcher = _parse_matcher(item["match"], f"{where}.match")
        key = matcher.key()
        if key in seen:
            raise ValueError(
                f"[quant_pipeline] {where} duplicates the matcher of rules[{seen[key]}] "
                f"({matcher.describe()}); drop one of them."
            )
        seen[key] = index
        rules.append(
            Rule(
                match=matcher,
                overrides=_parse_overrides({k: v for k, v in item.items() if k != "match"}, where),
                index=index,
            )
        )
    return tuple(rules)


def _parse_excludes(raw: Any) -> tuple[Matcher, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("[quant_pipeline] exclude must be a list.")
    return tuple(_parse_matcher(item, f"exclude[{index}]") for index, item in enumerate(raw))


#: Structural hooks that actually have a call site in this backend version. A hook that is
#: only *declared* (like kv_cache) is rejected while parsing the config: failing during engine
#: init looks the same as a modelling bug, failing while reading the config does not.
WIRED_STRUCTURAL_HOOKS = ("absorbed_weight",)


def _parse_scope(raw: Any) -> str:
    if raw is None:
        return "all"
    if raw not in _SCOPES:
        raise ValueError(f"[quant_pipeline] scope must be one of {list(_SCOPES)}, got {raw!r}.")
    return raw


def _parse_structural(raw: Any, default: LayerOverrides | None) -> dict[str, LayerSpec]:
    """Parse ``quant_pipeline.structural``: hook name -> full LayerSpec."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("[quant_pipeline] structural must be an object of hook_name -> spec.")
    parsed: dict[str, LayerSpec] = {}
    for name, item in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"[quant_pipeline] structural hook names must be non-empty strings, got {name!r}.")
        if name not in WIRED_STRUCTURAL_HOOKS:
            raise ValueError(
                f"[quant_pipeline] structural hook {name!r} has no call site in this backend version; "
                f"wired hooks: {list(WIRED_STRUCTURAL_HOOKS)}. Remove it from the config instead of "
                "expecting a silent no-op."
            )
        parsed[name] = _parse_overrides(item, f"structural.{name}").to_layer_spec(default)
    return parsed


def parse_pipeline_config(raw: Mapping[str, Any] | None) -> PipelineConfig:
    """Validate and parse a ``quant_pipeline`` block (or a dict containing one)."""
    if raw is None:
        raise ValueError(
            "[quant_pipeline] no config found. Put a 'quant_pipeline' block in the model "
            "config's quantization_config, or pass --hf-overrides "
            '\'{"quantization_config_file": "<pipeline.json>"}\'.'
        )
    if not isinstance(raw, Mapping):
        raise ValueError(f"[quant_pipeline] config must be an object, got {type(raw).__name__}.")
    if "quant_pipeline" in raw:
        body = raw["quant_pipeline"]
    elif set(raw) & set(_BODY_KEYS):
        body = raw  # inner form: the pipeline block itself was passed
    else:
        raise ValueError(
            f"[quant_pipeline] config not found: expected a 'quant_pipeline' block (got keys {sorted(raw)})."
        )
    if not isinstance(body, Mapping):
        raise ValueError(f"[quant_pipeline] 'quant_pipeline' must be an object, got {type(body).__name__}.")
    body = {key: value for key, value in body.items() if key not in _META_BODY_KEYS}
    removed = sorted(set(body) & set(_REMOVED_BODY_KEYS))
    if removed:
        raise ValueError(
            f"[quant_pipeline] removed key(s) {removed}: 'source'/'transcode' and 'inject' are gone. "
            "Quantized hosts are handled by host=auto plus the per-layer decode; the insertion form "
            "follows host, there is no mode switch."
        )
    unknown = sorted(set(body) - set(_BODY_KEYS))
    if unknown:
        raise ValueError(f"[quant_pipeline] unknown key(s) {unknown}; allowed: {list(_BODY_KEYS)}.")
    if "default" not in body and "rules" not in body:
        raise ValueError("[quant_pipeline] needs at least one of 'default' / 'rules'.")
    default = _parse_overrides(body["default"], "default") if "default" in body else None
    return PipelineConfig(
        default=default,
        rules=_parse_rules(body.get("rules")),
        excludes=_parse_excludes(body.get("exclude")),
        sidecar=_parse_sidecar(body.get("sidecar")),
        host=_parse_host(body.get("host")),
        hosts=_parse_hosts(body.get("hosts")),
        structural=_parse_structural(body.get("structural"), default),
        scope=_parse_scope(body.get("scope")),
    )


def parse_pipeline_file(path: str) -> PipelineConfig:
    """Parse a JSON file holding the ``quant_pipeline`` block (or a dict with one)."""
    with open(path, encoding="utf-8") as handle:
        return parse_pipeline_config(json.load(handle))


def quant_pipeline_from_hf_config(hf_config: Any) -> Mapping[str, Any] | None:
    """Return the raw ``quant_pipeline`` body from a HF config, or ``None``.

    Checked locations, in order: ``hf_config.quant_pipeline`` then
    ``hf_config.quantization_config["quant_pipeline"]``. Only a mapping is
    accepted for the top-level attribute (it is not a documented HF field, so a
    non-mapping value simply means "not configured"); a non-mapping value inside
    ``quantization_config`` is a hard error because that is our documented spot.
    """
    if hf_config is None:
        return None
    raw = getattr(hf_config, "quant_pipeline", None)
    if not isinstance(raw, Mapping):
        raw = None
    if raw is None:
        quant_config = getattr(hf_config, "quantization_config", None)
        if isinstance(quant_config, Mapping):
            raw = quant_config.get("quant_pipeline")
            if raw is not None and not isinstance(raw, Mapping):
                raise ValueError(f"[quant_pipeline] 'quant_pipeline' must be an object, got {type(raw).__name__}.")
    return raw


def resolve_layer_spec(config: PipelineConfig, prefix: str, layer_type: str | None = None) -> LayerSpec | None:
    """Module-level alias of :meth:`PipelineConfig.resolve`."""
    return config.resolve(prefix, layer_type)


# ---------------------------------------------------------------------------
# codec / quantizer construction
# ---------------------------------------------------------------------------
def build_codec(axis: CodecSpec, is_act: bool, extra: Mapping[str, Any] | None = None):
    """Instantiate the codec for one axis (``extra`` = reserved ``params.codec``)."""
    if not isinstance(axis, CodecSpec):
        raise TypeError(f"[quant_pipeline] expected CodecSpec, got {type(axis).__name__}.")
    cls = _codec_class(axis.family)
    try:
        return cls(
            axis.bits,
            is_act=is_act,
            block_size=axis.block_size,
            scale_dtype=axis.scale_dtype,
            **dict(extra or {}),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"[quant_pipeline] cannot build {axis.family}{axis.bits} codec: {exc}") from exc


def codec_extras(spec: LayerSpec, axis: str) -> dict[str, Any]:
    """Per-axis codec constructor extras carried in ``spec.params["codec"]``."""
    codec = spec.params.get(_CODEC_PARAMS_KEY, {})
    if not isinstance(codec, Mapping):
        raise ValueError(f"[quant_pipeline] reserved params key 'codec' must be an object, got {type(codec).__name__}.")
    axis_cfg = codec.get(axis, {})
    if not isinstance(axis_cfg, Mapping):
        raise ValueError(f"[quant_pipeline] params.codec.{axis} must be an object.")
    return dict(axis_cfg)


def merge_stage_params(base: Mapping[str, Any], extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge sidecar-resolved stage kwargs over the layer's inline ``params``.

    ``extra`` wins per key; the base mapping is never mutated (``LayerSpec`` is
    shared between forward calls).
    """
    merged = {key: (dict(value) if isinstance(value, Mapping) else value) for key, value in base.items()}
    for stage, kwargs in (extra or {}).items():
        current = merged.get(stage)
        merged[stage] = {**dict(current or {}), **dict(kwargs)}
    return merged


def build_axis_quantizer(
    spec: LayerSpec,
    axis: str,
    tp_size: int = 1,
    stage_params: Mapping[str, Any] | None = None,
) -> AxisQuantizer:
    """``algorithm stack -> exactly one QDQ`` for one axis of one layer.

    ``stage_params`` carries the sidecar-resolved kwargs (see
    :mod:`fake_quant_pipeline.sidecar`); they are merged over ``spec.params``
    and any preloaded transform state (RHT signs) is installed on the built
    transforms.
    """
    if axis not in ("weight", "act"):
        raise ValueError(f"[quant_pipeline] axis must be 'weight' or 'act', got {axis!r}.")
    axis_spec = spec.weight if axis == "weight" else spec.act
    codec = build_codec(axis_spec, is_act=(axis == "act"), extra=codec_extras(spec, axis))
    params = merge_stage_params(spec.params, stage_params)
    transforms = build_stack(list(spec.stages), params)
    apply_preloaded_transform_params(transforms)
    return AxisQuantizer(codec, transforms, params)


def check_block_alignment(codec, last_dim: int, tp_size: int = 1, where: str = "") -> None:
    """MX / grouped formats need ``last_dim % (block * tp_size) == 0``.

    Sequential codecs (``int`` per-channel, ``hifp``) have no block and pass.
    ``bits=16`` is a passthrough and is exempt as well.
    """
    if getattr(codec, "passthrough", False):
        return
    block = getattr(codec, "block_size", None)
    if not block or int(block) <= 1:
        return
    tp_size = max(int(tp_size), 1)
    need = int(block) * tp_size
    if int(last_dim) % need:
        raise ValueError(
            f"[fake_quant_pipeline] {where or 'layer'}: last dim {last_dim} is not divisible by "
            f"block_size {block} * tp_size {tp_size} = {need}. MX/grouped fake-quant requires "
            f"last_dim % (block_size * tp_size) == 0; change the format/block size or TP."
        )
