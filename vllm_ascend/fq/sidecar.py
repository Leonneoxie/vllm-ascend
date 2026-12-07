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
"""Sidecar loader: checkpoint-exported algorithm state -> ``build_stack`` kwargs.

The learning-based algorithms do not reconstruct their parameters from the
checkpoint weights: AMCT exports them next to the model (a ``*.safetensors``
"sidecar") and runtimes must **load** them (PLAN section 3.1). This module owns
that contract on the consuming side.

Config entry (the only supported form)::

    "quant_pipeline": {
        "sidecar": {"path": "sidecar.safetensors", "stages": ["rht", "flatquant"]},
        ...
    }

``stages`` lists every algorithm whose parameters this file provides. A stage
listed there MUST resolve for every layer that uses it - a missing key raises
``KeyError`` instead of silently regenerating parameters (which would no longer
match the AMCT calibration). Relative ``path`` values are resolved against the
process working directory; use an absolute path when serving from elsewhere.

Tensor names (``<prefix>`` is the layer's module path, e.g.
``model.layers.0.mlp.down_proj``; every AMCT-exported field name is used
verbatim, matching the ``feat/lht-rht-final`` / master exporters):

============ ============================================ ===========================
stage        required fields                              optional fields
============ ============================================ ===========================
``rht``      ``rht_signs`` (int8, numel == ``rht_size``)   ``rht_size``
``lht``      ``transform_weight`` (K x K, orthogonal)      -
``flatquant`` ``left_trans``, ``right_trans`` (square)     ``diag_scale``, ``left_dim``,
                                                          ``right_dim``
``omniquant`` ``log_scale`` (feature dim)                  -
============ ============================================ ===========================

Linear layers use ``<prefix>.<field>``. MoE layers run one GEMM per axis, so
their keys carry the GEMM name: ``<prefix>.w13.<field>`` (gate/up) and
``<prefix>.w2.<field>`` (down). RHT signs are GEMM- and expert-independent in
the AMCT export (seed 0, ``float()`` maths), hence a single
``<prefix>.rht_signs`` covers both GEMMs.

Expert stacking: a MoE sidecar tensor may carry a leading **logical expert**
dimension (``[num_logical_experts, ...]``). The local physical slot ``p`` of
``layer.ascend_expert_map`` consumes row ``logical(p)``; v0.30's
``ascend_expert_map`` maps logical -> physical, so it is inverted here. Tensors
without that leading dimension are shared by every expert.

Deviations from the "patch the core" rule (the vendored core is byte-identical
to the overlay and stays untouched):

* ``core.Rht`` can only regenerate signs from ``seed``; it has no
  preloaded-signs constructor argument. The loaded signs are therefore passed
  through ``**params`` under :data:`PRELOADED_SIGNS_KEY` and installed on the
  transform by :func:`apply_preloaded_transform_params` (called from
  ``build_axis_quantizer``). The loaded signs remain the authority and are
  additionally verified against the seed-0 regeneration, so a sidecar exported
  from a different seed/matrix fails loudly instead of producing a silently
  different transform.
* ``core.algorithms._ops`` has no ``get_decompose_dim`` helper, so absent
  ``left_dim``/``right_dim`` sidecar entries are derived from the FlatQuant
  matrix shapes and validated with ``left_dim * right_dim == feature_dim``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .algorithms.rotations import Rht

__all__ = [
    "MOE_GEMMS",
    "PRELOADED_SIGNS_KEY",
    "SIDECAR_STAGES",
    "SidecarSpec",
    "apply_preloaded_transform_params",
    "check_stage_coverage",
    "layer_prefix",
    "load_sidecar_tensors",
    "logical_expert_for_slot",
    "physical_to_logical_experts",
    "prefix_candidates",
    "resolve_stage_params",
]

#: Algorithms whose parameters come from a sidecar (one entry per stage contract).
SIDECAR_STAGES = ("rht", "lht", "flatquant", "omniquant")
#: MoE GEMM selectors used in sidecar keys (``<prefix>.w13.<field>``).
MOE_GEMMS = ("w13", "w2")
#: Internal params key carrying preloaded RHT signs (see the module docstring).
PRELOADED_SIGNS_KEY = "signs"

_SIGN_VALUES = (-1, 1)


# ---------------------------------------------------------------------------
# config-side spec
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SidecarSpec:
    """One sidecar file plus the algorithm stages it provides parameters for."""

    path: str
    stages: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError(f"[fake_quant_pipeline] sidecar.path must be a non-empty string, got {self.path!r}.")
        if not isinstance(self.stages, (tuple, list)) or not self.stages:
            raise ValueError(
                "[fake_quant_pipeline] sidecar.stages must be a non-empty list of algorithm names; "
                f"algorithms that consume sidecar parameters are {list(SIDECAR_STAGES)}."
            )
        for name in self.stages:
            if name not in SIDECAR_STAGES:
                raise ValueError(
                    f"[fake_quant_pipeline] sidecar.stages contains {name!r}, which does not consume sidecar "
                    f"parameters; allowed: {list(SIDECAR_STAGES)}."
                )
        if len(set(self.stages)) != len(self.stages):
            raise ValueError(f"[fake_quant_pipeline] sidecar.stages has duplicates: {list(self.stages)}.")

    def describe(self) -> str:
        return f"path={self.path!r} stages={list(self.stages)}"


# ---------------------------------------------------------------------------
# loading (one immutable copy per worker process)
# ---------------------------------------------------------------------------
_LOADED: dict[str, dict[str, torch.Tensor]] = {}


def load_sidecar_tensors(spec: SidecarSpec | str) -> dict[str, torch.Tensor]:
    """Load (and cache) the sidecar tensors; raises ``FileNotFoundError``."""
    path = spec.path if isinstance(spec, SidecarSpec) else spec
    resolved = os.path.abspath(os.path.expanduser(path))
    cached = _LOADED.get(resolved)
    if cached is not None:
        return cached
    if not os.path.isfile(resolved):
        raise FileNotFoundError(
            f"[fake_quant_pipeline] sidecar not found: {path!r} (resolved to {resolved!r}). "
            "Point quant_pipeline.sidecar.path at the AMCT-exported safetensors file."
        )
    from safetensors.torch import load_file

    tensors = load_file(resolved)
    _LOADED[resolved] = tensors
    return tensors


# ---------------------------------------------------------------------------
# layer prefix matching
# ---------------------------------------------------------------------------
def layer_prefix(layer: torch.nn.Module) -> str:
    """Module path of a Linear (``prefix``) or MoE (``prefix``/``layer_name``) layer."""
    return getattr(layer, "prefix", "") or getattr(layer, "layer_name", "") or ""


def prefix_candidates(prefix: str) -> tuple[str, ...]:
    """Map a vLLM layer prefix onto the prefixes AMCT exporters emit.

    Handles the fused ``gate_up_proj`` (exported as the two logical
    ``gate_proj``/``up_proj`` modules), the ``model.`` wrapper and the
    ``language_model.model.`` <-> ``model.language_model.`` swap used by
    multi-modal / text-backbone wrappers.
    """
    logical = [prefix]
    if prefix.endswith(".gate_up_proj"):
        stem = prefix.removesuffix(".gate_up_proj")
        logical.extend([f"{stem}.gate_proj", f"{stem}.up_proj"])
    candidates: list[str] = []
    for candidate in logical:
        variants = [candidate, f"model.{candidate}"]
        if "language_model.model." in candidate:
            variants.append(candidate.replace("language_model.model.", "model.language_model."))
        if "model.language_model." in candidate:
            variants.append(candidate.replace("model.language_model.", "language_model.model."))
        for variant in list(variants):
            # The export may also be rooted directly at the text backbone.
            for head in ("language_model.model.", "model.language_model.", "model."):
                stripped = variant.removeprefix(head)
                if stripped != variant:
                    variants.append(stripped)
                    break
        candidates.extend(variants)
    return tuple(dict.fromkeys(candidate for candidate in candidates if candidate and not candidate.startswith(".")))


def apply_preloaded_transform_params(transforms: Sequence[Any]) -> None:
    """Install sidecar-loaded transform state the core constructor cannot take.

    ``core.Rht`` only accepts ``matrix_size``/``seed`` and always regenerates
    the Rademacher signs from the seed. The loader therefore hands the exported
    signs through ``**params`` (``core.Transform`` stores unknown kwargs in
    ``self.params``) and this function moves them onto the instance. The vendored
    core stays byte-identical; see the module docstring for the deviation note.
    """
    for transform in transforms:
        extra = getattr(transform, "params", None)
        if not isinstance(extra, dict):
            continue
        signs = extra.pop(PRELOADED_SIGNS_KEY, None)
        if signs is None:
            continue
        if not hasattr(transform, "signs"):
            raise ValueError(
                f"[fake_quant_pipeline] {type(transform).__name__} does not support preloaded signs, but the "
                "stage params carry them. Remove the sidecar 'rht_signs' entry or fix the stage name."
            )
        transform.signs = signs


def _find_tensor(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    suffix: str,
) -> tuple[str, torch.Tensor] | None:
    """Find ``<candidate>.<suffix>``; fused-projection duplicates must agree."""
    keys = [f"{candidate}.{suffix}" for candidate in candidates]
    matches = [(key, tensors[key]) for key in dict.fromkeys(keys) if key in tensors]
    if not matches:
        return None
    if len(matches) > 1:
        first_key, first_value = matches[0]
        first_fp32 = first_value.to(torch.float32)
        for key, value in matches[1:]:
            if value.shape != first_value.shape or not torch.allclose(
                value.to(torch.float32), first_fp32, rtol=1e-5, atol=1e-8
            ):
                raise ValueError(
                    f"[fake_quant_pipeline] sidecar fused-projection parameter {suffix!r} is ambiguous: "
                    f"{first_key!r} and {key!r} carry different values. vLLM runs ONE fused module with a "
                    "single transform, so diverging per-projection transforms cannot be honoured; re-export "
                    "the sidecar with one shared transform."
                )
    return matches[0]


def _required(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    suffix: str,
    where: str,
) -> torch.Tensor:
    match = _find_tensor(tensors, candidates, suffix)
    if match is None:
        tried = [f"{candidate}.{suffix}" for candidate in candidates]
        raise KeyError(
            f"[fake_quant_pipeline] sidecar is missing required parameter {suffix!r} for {where}; "
            f"tried keys: {tried}. Refusing to fall back to generated parameters while a sidecar is "
            "provided - the run would no longer match the AMCT calibration."
        )
    return match[1]


def _suffix(gemm: str | None, field: str) -> str:
    return field if gemm is None else f"{gemm}.{field}"


# ---------------------------------------------------------------------------
# expert map (logical -> physical in v0.30, inverted here to physical -> logical)
# ---------------------------------------------------------------------------
def physical_to_logical_experts(expert_map: torch.Tensor | Sequence[int] | None) -> dict[int, int] | None:
    """Invert ``ascend_expert_map`` (logical -> local physical slot or -1)."""
    if expert_map is None:
        return None
    values = expert_map.detach().to("cpu").tolist() if isinstance(expert_map, torch.Tensor) else list(expert_map)
    mapping: dict[int, int] = {}
    for logical, physical in enumerate(values):
        physical = int(physical)
        if physical < 0:
            continue
        if physical in mapping:
            raise ValueError(
                f"[fake_quant_pipeline] ascend_expert_map maps logical experts {mapping[physical]} and "
                f"{logical} to the same physical slot {physical}; the sidecar parameter assignment would "
                "be ambiguous."
            )
        mapping[physical] = logical
    return mapping


def logical_expert_for_slot(
    expert_map: torch.Tensor | Sequence[int] | None,
    slot: int,
    *,
    where: str = "",
) -> int:
    """Return the logical expert id hosted in local physical slot ``slot``."""
    mapping = physical_to_logical_experts(expert_map)
    if mapping is None:
        return int(slot)
    if int(slot) not in mapping:
        raise KeyError(
            f"[fake_quant_pipeline] {where or 'layer'}: physical expert slot {slot} is not covered by "
            f"ascend_expert_map (mapped slots: {sorted(mapping)}). The sidecar parameter for that slot "
            "cannot be resolved."
        )
    return mapping[int(slot)]


# ---------------------------------------------------------------------------
# per-stage parameter resolution
# ---------------------------------------------------------------------------
def _select_expert(
    value: torch.Tensor,
    *,
    field: str,
    where: str,
    logical_expert: int | None,
    num_experts: int | None,
    is_shared: Any,
    expected: str,
) -> torch.Tensor:
    """Select one expert's row from a possibly expert-stacked sidecar tensor."""
    if is_shared(value):
        return value
    if logical_expert is not None:
        if num_experts is None:
            raise ValueError(
                f"[fake_quant_pipeline] sidecar {field!r} for {where} looks expert-stacked "
                f"(shape {tuple(value.shape)}) but the number of logical experts is unknown."
            )
        if value.ndim >= 2 and value.shape[0] == num_experts:
            return value[int(logical_expert)]
    raise ValueError(
        f"[fake_quant_pipeline] sidecar {field!r} for {where} must be {expected}, got shape "
        f"{tuple(value.shape)}. Expert-stacked exports use a leading dimension equal to the "
        f"number of logical experts ({num_experts})."
    )


def _check_square(value: torch.Tensor, field: str, where: str) -> None:
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar {field!r} for {where} must be a square 2-D matrix, "
            f"got shape {tuple(value.shape)}."
        )


def _rht_kwargs(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    where: str,
    feature_dim: int,
) -> dict[str, Any]:
    signs = _required(tensors, candidates, "rht_signs", where)
    size_match = _find_tensor(tensors, candidates, "rht_size")
    matrix_size = int(size_match[1].reshape(-1)[0].item()) if size_match is not None else signs.numel()
    if signs.dtype != torch.int8:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar 'rht_signs' for {where} must be int8 (AMCT contract), got {signs.dtype}."
        )
    if signs.ndim != 1:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar 'rht_signs' for {where} must be 1-D, got shape {tuple(signs.shape)}."
        )
    if signs.numel() != matrix_size:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar 'rht_signs' for {where} has {signs.numel()} values but "
            f"rht_size is {matrix_size} (AMCT exports one sign per matrix row)."
        )
    invalid = [int(value) for value in signs.unique().tolist() if int(value) not in _SIGN_VALUES]
    if invalid:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar 'rht_signs' for {where} must contain only -1/+1, found {invalid[:8]}."
        )
    if feature_dim % matrix_size:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar 'rht_size' {matrix_size} for {where} does not divide the "
            f"feature dim {feature_dim}."
        )
    reference = Rht(matrix_size=matrix_size, seed=0).signs
    if not torch.equal(signs.to(torch.int8), reference):
        raise ValueError(
            f"[fake_quant_pipeline] sidecar 'rht_signs' for {where} does not match the seed-0 Rademacher "
            f"signs for matrix_size {matrix_size}. The sidecar was exported with a different seed/size; "
            "re-export the signs (or fix rht_size) before running - otherwise the configured stack would "
            "no longer match the AMCT calibration."
        )
    # The loaded signs are the authority and are installed on the transform later
    # (the core Rht constructor only knows the seed).
    return {"matrix_size": matrix_size, "seed": 0, PRELOADED_SIGNS_KEY: signs}


def _lht_kwargs(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    where: str,
    feature_dim: int,
    *,
    gemm: str | None,
    logical_expert: int | None,
    num_experts: int | None,
) -> dict[str, Any]:
    field = "transform_weight"
    value = _required(tensors, candidates, _suffix(gemm, field), where)
    value = _select_expert(
        value,
        field=field,
        where=where,
        logical_expert=logical_expert,
        num_experts=num_experts,
        is_shared=lambda tensor: tensor.ndim == 2,
        expected="a square 2-D matrix (K x K)",
    )
    if not value.is_floating_point():
        raise ValueError(
            f"[fake_quant_pipeline] sidecar {field!r} for {where} must be floating point, got {value.dtype}."
        )
    _check_square(value, field, where)
    matrix_size = value.shape[0]
    if feature_dim % matrix_size:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar {field!r} for {where} has size {matrix_size}, which does not "
            f"divide the feature dim {feature_dim}."
        )
    return {"matrix": value}


def _flatquant_kwargs(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    where: str,
    feature_dim: int,
    *,
    gemm: str | None,
    logical_expert: int | None,
    num_experts: int | None,
) -> dict[str, Any]:
    def _matrix(field: str) -> torch.Tensor:
        value = _required(tensors, candidates, _suffix(gemm, field), where)
        value = _select_expert(
            value,
            field=field,
            where=where,
            logical_expert=logical_expert,
            num_experts=num_experts,
            is_shared=lambda tensor: tensor.ndim == 2,
            expected="a square 2-D matrix",
        )
        if not value.is_floating_point():
            raise ValueError(
                f"[fake_quant_pipeline] sidecar {field!r} for {where} must be floating point, got {value.dtype}."
            )
        _check_square(value, field, where)
        return value

    left = _matrix("left_trans")
    right = _matrix("right_trans")
    left_dim = _sidecar_scalar(tensors, candidates, "left_dim", where, default=left.shape[0])
    right_dim = _sidecar_scalar(tensors, candidates, "right_dim", where, default=right.shape[0])
    if left.shape[0] != left_dim or right.shape[0] != right_dim:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar FlatQuant dims for {where} disagree with the matrices: "
            f"left_dim={left_dim} (matrix {left.shape[0]}), right_dim={right_dim} (matrix {right.shape[0]})."
        )
    if left_dim * right_dim != feature_dim:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar FlatQuant transform for {where} decomposes the feature dim as "
            f"{left_dim} x {right_dim}, but the layer's feature dim is {feature_dim}. "
            "(The core has no get_decompose_dim helper; the dims are derived from the exported matrices.)"
        )
    kwargs: dict[str, Any] = {
        "left_trans": left,
        "right_trans": right,
        "left_dim": left_dim,
        "right_dim": right_dim,
    }
    diag = _find_tensor(tensors, candidates, _suffix(gemm, "diag_scale"))
    if diag is not None:
        value = _select_expert(
            diag[1],
            field="diag_scale",
            where=where,
            logical_expert=logical_expert,
            num_experts=num_experts,
            is_shared=lambda tensor: tensor.numel() == left_dim * right_dim,
            expected=f"{left_dim * right_dim} values (left_dim * right_dim)",
        )
        if value.numel() != left_dim * right_dim:
            raise ValueError(
                f"[fake_quant_pipeline] sidecar 'diag_scale' for {where} has {value.numel()} values, "
                f"expected {left_dim * right_dim} (left_dim * right_dim)."
            )
        if not value.is_floating_point():
            raise ValueError(
                f"[fake_quant_pipeline] sidecar 'diag_scale' for {where} must be floating point, got {value.dtype}."
            )
        kwargs["diag_scale"] = value
    return kwargs


def _omniquant_kwargs(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    where: str,
    feature_dim: int,
    *,
    gemm: str | None,
    logical_expert: int | None,
    num_experts: int | None,
) -> dict[str, Any]:
    field = "log_scale"
    log_scale = _required(tensors, candidates, _suffix(gemm, field), where)
    value = _select_expert(
        log_scale,
        field=field,
        where=where,
        logical_expert=logical_expert,
        num_experts=num_experts,
        is_shared=lambda tensor: tensor.numel() == feature_dim,
        expected=f"{feature_dim} values (the feature dim)",
    )
    if not value.is_floating_point():
        raise ValueError(
            f"[fake_quant_pipeline] sidecar {field!r} for {where} must be floating point, got {value.dtype}."
        )
    if value.numel() != feature_dim:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar {field!r} for {where} has {value.numel()} values, "
            f"expected the feature dim {feature_dim}."
        )
    scale = torch.exp(value.to(torch.float32)).clamp(1e-4, 1e4)
    return {"scale": scale}


def _sidecar_scalar(
    tensors: Mapping[str, torch.Tensor],
    candidates: Sequence[str],
    field: str,
    where: str,
    *,
    default: int,
) -> int:
    match = _find_tensor(tensors, candidates, field)
    if match is None:
        return int(default)
    value = match[1]
    if value.numel() != 1:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar {field!r} for {where} must be a scalar, got shape {tuple(value.shape)}."
        )
    return int(value.reshape(-1)[0].item())


_STAGE_BUILDERS = {
    "lht": _lht_kwargs,
    "flatquant": _flatquant_kwargs,
    "omniquant": _omniquant_kwargs,
}


def resolve_stage_params(
    sidecar: SidecarSpec,
    stages: Sequence[str],
    *,
    prefix: str,
    feature_dim: int,
    gemm: str | None = None,
    slot: int | None = None,
    expert_map: torch.Tensor | Sequence[int] | None = None,
    num_experts: int | None = None,
    where: str = "",
) -> dict[str, dict[str, Any]]:
    """Return ``{stage: kwargs}`` for the sidecar-covered stages of one layer axis.

    Args:
        sidecar: the parsed config entry.
        stages: the layer's ordered algorithm stack.
        prefix: the layer's module path.
        feature_dim: the reduction (last) dimension of this axis.
        gemm: MoE GEMM selector (``"w13"``/``"w2"``); ``None`` for a Linear layer.
        slot: local physical expert slot to resolve (MoE only); ``None`` for a
            layer-shared resolution.
        expert_map: ``layer.ascend_expert_map`` (logical -> physical) for MoE.
        num_experts: number of logical experts in a stacked export (MoE only).
        where: diagnostic location used in error messages.

    Raises:
        KeyError: a covered stage's required parameter is missing from the file.
        ValueError: a parameter has the wrong shape/dtype/value for the layer.
    """
    if not isinstance(prefix, str) or not prefix:
        raise ValueError(f"[fake_quant_pipeline] sidecar resolution for {where or 'layer'} needs a layer prefix.")
    if not isinstance(feature_dim, int) or feature_dim <= 0:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar resolution for {where or prefix} needs a positive feature dim."
        )
    if gemm is not None and gemm not in MOE_GEMMS:
        raise ValueError(f"[fake_quant_pipeline] MoE GEMM selector must be one of {list(MOE_GEMMS)}, got {gemm!r}.")
    covered = tuple(stage for stage in stages if stage in sidecar.stages)
    if not covered:
        return {}
    if slot is not None and num_experts is None:
        raise ValueError(
            f"[fake_quant_pipeline] sidecar resolution for {where or prefix} needs num_experts to pick a "
            "local expert slot out of a stacked export."
        )
    logical_expert = None if slot is None else logical_expert_for_slot(expert_map, slot, where=where)
    tensors = load_sidecar_tensors(sidecar)
    candidates = prefix_candidates(prefix)
    params: dict[str, dict[str, Any]] = {}
    for stage in covered:
        if stage == "rht":
            params[stage] = _rht_kwargs(tensors, candidates, where, feature_dim)
            continue
        builder = _STAGE_BUILDERS[stage]
        params[stage] = builder(
            tensors,
            candidates,
            where,
            feature_dim,
            gemm=gemm,
            logical_expert=logical_expert,
            num_experts=num_experts,
        )
    return params


def check_stage_coverage(spec: Any, sidecar: SidecarSpec | None, where: str = "") -> None:
    """Fail fast when a sidecar stage would silently fall back to generated params.

    Every stage listed in ``sidecar.stages`` must resolve for each layer that
    uses it (``resolve_stage_params`` raises ``KeyError`` otherwise). This guard
    covers the reverse case: a sidecar-consuming stage in the layer's stack that
    the sidecar does not provide, with no inline ``params`` either - e.g. ``rht``
    would otherwise regenerate seed-0 signs without saying so.
    """
    if sidecar is None:
        return
    inline = getattr(spec, "params", None) or {}
    for stage in getattr(spec, "stages", ()):  # noqa: SIM118 - tolerate any sequence type
        if stage not in SIDECAR_STAGES or stage in sidecar.stages:
            continue
        if inline.get(stage):
            continue
        raise ValueError(
            f"[fake_quant_pipeline] {where or 'layer'}: stage {stage!r} has no parameters. The sidecar "
            f"provides {list(sidecar.stages)} only, and there are no inline params.{stage!r}. Add "
            f"{stage!r} to quant_pipeline.sidecar.stages or configure params.{stage!r} explicitly."
        )
