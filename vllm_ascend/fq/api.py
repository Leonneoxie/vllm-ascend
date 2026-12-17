"""Frozen public API — the *only* surface a runtime or an invasive patch may call.

Design contract
---------------
* Everything an injector needs lives behind these four functions; a patched
  ``forward``/``load_weights`` contains exactly one call and **no** codec or
  naming logic of its own;
* every function takes the same ``spec`` mapping, so *how* we reach the
  injection point (plugin config / overlay checkpoint / runtime hook / invasive
  patch) never changes *what* gets injected;
* adding an injection axis means adding a function here, not inventing a new
  convention in a patch.

The later stages (activation axis, cache points) are deliberately declared and
unimplemented: callers get a clear error instead of silently injecting nothing.
"""

from __future__ import annotations

import json
import os
from typing import Any

_ENV_SPEC = "FQ_SPEC"


def spec_from_env() -> dict[str, Any]:
    """Load the injection spec (``FQ_SPEC`` JSON file); empty dict when unset."""
    path = os.environ.get(_ENV_SPEC)
    if not path:
        return {}
    from . import config as fq_config

    return fq_config.load(path)


def inject_weights(model: Any, spec: dict[str, Any] | None = None) -> int:
    """Weight axis: decode host layout -> target QDQ -> re-encode, once per module.

    Returns the number of modules touched (0 means "nothing matched", which is a
    configuration error, not a success).
    """
    from .injection import inject_model

    spec = spec if spec is not None else spec_from_env()
    if not spec:
        return 0
    return inject_model(model, spec)


def wrap_forward(module: Any, spec: dict[str, Any], axis: str, *, prefix: str) -> None:
    """Activation axis: QDQ every forward, idempotent per module."""
    from .act import wrap_module
    from .injection import _codec_for

    wrap_module(module, _codec_for(spec, axis, kind="act"), prefix, axis)


def inject_cache(bundle: Any, spec: dict[str, Any], point: str, *, prefix: str) -> None:
    """Cache axis: QDQ the tensors written to a cache slot. Declared, deliberately unimplemented."""
    raise NotImplementedError(
        f"cache point {point!r} is not implemented yet: the kv_cache structural hook "
        "has math (quantization/methods/fake_quant_pipeline/structural_hooks.py) but no "
        "backend wiring; see WIRED_STRUCTURAL_HOOKS in fq/pipeline.py. Storage low-precision "
        "and error injection are separate concerns (agent repo: references/points.md 4)."
    )
