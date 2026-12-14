"""Post-load carrier: run the weight QDQ once, after the host finished loading.

Semantics
---------
We are a **format carrier**: read the host's stored weight, decode to fp32, inject the target
format's error, encode back into the *same* host format. The host's quantization implementation
(declaration, `process_weights_after_loading`, kernels) is never replaced or re-ordered — that
is why this lives at the end of loading instead of inside a quantization method.

Both access modes share this entry point:

* invasive: one line at the end of ``load_weights`` that calls :func:`carry`;
* non-invasive: a vLLM general plugin wraps ``load_weights`` and calls the same function.

The spec comes from ``FQ_SPEC`` (a JSON file) and is validated by ``fq.config``.
"""
from __future__ import annotations

import functools
import os

from vllm.logger import init_logger

logger = init_logger(__name__)

_INSTALLED_ATTR = "_fq_postload_installed"
_DONE_ATTR = "_fq_postload_done"


def carry(model: object, spec: dict) -> int:
    """Apply the spec to an already-loaded model in place. Returns modules touched."""
    from vllm_ascend.fq.runtime import inject_model

    touched = inject_model(model, spec)
    logger.info("[fq] carrier: %d module(s) rewritten in place (host quant unchanged)", touched)
    return touched


def wrap_load_weights(cls: type, spec: dict) -> bool:
    """Make ``cls.load_weights`` run :func:`carry` once, after the original returns.

    The wrapper is deliberately tiny and order-preserving: the host performs its own load and
    preparation, and only then do we rewrite the resulting tensors in place.
    """
    if getattr(cls, _INSTALLED_ATTR, False):
        return False
    original = getattr(cls, "load_weights", None)
    if original is None:
        logger.warning("[fq] %s has no load_weights; cannot install the carrier", cls.__name__)
        return False

    @functools.wraps(original)
    def patched(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not getattr(self, _DONE_ATTR, False):
            setattr(self, _DONE_ATTR, True)
            try:
                carry(self, spec)
            except Exception:  # noqa: BLE001 - never break a served model on a diagnostic path
                logger.exception("[fq] carrier failed; serving continues with host weights")
        return result

    setattr(cls, "load_weights", patched)
    setattr(cls, _INSTALLED_ATTR, True)
    return True


_REGISTRY_HOOK_ATTR = "_fq_registry_hooked"


def install(spec: dict) -> int:
    """Hook the model registry so the resolved class gets the carrier.

    vLLM exposes ``ModelRegistry.resolve_model_cls(arch)``; wrapping that call is enough and it
    avoids importing every model implementation up front (386 registrations on this version).
    """
    from vllm.model_executor.models.registry import ModelRegistry

    if getattr(ModelRegistry, _REGISTRY_HOOK_ATTR, False):
        return 0
    original = ModelRegistry.resolve_model_cls

    @functools.wraps(original)
    def patched(arch, *args, **kwargs):
        cls = original(arch, *args, **kwargs)
        target = cls[0] if isinstance(cls, tuple) else cls
        if isinstance(target, type):
            wrap_load_weights(target, spec)
        return cls

    setattr(ModelRegistry, "resolve_model_cls", patched)
    setattr(ModelRegistry, _REGISTRY_HOOK_ATTR, True)
    logger.info("[fq] carrier armed: the resolved model class is wrapped on first use")
    return 1


def install_from_env() -> bool:
    """Install when ``FQ_SPEC`` points at a readable spec file."""
    path = os.environ.get("FQ_SPEC")
    if not path:
        return False
    from vllm_ascend.fq import config as fq_config

    spec = fq_config.load(path)
    if not spec:
        logger.warning("[fq] FQ_SPEC=%s is empty; carrier not installed", path)
        return False
    install(spec)
    return True
