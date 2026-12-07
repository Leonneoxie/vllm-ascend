"""Inject expert weights at **weight-loader** time.

Why this exists: the fp4 expert tensors are converted to Ascend's internal
``FRACTAL_NZ`` format while the checkpoint is loaded, so any after-load hook
(``process_weights_after_loading``, even with ``FQ_PRE=1``) already sees an
internal-format tensor and the aclnn format cast refuses to touch it:

    npu_format_cast aclnn interface does not support non-contiguous tensor with
    internal format FRACTAL_NZ_C0_16
    Current device only support aclnn operator, and ... clone do not support
    internal format

The only place where an expert weight is still a plain ND tensor is inside the
weight loader, right after the last shard of a layer has been copied. This module
wraps ``RoutedExperts.weight_loader`` and runs the ordinary decode -> QDQ ->
encode step there, once per layer, before the quant method casts to NZ.

Enable it from a spec with ``"loader_hook": true`` (``runtime.install_from_env``
calls :func:`install`).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from . import trace

try:  # vllm wires its own handlers; a bare getLogger() swallows INFO in workers
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:  # noqa: BLE001 - standalone use (tests, tooling)
    logger = logging.getLogger(__name__)

#: per-layer pairs: the first pass covers w13 (or the only expert weight), the second
#: the w2 half. Both exist for every host layout the injector supports on experts.
LAYER_LAYOUTS = {
    "mxfp4_packed": ("mxfp4_packed", "mxfp4_packed_w2"),
    "bf16": ("bf16", "bf16_w2"),
    "int8_per_channel": ("int8_per_channel", "int8_per_channel_w2"),
    "mxfp8": ("mxfp8", "mxfp8_w2"),
}
_TRACE_AXIS = "moe_experts"
#: prefixes of the expert layers already injected (a shared parent object must not
#: stop the remaining layers, so the guard is keyed by name, not by attribute).
_DONE: set[str] = set()


def _install_attr(layer: Any) -> str:
    """Stable, human-readable prefix for one expert layer."""
    for attr in ("layer_name", "prefix", "moe_layer_name"):
        value = getattr(layer, attr, None)
        if isinstance(value, str) and value:
            return value
    return f"experts.{id(layer) % 100000}"


#: per (layer-prefix, half) buffers: the scale arrives in its own loader call, and the
#: packed weight must be quantised *before* the original loader copies it (afterwards the
#: device already holds an internal-format tensor that aclnn refuses to rewrite).
_SCALES: dict[tuple[str, str], torch.Tensor] = {}
_NEW_SCALES: dict[tuple[str, str], torch.Tensor] = {}
_DONE_PAIRS: set[tuple[str, str]] = set()


def _half_of(weight_name: str) -> str:
    return "w2" if "w2" in weight_name else "w13"


def _is_scale(weight_name: str) -> bool:
    tail = weight_name.split(".")[-1]
    return tail.endswith("scale") or tail.endswith("scale_inv") or tail == "scale"


_INDEX_CACHE: dict[str, dict[str, str]] = {}


def _checkpoint_index(root: str) -> dict[str, str]:
    """name -> shard file, read once from the checkpoint's safetensors index."""
    if root in _INDEX_CACHE:
        return _INDEX_CACHE[root]
    import json
    import os

    index: dict[str, str] = {}
    for name in ("model.safetensors.index.json", "model.safetensors.index.json"):
        path = os.path.join(root, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as stream:
                index = json.load(stream).get("weight_map") or {}
            break
    _INDEX_CACHE[root] = index
    return index


def _scale_from_checkpoint(root: str | None, scale_name: str):
    """Read the matching scale straight from the checkpoint.

    The loader may hand the weight over *before* its scale, and once the weight is
    copied into the parameter it is already an internal-format tensor that cannot be
    rewritten. Reading the scale from the checkpoint removes that ordering dependency.
    """
    if not root:
        return None
    index = _checkpoint_index(root)
    shard = index.get(scale_name)
    if not shard:
        return None
    import os

    from safetensors import safe_open

    with safe_open(os.path.join(root, shard), framework="pt") as handle:
        return handle.get_tensor(scale_name)


def _qdq_pair(weight, scale, codec, layout: str):
    """Decode a packed expert tensor on the host, run the codec, return (new_weight, new_scale).

    ``decode``/``encode`` live on the *layout* (they know the packing), while the codec only
    performs the fake-quant on the dense tensor -- mixing them up produced
    ``AttributeError: 'HifpCodec' object has no attribute 'decode'``.
    """
    from .proxy import _cpu, build_layout

    lay = build_layout(layout)
    host_w, host_s = _cpu(weight), _cpu(scale)
    decoded = lay.decode(host_w, host_s, lay.block_size) if host_s is not None else lay.decode(host_w, lay.block_size)
    quantised = codec.fake_quant(decoded)
    new_w, new_s = lay.encode(quantised, lay.block_size)
    return new_w.to(weight.dtype).to(weight.device), new_s.to(scale.dtype).to(scale.device)


def inject_experts(layer: torch.nn.Module, spec: dict[str, Any]) -> int:
    """Decode -> QDQ -> encode w13 and w2 of one expert layer. Returns the count."""
    from .adapters import resolve_adapter
    from .proxy import inject_module
    from .runtime import _codec_for

    adapter = resolve_adapter(spec.get("model_type"), tuple(spec.get("architectures") or ()))
    targets = spec.get("targets") or {}
    entry = targets.get(_TRACE_AXIS) or targets.get("default") or {}
    if not isinstance(entry, dict) or not entry:
        return 0
    if entry.get("skip") or entry.get("family") in (None, "identity"):
        return 0
    codec = _codec_for(spec, _TRACE_AXIS)
    prefix = _install_attr(layer)
    host = (spec.get("layouts") or {}).get(_TRACE_AXIS) or adapter.layouts.get(_TRACE_AXIS) or "mxfp4_packed"
    done = 0
    for layout in LAYER_LAYOUTS.get(host, (host,)):
        try:
            if inject_module(layer, codec, layout, prefix, axis=_TRACE_AXIS):
                done += 1
        except NotImplementedError as exc:
            if "no codec" in str(exc):
                continue
            raise
        except Exception:  # noqa: BLE001 - a bad tensor must not take the loader down
            logger.warning("[fq] loader-hook injection failed for %s/%s", prefix, layout, exc_info=True)
    if done:
        logger.info("[fq] loader-hook injected %d expert tensors for %s", done, prefix)
    return done


_TARGET_MODULE = "vllm.model_executor.layers.fused_moe.routed_experts"


class _PatchOnImport:
    """Install the loader hook *when vllm imports the module itself*.

    Importing ``vllm.model_executor...`` from ``vllm_ascend/__init__.py`` (where
    ``install_from_env`` runs) happens in the middle of vllm's own bootstrap and
    deadlocks the weight load: the process stays alive, prints nothing for ten
    minutes, and never raises. Deferring to the import machinery removes that
    re-entrancy completely.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.done = False

    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001 - importlib API
        if self.done or fullname != _TARGET_MODULE:
            return None
        import sys

        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec_obj = find_spec(fullname, path, target)
            if spec_obj is None:
                continue
            loader = spec_obj.loader
            if loader is None or not hasattr(loader, "exec_module"):
                return spec_obj
            original_exec = loader.exec_module
            spec_ref = self

            def exec_module(module, _orig=original_exec):  # noqa: ANN001
                _orig(module)
                if not spec_ref.done:
                    spec_ref.done = True
                    target = getattr(module, "RoutedExperts", None)
                    if target is None:
                        # dense models (no MoE) have no RoutedExperts at all: a spec that asks
                        # for the loader hook must not kill their startup
                        logger.info("[fq] loader hook skipped: module has no RoutedExperts")
                    else:
                        _patch(target, spec_ref.spec)

            loader.exec_module = exec_module
            return spec_obj
        return None


def _patch(RoutedExperts, spec: dict[str, Any]) -> bool:  # noqa: ANN001 - the vllm class
    if getattr(RoutedExperts, "_fq_loader_hooked", False):
        return True
    original = RoutedExperts.weight_loader

    def weight_loader(self, param, loaded_weight, weight_name, *args, **kwargs):  # noqa: ANN001
        if isinstance(weight_name, str) and ".experts." in weight_name:
            layer = getattr(self, "layer", None) or self
            prefix = _install_attr(layer)
            half = _half_of(weight_name)
            if _is_scale(weight_name):
                _SCALES[(prefix, half)] = loaded_weight.detach()
                if (prefix, half) in _NEW_SCALES:
                    loaded_weight = _NEW_SCALES.pop((prefix, half))
                return original(self, param, loaded_weight, weight_name, *args, **kwargs)
            scale = _SCALES.get((prefix, half))
            if scale is None and isinstance(weight_name, str):
                scale = _scale_from_checkpoint(spec.get("checkpoint"), weight_name[:-len("weight")] + "weight_scale")
            if scale is not None and weight_name.endswith("weight") and (prefix, half) not in _DONE_PAIRS:
                try:
                    from .runtime import _codec_for

                    codec = _codec_for(spec, _TRACE_AXIS)
                    layout_name = (spec.get("layouts") or {}).get(_TRACE_AXIS) or "mxfp4_packed"
                    loaded_weight, new_scale = _qdq_pair(loaded_weight, scale, codec, layout_name)
                    _NEW_SCALES[(prefix, half)] = new_scale
                    _DONE_PAIRS.add((prefix, half))
                    trace.record(prefix + "." + half, _TRACE_AXIS, "mxfp4_packed",
                                 getattr(codec, "describe", lambda: "?")(), loaded_weight.numel())
                    logger.info("[fq] loader-qdq %s.%s", prefix, half)
                except Exception:  # noqa: BLE001 - never fail the load
                    logger.warning("[fq] loader-qdq failed for %s.%s", prefix, half, exc_info=True)
            return original(self, param, loaded_weight, weight_name, *args, **kwargs)
        out = original(self, param, loaded_weight, weight_name, *args, **kwargs)
        # Run once the layer's last expert tensor has landed: the checker below
        # only needs one of the two scale names to know the pair is complete.
        if os.environ.get("FQ_LOADER_DRYRUN") == "1" and isinstance(weight_name, str):
            # Diagnostic: prove the loader is reached without touching any tensor.
            logger.info("[fq] loader sees %s %s", weight_name, tuple(getattr(loaded_weight, "shape", ())))
            return out
        if isinstance(weight_name, str) and weight_name.endswith(
            ("w2_weight_scale", "w2_weight_scale_inv")
        ):
            layer = getattr(self, "layer", None) or self
            # The loader calls back once per tensor/shard; inject exactly once per layer,
            # and only after both expert halves are actually present.
            prefix = _install_attr(layer)
            if prefix in _DONE:
                return out
            if os.environ.get("FQ_LOADER_TRACE") == "1":
                logger.info("[fq] loader call %s %s", prefix, weight_name)
            try:
                # Retry on every later tensor of this layer until the pair is complete:
                # the loader order differs between hosts, so a missing half must not
                # mark the layer as done.
                if inject_experts(layer, spec):
                    _DONE.add(prefix)
            except Exception:  # noqa: BLE001 - never fail the load
                logger.warning("[fq] loader-hook skipped for one layer", exc_info=True)
        return out

    RoutedExperts.weight_loader = weight_loader
    RoutedExperts._fq_loader_hooked = True
    trace.record("loader-hook", _TRACE_AXIS, "installed", "hook", 0)
    logger.info("[fq] loader hook installed on RoutedExperts.weight_loader")
    return True


def install(spec: dict[str, Any]) -> bool:
    """Patch ``RoutedExperts.weight_loader`` -- directly when possible, else on import.

    The direct import is the simple path and is what the successful runs used; the
    import hook exists only for the case where vllm has not imported the module yet.
    """
    import sys

    logger.info("[fq] install() reached (%s)", _TARGET_MODULE)
    module = sys.modules.get(_TARGET_MODULE)
    if module is not None:
        logger.info("[fq] module already imported; patching now")
        return _patch(getattr(module, "RoutedExperts", None), spec)
    try:  # when vllm is already fully imported this is the simplest path
        from vllm.model_executor.layers.fused_moe.routed_experts import (  # noqa: PLC0415
            RoutedExperts,
        )

        return _patch(RoutedExperts, spec)
    except ImportError:
        # Called from vllm_ascend/__init__ while vllm itself is half-initialised:
        # importing now hits a circular import, so watch sys.modules instead.
        # vllm imports this module while building the model, i.e. before load_weights.
        import threading

        def _watch() -> None:
            import sys
            import time

            deadline = time.time() + 1800
            while time.time() < deadline:
                module = sys.modules.get(_TARGET_MODULE)
                if module is not None:
                    try:
                        _patch(getattr(module, "RoutedExperts", None), spec)
                    except Exception:  # noqa: BLE001
                        logger.warning("[fq] deferred patch failed", exc_info=True)
                    return
                time.sleep(0.05)
            logger.warning("[fq] %s never imported; experts stay untouched", _TARGET_MODULE)

        threading.Thread(target=_watch, daemon=True, name="fq-loaderhook").start()
        trace.record("loader-hook", _TRACE_AXIS, "watcher", "hook", 0)
        logger.info("[fq] loader hook waiting for vllm to import %s", _TARGET_MODULE)
        return True
    finder = _PatchOnImport(spec)
    sys.meta_path.insert(0, finder)
    trace.record("loader-hook", _TRACE_AXIS, "deferred", "hook", 0)
    logger.info("[fq] loader hook deferred until %s is imported by vllm", _TARGET_MODULE)
    return True
