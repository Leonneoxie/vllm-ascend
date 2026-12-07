"""vLLM general-plugin entry point: a *delegating* fake-quant overlay.

Design (learned the hard way, see references/injection-registration.md):

* The overlay must **not** subclass a concrete native config.  A concrete base
  couples the overlay to one checkpoint type — an fp8 base demands
  ``weight_block_size`` and dies on a bf16 checkpoint.
* Instead the overlay owns an ``inner`` config chosen from the *checkpoint's own*
  ``quant_method`` at ``from_config`` time, and delegates every API call to it;
  when the checkpoint declares no quantization, ``inner`` is ``None`` and we fall
  back to vLLM's ``UnquantizedLinearMethod``.
* ``get_quant_method`` is the only hook we implement: delegate to ``inner``, then
  wrap the per-axis methods declared by the model adapter in ``QDQProxy``.

Registration happens through the standard ``vllm.general_plugins`` entry point,
which vLLM loads before ``ModelConfig`` validates ``--quantization``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

OVERLAY_METHOD = "fake_quant_overlay"
_ENV_PIPELINE = "FQ_PIPELINE"
_ENV_PIPELINE_FILE = "FQ_PIPELINE_FILE"
_ENV_LAYOUTS = "FQ_LAYOUTS"
_ENV_EXCLUDE = "FQ_EXCLUDE"
_ENV_MARK = "FQ_MARK"


def _semantics() -> dict:
    """Resolve the injection semantics from the configuration file, with the legacy env as fallback.

    The file wins. A legacy variable that contradicts it raises, because "which of the two did this
    run actually use" must never be a question. A legacy variable the file does not define is still
    honoured, but it is marked so the run records the downgrade.
    """
    from vllm_ascend.fq import config as fq_config

    path = os.environ.get("FQ_CONFIG") or os.environ.get("FQ_SPEC")
    document = fq_config.load(path) if path else {}
    legacy = fq_config.legacy_from_env()
    merged, downgraded = fq_config.merge(document, legacy)
    if downgraded:
        _mark(f"legacy-env {','.join(sorted(downgraded))} (not defined in the configuration)")
        logger.warning(
            "[fq] legacy environment variables still drive this run: %s; move them into %s",
            sorted(downgraded), path or "a configuration file")
    return merged


def _json_env(name: str) -> dict:
    raw = os.environ.get(name)
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:  # noqa: BLE001 - a broken env must never break serving
        logger.exception("[fq] bad %s; ignoring", name)
        return {}


def _native_prefix(prefix: str) -> str:  # noqa: D401 - kept for reference, not used
    # NOTE: hand-normalising the prefix made things *worse* (407 layers raised KeyError instead
    # of 1): the native config already remaps through ``quant_prefix_mapper``. Left here as a
    # record of the experiment, not called.
    """Map a runtime module prefix onto the checkpoint description's naming.

    Qwen3.5 checkpoints describe layers as ``model.language_model.layers.N...`` while the runtime
    module is ``language_model.model.layers.N...`` (the two segments are swapped). Without this the
    native config looks the layer up, misses, and returns nothing -- which silently degrades to an
    unquantized method that never creates ``weight_scale``.
    """
    if prefix.startswith("language_model.model."):
        return "model.language_model." + prefix[len("language_model.model."):]
    return prefix

def _quant_model_description() -> dict:
    """Read the checkpoint's ModelSlim description (what the native path feeds the config)."""
    try:
        from vllm.config import get_current_vllm_config

        model_path = get_current_vllm_config().model_config.model
        for name in ("quant_model_description.json", "quantize_config.json"):
            candidate = os.path.join(str(model_path), name)
            if os.path.isfile(candidate):
                with open(candidate, encoding="utf-8") as stream:
                    return json.load(stream)
    except Exception:  # noqa: BLE001 - a missing file just means "not ModelSlim"
        logger.debug("[fq] no quant description found", exc_info=True)
    return {}

def _pipeline_from_env() -> dict:
    """Pipeline from a JSON *file* first (immune to shell quoting), then from env."""
    path = os.environ.get(_ENV_PIPELINE_FILE)
    if path:
        try:
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)
        except Exception:  # noqa: BLE001
            logger.exception("[fq] bad %s", _ENV_PIPELINE_FILE)
    configured = _semantics().get("targets")
    if configured:
        return {"default": configured["default"]} if isinstance(configured, dict) and "default" in configured else configured
    return _json_env(_ENV_PIPELINE)


def _install_stack_dumper() -> None:
    """Optional: ``FQ_FAULTHANDLER=1`` dumps every thread's stack on SIGUSR1.

    Startup hangs on 8 ranks cannot be diagnosed with the log alone (the last line is
    usually unrelated). Send ``kill -USR1 <worker pid>`` and the stack lands in the
    serve log without killing the process, so all ranks can be compared side by side.
    """
    if not os.environ.get("FQ_FAULTHANDLER"):
        return
    try:
        import faulthandler
        import signal

        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
        _mark("faulthandler on SIGUSR1 enabled")
    except Exception:  # noqa: BLE001 - never break startup for a debug aid
        pass


def _mark(event: str) -> None:
    """File breadcrumb: independent of vLLM's logging configuration."""
    path = os.environ.get(_ENV_MARK)
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(f"{os.getpid()} {event}\n")
    except OSError:
        pass


def build_overlay_class():
    """Create and register the overlay config class (no native base class)."""
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization import (
        get_quantization_config,
        register_quantization_config,
    )
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_ascend.fq.compat import linear_base_types
    from vllm_ascend.fq.proxy import QDQProxy

    class FakeQuantOverlayConfig(QuantizationConfig):
        """Delegating config: native execution + per-axis QDQ at load time."""

        def __init__(self, inner: Any = None, pipeline: dict | None = None,
                     inner_method: str | None = None) -> None:
            super().__init__()
            self.inner = inner
            # the native scheme to delegate to, kept until the config context exists.
            # NOTE: this is also read from the environment inside __init__, because vLLM may build
            # the config without going through from_config (observed on this build: no
            # ``inner ...`` mark at all), and then the env is the only carrier.
            self.inner_method = inner_method or os.environ.get("FQ_INNER_METHOD") or None
            _mark(f"overlay inner_method={self.inner_method}")
            self._inner_attempted = False
            self.pipeline = pipeline or {}
            self._adapter = None
            self._codecs: dict[str, Any] = {}
            _mark(f"overlay init inner={type(inner).__name__ if inner else None}")

        def __getattr__(self, name: str):
            # vllm-ascend reads host-specific attributes that are not part of vLLM's
            # QuantizationConfig API (e.g. ``quant_description``). A delegating config must
            # forward them, otherwise worker startup dies with
            # AttributeError: 'FakeQuantOverlayConfig' object has no attribute 'quant_description'.
            inner = self.__dict__.get("inner")
            if inner is not None:
                try:
                    return getattr(inner, name)
                except AttributeError:
                    pass
            raise AttributeError(f"{type(self).__name__} object has no attribute {name!r}")

        # -- vLLM QuantizationConfig API -------------------------------------
        def get_name(self) -> str:
            return OVERLAY_METHOD

        def get_supported_act_dtypes(self) -> list:
            if self.inner is not None:
                return list(self.inner.get_supported_act_dtypes())
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 0

        @classmethod
        def get_config_filenames(cls) -> list[str]:
            return []

        @classmethod
        def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
            """Take over when asked, or when the environment asks for an overlay.

            A checkpoint that declares ``quant_method: fp8`` (V4.1) makes vLLM reject
            ``--quantization fake_quant_overlay`` ("specified in the model config (fp8) does not
            match the CLI argument"). The supported way in is the override hook: with FQ_* env set
            we claim the model, and ``FQ_INNER_METHOD`` says which native scheme to delegate to.
            """
            if user_quant == OVERLAY_METHOD:
                return OVERLAY_METHOD
            if (os.environ.get(_ENV_PIPELINE) or os.environ.get(_ENV_PIPELINE_FILE)
                    or os.environ.get(_ENV_LAYOUTS)) and hf_quant_cfg:
                declared = hf_quant_cfg.get("quant_method")
                if declared and declared != OVERLAY_METHOD:
                    _mark(f"override {declared} -> {OVERLAY_METHOD} (env)")
                    return OVERLAY_METHOD
            return None

        @classmethod
        def from_config(cls, config):
            cfg = dict(config or {})
            pipeline = cfg.pop("quant_pipeline", None) or _pipeline_from_env()
            # ``--quantization fake_quant_overlay`` makes vLLM hand us only
            # {"quant_method": "fake_quant_overlay"}, so the native scheme of a *quantized*
            # checkpoint would be lost and every scaled axis would return None (vllm-ascend then
            # asserts ``quant_method is not None``). FQ_INNER_METHOD keeps that information.
            method = (cfg.pop("fq_inner_method", None)
                      or os.environ.get("FQ_INNER_METHOD")
                      or cfg.get("quant_method"))
            inner = None
            if method and method != OVERLAY_METHOD:
                try:
                    inner_cfg = dict(cfg)
                    inner_cfg["quant_method"] = method  # the native config must see its own name
                    # vllm-ascend registers the ModelSlim ("ascend") config from a module that
                    # needs a live vLLM config context; inside a serve that context exists, but the
                    # name is only in the registry after that import. Without this, from_config
                    # raises "Invalid quantization method: ascend" and every scaled axis ends up
                    # returning None (vllm-ascend then asserts quant_method is not None).
                    if method == "ascend":
                        try:
                            import vllm_ascend.quantization.configs.modelslim_config  # noqa: F401
                        except Exception:  # noqa: BLE001 - older builds register it on import
                            logger.debug("[fq] modelslim config import skipped", exc_info=True)
                    inner = get_quantization_config(method).from_config(inner_cfg)
                    _mark(f"inner {method} -> {type(inner).__name__}")
                except Exception:  # noqa: BLE001 - fall back to unquantized
                    logger.exception("[fq] cannot build inner config for %r", method)
                    _mark(f"inner {method} failed")
            return cls(inner=inner, pipeline=pipeline)

        # -- injection -------------------------------------------------------
        def _resolve_adapter(self):
            if self._adapter is not None:
                return self._adapter
            from vllm_ascend.fq.adapters import resolve_adapter

            model_type = os.environ.get("FQ_MODEL_TYPE")
            archs: tuple[str, ...] = ()
            if not model_type:
                try:
                    from vllm.config import get_current_vllm_config

                    hf = get_current_vllm_config().model_config.hf_config
                    text = getattr(hf, "text_config", None)
                    model_type = getattr(hf, "model_type", None) or getattr(text, "model_type", None)
                    archs = tuple(
                        getattr(hf, "architectures", None) or getattr(text, "architectures", None) or ()
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("[fq] cannot read the model config")
            self._adapter = resolve_adapter(model_type, archs)
            _mark(f"adapter {self._adapter.name} axes={sorted(self._adapter.names)}")
            return self._adapter

        def _axis(self, prefix: str) -> str | None:
            # one implementation only: reuse the runtime matcher (excludes included)
            from vllm_ascend.fq.runtime import _axis_for

            extra = tuple(p for p in os.environ.get(_ENV_EXCLUDE, "").split(",") if p.strip())
            return _axis_for(self._resolve_adapter(), prefix, extra)

        def _codec(self, axis: str, kind: str = "weight"):
            if not self.pipeline:  # some construction paths bypass from_config
                self.pipeline = _pipeline_from_env()
            key = (axis, kind)
            if key not in self._codecs:
                from vllm_ascend.fq.runtime import _codec_for

                self._codecs[key] = _codec_for(self.pipeline, axis, kind=kind)
            return self._codecs[key]

        def _act_codec(self, axis: str):
            """The activation codec for an axis, or None when the configuration asks for none."""
            def _has_act(targets: dict) -> bool:
                entry = targets.get(axis)
                if isinstance(entry, dict) and entry.get("act"):
                    return True
                default = targets.get("default")
                return isinstance(default, dict) and bool(default.get("act"))

            if not _has_act((_semantics().get("targets") or {})):
                return None
            try:
                return self._codec(axis, kind="act")
            except Exception:  # noqa: BLE001 - an act target that cannot be built must be loud
                logger.exception("[fq] cannot build an activation codec for %s", axis)
                raise

        def _ensure_inner(self) -> None:
            """Build the native config on first use: ModelSlim needs a live vLLM config context."""
            if self.inner is not None or self._inner_attempted or not self.inner_method:
                return
            self._inner_attempted = True
            try:
                if self.inner_method == "ascend":
                    import vllm_ascend.quantization.configs.modelslim_config  # noqa: F401
                inner_cfg = {"quant_method": self.inner_method}
                if self.inner_method == "ascend":
                    # ModelSlim decides per layer from its quant_description; an empty one makes
                    # get_quant_method return None for every layer, and the resulting
                    # UnquantizedLinearMethod creates only ``weight`` -- merged linears then die in
                    # load_weights looking for ``weight_scale`` / ``weight_offset``.
                    desc = _quant_model_description()
                    if desc:
                        inner_cfg = desc
                        _mark(f"inner lazy ascend desc keys={len(desc)}")
                self.inner = get_quantization_config(self.inner_method).from_config(inner_cfg)
                # vLLM hands model-specific metadata to the config *it* created (us), not to the
                # inner one. Without these, ModelSlim cannot resolve packed/merged prefixes
                # (qkvz, ba) and returns no method -- which silently degrades to an unquantized
                # linear that never creates weight_scale / weight_offset.
                for attr in ("packed_modules_mapping", "model_type", "hf_to_vllm_mapper"):
                    value = getattr(self, attr, None)
                    if value:
                        try:
                            setattr(self.inner, attr, value)
                        except Exception:  # noqa: BLE001 - read-only attribute on older builds
                            logger.debug("[fq] cannot copy %s to inner", attr, exc_info=True)
                if getattr(self.inner, "model_type", None) is None:
                    # ModelSlim normalises prefixes through quant_prefix_mapper(model_type, ...).
                    # vLLM assigns model_type to the config *it* created (us) only later, so the
                    # inner one would keep None and the merged prefixes (in_proj_qkvz / in_proj_ba)
                    # would never match the checkpoint description -> no method -> no scale params.
                    try:
                        from vllm.config import get_current_vllm_config

                        hf = get_current_vllm_config().model_config.hf_config
                        text = getattr(hf, "text_config", None)
                        mt = getattr(hf, "model_type", None) or getattr(text, "model_type", None)
                        if mt:
                            self.inner.model_type = mt
                    except Exception:  # noqa: BLE001
                        logger.debug("[fq] cannot read model_type for inner", exc_info=True)
                _mark(f"inner lazy {self.inner_method} -> {type(self.inner).__name__}")
                _packed = getattr(self.inner, "packed_modules_mapping", {}) or {}
                _mark(f"inner cached packed={len(_packed)} model_type={getattr(self.inner, 'model_type', None)} "
                      f"keys={sorted(_packed)[:8]}")
            except Exception:  # noqa: BLE001 - fall back to unquantized (and say so)
                _mark(f"inner lazy {self.inner_method} failed")
                logger.exception("[fq] lazy inner config %r failed", self.inner_method)

        def get_quant_method(self, layer, prefix: str = "", *args, **kwargs):
            self._calls = getattr(self, "_calls", 0) + 1
            self._ensure_inner()
            if self._calls <= 3 or self._calls % 500 == 0:
                _mark(f"gqm entry #{self._calls} layer={type(layer).__name__} prefix={prefix}")
            inner = None
            if self.inner is not None:
                try:
                    inner = self.inner.get_quant_method(layer, prefix, *args, **kwargs)
                except KeyError:
                    # the native config looks the layer up in its quant description; modules that
                    # are not described there (visual tower, mtp, indexer, ...) raise. vllm-ascend's
                    # linear asserts ``quant_method is not None``, so hand back the plain
                    # unquantized method: those layers are bf16 anyway, and this is what "leave
                    # them native" has to look like from here.
                    _mark(f"inner-keyerror {prefix} -> unquantized")
                    return UnquantizedLinearMethod()
            if not isinstance(layer, linear_base_types()):
                # Non-linear layers (embeddings, attention, norms) must get back exactly what the
                # host would have used. Returning an UnquantizedLinearMethod here breaks
                # embeddings: their forward calls ``quant_method.embedding(...)``, which the
                # linear unquantized method does not implement, so startup dies with
                # NotImplementedError from QuantizeMethodBase.embedding.
                if self._calls <= 3:
                    _mark(f"gqm skip-not-linear {type(layer).__name__} -> {type(inner).__name__}")
                # the embedding/LM-head branch must come FIRST: with an inner config present the
                # inner method has no ``embedding`` override and vllm-ascend calls it anyway
                name = type(layer).__name__.lower()
                if "embedding" in name or "lmhead" in name:
                    try:
                        from vllm.model_executor.layers.vocab_parallel_embedding import (
                            UnquantizedEmbeddingMethod,
                        )

                        return UnquantizedEmbeddingMethod()
                    except Exception:  # noqa: BLE001 - older builds expose it elsewhere
                        try:
                            from vllm.model_executor.layers.quantization.unquantized import (
                                UnquantizedEmbeddingMethod,
                            )

                            return UnquantizedEmbeddingMethod()
                        except Exception:  # noqa: BLE001
                            pass
                if inner is not None:
                    return inner
                return None
            fallback = inner if inner is not None else UnquantizedLinearMethod()
            # Merged linears (vllm-ascend's AscendMergedColumnParallelLinear, e.g. the fused
            # ``in_proj_qkvz`` / ``in_proj_ba`` of hybrid linear attention) load their weight through
            # their own ``load_weights``: it does ``param = getattr(self, name, self)`` and then
            # ``param.weight_loader(param, ...)``, so a weight attribute our delegation does not
            # create makes ``param`` the *module* and dies on ``param.data``. Until the proxy learns
            # merged shards, leave those layers completely native and say so.
            if "merged" in type(layer).__name__.lower():
                # Delegating is the only correct move here: the fused weight and its scales are
                # created by the native config, so the *only* thing this method must not do is
                # invent parameters. The QDQ itself is done after loading by the runtime hook
                # (``process_weights_after_loading`` -> segments), which sees the concrete fused
                # weight and can split it by ``output_sizes``.
                if inner is not None:
                    _mark(f"merged-delegate {prefix} ({type(layer).__name__})")
                    return inner
                _mark(f"skip-merged {prefix} ({type(layer).__name__})")
                logger.warning(
                    "[fq] %s: merged linear has no native method to delegate to (inner=None); "
                    "left native", prefix)
                return fallback
            axis = self._axis(prefix)
            if axis is None:
                return fallback
            adapter = self._resolve_adapter()
            layout = (_semantics().get("layouts") or {}).get(axis) or adapter.layouts.get(axis)
            if layout is None:
                return fallback
            if inner is None and not str(layout).startswith("bf16"):
                # The host itself does NOT quantize this layer, so the checkpoint carries no scale
                # for it (e.g. V4.1's ``self_attn.wkv``). Wrapping it anyway would make the codec
                # read ``<prefix>.weight_scale`` and load_weights dies with
                # KeyError: 'model.layers.0.self_attn.wkv.weight_scale'.
                if self._calls <= 5:
                    _mark(f"gqm skip-no-host-scale {prefix} layout={layout}")
                return None
            if inner is None:
                inner = UnquantizedLinearMethod()
            _mark(f"wrap {axis} {prefix} layout={layout}")
            return QDQProxy(inner, self._codec(axis), prefix, layout, axis,
                            act_codec=self._act_codec(axis))

    FakeQuantOverlayConfig.__name__ = "FakeQuantOverlayConfig"
    FakeQuantOverlayConfig.__qualname__ = "FakeQuantOverlayConfig"
    register_quantization_config(OVERLAY_METHOD)(FakeQuantOverlayConfig)
    return FakeQuantOverlayConfig


def register_plugin() -> None:
    _install_stack_dumper()
    """Entry point: ``vllm.general_plugins``."""
    try:
        cls = build_overlay_class()
        _mark(f"registered {cls.__name__}")
        logger.warning("[fq] registered %r as %s", OVERLAY_METHOD, cls.__name__)
    except Exception:  # noqa: BLE001 - never break vllm startup
        logger.exception("[fq] overlay registration failed; falling back to no-op")
