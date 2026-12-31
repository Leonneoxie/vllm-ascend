"""Structural insertion hooks (L1): points that are not on the Layer boundary.

The layer-boundary pipeline (``linear_scheme`` / ``moe_scheme``) covers
``nn.Linear`` and fused-MoE weights/activations. Some quantization points live
inside an operator (KV-cache write/read, MLA latent cache, GDN/KDA recurrent
state, indexer/router decisions); they cannot be expressed as layer rules and
need a named hook.

This module is deliberately small and CPU-testable:

* one registry mapping a config name (``structural.kv_cache``) to a hook class;
* the hook owns the QDQ math for one such point and exposes ``describe()`` so a
  run can be audited;
* ``build_structural_hooks(config)`` validates the configured names and returns
  ready-to-use hooks.

Wiring a hook into the vllm-ascend attention backend is a separate, explicit
step: until it is done the config layer fails fast instead of silently leaving
the point unquantized (see ``references/structural-hooks.md``).
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_ascend.fq.pipeline import (
    PipelineConfig,
    build_axis_quantizer,
)
from vllm_ascend.fq.spec import LayerSpec

__all__ = [
    "HOOK_REGISTRY",
    "AbsorbedWeightHook",
    "KVCacheHook",
    "StructuralHook",
    "build_structural_hooks",
]


class StructuralHook:
    """One named insertion point; subclasses own the point-specific QDQ."""

    name: str = ""
    #: The layer types this hook can be attached to (diagnostics / validation).
    applies_to: frozenset[str] = frozenset()

    def __init__(self, spec: LayerSpec, tp_size: int = 1) -> None:
        self.spec = spec
        self.tp_size = max(int(tp_size), 1)
        self.calls = 0

    def describe(self) -> str:
        return f"{self.name}: {self.spec.describe()}"

    def _count(self) -> None:
        self.calls += 1


class KVCacheHook(StructuralHook):
    """QDQ on the K/V cache (simulates an 8-bit cache, cf. modelslim ``c8``).

    ``spec.weight`` is the codec of the value that gets **stored** in the cache;
    ``spec.act`` is the codec of the value **read back** for attention. Both are
    applied exactly once per call so the fake error matches a real int8/fp8
    cache round-trip instead of compounding.
    """

    name = "kv_cache"
    applies_to = frozenset({"attention"})

    def __init__(self, spec: LayerSpec, tp_size: int = 1) -> None:
        super().__init__(spec, tp_size)
        self._store_qdq = build_axis_quantizer(spec, "weight")
        self._read_qdq = build_axis_quantizer(spec, "act")

    def quantize_store(self, value: torch.Tensor) -> torch.Tensor:
        """QDQ applied when the K/V value is written into the cache."""
        self._count()
        return self._store_qdq(value, is_weight=True)

    def quantize_read(self, value: torch.Tensor) -> torch.Tensor:
        """QDQ applied when the K/V value is read back."""
        self._count()
        return self._read_qdq(value, is_weight=False)

    def describe(self) -> str:
        return (
            f"{self.name}: store={self.spec.weight.family}{self.spec.weight.bits} "
            f"read={self.spec.act.family}{self.spec.act.bits}"
        )


class AbsorbedWeightHook(StructuralHook):
    """QDQ on a weight the backend **absorbs** instead of running through ``quant_method``.

    MLA's ``AscendMLAAttention.process_weights_after_loading`` takes ``kv_b_proj.weight``,
    reshapes it into ``W_UK``/``W_UV`` and bmm's those constants - it never calls that
    layer's ``quant_method``, and it asserts the layer stays ``UnquantizedLinearMethod``.
    The weight error can still be injected: quantise the tensor **before** absorption.

    Ordering is the whole contract: the patch runs our QDQ, then the original method
    absorbs the already-quantised values. Doing it after would quantise the derived
    ``W_UK``/``W_UV`` instead, which is a different (wrong) point.
    """

    name = "absorbed_weight"
    applies_to = frozenset({"attention"})

    def __init__(self, spec: LayerSpec, tp_size: int = 1) -> None:
        super().__init__(spec, tp_size)
        self._weight_qdq = build_axis_quantizer(spec, "weight")
        self._installed = False

    def quantize_weight(self, weight: torch.Tensor) -> torch.Tensor:
        self._count()
        return self._weight_qdq(weight, is_weight=True)

    def describe(self) -> str:
        return f"{self.name}: weight={self.spec.weight.family}{self.spec.weight.bits} (before absorption)"

    def install(self) -> bool:
        """Patch ``AscendMLAAttention.process_weights_after_loading`` once.

        Returns True when the patch is in place (idempotent). The patch is deliberately
        narrow: it only touches ``kv_b_proj.weight`` on instances the backend builds, and
        marks each weight so a re-load cannot quantise it twice.
        """
        if self._installed:
            return True
        from vllm_ascend.attention.mla_v1 import AscendMLAAttention

        original = AscendMLAAttention.process_weights_after_loading
        if getattr(original, "_fq_absorbed_weight", False):
            self._installed = True
            return True

        hook = self

        def patched(attn_self, act_dtype):
            weight = getattr(attn_self, "kv_b_proj", None)
            if weight is not None and not getattr(weight, "_fq_absorbed_weight_done", False):
                tensor = weight.weight.data
                original_dtype = tensor.dtype
                quantised = hook.quantize_weight(tensor)
                tensor.copy_(quantised.to(original_dtype))
                weight._fq_absorbed_weight_done = True
                print(
                    f"[fq_absorb_weight] kv_b_proj {tuple(tensor.shape)} "
                    f"mean_abs={float(tensor.abs().mean()):.6e}",
                    flush=True,
                )
            return original(attn_self, act_dtype)

        patched._fq_absorbed_weight = True
        AscendMLAAttention.process_weights_after_loading = patched
        self._installed = True
        return True


HOOK_REGISTRY: dict[str, type[StructuralHook]] = {
    KVCacheHook.name: KVCacheHook,
    AbsorbedWeightHook.name: AbsorbedWeightHook,
}


def build_structural_hooks(config: PipelineConfig, tp_size: int = 1) -> dict[str, StructuralHook]:
    """Instantiate the hooks named in ``quant_pipeline.structural``.

    Raises:
        ValueError: an unknown hook name, or a hook that needs a spec but has none.
    """
    hooks: dict[str, StructuralHook] = {}
    for name, spec in config.structural.items():
        cls = HOOK_REGISTRY.get(name)
        if cls is None:
            raise ValueError(
                f"[fake_quant_pipeline] unknown structural hook {name!r}; "
                f"registered hooks: {sorted(HOOK_REGISTRY)}."
            )
        hooks[name] = cls(spec, tp_size=tp_size)
    return hooks
