"""Algorithm transforms: pre-quantization transforms and rounding-offset providers.

Mirrors AMCT's algorithm contract closely enough to keep arithmetic identical:

* a transform may rewrite the tensor (Hadamard/rotation, smooth scaling, ...);
* a transform may provide the rounding offset ``v`` consumed by the codec
  (AMCT's ``algo_forward`` returns a ``quantize_algo`` that carries ``v``);
* a transform may take over quantization itself (AMCT's ``quantize(x, quant_obj)``
  hook), which the orchestrator honours instead of calling the codec directly.

The *stack* is order-sensitive and is applied exactly once per axis: transforms
then a single QDQ. That is the project's one-shot-injection rule.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field

import torch

from ..registry import ALGO_REGISTRY


@dataclass
class TransformContext:
    is_weight: bool
    params: dict = field(default_factory=dict)


class Transform(ABC):
    name: str = ""
    targets: frozenset[str] = frozenset({"act", "weight"})

    def __init__(self, **params) -> None:
        self.params = params

    def applies_to(self, is_weight: bool) -> bool:
        return ("weight" if is_weight else "act") in self.targets

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, torch.Tensor | float]:
        """Return ``(x, v)``; ``v`` is 0 unless the algorithm provides an offset."""
        return x, 0.0

    def quantize(self, x: torch.Tensor, codec) -> torch.Tensor | None:
        """Optional takeover of the QDQ step (AMCT's custom ``quantize`` hook)."""
        return None


@ALGO_REGISTRY.register("rtn")
class Rtn(Transform):
    """No-op baseline: plain round-to-nearest through the codec."""


def build_transform(name: str, **params) -> Transform:
    return ALGO_REGISTRY.get(name)(**params)


def build_stack(stages: tuple[str, ...] | list[str], params: dict | None = None) -> tuple[Transform, ...]:
    params = params or {}
    return tuple(build_transform(name, **params.get(name, {})) for name in stages)
