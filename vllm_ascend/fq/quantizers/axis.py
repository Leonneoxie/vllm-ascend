"""Axis quantizer: algorithm stack -> exactly one QDQ (AMCT-equivalent)."""

from __future__ import annotations

import torch

from ..algorithms.base import Transform, TransformContext
from ..dtypes.base import Codec


#: The grid-preserving INT8 encoder lives in :mod:`..codecs` next to its symmetric sibling, so
#: the two modes cannot drift apart. This alias keeps the name the overlay path imports.
from ..codecs import encode_int8_on_grid as encode_int8_channel_weights  # noqa: E402

__all__ = ["AxisQuantizer", "encode_int8_channel_weights"]


class AxisQuantizer:
    """One axis (weight or activation) of one layer.

    ``forward(x)`` applies the algorithm stack in order, then a single
    ``codec.fake_quant`` - the same shape as AMCT's ``ActivationQuantizer`` and
    ``WeightQuantizer``. Transforms that override quantization (AMCT's
    ``quantize`` hook) take precedence, still exactly once.
    """

    def __init__(self, codec: Codec, transforms: tuple[Transform, ...] = (), params: dict | None = None):
        self.codec = codec
        self.transforms = tuple(transforms)
        self.params = params or {}

    def __call__(self, x: torch.Tensor, is_weight: bool | None = None) -> torch.Tensor:
        is_weight = self.codec.is_act is False if is_weight is None else is_weight
        ctx = TransformContext(is_weight=is_weight, params=self.params)
        v: torch.Tensor | float = 0.0
        for transform in self.transforms:
            if not transform.applies_to(is_weight):
                continue
            x, transform_v = transform.apply(x, ctx)
            if transform_v is not None:
                v = transform_v
        for transform in self.transforms:
            if not transform.applies_to(is_weight):
                continue
            out = transform.quantize(x, self.codec)
            if out is not None:
                return out
        return self.codec.fake_quant(x, v=v)

    def describe(self) -> str:
        stages = ",".join(t.name or type(t).__name__ for t in self.transforms) or "none"
        return f"{self.codec.describe()} stages={stages}"
