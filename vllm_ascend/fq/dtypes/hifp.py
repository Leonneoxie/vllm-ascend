"""HiFP4 block QDQ and HiFP8 casts.

Use dtype for elementwise HiFP8. The explicit npu_hif8 deployment rule
adds per-output weight scaling and per-token activation scaling.
"""

from __future__ import annotations

import torch

from .registry import DTYPE_REGISTRY
from .hifp8_reference import (
    fake_hifp8_activation_qdq,
    fake_hifp8_weight_qdq,
)
from .hifp_ops import hifp4_dispatch, hifp8_dispatch
from .base import Codec

SCALE_RULES = ("dtype", "npu_hif8")


@DTYPE_REGISTRY.register("hifp")
class HifpCodec(Codec):
    family = "hifp"
    kind = "block_float"
    supported_bits = (4, 8, 16)

    def __init__(
        self,
        bits: int = 8,
        is_act: bool = False,
        block_size: int | None = None,
        scale_dtype: str = "fp32",
        scale_rule: str = "dtype",
    ):
        super().__init__(bits, is_act, block_size, scale_dtype)
        if scale_rule not in SCALE_RULES:
            raise ValueError(f"hifp scale_rule must be one of {SCALE_RULES}, got {scale_rule!r}")
        if scale_rule == "npu_hif8" and bits != 8:
            raise ValueError("scale_rule='npu_hif8' only applies to HiFP8.")
        self.scale_rule = scale_rule

    def _inject(self, x: torch.Tensor, v: torch.Tensor | float) -> torch.Tensor:
        if not isinstance(v, torch.Tensor) and float(v) != 0.0:
            raise ValueError("HiFP has no rounding-offset semantics in AMCT (v must be 0).")
        if isinstance(v, torch.Tensor) and torch.any(v != 0):
            raise ValueError("HiFP has no rounding-offset semantics in AMCT (v must be 0).")

        if self.bits == 4:
            work_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            dequant, self.last_backend = hifp4_dispatch(x.to(work_dtype))
            dequant = dequant.to(x.dtype)
            return dequant.detach() + (x - x.detach())

        if self.scale_rule == "npu_hif8":
            return fake_hifp8_activation_qdq(x) if self.is_act else fake_hifp8_weight_qdq(x)
        dequant, self.last_backend = hifp8_dispatch(x)
        return dequant.detach() + (x - x.detach())
