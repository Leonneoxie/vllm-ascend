"""HiFP codec (HiFP8 / HiFP4).

Three different implementations exist for HiFP8 in this project's history, and
they are NOT interchangeable on A3:

* AMCT ``dtypes/hifp.py::hifloat8_fake_quant`` -> requires the native torch_npu
  HiFloat8 cast or ``amct_ops``; A3 has no native hifloat8 cast
  (``aclnnCast 161002``), so AMCT raises there and cannot be the A3 oracle.
* our own pure-PyTorch bit-exact cast (``_legacy_hifp8.hifloat8_fake_quant``),
  aligned with AMCT-Q's ``hifloat8_cast.cpp`` golden values -> the A3 golden.
* the deploy-op semantics used for the validated 27B runs: per-output-channel
  ``abs_max/16`` for weights and per-token ``abs_max/15`` for activations
  (``NpuHIF8Linear``), i.e. a *scale rule* wrapped around the same cast.

So the codec exposes ``scale_rule``:

* ``"dtype"``     : pure cast, same semantics as AMCT's dtype layer;
* ``"npu_hif8"``  : cast wrapped in the NPU deploy-op scaling (what the old 27B
                    validation used; needed to reproduce those results).

HiFP4 uses amct_ops on eligible NPU tensors, otherwise the Torch reference.
"""

from __future__ import annotations

import torch

from .registry import DTYPE_REGISTRY
from .hifp8_reference import (
    fake_hifp8_activation_qdq,
    fake_hifp8_weight_qdq,
)
from .hifp_ops import hifp4_dispatch, hifp8_qdq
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
        return hifp8_qdq(x).detach() + (x - x.detach())
