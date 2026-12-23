"""Codec base: one error-injection entry point per dtype family.

Contract (deliberately identical to AMCT's dtype modules so the oracle can
compare bit-for-bit):

    codec = DTYPE_REGISTRY.get(family)(bits, is_act, block_size, scale_dtype)
    y = codec.fake_quant(x, v=0.0)

``is_act`` selects the activation granularity (per-token) vs the weight
granularity (per-output-channel); ``bits=16`` means "no injection".
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Codec(ABC):
    family: str = ""
    kind: str = ""            # "int" | "block_float" | "float"
    supported_bits: tuple[int, ...] = ()

    def __init__(self, bits: int = 8, is_act: bool = False, block_size: int | None = None, scale_dtype: str = "fp32"):
        if self.supported_bits and bits not in self.supported_bits:
            raise ValueError(f"{self.family}: bits={bits} not in {self.supported_bits}.")
        self.bits = int(bits)
        self.is_act = bool(is_act)
        self.block_size = block_size
        self.scale_dtype = scale_dtype

    @property
    def passthrough(self) -> bool:
        return self.bits == 16

    def fake_quant(self, x: torch.Tensor, v: torch.Tensor | float = 0.0) -> torch.Tensor:
        if self.passthrough:
            return x
        return self._inject(x, v=v)

    @abstractmethod
    def _inject(self, x: torch.Tensor, v: torch.Tensor | float) -> torch.Tensor:
        ...

    def describe(self) -> str:
        return f"{self.family}{self.bits}{'/act' if self.is_act else '/w'}"
