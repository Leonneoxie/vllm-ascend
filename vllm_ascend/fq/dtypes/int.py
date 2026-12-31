"""INT fake-quant codec, aligned with AMCT (amct_pytorch/quantization/dtypes/int_impl.py).

Keep the numerics byte-identical to AMCT; the oracle test compares both
implementations elementwise. Notable details copied on purpose:

* round_ste is round to nearest, ties to even with a straight-through estimator on
  the backward pass (forward value = torch.round);
* weight path: qmax = 2**(bits-1)-1, clamp to [-qmax, qmax] (symmetric, one code
  wasted), scale = clamp(abs_max/qmax, min=1e-9), abs_max over dim=1;
* act path: same qmax but clamp to [-(2**(bits-1)), qmax] and abs_max over the
  last dim with clamp(min=1e-5) first - this asymmetry is AMCT's, not ours;
* fp16 inputs are computed in fp32 and cast back; bf16 stays bf16.
"""

from __future__ import annotations

import torch

from .registry import DTYPE_REGISTRY
from .base import Codec


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def weight_inject(tensor: torch.Tensor, bits: int = 8, v: torch.Tensor | float = 0.0) -> torch.Tensor:
    """AMCT weight_quant() with real_quant=False: per-output-channel symmetric QDQ."""
    assert tensor.dim() == 2, f"weight injection expects a 2-D tensor, got {tuple(tensor.shape)}"
    dtype = tensor.dtype
    if dtype == torch.float16:
        tensor = tensor.float()
    qmax = 2 ** (bits - 1) - 1
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0]
    scale = (abs_max / qmax).clamp_min(1e-9)
    if isinstance(v, torch.Tensor):
        v = v.to(device=tensor.device, dtype=tensor.dtype)
    quantized = round_ste(tensor / scale + v)
    quantized = torch.clamp(quantized, -qmax, qmax)
    return (quantized * scale).to(dtype)


def act_inject(tensor: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """AMCT dynamic_per_token_quant(): per-token symmetric QDQ (no v support)."""
    dtype = tensor.dtype
    if dtype == torch.float16:
        tensor = tensor.float()
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    abs_max = torch.abs(tensor).max(dim=-1, keepdim=True)[0].clamp(min=1e-5)
    scale = (abs_max / qmax).clamp_min(1e-9)
    tensor = round_ste(tensor / scale)
    tensor = torch.clamp(tensor, qmin, qmax)
    return (tensor * scale).to(dtype)


@DTYPE_REGISTRY.register("int")
class IntCodec(Codec):
    family = "int"
    kind = "int"
    supported_bits = (4, 8, 16)

    def _inject(self, x: torch.Tensor, v: torch.Tensor | float) -> torch.Tensor:
        if self.is_act:
            if isinstance(v, torch.Tensor) and torch.any(v != 0):
                raise ValueError("int activation quant has no asymmetric offset in AMCT (v must be 0).")
            return act_inject(x, self.bits)
        return weight_inject(x, self.bits, v=v)
