"""MXFP4/MXFP8 codec, ported verbatim from AMCT.

Source: ``amct_pytorch/quantization/dtypes/fp_impl.py`` (shared_exponents,
round_to_decimal, round_ste, quantize_elewise) and ``dtypes/mxfp.py``
(per-bit format parameters and the quant()->dequant() flow).

The MX element encoding itself (E2M1/E4M3 mantissa rounding) is expressed by
the AMCT primitives below, which are bit-exact by construction; the deployed
``deploy()``/pack paths are intentionally not ported (we only insert errors).
"""

from __future__ import annotations

import torch

from .registry import DTYPE_REGISTRY
from .base import Codec

FP32_EXPONENT_BIAS = 127
FP32_MIN_NORMAL = 2 ** (-FP32_EXPONENT_BIAS + 1)

# amct_pytorch/quantization/dtypes/mxfp.py::_get_format_params
_FORMAT_PARAMS = {
    8: dict(ebits=4, mbits=5, emax=8, max_norm=448.0, shift_val=8, min_exp=-6),
    4: dict(ebits=2, mbits=3, emax=2, max_norm=6.0, shift_val=2, min_exp=0),
}
DEFAULT_BLOCK_SIZE = 32


def round_to_decimal(x: torch.Tensor) -> torch.Tensor:
    exponent = torch.floor(torch.log2(x))
    mantissa = x / (2**exponent)
    exponent = torch.where(mantissa > 1.75, exponent + 1, exponent)
    return exponent


def shared_exponents(x: torch.Tensor, emax: int) -> torch.Tensor:
    shared_exp, _ = torch.max(torch.abs(x), dim=-1, keepdim=True)
    shared_exp = shared_exp + FP32_MIN_NORMAL * (shared_exp == 0).type(shared_exp.dtype)
    shared_exp = round_to_decimal(shared_exp)
    shared_exp = shared_exp - emax
    shared_exp = shared_exp.clamp(min=-127, max=1e10)
    return shared_exp


def round_ste(x: torch.Tensor) -> torch.Tensor:
    rounded = torch.sign(x) * torch.floor(torch.abs(x) + 0.5)
    return (rounded - x).detach() + x


def quantize_elewise(
    x: torch.Tensor, min_exp: int, max_norm: float, shift_val: int, v: torch.Tensor | float = 0.0
) -> torch.Tensor:
    private_exp = torch.floor(torch.log2(torch.abs(x) + (x == 0).type(x.dtype)))
    private_exp = 2 ** (private_exp.clip(min=min_exp))
    x = x / private_exp * shift_val
    x = round_ste(x + v)
    x = x / shift_val * private_exp
    x = torch.clamp(x, min=-max_norm, max=max_norm)
    return x


@DTYPE_REGISTRY.register("mxfp")
class MxCodec(Codec):
    family = "mxfp"
    kind = "block_float"
    supported_bits = (4, 8, 16)

    def __init__(self, bits: int = 8, is_act: bool = False, *args, block_size: int | None = None, scale_dtype: str = "fp32"):
        # AMCT's QuantDequantMx ignores constructor positionals and hardcodes
        # block_size=32; mirror that so callers passing (bits, is_act, 128, ...)
        # do not silently change the MX block.
        super().__init__(bits, is_act, block_size or DEFAULT_BLOCK_SIZE, scale_dtype)

    def _inject(self, x: torch.Tensor, v: torch.Tensor | float) -> torch.Tensor:
        params = _FORMAT_PARAMS[self.bits]
        if x.shape[-1] % self.block_size:
            raise ValueError(
                f"MX block {self.block_size} must divide the last dim, got {x.shape[-1]}."
            )
        dtype = x.dtype
        work = x.float() if dtype == torch.float16 else x
        blocked = work.unflatten(-1, (-1, self.block_size))
        if isinstance(v, torch.Tensor):
            v = v.to(device=work.device, dtype=work.dtype)
            if v.ndim and v.shape != blocked.shape and v.shape != (1,):
                # Per-element offsets follow the logical K axis, just like x.
                v = v.unflatten(-1, (-1, self.block_size))
            if torch.broadcast_shapes(v.shape, blocked.shape) != blocked.shape:
                raise ValueError("MX rounding offsets cannot expand the input")
        e8m0 = shared_exponents(blocked, params["emax"])
        scaled = blocked / (2.0**e8m0)
        elems = quantize_elewise(
            scaled, params["min_exp"], params["max_norm"], params["shift_val"], v=v
        )
        return ((2.0**e8m0) * elems).flatten(-2, -1).to(dtype)


def mxfp4_bf16_reference(x: torch.Tensor) -> torch.Tensor:
    """Explicit E2M1 thresholds for finite BF16 activations, K-last blocks of 32.

    An opt-in inference reference. Exact binary powers avoid device-dependent
    power approximations at the shared exponent and element rounding boundaries.
    The caller must check the result against the FP32 oracle on new devices.
    """
    if x.dtype != torch.bfloat16 or not x.ndim or not x.numel() or x.shape[-1] % 32:
        raise ValueError("expected BF16 activations and K divisible by 32")
    powers = torch.tensor([2.0 ** i for i in range(-127, 128)], dtype=torch.float32, device=x.device)
    return mxfp4_thresholds(x.float(), powers).bfloat16()


def mxfp4_thresholds(x: torch.Tensor, powers: torch.Tensor) -> torch.Tensor:
    """FP32 E2M1 rounding with an E8M0 power table resident on the input device."""
    blocks = x.unflatten(-1, (-1, DEFAULT_BLOCK_SIZE))
    magnitude = blocks.abs()
    peak = magnitude.amax(-1, keepdim=True)
    # The logarithm only locates the bin. Compare against an exact power of two.
    index = torch.log2(peak.clamp_min(2.0 ** -126)).floor().clamp(-126, 127).long() + 127
    base = powers[index]
    index = index + (peak > base * 1.75).long()
    step = powers[(index - 2).clamp_min(0)]
    # Match round_ste's FP32 addition: the predecessor of 0.25 also
    # reaches 1.0 after scaling by two and adding 0.5 (paired transforms).
    value = torch.where((magnitude / step) * 2 + .5 >= 1., step * .5, 0.)
    for edge, level in ((.75, 1.), (1.25, 1.5), (1.75, 2.), (2.5, 3.), (3.5, 4.), (5., 6.)):
        value = torch.where(magnitude >= step * edge, step * level, value)
    return (blocks.sign() * value).flatten(-2)
