"""Fixed-grid activation injection and independent CPU reference paths.

All paths leave their inputs intact and preserve the caller's scale. Only
the explicit formats below are legal. A caller must bind the returned codes to
the actual consumer. Do not use these CPU checks in a device request loop.
"""
from functools import lru_cache

import torch

from .dtypes.mxfp import DEFAULT_BLOCK_SIZE, MxCodec, mxfp4_thresholds


class Int8TokenMXFP4:
    """Prepared symmetric INT8 tokens. Host owns the FP32 scale and the output dtype."""

    def __init__(self, device):
        self.powers = torch.tensor([2.0 ** i for i in range(-127, 128)], dtype=torch.float32, device=device)

    def __call__(self, codes: torch.Tensor, scale: torch.Tensor, *, enabled: bool) -> torch.Tensor:
        if (codes.dtype != torch.int8 or codes.ndim != 2 or codes.shape[1] % DEFAULT_BLOCK_SIZE
                or scale is None or scale.dtype != torch.float32 or scale.shape != (codes.shape[0],)
                or scale.device != codes.device or self.powers.device != codes.device):
            raise ValueError("expected co-located INT8 [tokens,K] and FP32 [tokens], K divisible by 32")
        if not enabled or not codes.numel():
            return codes
        step = scale[:, None]
        target = mxfp4_thresholds(codes.float() * step, self.powers)
        # Padded all-zero tokens may have zero scale. Preserve their native codes.
        safe = torch.where(step == 0, 1.0, step)
        result = (target / safe).round().clamp(-127, 127).to(torch.int8)
        return torch.where(step == 0, codes, result)


def int8_token_mxfp4(codes: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Signed symmetric INT8 [tokens,K], FP32 [tokens,1], saturate on the original grid."""
    if (codes.device.type != "cpu" or scale.device.type != "cpu" or codes.dtype != torch.int8
            or codes.ndim != 2 or not codes.numel() or codes.shape[-1] % 32
            or scale.dtype != torch.float32 or scale.shape != (codes.shape[0], 1)):
        raise ValueError("expected CPU INT8 [tokens,K] and FP32 [tokens,1], K divisible by 32")
    if (codes == -128).any() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("expected symmetric [-127,127] and positive finite scales")
    x = codes.float() * scale
    if not torch.isfinite(x).all() or not torch.equal((x / scale).round(), codes.float()):
        raise ValueError("host codes do not round-trip through FP32")
    rounded = (MxCodec(4, is_act=True).fake_quant(x) / scale).round()
    if not torch.isfinite(rounded).all():
        raise ValueError("nonfinite target")
    return rounded.clamp(-127, 127).to(torch.int8), int((rounded.abs() > 127).sum())


@lru_cache(maxsize=1)
def _e4m3_table() -> torch.Tensor:
    """Map (max magnitude byte, magnitude byte) to the new magnitude byte."""
    values = torch.arange(127, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn).float()
    mantissa, exp = torch.frexp(values[:, None])
    # AMCT criterion mantissa > 1.75 on [1,2), E2M1 emax=2.
    ratio = torch.exp2((exp - 3 + (mantissa > .875).int()).float())
    edges = values.new_tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    index = torch.bucketize(values / ratio, edges, right=True)
    rounded = values.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[index]
    return (rounded * ratio).to(torch.float8_e4m3fn).view(torch.uint8)


def mxfp8_mxfp4(codes: torch.Tensor, scale: torch.Tensor, *, direct: bool = True) -> tuple[torch.Tensor, str]:
    """E4M3FN [...,K] and raw E8M0 [...,K/32], AMCT ties away, same logical K blocks.

    Explicit offline API only. The independent FP32 path handles small scales where
    the target exponent floor invalidates cancellation. Numeric zero is unsigned
    for comparison. Keep input scale bytes unchanged.
    """
    if (codes.device.type != "cpu" or scale.device.type != "cpu" or codes.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.uint8 or not codes.ndim or not codes.numel() or codes.shape[-1] % 32
            or scale.shape != (*codes.shape[:-1], codes.shape[-1] // 32)):
        raise ValueError("expected CPU E4M3FN [...,K] with raw E8M0 [...,K/32]")
    blocks = codes.contiguous().unflatten(-1, (-1, 32))
    raw = blocks.view(torch.uint8)
    magnitude = raw & 127
    maximum = magnitude.amax(-1, keepdim=True)
    if (maximum == 127).any() or (scale == 255).any():
        raise ValueError("nonfinite MX input")
    if direct and scale.min() >= 27 and scale.max() <= 227:
        lut = _e4m3_table()
        result = lut[maximum.long(), magnitude.long()] | (raw & 128)
        return result.view(codes.dtype).reshape_as(codes), "direct"
    step = torch.exp2(scale.float() - 127).unsqueeze(-1)
    x = blocks.float() * step
    if not torch.isfinite(x).all() or not torch.equal(x / step, blocks.float()):
        raise ValueError("MX input exceeds FP32 reference range")
    y = MxCodec(4).fake_quant(x)
    result = (y / step).to(codes.dtype)
    if not torch.isfinite(y).all() or not torch.equal(result.float() * step, y):
        raise ValueError("target cannot be preserved on the original grid")
    return result.reshape_as(codes), "reference"
