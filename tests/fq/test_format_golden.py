"""Two checks whose reference comes from the *format specifications*, not from our code.

Our usual proof is ``encode(decode(w)) == w``. That is self-consistency: if decode and encode share
the same wrong assumption (E8M0 stored as a value instead of bits, sign handled as two's complement
in a sign-magnitude format, ...) the round trip still passes and the injected "error" is not the
format's error at all.

Hardware cross-checks (e.g. against Humming's kernels) are not available to us, but two algebraic
facts from the specs are, and they are independent of any implementation:

1. ``float8 e0m7`` (one sign bit, zero exponent bits, seven mantissa bits) represents exactly the
   integers ``[-127, 127]`` — the same value set as **symmetric INT8** (two's complement without
   ``-128``). So our INT8 decode must agree element by element with the e0m7 value definition.
2. An **MX / UE8M0** scale byte is *all exponent*: every valid byte decodes to an exact power of two
   (``2**(b-127)``), and re-encoding those powers must reproduce the byte. Value-vs-bit confusion
   dies here.

The references below are written from those definitions, deliberately without importing any codec
helper (only the codec under test is imported).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]  # repository root

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fq_codecs_under_test", str(ROOT / "vllm_ascend" / "fq" / "codecs.py"))
codecs = importlib.util.module_from_spec(_spec)
sys.modules["fq_codecs_under_test"] = codecs
_spec.loader.exec_module(codecs)


# ---------------------------------------------------------------- references
def ref_e0m7(byte: int) -> float:
    """float8 with 0 exponent bits: value = (-1)^s * m, m in [0, 127]."""
    sign = -1.0 if byte & 0x80 else 1.0
    mantissa = byte & 0x7F
    return sign * float(mantissa)


def ref_int8_symmetric(byte: int) -> float:
    """Two's complement int8 without -128 (0x80 is the only excluded code)."""
    value = byte - 256 if byte >= 128 else byte
    return float(value)


def ref_ue8m0(byte: int) -> float:
    """All-exponent byte: 2**(b-127); 0xFF is NaN by the spec."""
    if byte == 0xFF:
        return float("nan")
    return math.ldexp(1.0, byte - 127)


def e0m7_bits(value: int) -> int:
    """Sign-magnitude encoding of an integer in [-127, 127] (the e0m7 bit pattern)."""
    assert -127 <= value <= 127
    return (0x80 if value < 0 else 0x00) | abs(value)


def int8_bits(value: int) -> int:
    return value & 0xFF


# -------------------------------------------------------------------- checks
def test_e0m7_and_symmetric_int8_agree_value_by_value():
    """The two encodings of the same integer must decode to the same number."""
    values = list(range(-127, 128))

    e0m7 = torch.tensor([e0m7_bits(v) for v in values], dtype=torch.uint8)
    decoded_e0m7 = torch.tensor([ref_e0m7(int(b)) for b in e0m7], dtype=torch.float32)

    int8 = torch.tensor([int8_bits(v) for v in values], dtype=torch.uint8).view(torch.int8)
    decoded_int8 = codecs.decode_int8_per_channel(
        int8, torch.ones(len(values), dtype=torch.float32))

    assert torch.equal(decoded_e0m7, torch.tensor([float(v) for v in values]))
    # bf16 holds every integer up to 256 exactly, so this comparison must be exact
    assert torch.equal(decoded_int8.float(), decoded_e0m7)


def test_symmetric_int8_never_uses_the_minus_128_code():
    """Symmetric quantisation represents -127..127, so 0x80 must never be produced."""
    weights = torch.randn(64, 64, dtype=torch.float32) * 10
    quantised, _scale = codecs.encode_int8_per_channel(weights.to(torch.bfloat16))
    assert int((quantised.view(torch.uint8) == 0x80).sum()) == 0
    assert int(quantised.min()) >= -127


def test_ue8m0_decodes_to_exact_powers_of_two():
    codes = list(range(0, 255))
    raw = torch.tensor(codes, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    decoded = codecs.decode_e8m0(raw).tolist()
    for byte, value in zip(codes, decoded):
        assert value == ref_ue8m0(byte), (byte, value, ref_ue8m0(byte))
        mantissa, _exponent = math.frexp(value)
        assert mantissa == 0.5, f"byte {byte} is not a pure power of two: {value}"


def test_ue8m0_round_trips_bit_exactly():
    """A value-cast instead of a bit-cast would break this."""
    codes = list(range(0, 255))
    raw = torch.tensor(codes, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    decoded = codecs.decode_e8m0(raw)
    again = codecs.encode_e8m0(decoded)
    assert torch.equal(again.view(torch.uint8), raw.view(torch.uint8))


def test_ue8m0_nan_is_explicit():
    nan_code = torch.tensor([0xFF], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    assert math.isnan(codecs.decode_e8m0(nan_code).item())
    # NaN has no meaningful exponent; our encoder maps it to 0 (2**-127) and must not emit 0xFF
    encoded = codecs.encode_e8m0(torch.tensor([float("nan")]))
    assert int(encoded.view(torch.uint8)) == 0


def test_mxfp4_codes_are_e2m1():
    """MX weights are e2m1: only the 16 codes {-6,-4,-3,-2,-1.5,-1,-0.5,0,...} exist."""
    allowed = {-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
               0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    values = codecs.decode_mxfp4_packed(
        torch.tensor([[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                       0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]], dtype=torch.uint8),
        torch.full((1, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        block=32,
    )
    flat = values.reshape(-1).tolist()
    assert all(value in allowed for value in flat), sorted(set(flat))
