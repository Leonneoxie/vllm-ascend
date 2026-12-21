"""The target formats we support — deliberately a short list.

Only three families are supported: ``hifp`` (our own floating-point family), ``mxfp`` (OCP
microscaling) and ``int`` (symmetric integer). Anything else — NVFP4, plain FP8, INT3 — is rejected
here, at configuration time, instead of failing halfway through a load or, worse, quietly producing
numbers that are not the format anyone asked for.

Keeping this table in one place means the runtime, the spec-derivation tool and the pre-check all
agree; a target that is not listed cannot be requested by accident.
"""
from __future__ import annotations

from typing import Any

#: family -> bit widths we actually implement and test
SUPPORTED_TARGETS: dict[str, tuple[int, ...]] = {
    "hifp": (4, 8),
    "mxfp": (4, 8),
    "int": (4, 8),
}

#: 16-bit entries exist internally (identity-like comparisons) but are not part of the public matrix
INTERNAL_BITS: dict[str, tuple[int, ...]] = {"hifp": (16,), "mxfp": (16,)}


def supported_summary() -> str:
    return ", ".join(f"{family}{{{'/'.join(str(b) for b in bits)}}}"
                     for family, bits in sorted(SUPPORTED_TARGETS.items()))


def validate_target(family: str, bits: Any = None) -> tuple[str, int]:
    """Return ``(family, bits)`` or raise with the supported list."""
    key = str(family).strip().lower()
    if key not in SUPPORTED_TARGETS:
        raise ValueError(
            f"target family {family!r} is not supported; supported: {supported_summary()}")
    widths = SUPPORTED_TARGETS[key]
    if bits is None:
        bits = widths[0]
    try:
        width = int(bits)
    except (TypeError, ValueError):
        raise ValueError(f"target bits {bits!r} is not an integer") from None
    if width not in widths and width not in INTERNAL_BITS.get(key, ()):
        raise ValueError(
            f"target {key}{width} is not supported; {key} supports {widths}")
    return key, width


def parse_target(spec: str | dict) -> dict:
    """Accept ``"hifp4"``, ``{"family": "hifp", "bits": 4}`` or ``"hifp"`` (default width)."""
    if isinstance(spec, dict):
        family, bits = validate_target(spec.get("family", ""), spec.get("bits"))
        rest = {k: v for k, v in spec.items() if k not in ("family", "bits")}
        return {"family": family, "bits": bits, **rest}
    text = str(spec).strip().lower()
    for family in SUPPORTED_TARGETS:
        if text.startswith(family):
            suffix = text[len(family):]
            bits = int(suffix) if suffix.isdigit() else None
            family, bits = validate_target(family, bits)
            return {"family": family, "bits": bits}
    raise ValueError(f"cannot parse target {spec!r}; supported: {supported_summary()}")
