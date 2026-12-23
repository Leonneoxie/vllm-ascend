"""Target codecs (fake-quant formats) — self-contained, pure torch."""

from .registry import DTYPE_REGISTRY, register_dtypes
from .targets import SUPPORTED_TARGETS, parse_target, supported_summary, validate_target

__all__ = ["DTYPE_REGISTRY", "register_dtypes", "SUPPORTED_TARGETS",
           "parse_target", "supported_summary", "validate_target"]
