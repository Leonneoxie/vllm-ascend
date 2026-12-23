"""Dtype registry — a re-export of the one registry at ``vllm_ascend.fq.registry``.

The codecs and the algorithms both key off the same ``Registry`` class, so there is exactly
one definition (``fq/registry.py``); this module stays as the import path the codec modules
have always used.
"""
from __future__ import annotations

from ..registry import DTYPE_REGISTRY, Registry, register_dtypes  # noqa: F401

__all__ = ["DTYPE_REGISTRY", "Registry", "register_dtypes"]
