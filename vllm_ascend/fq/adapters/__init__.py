"""Per-model adapters: the *only* place that knows model-specific naming.

The generic kernel (rules + codecs + :func:`~..proxy.inject_weight`) is model
agnostic.  Everything that differs between DeepSeek-V4.1, a V3-style MLA model
and a plain dense model lives in a :class:`ModelAdapter` descriptor:

* ``hook``            — which class/method actually finishes weight loading,
* ``names``           — canonical axis -> layer-prefix glob,
* ``layouts``         — canonical axis -> checkpoint layout id,
* ``derived_weights`` — tensors the hook derives (must be rewritten *after* we
  inject, otherwise the kernel keeps using the un-injected copies),
* ``cache_family``    — ``"v3-mla"`` / ``"v4-matmul"`` / ``None``.

Adding a model therefore means adding a descriptor (plus a smoke run), not
writing new code.
"""

from __future__ import annotations

from .builtin import BUILTIN_ADAPTERS, adapter_names, resolve_adapter
from .schema import KNOWN_AXES, KNOWN_LAYOUTS, ModelAdapter, load_adapter

__all__ = [
    "BUILTIN_ADAPTERS",
    "KNOWN_AXES",
    "KNOWN_LAYOUTS",
    "ModelAdapter",
    "adapter_names",
    "load_adapter",
    "resolve_adapter",
]
