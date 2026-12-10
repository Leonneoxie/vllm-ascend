"""Model-agnostic fake-quant injection framework (importable before vllm is fully up).

The package holds one complete quantisation base and nothing per-route:

* ``dtypes/`` — the format codecs (hifp / mxfp / int), i.e. decode/encode/QDQ maths;
* ``algorithms/`` — weight transforms applied before quantising (rotations, clipping,
  FlatQuant, expert transforms) plus their registry;
* ``quantizers/`` — the per-axis quantiser that ties codecs and algorithms together;
* ``sidecar.py`` / ``host.py`` / ``pipeline.py`` / ``description.py`` — the layer plan,
  the host-side arithmetic, and the checkpoint description;
* ``proxy.py`` / ``segments.py`` — the one injector (weight QDQ, fused-layer segmentation);
* ``act.py`` — the operator-boundary activation injection;
* ``runtime.py`` / ``api.py`` / ``loaderhook.py`` / ``trace.py`` — how a host gets wired;
* ``config.py`` — the ``fq-config/1`` run document, validated before a weight is touched.

Nothing in this package imports ``vllm`` at module scope: every vllm dependency is
resolved lazily inside functions, which is what lets :mod:`vllm_ascend.platform` register
the overlay config before ``ModelConfig`` validates the method name.
"""

from .adapters import BUILTIN_ADAPTERS, ModelAdapter, adapter_names, resolve_adapter
from .description import SCALE_STYLE, producer_of, serve_method
from .registry import ALGO_REGISTRY, DTYPE_REGISTRY

__all__ = [
    "ALGO_REGISTRY",
    "BUILTIN_ADAPTERS",
    "DTYPE_REGISTRY",
    "ModelAdapter",
    "SCALE_STYLE",
    "adapter_names",
    "producer_of",
    "serve_method",
    "resolve_adapter",
]
