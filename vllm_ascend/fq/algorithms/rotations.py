"""Rotation/scaling algorithms, ported verbatim from the validated fake-quant branch.

Convention (vLLM layout): ``y = x @ W.T`` with ``W`` shaped ``[out, in]``. Every
algorithm applies the SAME right-multiplication to the activation and the weight:

* RHT : ``randomized_hadamard_transform`` (blockwise, ``matrix_size``, broadcast signs);
* LHT : ``learned_hadamard_transform`` (blockwise ``K x K`` orthogonal matrix);
* OmniQuant : weight ``* scale``, activation ``/ scale``.

This matches the legacy method classes (``prepare_weight`` / ``transform_activation``)
exactly; ``tests/test_legacy_parity.py`` asserts it bit-for-bit.
"""

from __future__ import annotations

import torch

from ..registry import ALGO_REGISTRY
from ._ops import learned_hadamard_transform, make_rademacher_signs, randomized_hadamard_transform
from .base import Transform, TransformContext


@ALGO_REGISTRY.register("rht")
class Rht(Transform):
    """RHT: seeded Rademacher signs + normalised FWHT, applied per ``matrix_size`` block."""

    name = "rht"

    def __init__(self, matrix_size: int = 128, seed: int = 0, **params) -> None:
        super().__init__(**params)
        if matrix_size <= 0 or matrix_size & (matrix_size - 1):
            raise ValueError(f"rht matrix_size must be a positive power of two, got {matrix_size}.")
        self.matrix_size = matrix_size
        self.seed = seed
        self.signs = make_rademacher_signs(matrix_size, seed)

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, float]:
        return randomized_hadamard_transform(x, self.signs, self.matrix_size), 0.0


@ALGO_REGISTRY.register("lht")
class Lht(Transform):
    """LHT: learned orthogonal matrix from the checkpoint sidecar, applied blockwise."""

    name = "lht"

    def __init__(self, matrix: torch.Tensor | None = None, **params) -> None:
        super().__init__(**params)
        if matrix is None:
            raise ValueError("lht requires the learned 'matrix' param from the sidecar.")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"lht matrix must be square, got {tuple(matrix.shape)}.")
        self._matrix = matrix

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, float]:
        return learned_hadamard_transform(x, self._matrix), 0.0


@ALGO_REGISTRY.register("omniquant")
class OmniQuant(Transform):
    """OmniQuant: per-channel log-scale; weight scaled up, activation scaled down."""

    name = "omniquant"

    def __init__(self, scale: torch.Tensor | None = None, **params) -> None:
        super().__init__(**params)
        if scale is None:
            raise ValueError("omniquant requires the 'scale' param from the sidecar.")
        self.scale = scale

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, float]:
        scale = self.scale.to(device=x.device)
        if scale.numel() != x.shape[-1]:
            raise ValueError(f"omniquant scale must be the feature dim {x.shape[-1]}, got {scale.numel()}")
        if ctx.is_weight:
            return (x.to(torch.float32) * scale.to(torch.float32)).to(x.dtype), 0.0
        return (x.to(torch.float32) / scale.to(torch.float32)).to(x.dtype), 0.0
