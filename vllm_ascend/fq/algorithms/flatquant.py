"""FlatQuant transform (ported from the validated fake-quant branch).

The checkpoint supplies the BF16/FP16 weight; FlatQuant's transform matrices
come from the sidecar. The activation is moved into the transformed space
(forward transform) and the weight is inverse-transformed, so that

    x @ W  ==  flatquant_activation(x) @ flatquant_weight(W)

which the tests assert numerically. Quantization then happens on the rotated
tensors, and the exact same codec as RTN is applied exactly once.

Pure math is kept here; loading the matrices from the sidecar belongs to the
host adapter (it needs layer prefixes and expert maps).
"""

from __future__ import annotations

import torch

from ..registry import ALGO_REGISTRY
from ._ops import inverse_fp32
from .base import Transform, TransformContext


@ALGO_REGISTRY.register("flatquant")
class FlatQuant(Transform):
    """W' = inv(left) @ (W / diag) @ inv(right).T ; x' = left.T @ (x * diag) @ right."""

    name = "flatquant"
    targets = frozenset({"act", "weight"})

    def __init__(
        self,
        left_trans: torch.Tensor | None = None,
        right_trans: torch.Tensor | None = None,
        diag_scale: torch.Tensor | None = None,
        left_dim: int | None = None,
        right_dim: int | None = None,
        **params,
    ) -> None:
        super().__init__(**params)
        if left_trans is None or right_trans is None:
            raise ValueError("flatquant requires left_trans/right_trans from the sidecar.")
        self.left_trans = left_trans
        self.right_trans = right_trans
        self.left_dim = left_dim if left_dim is not None else left_trans.shape[0]
        self.right_dim = right_dim if right_dim is not None else right_trans.shape[0]
        # Freeze the sidecar before capture. A tensor-dependent Python branch
        # in forward breaks fullgraph and synchronizes the device on every token.
        self.diag_scale = None
        if diag_scale is not None:
            diag = diag_scale.detach().float().reshape(self.left_dim, self.right_dim).clone()
            if not torch.isfinite(diag).all():
                raise ValueError("FlatQuant diag_scale contains NaN or Inf.")
            if torch.any(diag.abs() < 1e-8):
                raise ValueError("FlatQuant diag_scale contains near-zero values.")
            self.diag_scale = diag

    def _diag(self, device) -> torch.Tensor | None:
        return None if self.diag_scale is None else self.diag_scale.to(device=device)

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, float]:
        if ctx.is_weight:
            return self._weight(x), 0.0
        return self._activation(x), 0.0

    def _activation(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        reshaped = x.reshape(-1, self.left_dim, self.right_dim)
        diag = self._diag(x.device)
        if diag is not None:
            reshaped = reshaped * diag.reshape(1, self.left_dim, self.right_dim).to(x.dtype)
        left = self.left_trans.to(device=x.device, dtype=x.dtype)
        right = self.right_trans.to(device=x.device, dtype=x.dtype)
        # AMCT does x @ R first, then L^T @ (x @ R); same math as the reverse
        # order but not bit-identical in fp32, so mirror AMCT exactly.
        out = torch.matmul(reshaped, right)
        out = torch.matmul(left.transpose(0, 1), out)
        return out.reshape(*shape)

    def _weight(self, w: torch.Tensor) -> torch.Tensor:
        original_shape = w.shape
        blocked = w.to(torch.float32).reshape(-1, self.left_dim, self.right_dim)
        diag = self._diag(w.device)
        if diag is not None:
            blocked = blocked / diag.unsqueeze(0)
        inv_left = inverse_fp32(self.left_trans.to(w.device))
        inv_right_t = inverse_fp32(self.right_trans.to(w.device), transpose=True)
        rotated = torch.matmul(blocked, inv_right_t)
        rotated = torch.matmul(inv_left, rotated)
        return rotated.reshape(original_shape)

