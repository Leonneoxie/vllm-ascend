"""Clipping transforms: AMCT ``LWC`` (learnable weight clipping) and ``LAC`` (activation clipping).

Both mirror AMCT's arithmetic so exported PTQ parameters can be replayed here:

* LWC clamps every output channel to **its own** row min/max, each scaled by
  ``sigmoid(clip_factor)`` (``amct_pytorch/algorithms/quant/auto_clip.py::LWC.apply_clip``);
* LAC clamps activations per tensor to ``maxval * sigmoid(clip_factor_max)`` /
  ``minval * sigmoid(clip_factor_min)`` (``LAC.apply_clip``).

Scoped deviation: AMCT's MXFP LWC works on 32-column blocks; this transform
supports the per-output-channel form (``clip_dim == out``) and rejects block
layouts with an explicit error, so a block-wise export cannot silently apply the
wrong clip.
"""

from __future__ import annotations

import torch

from ..registry import ALGO_REGISTRY
from .base import Transform, TransformContext


def _sigmoid_factor(factor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.sigmoid(factor.to(device=device, dtype=torch.float32))


@ALGO_REGISTRY.register("lwc")
class Lwc(Transform):
    """LWC: clamp each output channel against its own scaled min/max."""

    name = "lwc"
    targets = frozenset({"weight"})

    def __init__(self, clip_factor_min=None, clip_factor_max=None, **params) -> None:
        super().__init__(**params)
        if clip_factor_min is None or clip_factor_max is None:
            raise ValueError("lwc requires 'clip_factor_min' and 'clip_factor_max' from the sidecar.")
        self.clip_factor_min = clip_factor_min.reshape(-1)
        self.clip_factor_max = clip_factor_max.reshape(-1)
        if self.clip_factor_min.numel() != self.clip_factor_max.numel():
            raise ValueError(
                "lwc clip_factor_min/clip_factor_max must have the same number of values, got "
                f"{self.clip_factor_min.numel()} and {self.clip_factor_max.numel()}."
            )

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, float]:
        if not ctx.is_weight:
            return x, 0.0
        if x.dim() != 2:
            raise ValueError(f"lwc expects a 2-D weight [out, in], got {tuple(x.shape)}.")
        out = int(x.shape[0])
        if self.clip_factor_max.numel() != out:
            raise ValueError(
                "lwc supports the per-output-channel form only: expected "
                f"{out} clip factors, got {self.clip_factor_max.numel()} (block-wise MXFP exports "
                "are not replayed yet)."
            )
        fmax = _sigmoid_factor(self.clip_factor_max, x.device).unsqueeze(1)
        fmin = _sigmoid_factor(self.clip_factor_min, x.device).unsqueeze(1)
        work = x.to(torch.float32)
        cur_max = work.max(dim=1, keepdim=True)[0] * fmax
        cur_min = work.min(dim=1, keepdim=True)[0] * fmin
        return torch.clamp(work, min=cur_min, max=cur_max).to(x.dtype), 0.0


@ALGO_REGISTRY.register("lac")
class Lac(Transform):
    """LAC: clamp activations to per-tensor scaled maxval/minval."""

    name = "lac"
    targets = frozenset({"act"})

    def __init__(self, clip_factor_min=None, clip_factor_max=None, minval=None, maxval=None, **params) -> None:
        super().__init__(**params)
        if clip_factor_min is None or clip_factor_max is None:
            raise ValueError("lac requires 'clip_factor_min' and 'clip_factor_max' from the sidecar.")
        if minval is None or maxval is None:
            raise ValueError("lac requires 'minval' and 'maxval' from the sidecar.")
        self.clip_factor_min = clip_factor_min.reshape(-1)
        self.clip_factor_max = clip_factor_max.reshape(-1)
        self.minval = minval.reshape(-1).to(torch.float32)
        self.maxval = maxval.reshape(-1).to(torch.float32)
        if self.clip_factor_min.numel() != 1 or self.clip_factor_max.numel() != 1:
            raise ValueError("lac supports the per-tensor form only (one clip factor per direction).")

    def apply(self, x: torch.Tensor, ctx: TransformContext) -> tuple[torch.Tensor, float]:
        if ctx.is_weight:
            return x, 0.0
        high = self.maxval.to(x.device) * _sigmoid_factor(self.clip_factor_max, x.device)
        low = self.minval.to(x.device) * _sigmoid_factor(self.clip_factor_min, x.device)
        return torch.clamp(x.to(torch.float32), min=low, max=high).to(x.dtype), 0.0
