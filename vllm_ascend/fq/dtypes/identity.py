"""Identity target codec: injects *no* error, used as the counterfactual baseline.

Serving the same model twice — once with ``identity``, once with a real target —
isolates the effect of the injection from every other variable (same weights,
same runtime, same prompts).  Any output difference is then attributable to the
injection alone.
"""

from __future__ import annotations

import torch

from .registry import DTYPE_REGISTRY


@DTYPE_REGISTRY.register("identity")
class IdentityCodec:
    #: tells the injector to leave the tensors untouched (a true counterfactual)
    is_identity = True

    """Returns its input unchanged (a no-op QDQ)."""

    def __init__(self, bits: int = 16, **kwargs) -> None:
        self.bits = int(bits)

    def fake_quant(self, tensor: torch.Tensor) -> torch.Tensor:  # noqa: D401 - no-op
        return tensor

    def describe(self) -> str:
        return f"identity/{self.bits}"
