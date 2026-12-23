"""Layer spec: the declarative form of one quantization plan.

Two independent axes (weight, act), each an open (family, bits) pair; an ordered
algorithm stack; per-layer params. ``baseline`` is metadata only (which
checkpoint the run starts from), never an error stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CodecSpec:
    family: str = "mxfp"          # int | mxfp | hifp | fp (open registry)
    bits: int = 8                 # 4 / 8 / 16 (16 = passthrough)
    block_size: int | None = None  # mxfp: 32; int: optional group size
    scale_dtype: str = "fp32"


@dataclass(frozen=True)
class LayerSpec:
    weight: CodecSpec = CodecSpec()
    # Activation injection is OPT-IN. Defaulting to mxfp8 here silently quantised every
    # activation to per-32 blocks on top of the host's own activation quantisation, which
    # collapsed a served model's logprobs (-1.78 -> -11.50). Passthrough unless declared.
    act: CodecSpec = CodecSpec(family="mxfp", bits=16)   # bits=16 -> passthrough
    stages: tuple[str, ...] = ()   # algorithm stack, order-sensitive
    params: dict = field(default_factory=dict)
    baseline: str = "bf16"         # provenance / comparison baseline only
    # int8 re-encode grid declared in a `hosts` entry (work-34 M2): "fresh" | "on_grid".
    # None = the executor's implicit default (scheme side = on_grid). Resolution lives in
    # PipelineConfig.resolve, which copies the best-matching hosts rule's grid in here.
    grid: str | None = None

    def describe(self) -> str:
        w, a = self.weight, self.act
        stages = ",".join(self.stages) if self.stages else "none"
        return f"W {w.family}{w.bits} | A {a.family}{a.bits} | stages={stages}"
