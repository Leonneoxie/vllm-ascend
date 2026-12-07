"""Model-adapter descriptor: schema, validation and matching (fail-fast).

A descriptor is intentionally *declarative*: an AI (or a human) fills in the
fields, the framework validates them against the known vocabularies and refuses
anything it cannot execute.  Unknown axis / layout / empty matcher is an error,
never a silent skip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

#: canonical injection axes.  ``moe_experts`` is per-expert, the others are per layer.
KNOWN_AXES = (
    "attn_q",
    "attn_kv",
    "attn_o",
    "mlp_gate_up",
    "mlp_down",
    "moe_experts",
    "moe_shared",
    # Qwen3.5-style hybrid linear attention (gated delta net): the projections are separate
    # tensors and carry scales in the checkpoint, but they are neither ``attn_*`` (no softmax
    # attention) nor ``mlp_*`` — before these axes existed a 27B checkpoint left 301 modules
    # unclassified (derive_spec refused, correctly: silently skipping them would look like success).
    "linear_attn_qkv",
    "linear_attn_z",
    "linear_attn_a",
    "linear_attn_b",
    "linear_attn_o",
    "lm_head",
    "embed",
)

#: checkpoint layouts the codec layer knows how to decode (and re-encode).
KNOWN_LAYOUTS = (
    "fp8_block32",     # DeepSeek-V4 linear: F8_E4M3 + 32x32 ue8m0 tiles
    "mxfp8",           # OCP MX: F8_E4M3 + 1x32 shared exponent, grouped on the output axis
    "mxfp8_in",        # OCP MX grouped on the *input* axis: weight (in, out), scale (in//64, out, 2)
                       #   — what vllm-ascend actually hands the proxy on V4.1
    "mxfp4_packed",    # DeepSeek-V4 experts: two E2M1 per byte + 1x32 e8m0
    "int8_per_channel",
    "int4_packed",
    "bf16",
)

CACHE_HOOKS = ("mla-two-slot", "gqa-kv", "csa2-packed", "modelslim-c8", "null")
#: kept for backwards compatibility with earlier descriptors
CACHE_FAMILIES = ("v3-mla", "v4-matmul", "modelslim-c8", "none")


@dataclass(frozen=True)
class ModelAdapter:
    """Declarative description of one model family."""

    name: str
    model_types: tuple[str, ...]
    architectures: tuple[str, ...] = ()
    hook: str = ""
    hooks: tuple[str, ...] = ()
    names: dict[str, str] = field(default_factory=dict)
    layouts: dict[str, str] = field(default_factory=dict)
    exclude: tuple[str, ...] = ()
    derived_weights: tuple[str, ...] = ()
    cache_hook: str = "null"
    notes: str = ""

    def __post_init__(self) -> None:
        # a dict value may be a single glob or a list of globs; normalise to tuples
        object.__setattr__(
            self,
            "names",
            {axis: ((value,) if isinstance(value, str) else tuple(value)) for axis, value in self.names.items()},
        )
        object.__setattr__(self, "exclude", tuple(self.exclude))
        object.__setattr__(self, "derived_weights", tuple(self.derived_weights))
        object.__setattr__(self, "hooks", tuple(self.hooks) or ((self.hook,) if self.hook else ()))

    # -- validation ---------------------------------------------------------
    def validate(self) -> None:
        if not self.name:
            raise ValueError("adapter needs a name")
        if not self.model_types:
            raise ValueError(f"adapter {self.name!r}: model_types must not be empty")
        if self.cache_hook not in CACHE_HOOKS:
            raise ValueError(
                f"adapter {self.name!r}: cache_hook {self.cache_hook!r} not in {CACHE_HOOKS}"
            )
        unknown = set(self.names) - set(KNOWN_AXES)
        if unknown:
            raise ValueError(f"adapter {self.name!r}: unknown axes {sorted(unknown)}")
        bad = {axis: layout for axis, layout in self.layouts.items() if layout not in KNOWN_LAYOUTS}
        if bad:
            raise ValueError(f"adapter {self.name!r}: unknown layouts {bad}; known {KNOWN_LAYOUTS}")
        if set(self.layouts) - set(self.names):
            raise ValueError(
                f"adapter {self.name!r}: layouts for undeclared axes {sorted(set(self.layouts) - set(self.names))}"
            )
        for axis, patterns in self.names.items():
            if not patterns:
                raise ValueError(f"adapter {self.name!r}: axis {axis!r} has an empty matcher")
            if any(not pattern for pattern in patterns):
                raise ValueError(f"adapter {self.name!r}: axis {axis!r} has an empty glob")
        if self.hook and ":" not in self.hook:
            raise ValueError(
                f"adapter {self.name!r}: hook must be 'module:Class.method', got {self.hook!r}"
            )

    # -- matching -----------------------------------------------------------
    def matches(self, model_type: str | None, architectures: tuple[str, ...] | list[str] = ()) -> bool:
        if model_type and model_type in self.model_types:
            return True
        archs = set(architectures or ())
        return bool(archs & set(self.architectures))

    def to_json(self) -> str:
        return json.dumps(self.__dict__, default=list, indent=2, ensure_ascii=False)


def load_adapter(payload: dict[str, Any] | str) -> ModelAdapter:
    """Build (and validate) an adapter from a dict or a JSON string/path."""
    if isinstance(payload, str):
        text = payload
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            with open(text, encoding="utf-8") as stream:  # treat as a path
                payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"adapter payload must be a mapping, got {type(payload).__name__}")
    adapter = ModelAdapter(
        name=str(payload.get("name", "")),
        model_types=tuple(payload.get("model_types", ())),
        architectures=tuple(payload.get("architectures", ())),
        hook=str(payload.get("hook", "")),
        hooks=tuple(payload.get("hooks", ())),
        names=dict(payload.get("names", {})),
        layouts=dict(payload.get("layouts", {})),
        exclude=tuple(payload.get("exclude", ())),
        derived_weights=tuple(payload.get("derived_weights", ())),
        cache_hook=str(payload.get("cache_hook", "null")),
        notes=str(payload.get("notes", "")),
    )
    adapter.validate()
    return adapter
