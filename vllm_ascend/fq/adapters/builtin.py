"""Built-in model adapters shipped with the fake-quant pipeline.

Each entry is the *whole* model-specific knowledge needed for injection.  Add a
model by adding a ``ModelAdapter`` here (or by loading a JSON descriptor with
:func:`..schema.load_adapter`) plus one smoke run — no new code paths.
"""

from __future__ import annotations

from .schema import ModelAdapter

#: DeepSeek-V4.1-Flash — CSA2 attention (``attn.wq_a/wq_b/wkv/wo_a/wo_b``),
#: MXFP4-packed experts, 32x32 block FP8 linears.
DEEPSEEK_V4_1 = ModelAdapter(
    name="deepseek_v4_1",
    model_types=("deepseek_v41", "deepseek_v4"),
    architectures=("DeepseekV41ForCausalLM", "AscendDeepseekV41ForCausalLM"),
    hook=(
        "vllm_ascend.models.deepseek_v41.vl_model:"
        "AscendDeepseekV41ForCausalLM.process_weights_after_loading"
    ),
    names={
        "attn_q": ("*attn.wq_a*", "*attn.wq_b*"),
        "attn_kv": "*attn.wkv*",
        "attn_o": ("*attn.wo_a*", "*attn.wo_b*"),
        # checkpoint keys say ``ffn.experts``; the runtime module prefix is
        # ``language_model.model.layers.N.mlp.experts`` — cover both.
        "moe_experts": ("*ffn.experts.*", "*mlp.experts", "*mlp.experts.routed_experts"),
        "moe_shared": ("*ffn.shared_experts.*", "*mlp.shared_experts*"),
    },
    # Runtime layouts, *not* checkpoint layouts: the fp8-block scheme expands
    # every block-scaled weight to a dense matrix in process_weights_after_loading
    # and then either NZ-casts it (when the attention backend absorbs the layer)
    # or re-quantises it with npu_dynamic_mx_quant -> 1x32 MXFP8 (weight_scale
    # [out, in // 32]).  A checkpoint is 32x32 block FP8; the proxy only ever
    # sees the post-load form.
    layouts={
        # measured runtime shapes: weight (in, out), scale (in // 64, out, 2)
        "attn_q": "mxfp8_in",
        "attn_kv": "mxfp8_in",
        "attn_o": "mxfp8_in",
        # runtime MoE experts: packed fp4 with a 4-D e8m0 scale (measured 2026-12-15)
        "moe_experts": "mxfp4_packed_in",
        "moe_shared": "mxfp8_in",
    },
    exclude=("indexer", "engram", "compressor", "mtp", "embed_tokens", "lm_head", "visual"),
    derived_weights=(
        "mlapo_W_UK_T",
        "dequant_scale_w_uq_qr",
        "dequant_scale_w_dq",
        "dequant_scale_w_dkv_kr",
    ),
    cache_hook="csa2-packed",
    notes="FP4 main KV is architectural; cache points stay off until stage 3.",
)

#: V3-style MLA (DeepSeek-V2-Lite / V3.x): latent 512 + rope 64 cache slots.
DEEPSEEK_V3_MLA = ModelAdapter(
    name="deepseek_v3_mla",
    model_types=("deepseek_v2", "deepseek_v3", "deepseek_v32"),
    architectures=("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"),
    hooks=(
        "vllm.model_executor.models.deepseek_v2:DeepseekV2ForCausalLM.load_weights",
        "vllm.model_executor.models.deepseek_v3:DeepseekV3ForCausalLM.load_weights",
    ),
    names={
        # vllm-ascend MLA naming (wq_a/wkv/wo_b) with HF names as fallbacks.
        # V2-Lite has no q-LoRA, so the real module is ``q_proj`` (not ``q_a_proj``).
        "attn_q": ("*wq_a*", "*q_a_proj*", "*q_proj*"),
        "attn_kv": ("*wkv*", "*kv_a_proj_with_mqa*"),
        "attn_o": ("*wo_b*", "*o_proj*"),
        "mlp_gate_up": ("*gate_up_proj*", "*gate_proj*"),
        "mlp_down": ("*down_proj*",),
        # V2-Lite is a MoE model: experts carry most of the weights.
        "moe_experts": ("*mlp.experts.*",),
        "moe_shared": ("*mlp.shared_expert*",),
    },
    layouts={
        "attn_q": "mxfp8",
        "attn_kv": "mxfp8",
        "attn_o": "mxfp8",
        "mlp_gate_up": "mxfp8",
        "mlp_down": "mxfp8",
        "moe_experts": "mxfp8",
        "moe_shared": "mxfp8",
    },
    exclude=("lm_head", "embed_tokens"),
    cache_hook="mla-two-slot",
    notes="Legacy MLA: mla_cache point applies (two cache slots).",
)

#: Plain dense Qwen-style decoder (no MoE, GQA attention).
QWEN_DENSE = ModelAdapter(
    name="qwen_dense",
    model_types=("qwen3", "qwen3_5", "qwen2"),
    architectures=("Qwen3ForCausalLM", "Qwen3_5ForCausalLM", "Qwen35ForCausalLM"),
    hooks=(
        "vllm.model_executor.models.qwen3:Qwen3ForCausalLM.load_weights",
        "vllm.model_executor.models.qwen3_5:Qwen3_5ForCausalLM.load_weights",
    ),
    names={
        # vllm-ascend fuses q/k/v into ``qkv_proj``; keep HF names as fallbacks.
        "attn_q": ("*qkv_proj*", "*q_proj*"),
        # separate k/v (Qwen3 does not fuse them at checkpoint level): both belong to attn_kv,
        # otherwise every ``v_proj`` in a 27B model stays unclassified
        "attn_kv": ("*kv_proj*", "*k_proj*", "*v_proj*"),
        "attn_o": ("*o_proj*",),
        # unfused SwiGLU: Qwen3 keeps gate/up as separate tensors (only some builds fuse them)
        "mlp_gate_up": ("*gate_up_proj*", "*gate_proj*", "*up_proj*"),
        "mlp_down": ("*down_proj*",),
        # hybrid linear attention (Qwen3.5 "GatedDeltaNet"): separate in_proj_qkv / z / a / b
        # plus its own output projection. Each is a plain Linear with per-channel scales.
        "linear_attn_qkv": ("*linear_attn.in_proj_qkv*",),
        "linear_attn_z": ("*linear_attn.in_proj_z*",),
        "linear_attn_a": ("*linear_attn.in_proj_a*",),
        "linear_attn_b": ("*linear_attn.in_proj_b*",),
        "linear_attn_o": ("*linear_attn.out_proj*",),
    },
    layouts={
        "attn_q": "int8_per_channel",
        "attn_kv": "int8_per_channel",
        "attn_o": "int8_per_channel",
        "mlp_gate_up": "int8_per_channel",
        "mlp_down": "int8_per_channel",
        "linear_attn_qkv": "int8_per_channel",
        "linear_attn_z": "int8_per_channel",
        "linear_attn_a": "int8_per_channel",
        "linear_attn_b": "int8_per_channel",
        "linear_attn_o": "int8_per_channel",
    },
    exclude=("lm_head", "embed_tokens", "visual"),
    cache_hook="gqa-kv",
    notes="No cache point: GQA K/V cache has no latent slot semantics.",
)

#: Qwen-style MoE decoder (35B-A3B): int8 per-expert experts.
QWEN_MOE = ModelAdapter(
    name="qwen_moe",
    model_types=("qwen3_5_moe", "qwen3_moe"),
    architectures=(
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen35MoeForCausalLM",
        "Qwen3MoeForCausalLM",
    ),
    hooks=(
        "vllm.model_executor.models.qwen3_5:Qwen3_5MoeForCausalLM.load_weights",
        "vllm.model_executor.models.qwen3_5:Qwen3_5MoeForConditionalGeneration.load_weights",
        "vllm.model_executor.models.qwen3_moe:Qwen3MoeForCausalLM.load_weights",
    ),
    names={
        # hybrid variants (qwen3_5_moe) keep the linear-attention projections of the dense family
        "linear_attn_qkv": ("*linear_attn.in_proj_qkv*", "*linear_attn.in_proj_qkvz*",
                            "*linear_attn.qkv_proj*"),
        "linear_attn_z": ("*linear_attn.in_proj_z*",),
        "linear_attn_b": ("*linear_attn.in_proj_b*", "*linear_attn.in_proj_ba*"),
        "linear_attn_a": ("*linear_attn.in_proj_a*",),
        "linear_attn_o": ("*linear_attn.out_proj*", "*linear_attn.o_proj*"),
        "attn_q": ("*qkv_proj*", "*q_proj*"),
        "attn_kv": ("*kv_proj*", "*k_proj*", "*v_proj*"),
        "attn_o": ("*o_proj*",),
        # stacked experts (one 3-D tensor per layer) match ``*experts.*`` too
        "moe_experts": "*experts.*",
        "moe_shared": "*shared_expert*",
        "mlp_gate_up": ("*mlp.gate_proj*", "*mlp.up_proj*"),
        "mlp_down": ("*mlp.down_proj*",),
    },
    layouts={
        "attn_q": "int8_per_channel",
        "attn_kv": "int8_per_channel",
        "attn_o": "int8_per_channel",
        "moe_experts": "int8_per_channel",
        "moe_shared": "int8_per_channel",
    },
    exclude=("lm_head", "embed_tokens", "visual"),
    cache_hook="null",
    notes="Routed experts use int8 + per-expert scale (moe_insert path).",
)

BUILTIN_ADAPTERS: tuple[ModelAdapter, ...] = (
    DEEPSEEK_V4_1,
    DEEPSEEK_V3_MLA,
    QWEN_DENSE,
    QWEN_MOE,
)

for _adapter in BUILTIN_ADAPTERS:  # fail at import time, not mid-serving
    _adapter.validate()


def adapter_names() -> list[str]:
    return [adapter.name for adapter in BUILTIN_ADAPTERS]


def resolve_adapter(
    model_type: str | None, architectures: tuple[str, ...] | list[str] = ()
) -> ModelAdapter:
    """Return the first built-in adapter that matches, or raise with the candidates."""
    for adapter in BUILTIN_ADAPTERS:
        if adapter.matches(model_type, architectures):
            return adapter
    raise LookupError(
        f"no adapter for model_type={model_type!r} architectures={list(architectures)}; "
        f"known adapters: {adapter_names()}. Add a descriptor (see adapters/schema.py)."
    )
