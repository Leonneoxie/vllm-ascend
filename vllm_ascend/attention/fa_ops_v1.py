# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 vLLM Ascend contributors
"""ops-transformer flash_attn backend (FA) for dense causal attention on A5.

Mirrors the C8-MXFP (QFA) backend architecture: one uniform TND + PA_BBND
call per step, with every length derived on device from the runner's
persistent buffers and a per-step metadata plan, so the same code runs
eagerly and inside ACL graphs without any host-side length capture.

Layout contract:
  q        : (Q_T, Q_N, D)                       TND
  k/v      : (num_blocks, block_size, KV_N, D)   PA_BBND (the standard cache)
  out      : (Q_T, Q_N, D)                       TND

All attention states (fresh prefill, prefix-cache hit, chunked prefill,
decode) read the paged cache: the base forward already writes this step's
K/V through reshape_and_cache before forward_impl runs, the same assumption
the QFA backend relies on.

Mask contract (operator-enforced):
  mask_mode=0 (NO_MASK) -> attn_mask MUST be None      (single-query rows)
  mask_mode=3 (CAUSAL)  -> attn_mask MUST be int8 (2048, 2048),
                           upper-triangular (nonzero = masked), matching
                           the shared Ascend mask builder / FIA sparse_mode=3.
"""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType  # type: ignore

import vllm_ascend.envs as envs_ascend
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
)

LAYOUT_Q = "TND"
LAYOUT_KV_PAGED = "PA_BBND"
MASK_NONE = 0
MASK_CAUSAL = 3
_KERNEL_BLOCK_SIZES = [128]


class AscendOpsFAMetadataBuilder(AscendAttentionMetadataBuilder):
    """Metadata builder for the FA backend.

    No extra metadata is needed: the FA operator reads the persistent
    device-side length buffers directly. The builder only declares graph
    support, the same way the QFA builder does.
    """

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        mode = vllm_config.compilation_config.cudagraph_mode
        if mode.has_piecewise_cudagraphs() and not mode.has_full_cudagraphs():
            return AttentionCGSupport.UNIFORM_BATCH
        # FULL / FULL_DECODE_ONLY: capture the metadata op and flash_attn
        # itself; replay re-reads the persistent length buffers through the
        # in-graph derivation in AscendOpsFAImpl._step_lengths.
        return AttentionCGSupport.ALWAYS


class AscendOpsFABackend(AscendAttentionBackend):
    """Ascend backend that dispatches to cann_ops_transformer flash_attn."""

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return AscendOpsFAImpl

    @staticmethod
    def get_builder_cls():
        return AscendOpsFAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
    ) -> tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return list(_KERNEL_BLOCK_SIZES)


class AscendOpsFAImpl(AscendAttentionBackendImpl):
    """AttentionImpl that calls cann_ops_transformer.ops.flash_attn."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.sliding_window is not None:
            raise NotImplementedError(
                "ops-transformer flash_attn backend does not support sliding window."
            )
        if self.use_bnsd_kv_cache:
            raise NotImplementedError(
                "ops-transformer flash_attn backend requires the standard PA_BBND KV cache layout."
            )
        if self.attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "ops-transformer flash_attn backend supports decoder self-attention only."
            )

    @staticmethod
    def _step_cache(attn_metadata) -> dict:
        cache = getattr(attn_metadata, "fa_metadata_cache", None)
        if cache is None:
            cache = {}
            attn_metadata.fa_metadata_cache = cache
        return cache

    def _step_lengths(self, attn_metadata, num_tokens: int):
        """Derive cu_seqlens_q / seqused_kv once per step, on device."""
        cache = self._step_cache(attn_metadata)
        lengths = cache.get("lengths")
        if lengths is None:
            qsl = attn_metadata.query_start_loc_gpu
            seq = attn_metadata.seq_lens_gpu
            if qsl is None or seq is None:
                raise RuntimeError(
                    "FA attention requires query_start_loc_gpu / seq_lens_gpu on AscendMetadata."
                )
            # Same sanitize as QFA: unused query_start_loc slots carry -1 or
            # stale values from larger earlier batches; clamp + cummax turns
            # them into zero-length dummy requests.
            # FA TND contract: 1-D contiguous int32; cu_seqlens_q starts at 0,
            # is monotonic and ends at T; seqused_kv has one entry per request
            # (length == len(cu_seqlens_q) - 1) in the same request order.
            cu_seqlens_q = (
                qsl.to(torch.int32).clamp(min=0, max=num_tokens).cummax(dim=0).values.contiguous()
            )
            seqused_kv = seq.to(torch.int32).clamp(min=1).contiguous()
            lengths = (cu_seqlens_q, seqused_kv)
            cache["lengths"] = lengths
        return lengths

    def _step_metadata(
        self, attn_metadata, cu_seqlens_q, seqused_kv, max_query_len: int, mask_mode: int
    ):
        """Build the FA metadata plan once per step (per-step scratch cache)."""
        cache = self._step_cache(attn_metadata)
        key = ("plan", self.num_heads, self.num_kv_heads, self.head_size, max_query_len, mask_mode)
        plan = cache.get(key)
        if plan is None:
            from cann_ops_transformer.ops import flash_attn_metadata

            plan = flash_attn_metadata(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                cu_seqlens_q=cu_seqlens_q,
                seqused_kv=seqused_kv,
                max_seqlen_q=max_query_len,
                max_seqlen_kv=-1,
                mask_mode=mask_mode,
                layout_q=LAYOUT_Q,
                layout_kv=LAYOUT_KV_PAGED,
                layout_out=LAYOUT_Q,
            )
            cache[key] = plan
        return plan

    @staticmethod
    def _int8_mask(attn_metadata):
        mask = attn_metadata.attn_mask
        if mask is None:
            return None
        if mask.dtype != torch.int8:
            mask = (mask != 0).to(torch.int8)
        return mask

    def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
        # Coverage: one line per layer, opt-in via VLLM_ASCEND_ATTN_DEBUG=1.
        if envs_ascend.VLLM_ASCEND_ATTN_DEBUG and not getattr(self, "_dispatch_logged", False):
            self._dispatch_logged = True
            logger.info("[attn-dispatch] backend=fa layer=%s", getattr(self, "_layer_name", None))

        if not attn_metadata.causal:
            raise NotImplementedError("ops-transformer flash_attn backend supports causal attention only.")
        if getattr(attn_metadata, "pcp_local_num_input_tokens", None) is not None:
            raise NotImplementedError("ops-transformer flash_attn backend does not support PCP yet.")

        # Same token count FIA uses: the cumulative query length of this step.
        # This keeps padding / dummy-request behaviour identical to FIA and
        # guarantees cu_seqlens_q[-1] == T for the TND layout.
        query_lens = attn_metadata.actual_seq_lengths_q
        num_tokens = int(query_lens[-1]) if query_lens else int(query.shape[0])
        if num_tokens <= 0:
            return output
        if num_tokens > query.shape[0]:
            raise ValueError(
                f"FA attention received {num_tokens} query tokens but only {query.shape[0]} rows."
            )

        cu_seqlens_q, seqused_kv = self._step_lengths(attn_metadata, num_tokens)
        max_query_len = attn_metadata.max_query_len or num_tokens
        mask_mode = MASK_NONE if max_query_len == 1 else MASK_CAUSAL
        attn_mask = None if mask_mode == MASK_NONE else self._int8_mask(attn_metadata)
        if mask_mode == MASK_CAUSAL and attn_mask is None:
            raise RuntimeError("FA causal attention requires attn_metadata.attn_mask.")

        plan = self._step_metadata(attn_metadata, cu_seqlens_q, seqused_kv, max_query_len, mask_mode)
        k_cache = self.key_cache if self.key_cache is not None else kv_cache[0]
        v_cache = self.value_cache if self.value_cache is not None else kv_cache[1]
        block_table = attn_metadata.block_tables
        if block_table is not None:
            if block_table.dtype != torch.int32:
                block_table = block_table.to(torch.int32)
            block_table = block_table.contiguous()

        from cann_ops_transformer.ops import flash_attn

        result = flash_attn(
            query[:num_tokens].contiguous(),
            k_cache,
            v_cache,
            block_table=block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            attn_mask=attn_mask,
            sinks=self.sinks,
            metadata=plan,
            softmax_scale=self.scale,
            mask_mode=mask_mode,
            max_seqlen_q=max_query_len,
            max_seqlen_kv=-1,
            layout_q=LAYOUT_Q,
            layout_kv=LAYOUT_KV_PAGED,
            layout_out=LAYOUT_Q,
            return_softmax_lse=False,
        )
        attn_output = result[0] if isinstance(result, tuple) else result
        output[:num_tokens] = attn_output.view(num_tokens, self.num_heads, self.head_size)
        return output
