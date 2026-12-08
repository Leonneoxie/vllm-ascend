# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 vLLM Ascend contributors
"""ops-transformer flash_attn backend (FA) for dense-attention models on A5.

Replaces the FIA path (torch_npu.npu_fused_infer_attention_score) with
cann_ops_transformer.ops.flash_attn, which is A5-only, non-quantized, and
supports paged KV (layout_kv="PA_BBND") plus the explicit int8 causal mask
("painted" mask, mask_mode=3).

Layout contract:
  q        : (Q_T, Q_N, D)                       TND
  k/v      : (num_blocks, block_size, KV_N, D)   PA_BBND   (vllm-ascend default cache)
  out      : (Q_T, Q_N, D)                       TND

Mask contract (operator-enforced):
  mask_mode=0 (NO_MASK) -> attn_mask MUST be None      (decode)
  mask_mode=3 (CAUSAL)  -> attn_mask MUST be int8 (2048, 2048), lower-triangular,
                           diagonal 0, right-down aligned (prefill / chunked prefill)
"""

from __future__ import annotations

import torch
from vllm.logger import logger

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


class AscendOpsFABackend(AscendAttentionBackend):
    """Ascend backend that dispatches to ops-transformer flash_attn."""

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return AscendOpsFAImpl

    @staticmethod
    def get_builder_cls():
        return AscendAttentionMetadataBuilder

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

    @staticmethod
    def get_cudagraph_support(vllm_config, kv_cache_spec):  # noqa: ANN001
        """FA is a torch custom op; keep ACL graph off until verified on-device."""
        from vllm.config.compilation import CUDAGraphMode

        return CUDAGraphMode.NONE


class AscendOpsFAImpl(AscendAttentionBackendImpl):
    """AttentionImpl that calls cann_ops_transformer.ops.flash_attn."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.sliding_window is not None:
            raise NotImplementedError(
                "ops-transformer flash_attn backend does not support sliding window."
            )
        self._fa_meta_cache: dict[tuple, torch.Tensor] = {}

    # ------------------------------------------------------------------ #
    # low level
    # ------------------------------------------------------------------ #
    def _fa_metadata(self, cu_q, seqused_kv, max_q, max_kv, mask_mode, layout_kv):
        from cann_ops_transformer.ops import flash_attn_metadata

        key = (
            int(cu_q.shape[0]),
            int(max_q),
            int(max_kv),
            int(mask_mode),
            layout_kv,
            None if seqused_kv is None else int(seqused_kv.shape[0]),
        )
        md = self._fa_meta_cache.get(key)
        if md is None:
            md = flash_attn_metadata(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                cu_seqlens_q=cu_q,
                seqused_kv=seqused_kv,
                max_seqlen_q=int(max_q),
                max_seqlen_kv=int(max_kv),
                mask_mode=int(mask_mode),
                layout_q=LAYOUT_Q,
                layout_kv=layout_kv,
                layout_out=LAYOUT_Q,
            )
            self._fa_meta_cache[key] = md
        return md

    def _run_fa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        block_table,
        cu_q,
        seqused_kv,
        max_q: int,
        max_kv: int,
        mask,
        mask_mode: int,
        layout_kv: str,
    ) -> torch.Tensor:
        from cann_ops_transformer.ops import flash_attn

        md = self._fa_metadata(cu_q, seqused_kv, max_q, max_kv, mask_mode, layout_kv)
        out, _lse = flash_attn(
            q,
            k,
            v,
            block_table=block_table,
            cu_seqlens_q=cu_q,
            seqused_kv=seqused_kv,
            attn_mask=mask if mask_mode == MASK_CAUSAL else None,
            metadata=md,
            softmax_scale=self.scale,
            mask_mode=int(mask_mode),
            max_seqlen_q=int(max_q),
            max_seqlen_kv=int(max_kv),
            layout_q=LAYOUT_Q,
            layout_kv=layout_kv,
            layout_out=LAYOUT_Q,
            return_softmax_lse=False,
        )
        return out

    # ------------------------------------------------------------------ #
    # helpers on metadata
    # ------------------------------------------------------------------ #
    @staticmethod
    def _gpu_cu_seqlens(attn_metadata) -> torch.Tensor:
        cu = getattr(attn_metadata, "query_start_loc_gpu", None)
        if cu is not None:
            return cu.to(torch.int32)
        lens = attn_metadata.actual_seq_lengths_q
        if isinstance(lens, torch.Tensor):
            lens = lens.tolist()
        cum = [0]
        for i in range(len(lens)):
            cum.append(int(lens[i]))
        return torch.tensor(cum, dtype=torch.int32, device=attn_metadata.block_tables.device)

    @staticmethod
    def _gpu_seq_lens(attn_metadata) -> torch.Tensor:
        lens = getattr(attn_metadata, "seq_lens_gpu", None)
        if lens is not None:
            return lens.to(torch.int32)
        seq = attn_metadata.seq_lens_list
        return torch.tensor(seq, dtype=torch.int32, device=attn_metadata.block_tables.device)

    # ------------------------------------------------------------------ #
    # dispatch
    # ------------------------------------------------------------------ #
    def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
        # Coverage: one line per layer, opt-in via VLLM_ASCEND_ATTN_DEBUG=1.
        if envs_ascend.VLLM_ASCEND_ATTN_DEBUG and not getattr(self, "_dispatch_logged", False):
            self._dispatch_logged = True
            logger.info("[attn-dispatch] backend=fa layer=%s", getattr(self, "_layer_name", None))

        num_tokens = query.shape[0]
        state = attn_metadata.attn_state
        k_cache = self.key_cache
        v_cache = self.value_cache
        cu_q = self._gpu_cu_seqlens(attn_metadata)
        seq_lens = self._gpu_seq_lens(attn_metadata)

        # (1) prefill without cache: dense k/v, TND, painted causal mask
        if state.name == "PrefillNoCache" and key is not None:
            k = key[:num_tokens].contiguous()
            v = value[:num_tokens].contiguous()
            out = self._run_fa(
                query[:num_tokens], k, v,
                block_table=None, cu_q=cu_q, seqused_kv=None,
                max_q=attn_metadata.max_query_len,
                max_kv=attn_metadata.max_query_len,
                mask=attn_metadata.attn_mask, mask_mode=MASK_CAUSAL,
                layout_kv=LAYOUT_Q,
            )
            output[:num_tokens] = out.view(num_tokens, self.num_heads, self.head_size)
            return output

        # (2) pure decode: paged KV, no mask
        if state.name == "DecodeOnly":
            out = self._run_fa(
                query, k_cache, v_cache,
                block_table=attn_metadata.block_tables, cu_q=cu_q, seqused_kv=seq_lens,
                max_q=1, max_kv=attn_metadata.max_seq_len,
                mask=None, mask_mode=MASK_NONE, layout_kv=LAYOUT_KV_PAGED,
            )
            output[:num_tokens] = out.view(num_tokens, self.num_heads, self.head_size)
            return output

        # (3) chunked prefill / mixed batch
        return self._forward_chunked(query, k_cache, v_cache, attn_metadata, output)

    def _forward_chunked(self, query, k_cache, v_cache, attn_metadata, output):
        num_decodes = int(getattr(attn_metadata, "num_decodes", 0))
        num_decode_tokens = int(getattr(attn_metadata, "num_decode_tokens", 0))
        num_tokens = query.shape[0]
        cu_q = self._gpu_cu_seqlens(attn_metadata)
        seq_lens = self._gpu_seq_lens(attn_metadata)

        if num_decode_tokens > 0:
            out_d = self._run_fa(
                query[:num_decode_tokens], k_cache, v_cache,
                block_table=attn_metadata.block_tables[:num_decodes],
                cu_q=cu_q[: num_decodes + 1], seqused_kv=seq_lens[:num_decodes],
                max_q=1, max_kv=attn_metadata.max_seq_len,
                mask=None, mask_mode=MASK_NONE, layout_kv=LAYOUT_KV_PAGED,
            )
            output[:num_decode_tokens] = out_d.view(num_decode_tokens, self.num_heads, self.head_size)

        if attn_metadata.num_prefills > 0:
            cu_q_p = (cu_q[num_decodes:] - num_decode_tokens).to(torch.int32).contiguous()
            out_p = self._run_fa(
                query[num_decode_tokens:num_tokens], k_cache, v_cache,
                block_table=attn_metadata.block_tables[num_decodes:],
                cu_q=cu_q_p, seqused_kv=seq_lens[num_decodes:],
                max_q=attn_metadata.max_query_len,
                max_kv=attn_metadata.max_seq_len,
                mask=attn_metadata.attn_mask, mask_mode=MASK_CAUSAL,
                layout_kv=LAYOUT_KV_PAGED,
            )
            n_prefill = num_tokens - num_decode_tokens
            output[num_decode_tokens:num_tokens] = out_p.view(n_prefill, self.num_heads, self.head_size)
        return output
