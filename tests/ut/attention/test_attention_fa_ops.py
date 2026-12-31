from unittest.mock import patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.fa_ops_v1 import AscendOpsFAImpl


class TestFaStepHelpers(TestBase):
    def _impl(self):
        return AscendOpsFAImpl.__new__(AscendOpsFAImpl)

    def test_step_lengths_sanitize_tail_and_seq(self):
        meta = AscendMetadata()
        meta.query_start_loc_gpu = torch.tensor([0, 1, 1, -1, -1], dtype=torch.int32)
        meta.seq_lens_gpu = torch.tensor([5, 0, 0], dtype=torch.int32)
        impl = self._impl()

        cu, seq = impl._step_lengths(meta, 2)

        self.assertEqual(cu.tolist(), [0, 1, 1, 1, 1])
        self.assertEqual(seq.tolist(), [5, 1, 1])
        # second call is served by the per-step scratch cache
        cu2, seq2 = impl._step_lengths(meta, 2)
        self.assertIs(cu2, cu)
        self.assertIs(seq2, seq)

    def test_step_lengths_require_gpu_sources(self):
        meta = AscendMetadata()
        impl = self._impl()
        with self.assertRaises(RuntimeError):
            impl._step_lengths(meta, 2)

    def test_int8_mask_normalization(self):
        meta = AscendMetadata()
        meta.attn_mask = torch.tensor([[False, True], [False, False]])
        mask = AscendOpsFAImpl._int8_mask(meta)
        self.assertEqual(mask.dtype, torch.int8)
        self.assertEqual(mask.tolist(), [[0, 1], [0, 0]])

        meta.attn_mask = torch.zeros(2, 2, dtype=torch.int8)
        self.assertIs(AscendOpsFAImpl._int8_mask(meta), meta.attn_mask)

    def test_step_lengths_tnd_contract_and_dtype(self):
        meta = AscendMetadata()
        meta.query_start_loc_gpu = torch.tensor([0, 2, 2, -1], dtype=torch.int64)
        meta.seq_lens_gpu = torch.tensor([5, 0, 0], dtype=torch.int64)
        impl = self._impl()

        cu, seq = impl._step_lengths(meta, 2)

        self.assertEqual(cu.dtype, torch.int32)
        self.assertEqual(seq.dtype, torch.int32)
        self.assertTrue(cu.is_contiguous())
        self.assertTrue(seq.is_contiguous())
        self.assertEqual(cu.dim(), 1)
        self.assertEqual(seq.dim(), 1)
        self.assertEqual(int(cu[0]), 0)
        self.assertEqual(int(cu[-1]), 2)
        self.assertEqual(cu.numel() - 1, seq.numel())
        self.assertEqual(cu.tolist(), [0, 2, 2, 2])
