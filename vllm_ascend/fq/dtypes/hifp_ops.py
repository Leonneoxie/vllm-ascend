# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""HiFP backend layer: AMCT ops first, pure-PyTorch reference fallback.

One entry point per format, two interchangeable backends:

* **AMCT ops** (what a real AMCT deployment runs): the native ``torch_npu``
  HiFloat8 cast / ``amct_ops.hifloat8_cast`` and ``amct_ops.hifloat4_cast``
  kernels. Used whenever they are importable *and* the tensor lives on an NPU.
* **Pure-PyTorch reference** (:mod:`hifp8_reference` / :mod:`hifp4_reference`,
  bit-exact with the AMCT golden values): the portable path, used on CPU and
  wherever the ops are not installed.

So installing ``amct_ops`` silently switches the pipeline to the operator path
without any code change, and the numerical semantics stay AMCT's.
"""

import functools

import torch

from . import hifp8_reference
from .hifp4_reference import hif4_fake_quant_reference


_HIFLOAT8_BACKEND_ERRORS = (RuntimeError, OSError)
_HIFLOAT8_BACKEND_REQUIRED = (
    "HiFloat8 fake quantization is unavailable. To use HiFloat8, enable "
    "native HiFloat8 cast support in torch_npu or install amct_ops."
)


@functools.lru_cache(maxsize=1)
def is_native_hifloat8_cast_available():
    """Check native HiFloat8 cast support with a minimal round trip."""
    try:
        import torch_npu
    except ImportError:
        return False

    if not hasattr(torch_npu, "hifloat8") or not hasattr(torch_npu, "npu_dtype_cast"):
        return False

    try:
        fp_tensor = torch.zeros(1, dtype=torch.float16).npu()
        hifloat8_tensor = torch_npu.npu_dtype_cast(fp_tensor, torch_npu.hifloat8)
        torch_npu.npu_dtype_cast(
            hifloat8_tensor,
            torch.float16,
            input_dtype=torch_npu.hifloat8,
        )
    except Exception:
        return False
    return True


def _native_hifloat8_fake_quant(fp_tensor):
    """Run a native FP-to-HiFloat8-to-FP cast without fallback."""
    import torch_npu

    hifloat8_tensor = torch_npu.npu_dtype_cast(fp_tensor, torch_npu.hifloat8)
    return torch_npu.npu_dtype_cast(
        hifloat8_tensor,
        fp_tensor.dtype,
        input_dtype=torch_npu.hifloat8,
    )


def _load_amct_ops_cast():
    """Load amct_ops HiFloat8 cast functions only when requested."""
    try:
        from amct_ops.hifloat8_cast import (
            decode_from_hifloat8,
            encode_to_hifloat8,
        )
    except ImportError:
        return None
    return encode_to_hifloat8, decode_from_hifloat8


def _amct_ops_hifloat8_fake_quant(fp_tensor, encode, decode):
    """Run an amct_ops HiFloat8 round trip and restore input metadata."""
    work_dtype = (
        fp_tensor.dtype
        if fp_tensor.dtype in (torch.float16, torch.bfloat16)
        else torch.bfloat16
    )
    work_tensor = fp_tensor.to(work_dtype)
    if work_tensor.device.type != "npu":
        work_tensor = work_tensor.npu()
    codes = encode(work_tensor)
    return decode(codes, work_dtype).to(device=fp_tensor.device, dtype=fp_tensor.dtype)


@torch.no_grad()
def hifloat8_fake_quant(fp_tensor):
    """Run HiFloat8 fake quant with native cast and amct_ops fallback."""
    if is_native_hifloat8_cast_available():
        try:
            return _native_hifloat8_fake_quant(fp_tensor)
        except _HIFLOAT8_BACKEND_ERRORS:
            pass

    try:
        ops = _load_amct_ops_cast()
    except _HIFLOAT8_BACKEND_ERRORS:
        ops = None
    if ops is not None:
        try:
            return _amct_ops_hifloat8_fake_quant(fp_tensor, *ops)
        except _HIFLOAT8_BACKEND_ERRORS:
            pass

    raise RuntimeError(_HIFLOAT8_BACKEND_REQUIRED)


# ---- HiFP8 dispatch ----------------------------------------------------
@torch.no_grad()
def hifp8_qdq(fp_tensor):
    """HiFP8 fake quant: native cast -> amct_ops -> pure-torch reference."""
    if is_native_hifloat8_cast_available():
        try:
            return _native_hifloat8_fake_quant(fp_tensor)
        except _HIFLOAT8_BACKEND_ERRORS:
            pass

    try:
        ops = _load_amct_ops_cast()
    except _HIFLOAT8_BACKEND_ERRORS:
        ops = None
    if ops is not None:
        try:
            return _amct_ops_hifloat8_fake_quant(fp_tensor, *ops)
        except _HIFLOAT8_BACKEND_ERRORS:
            pass

    return hifp8_reference.hifloat8_fake_quant(fp_tensor)


# ---- HiFP4 dispatch ----------------------------------------------------
@functools.lru_cache(maxsize=1)
def _amct_ops_hif4_kernel():
    """Load the amct_ops HiFP4 fake-quant kernel once (``None`` if absent)."""
    try:
        from amct_ops.hifloat4_cast import hifloat4_fake_quant as _npu_fq
    except ImportError:
        return None
    return _npu_fq


@torch.no_grad()
def hifp4_qdq(fp_tensor, qdim=-1):
    return hifp4_dispatch(fp_tensor, qdim)[0]


@torch.no_grad()
def hifp4_dispatch(fp_tensor, qdim=-1):
    """HiFP4 fake quant: amct_ops NPU kernel -> pure-torch reference."""
    if fp_tensor.device.type == "npu" and fp_tensor.dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        kernel = _amct_ops_hif4_kernel()
        if kernel is not None:
            return kernel(fp_tensor, qdim=qdim), "amct_ops"
    return hif4_fake_quant_reference(fp_tensor, qdim), "torch"


def backend_status():
    """Which HiFP backend each format would use on this machine (diagnostics)."""
    return {
        "hifp8_native_cast": is_native_hifloat8_cast_available(),
        "hifp8_amct_ops": _load_amct_ops_cast() is not None,
        "hifp4_amct_ops": _amct_ops_hif4_kernel() is not None,
    }


# ---- HiF8 pack ---------------------------------------------------------
HIF8_WEIGHT_SCOPE = 16.0


@torch.no_grad()
def hif8_pack(x, weight_range=HIF8_WEIGHT_SCOPE):
    """Pack a 2-D weight to HiFloat8 uint8 codes and one float32 scale per row."""
    if x.dim() != 2:
        raise RuntimeError(
            "hif8_pack: input must be 2-D [n_rows, n_cols], got {} dims".format(x.dim())
        )
    if not is_native_hifloat8_cast_available():
        raise RuntimeError(
            "hif8_pack requires native HiFloat8 cast support in torch_npu."
        )
    import torch_npu

    values = x.detach().npu().to(torch.float32)
    scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / weight_range
    scaled = (values / scale).to(torch.bfloat16)
    codes = torch_npu.npu_dtype_cast(scaled, torch_npu.hifloat8)
    if codes.dtype != torch.uint8:
        raise RuntimeError(
            "hif8_pack expects uint8 HiFloat8 codes from npu_dtype_cast, got {}".format(
                codes.dtype
            )
        )
    return codes.cpu(), scale.cpu()
