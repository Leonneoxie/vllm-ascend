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

"""BF16 QDQ prefers compatible quant_cy kernels. Torch is the portable fallback.

Native casting and packing helpers retain their separate deployment contracts.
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


@functools.lru_cache(maxsize=16)
def resolve_hif_kernel(bits, device):
    """Resolve once before capture. Never substitute a different HiF8 codebook."""
    if getattr(device, "type", str(device).split(":")[0]) != "npu":
        return None
    try:
        if bits == 4:
            return _quant_cy_hif4()
        from quant_cy import api
        if not callable(api.kernel_entries().get("hif8")):
            return None
        kernel = api.quant_dequant_hif8
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return kernel if _matches_hif8(kernel, device) else None


def _matches_hif8(kernel, device):
    # HiF8 is elementwise. Cover every BF16 encoding once per worker/device.
    sample = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    expected = hifp8_reference.hifloat8_fake_quant(sample)
    actual = kernel(sample.to(device))
    if (actual.dtype != sample.dtype or actual.shape != sample.shape
            or actual.device != torch.device(device)):
        return None
    return torch.allclose(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@torch.no_grad()
def hifp8_dispatch(fp_tensor):
    if fp_tensor.device.type == "npu" and fp_tensor.dtype == torch.bfloat16 and fp_tensor.numel():
        kernel = resolve_hif_kernel(8, fp_tensor.device)
        if kernel is not None:
            return kernel(fp_tensor), "quant_cy"
    return hifp8_reference.hifloat8_fake_quant(fp_tensor), "torch"


def hifp8_qdq(fp_tensor):
    return hifp8_dispatch(fp_tensor)[0]


@functools.lru_cache(maxsize=1)
def _amct_ops_hif4_kernel():
    """Load the amct_ops HiFP4 fake-quant kernel once (``None`` if absent)."""
    try:
        from amct_ops.hifloat4_cast import hifloat4_fake_quant as _npu_fq
    except ImportError:
        return None
    return _npu_fq


@functools.lru_cache(maxsize=1)
def _quant_cy_hif4():
    """Resolve outside capture. The public API otherwise silently permits Torch fallback."""
    from quant_cy import api
    if not callable(api.kernel_entries().get("hif4")):
        raise RuntimeError("quant_cy HiF4 NPU kernel is not registered")
    return api.quant_dequant_hif4


@torch.no_grad()
def hifp4_qdq(fp_tensor, qdim=-1, *, backend="auto"):
    return hifp4_dispatch(fp_tensor, qdim, backend=backend)[0]


@torch.no_grad()
def hifp4_dispatch(fp_tensor, qdim=-1, *, backend="auto"):
    """Explicit requests fail closed. Auto prefers quant_cy then Torch."""
    if backend not in ("auto", "quant_cy"):
        raise ValueError(f"unknown HiFP4 backend: {backend}")
    explicit = backend == "quant_cy"
    if (fp_tensor.device.type == "npu" and fp_tensor.dtype == torch.bfloat16
            and fp_tensor.ndim == 2 and qdim in (-1, 1) and fp_tensor.is_contiguous()
            and fp_tensor.numel() and fp_tensor.shape[1] % 64 == 0):
        kernel = _quant_cy_hif4() if explicit else resolve_hif_kernel(4, fp_tensor.device)
        if kernel is not None:
            out = kernel(fp_tensor, dim=-1)
            if (out.shape, out.dtype, out.device) != (fp_tensor.shape, fp_tensor.dtype, fp_tensor.device):
                raise RuntimeError("quant_cy changed the HiFP4 tensor contract")
            return out, "quant_cy"
    elif explicit:
        raise ValueError("quant_cy requires NPU contiguous BF16 [N,K], K divisible by 64")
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
