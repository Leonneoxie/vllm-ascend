"""Bind BF16 operand transforms before eager execution or graph capture."""
import torch


def bind_axes(recipe, axes, *, backends=None):
    from .hifp import HifpCodec
    from .mxfp import MxCodec, mxfp4_bf16_reference
    from .int import IntCodec
    if set(axes) - set("wakv") or len(set(axes)) != len(axes):
        raise ValueError("invalid or repeated axes")
    codecs = {}
    for axis in axes:
        fmt = getattr(recipe, axis)
        cls = {"hifp": HifpCodec, "mxfp": MxCodec, "int": IntCodec}[fmt[:-1]]
        codecs[axis] = cls(int(fmt[-1]), is_act=axis != "w")

    def apply(axis, x):
        if axis not in ("w", "a", "k", "v"):
            raise ValueError("unknown axis")
        if axis not in codecs:
            return x
        fmt = getattr(recipe, axis)
        group = {"hifp4": 64, "mxfp4": 32, "mxfp8": 32}.get(fmt, 1)
        if fmt.startswith("int") and axis == "w" and x.ndim != 2:
            raise ValueError("INT weights require a logical [N,K] matrix")
        if x.dtype != torch.bfloat16 or x.ndim < 1 or x.size(-1) % group:
            raise ValueError(f"{axis}: expected BF16 with aligned logical groups of {group}")
        # Ascend power approximations can move FP4 ties. Compare the
        # explicit NPU thresholds against the independent CPU codec.
        if x.device.type == "npu" and fmt == "mxfp4":
            result = mxfp4_bf16_reference(x)
            backend = "torch_threshold"
        else:
            work = x if fmt == "hifp8" else x.float()
            result = codecs[axis].fake_quant(work).bfloat16()
            backend = getattr(codecs[axis], "last_backend", "torch")
        if backends is not None:
            key = f"{axis}.{fmt}.{x.device.type}.{backend}"
            backends[key] = backends.get(key, 0) + 1
        return result
    return apply


def graph_activation(fmt, device, width, pair=None):
    from .hifp4_reference import hif4_fake_quant_reference
    from .mxfp import mxfp4_thresholds

    from .hifp_ops import resolve_hif_kernel
    if pair is not None and fmt != "mxfp4":
        raise ValueError("graph pairs require MXFP4")
    if fmt == "hifp8":
        from .hifp8_reference import hifloat8_fake_quant
        cast = resolve_hif_kernel(8, device) or hifloat8_fake_quant

    elif fmt in ("hifp4", "mxfp4"):
        kernel = resolve_hif_kernel(4, device) if fmt == "hifp4" else None
        first = -149 if fmt == "hifp4" else -127
        powers = torch.tensor([2.0 ** i for i in range(first, 128)], dtype=torch.float32, device=device)
    else:
        raise ValueError("unsupported graph activation format")

    def apply(x):
        if x.dtype != torch.bfloat16 or x.shape[-1] != width:
            raise ValueError("unexpected graph input")
        if fmt == "hifp8":
            return cast(x)
        if kernel is not None:
            return kernel(x.reshape(-1, width).contiguous(), dim=-1).reshape_as(x)
        source = x if pair is None else pair.apply("a", x.reshape(-1, width)).reshape_as(x)
        if fmt == "mxfp4":
            return mxfp4_thresholds(source.float(), powers).bfloat16()
        return hif4_fake_quant_reference(x, powers=powers)

    return apply


def cache_pages(pages, key, hnd, physical):
    """Validate before native writes and expose [page, token, head, dim] views."""
    if len(pages) != 2 or any(p.ndim != 4 or p.dtype != torch.bfloat16
                              or p.device != key.device for p in pages):
        raise ValueError("unsupported page layout")
    k, v = (p.transpose(1, 2) if hnd else p for p in pages)
    if k.shape != v.shape or k.shape[2:] != key.shape[1:]:
        raise ValueError("unsupported page layout")
    if not physical or min(physical) < 0 or max(physical) >= k.size(0) * k.size(1):
        raise ValueError("bad physical slot")
    return k, v


def cache_rows(apply, key, value, slots, count):
    """Eager decoder only. [token, KV head, head dim], no PCP or sharing."""
    if (key.ndim != 3 or value.shape != key.shape or slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or key.device != value.device or slots.device != key.device
            or not 0 <= count <= min(key.size(0), slots.numel())):
        raise ValueError("invalid cache layout")
    live = slots[:count] >= 0
    if not live.any():
        return key, value
    result = []
    for axis, x in (("k", key), ("v", value)):
        rows = x[:count][live]
        y = apply(axis, rows)
        if y is rows:
            result.append(x)
        else:
            out = x.clone()
            out[:count][live] = y
            result.append(out)
    return tuple(result)
