"""Build paired logical linear operands. Hosts own decode, writeback and lifetime."""
from dataclasses import dataclass, replace

import torch

from vllm_ascend.fq.pipeline import build_axis_quantizer
from vllm_ascend.fq.spec import LayerSpec


@dataclass(frozen=True)
class LinearPair:
    width: int
    weight: object
    activation: object

    def apply(self, axis, x):
        if axis not in ("w", "a") or x.ndim != 2 or x.size(-1) != self.width:
            raise ValueError("expected w/a matrix with the reviewed local K")
        if not x.is_floating_point():
            raise ValueError("host must decode before applying a transform")
        return (self.weight if axis == "w" else self.activation)(x.float())


def bind_pair(spec: LayerSpec, width: int, *, transform_only=False, activation_device=None):
    """One shared parameter set, on unfolded local [N,K] and [M,K] matrices."""
    if spec.stages not in (("lht",), ("flatquant",)) or type(width) is not int or width <= 0:
        raise ValueError("expected one paired stage and a positive local width")
    stage, = spec.stages
    args = spec.params.get(stage, {})
    names = ("matrix",) if stage == "lht" else ("left_trans", "right_trans")
    if set(spec.params) != {stage} or set(args) - set(names) - ({"diag_scale"} if stage == "flatquant" else set()):
        raise ValueError("unexpected paired transform parameters")
    block = 1
    for key in names:
        m = args.get(key)
        if (not isinstance(m, torch.Tensor) or not m.is_floating_point() or m.ndim != 2
                or not m.size(0) or m.size(0) != m.size(1) or not torch.isfinite(m).all()):
            raise ValueError(f"invalid matrix {key}")
        block *= m.size(0)
        a = m.detach().float().cpu()
        if stage == "lht":
            if not torch.allclose(a.T @ a, torch.eye(a.size(0)), atol=1e-5, rtol=1e-5):
                raise ValueError("LHT requires an orthogonal matrix")
        elif torch.linalg.matrix_rank(a) != a.size(0):
            raise ValueError("singular FlatQuant matrix")
    if width % block or (stage == "flatquant" and width != block):
        raise ValueError("transform crosses the local K boundary")
    diag = args.get("diag_scale")
    if diag is not None and (not isinstance(diag, torch.Tensor) or not diag.is_floating_point()
                             or diag.numel() != width or not torch.isfinite(diag).all()
                             or diag.abs().min() < 1e-8):
        raise ValueError("invalid diagonal scale")
    if transform_only:
        spec = replace(spec, weight=replace(spec.weight, bits=16), act=replace(spec.act, bits=16))
    activation = spec
    if activation_device is not None:
        params = {k: v.to(activation_device, dtype=torch.float32) for k, v in args.items()}
        activation = replace(spec, params={stage: params})
    return LinearPair(width, build_axis_quantizer(spec, "weight"), build_axis_quantizer(activation, "act"))


def load_pair(stage, path, sha, formats, width, transform_only=False, *, activation_device=None):
    """Verify the exact sidecar bytes before constructing either axis."""
    import hashlib
    from pathlib import Path
    from safetensors.torch import load
    from vllm_ascend.fq.spec import CodecSpec
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("sidecar digest mismatch")
    def codec(fmt):
        return CodecSpec(fmt[:-1], int(fmt[-1]))
    spec = LayerSpec(codec(formats["w"]), codec(formats["a"]), (stage,), {stage: load(data)})
    return bind_pair(spec, width, transform_only=transform_only, activation_device=activation_device)
