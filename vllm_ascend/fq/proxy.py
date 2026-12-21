"""Generic injection proxy: wrap *any* native quant method, inject exactly once.

The proxy is the heart of the framework's generality:

* ``create_weights`` / ``apply`` / every future hook -> delegated to the native
  method untouched (kernels, layouts and fast paths stay exactly as shipped);
* ``process_weights_after_loading`` -> native first, then
  ``decode -> target QDQ -> encode`` in place, using the checkpoint *layout*
  declared by the model adapter.

Adding a format means adding an entry to :mod:`vllm_ascend.fq.codecs` — not
another proxy and not another injection convention.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch

from . import segments

try:  # vllm wires its own handlers; a bare getLogger() swallows INFO in workers
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:  # noqa: BLE001 - standalone use (tests, tooling)
    logger = logging.getLogger(__name__)


def _mark(event: str) -> None:
    path = os.environ.get("FQ_MARK")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(f"{os.getpid()} {event}\n")
    except OSError:
        pass


@dataclass(frozen=True)
class Layout:
    """Decode/encode pair plus the parameter names that hold weight and scale."""

    name: str
    weight_params: tuple[str, ...]
    scale_params: tuple[str, ...]
    decode: Callable[..., torch.Tensor]
    encode: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    block_size: int = 32
    offset_params: tuple[str, ...] = ()


def build_layout(name: str) -> Layout:
    """Map a declared layout id to its (self-contained) codec pair."""
    from .codecs import LAYOUTS

    if name not in LAYOUTS:
        raise NotImplementedError(
            f"layout {name!r} has no codec; known layouts: {sorted(LAYOUTS)}. "
            "Add a decode/encode pair in fq/codecs.py plus a round-trip test."
        )
    decode, encode, weight_params, scale_params, block_size = LAYOUTS[name]
    offset_params = () if name != "int8_per_channel_asym" else (
        "weight_offset",
        "w13_weight_offset",
        "w2_weight_offset",
    )
    return Layout(
        name=name,
        weight_params=tuple(weight_params),
        scale_params=tuple(scale_params),
        decode=decode,
        encode=encode,
        block_size=block_size,
        offset_params=offset_params,
    )


def _check_offset(module: torch.nn.Module, prefix: str) -> None:
    """Asymmetric int8 (modelslim ``weight_offset``) is not modelled yet: fail loudly.

    This guard is what makes ``codecs.encode_int8_fresh`` legitimate: that re-encoder is
    symmetric and has no zero-point term, so a layer whose stored offset is non-zero would be
    re-encoded into codes the kernel then dequantises without the offset - a systematic shift
    on every weight, invisible except as a collapsed model. Either extend the layouts with an
    offset-aware variant, or keep refusing here. Do not simply delete this check.
    """
    offset = getattr(module, "weight_offset", None)
    if isinstance(offset, torch.Tensor) and offset.numel() and bool(offset.abs().max().item() > 0):
        raise NotImplementedError(
            f"[fq] {prefix}: non-zero weight_offset (asymmetric int8) is unsupported; "
            "add a codec variant in fq/codecs.py instead of silently dequantizing wrong"
        )


def _pick(module: torch.nn.Module, layout: Layout):
    """Return ``(weight, scale, weight_name, scale_name)`` — names are needed to replace
    parameters on devices that forbid ``copy_`` into internal-format tensors."""
    for wname in layout.weight_params:
        weight = getattr(module, wname, None)
        if not isinstance(weight, torch.Tensor):
            continue
        if not layout.scale_params:  # bf16 host: weight only, no scale parameter
            return weight, None, wname, None
        for sname in layout.scale_params:
            scale = getattr(module, sname, None)
            if isinstance(scale, torch.Tensor):
                return weight, scale, wname, sname
    return None, None, None, None


def _pick_pairs(module: torch.nn.Module, layout: Layout):
    """Every ``(weight, scale, weight_name, scale_name)`` pair this module exposes.

    A fused MoE expert module holds both ``w13_weight`` and ``w2_weight``. ``_pick`` returns only
    the first pair, so the carrier used to inject w13 and silently leave w2 native; the caller
    now injects every pair. Scales are matched by the ``<weight>_scale`` convention first.
    """
    pairs = []
    for wname in layout.weight_params:
        weight = getattr(module, wname, None)
        if not isinstance(weight, torch.Tensor):
            continue
        if not layout.scale_params:
            pairs.append((weight, None, wname, None))
            continue
        candidates = [wname + "_scale"]
        candidates += [name for name in layout.scale_params if name not in candidates]
        for sname in candidates:
            scale = getattr(module, sname, None)
            if isinstance(scale, torch.Tensor):
                pairs.append((weight, scale, wname, sname))
                break
    return pairs


def _to_nd(tensor: torch.Tensor) -> torch.Tensor:
    """Return an ND view of ``tensor`` (Ascend keeps some weights in FRACTAL_NZ).

    Device->host copies of an internal-format tensor are rejected, so the tensor must be converted
    to ND on the device first. The vendor's own ``restore_weights_for_rl_loading`` does
    ``transpose(-1, -2)`` and only then ``npu_format_cast(..., 2)``; on 950 the cast refuses a
    non-contiguous internal-format tensor (ERR01007), so the transposed path is attempted second.
    Every candidate is shape-checked: a transposed ND result would decode as the wrong matrix, and
    a silent mis-shape is worse than a refusal.
    """
    import torch_npu  # noqa: PLC0415 - optional dependency, only on Ascend

    nd_format = 2  # ACL_FORMAT_ND (0 is NCHW)
    base = tensor.detach()
    expected = tuple(base.shape)

    def cast(candidate):
        try:
            out = torch_npu.npu_format_cast(candidate, nd_format)
        except Exception:  # noqa: BLE001 - try the next candidate
            return None
        return out if tuple(out.shape) == expected else None

    direct = cast(base)
    if direct is not None:
        return direct
    # Do NOT transpose-and-cast here: on 950 that path faults with an aicpu exception (507018),
    # taking the whole engine down. A clean refusal is the only safe fallback.
    return base


def _cpu(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Bring a tensor to host memory, converting device-internal formats to ND first."""
    if tensor is None:
        return None
    if tensor.device.type != "npu":
        return tensor.detach()
    try:
        return tensor.detach().to("cpu")
    except RuntimeError as exc:  # internal format: convert to ND on the device, then copy
        if "internal format" not in str(exc):
            raise
        return _to_nd(tensor).to("cpu")


#: Layouts whose write-back MUST preserve the on-device NPU format (fail loud instead of
#: falling back to ND). int8_per_channel_rt: the native kernel reads the NZ layout directly.
#: mxfp4_packed_in: 950 cannot invert FRACTAL_NZ_C0_16 (work-37/38 triple evidence), so a
#: silent ND fallback there is corruption, and the layout has no deployed users yet (V4.1
#: experts inject pre-process via the 2-D mxfp4_packed). Deliberately NOT mxfp8_in: the
#: V4.1 full-model fast20 20/20 parity was achieved through its current fallback-capable
#: path - tightening it would put a verified-working route at risk for no evidence of harm.
_STRICT_FORMAT_LAYOUTS = frozenset({"int8_per_channel_rt", "mxfp4_packed_in"})


def _write_back(
    module: torch.nn.Module, name: str | None, old: torch.Tensor, new_cpu: torch.Tensor,
    *, strict_format: bool = False,
) -> None:
    """Write a re-encoded tensor back, replacing the parameter when in-place is rejected.

    Ascend 950 keeps FP4 expert weights in an internal format where ``copy_`` raises
    "internal format tensors is not supported ... except device-to-host copies"; replacing
    the attribute avoids that restriction.
    """
    # A scale byte buffer (uint8) must receive the E8M0 *bits*, not the numeric value:
    # casting float8_e8m0fnu -> uint8 turns every 2**e into 0/1 and silently zeroes
    # the whole model.
    if new_cpu.dtype == torch.float8_e8m0fnu and old.dtype == torch.uint8:
        new_cpu = new_cpu.view(torch.uint8)  # bitcast, not value cast
    elif new_cpu.dtype == torch.uint8 and old.dtype == torch.float8_e8m0fnu:
        new_cpu = new_cpu.view(torch.float8_e8m0fnu)
    value = new_cpu.to(device=old.device, dtype=old.dtype).contiguous()
    if old.device.type == "npu":
        try:
            import torch_npu  # noqa: PLC0415

            want = int(torch_npu.get_npu_format(old))
            if want != 0:  # the source lives in an internal format (e.g. FRACTAL_NZ)
                value = torch_npu.npu_format_cast(value.contiguous(), want)
            if strict_format and int(torch_npu.get_npu_format(value)) != want:
                raise RuntimeError("fake-quant write-back did not preserve NPU format")
        except Exception as exc:  # noqa: BLE001 - legacy layouts allow an ND fallback
            if strict_format:
                raise
            # The ND fallback is legal for some layouts (V4.1 mxfp8_in passes fast20 20/20
            # through it) but silent corruption for others - never swallow it wordlessly.
            logger.warning(
                "[fq] write-back NPU format cast to %s failed for %s (%s: %s); falling back to ND",
                locals().get('want', '?'), name or type(module).__name__,
                type(exc).__name__, str(exc)[:120],
            )
    try:
        old.data.copy_(value)
        return
    except RuntimeError as exc:
        if "internal format" not in str(exc) or name is None:
            raise
    setattr(module, name, torch.nn.Parameter(value, requires_grad=False))



def _skip_file(prefix: str, text: str) -> None:
    """Append a skip reason to a file so it survives any logging configuration."""
    import os as _os

    path = _os.environ.get("FQ_SKIPS")
    if not path:
        trace_path = _os.environ.get("FQ_TRACE")
        path = f"{trace_path}.skips.txt" if trace_path else ""
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{prefix}\t{text}\n")
    except OSError:
        pass

_FQ_INJECTED_COUNT = 0


def _limit_reached() -> bool:
    """Optional cap (``FQ_MAX_MODULES``) for staged rollouts: inject the first N modules only."""
    import os as _os

    limit = _os.environ.get("FQ_MAX_MODULES")
    return bool(limit) and _FQ_INJECTED_COUNT >= int(limit)


def _inject_segments(module: torch.nn.Module, prefix: str, axis: str, planned, codec,
                    block_size: int = 0) -> bool:
    """Quantise a fused linear part by part, each with the codec its layout declares.

    A fused weight (``in_proj_qkvz`` = qkv+z, ``in_proj_ba`` = b+a) is one tensor whose parts can
    live on different hosts. One codec over the whole tensor would quantise one part with the
    other part's scheme -- a silent error that still serves. Every part is decoded, quantised and
    re-encoded on its own, and the trace records one entry per part so the audit can check them.
    """
    import time as _time

    from . import trace

    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        _mark(f"segment-noweight {prefix}")
        return False

    started = _time.perf_counter()
    pieces = []
    for (row_start, row_end, scale_start, scale_end), seg in zip(
            segments.row_ranges(planned, block_size), planned):
        lay = build_layout(seg.layout)
        part_cpu = _cpu(weight[row_start:row_end])
        scale_cpu = None
        if lay.scale_params:
            for name in lay.scale_params:
                candidate = getattr(module, name, None)
                if isinstance(candidate, torch.Tensor):
                    scale_cpu = _cpu(candidate[scale_start:scale_end])
                    break
            if scale_cpu is None:
                # the part claims a quantised host but the module carries no scale for it: say so
                # instead of counting this segment as injected
                _mark(f"segment-noscale {prefix} {seg.label} layout={seg.layout}")
                logger.warning("[fq] %s: segment %s (%s) has no scale; left alone",
                               prefix, seg.label, seg.layout)
                return False
        decoded = (lay.decode(part_cpu, scale_cpu, lay.block_size) if scale_cpu is not None
                   else lay.decode(part_cpu, lay.block_size))
        encoded = (codec.encode(codec.fake_quant(decoded), scale_cpu, lay.block_size)
                   if scale_cpu is not None else codec.encode(codec.fake_quant(decoded), lay.block_size))
        pieces.append((seg, encoded.to(weight.dtype), row_start, row_end))

    with torch.no_grad():  # write only after every segment encoded successfully
        for seg, encoded, row_start, row_end in pieces:
            try:
                weight[row_start:row_end].copy_(encoded)
            except RuntimeError:
                weight.data[row_start:row_end] = encoded

    elapsed = _time.perf_counter() - started
    rows = int(weight.shape[0])
    for seg, _, row_start, row_end in pieces:
        # one record per part, keyed by "<prefix>#<label>": a fused weight would otherwise keep
        # overwriting one record and the audit could not verify the parts separately
        trace.record(f"{prefix}#{seg.label}", axis, seg.layout, seg.layout,
                     int(weight.shape[1]) * seg.rows)
    trace.record_timing(prefix, axis, "segmented", int(weight.shape[1]) * rows, elapsed, path="cpu")
    module._fq_injected = True
    _mark(f"segment-injected {prefix} {segments.describe(planned)}")
    logger.info("[fq] injected(segments) %s: %s", prefix, segments.describe(planned))
    return True


#: Layouts whose int8 re-encode honours an explicit ``grid`` declaration (work-34 M2/M3).
#: Declaring a grid for anything else is a configuration error, refused loudly: the
#: encoder for these layouts is int8-specific and silently misapplying it would corrupt.
_GRID_LAYOUTS = ("int8_per_channel", "int8_per_channel_rt", "int8_per_channel_asym")


def inject_weight(
    module: torch.nn.Module, codec: Any, layout: Any, prefix: str, axis: str | None = None,
    grid: str | None = None,
) -> bool:
    """Decode -> QDQ -> encode every weight/scale pair the module exposes, in place.

    ``grid`` declares the int8 re-encode semantics (work-34 M2): ``"fresh"`` derives a new
    symmetric grid, ``"on_grid"`` reuses the host calibration grid. ``None`` keeps each
    layout's implicit default (runtime shapes -> on_grid, checkpoint shapes -> fresh), so
    declaration-free specs behave exactly as before.

    ``layout`` may be a plain layout name, or a segment spec
    ``{"segments": [{"label": ..., "layout": ...}, ...]}`` for a fused linear. Fused modules have
    one weight and no per-part submodules, so the segments are located through the module's
    ``output_sizes``; when their layouts differ we refuse loudly instead of quantising the whole
    fused weight with a single codec.
    """
    if getattr(module, "_fq_injected", False):
        return False
    if segments.declares_segments(layout):
        try:
            planned = segments.segment_rows(module, layout)
        except ValueError as exc:
            _mark(f"segment-plan-failed {prefix}: {exc}")
            logger.warning("[fq] %s: fused segments unusable (%s); leaving it native", prefix, exc)
            return False
        shared = segments.single_layout(planned)
        if shared is None:
            # different hosts per part: quantise them one by one (never one codec for all)
            block = int(getattr(module, "block_size", 0) or 0)
            return _inject_segments(module, prefix, axis or prefix, planned, codec, block)
        logger.info("[fq] %s: fused %s -> one layout %s", prefix, segments.describe(planned), shared)
        layout = shared
    lay = build_layout(layout)
    if grid is not None and grid not in ("fresh", "on_grid"):
        raise ValueError(f"[fq] {prefix}: grid must be 'fresh' or 'on_grid', got {grid!r}")
    if grid is not None and lay.name not in _GRID_LAYOUTS:
        raise ValueError(
            f"[fq] {prefix}: grid is declared for layout {lay.name!r}, which has no int8 "
            f"re-encode grid (legal layouts: {sorted(_GRID_LAYOUTS)}); remove the declaration")
    pairs = _pick_pairs(module, lay)
    if not pairs:
        return _inject_weight_one(module, codec, lay, prefix, axis, grid)
    injected = False
    for _weight, _scale, wname, sname in pairs:
        single = replace(lay, weight_params=(wname,), scale_params=(sname,) if sname else ())
        injected = _inject_weight_one(module, codec, single, prefix, axis, grid) or injected
    return injected


def _inject_weight_one(
    module: torch.nn.Module, codec: Any, layout: Any, prefix: str, axis: str | None = None,
    grid: str | None = None,
) -> bool:
    """Decode -> QDQ -> encode one (weight, scale) pair of a module (see inject_weight)."""
    if segments.declares_segments(layout):
        try:
            planned = segments.segment_rows(module, layout)
        except ValueError as exc:
            _mark(f"segment-plan-failed {prefix}: {exc}")
            logger.warning("[fq] %s: fused segments unusable (%s); leaving it native", prefix, exc)
            return False
        shared = segments.single_layout(planned)
        if shared is None:
            # different hosts per part: quantise them one by one (never one codec for all)
            block = int(getattr(module, "block_size", 0) or 0)
            return _inject_segments(module, prefix, axis or prefix, planned, codec, block)
        logger.info("[fq] %s: fused %s -> one layout %s", prefix, segments.describe(planned), shared)
        layout = shared
    global _FQ_INJECTED_COUNT
    if _limit_reached():
        return False
    if getattr(codec, "is_identity", False):
        # Counterfactual runs must not touch the tensors: a decode->encode round trip
        # that is *supposed* to be lossless still rewrites bits, and then a broken
        # assumption looks exactly like a broken model.
        module._fq_injected = True
        from . import trace

        trace.record(prefix, axis, layout, "identity", 0)
        return True
    lay = layout if isinstance(layout, Layout) else build_layout(layout)
    if grid is not None and grid not in ("fresh", "on_grid"):
        raise ValueError(f"[fq] {prefix}: grid must be 'fresh' or 'on_grid', got {grid!r}")
    if grid is not None and lay.name not in _GRID_LAYOUTS:
        raise ValueError(
            f"[fq] {prefix}: grid is declared for layout {lay.name!r}, which has no int8 "
            f"re-encode grid (legal layouts: {sorted(_GRID_LAYOUTS)}); remove the declaration")
    if not lay.offset_params:
        _check_offset(module, prefix)
    weight, scale, wname, sname = _pick(module, lay)
    offset = None
    for name in lay.offset_params:
        candidate = getattr(module, name, None)
        if isinstance(candidate, torch.Tensor):
            offset = candidate.data
            break
    if weight is None:
        if os.environ.get("FQ_DEBUG") == "1":
            import sys

            print(
                f"[fq] pick failed {prefix}: layout={lay.name} "
                f"want_w={lay.weight_params} want_s={lay.scale_params} "
                f"have={[n for n, _ in module.named_parameters(recurse=False)]}",
                file=sys.stderr, flush=True,
            )
        _mark(f"noweight {prefix}")
        return False
    if os.environ.get("FQ_LOG_SHAPES") == "1":
        logger.info(
            "[fq] match %s layout=%s weight=%s/%s scale=%s/offset=%s",
            prefix,
            lay.name,
            tuple(weight.shape),
            weight.dtype,
            None if scale is None else tuple(scale.shape),
            None if offset is None else tuple(offset.shape),
        )
    if os.environ.get("FQ_LOG_FORMAT") == "1" and weight.device.type == "npu":
        # which axes are already in a device-internal format at hook time?
        try:
            import torch_npu  # noqa: PLC0415

            fmt_w = int(torch_npu.get_npu_format(weight))
            fmt_s = int(torch_npu.get_npu_format(scale)) if scale is not None else -1
        except Exception:  # noqa: BLE001
            fmt_w, fmt_s = -2, -2
        _skip_file(
            prefix,
            f"format axis={axis} layout={lay.name} weight_fmt={fmt_w} scale_fmt={fmt_s} "
            f"weight={tuple(weight.shape)}",
        )
    if os.environ.get("FQ_SHAPES_ONLY") == "1":
        # diagnostics: collect the real runtime shapes of every matched module,
        # then decide the codec/layout offline instead of guessing.
        logger.info(
            "[fq] shapes %s weight=%s dtype=%s scale=%s",
            prefix,
            tuple(weight.shape),
            weight.dtype,
            None if scale is None else tuple(scale.shape),
        )
        return False
    if not lay.scale_params:  # bf16 host: QDQ the weight, no scale to re-encode
        # (a grid declaration cannot reach here: the _GRID_LAYOUTS guard above refuses it)
        # Load-time injection on a large model is dominated by device<->host copies.
        # For plain floating-point hosts every codec op works on the device too, so do
        # the whole QDQ there and copy in place (bf16 copy_ is allowed).
        if os.environ.get("FQ_DEVICE_QDQ") == "1" and weight.device.type == "npu":
            # RESERVED for the fused-kernel work: the device path is faster but must stay
            # byte-identical to the host reference. FQ_QDQ_PARITY=<k> samples k tensors, runs both
            # paths and falls back when they disagree; until that gate exists the default stays CPU.
            import time as _time

            with torch.no_grad():
                try:
                    _t0 = _time.perf_counter()
                    quantized = codec.fake_quant(weight.detach())
                    weight.data.copy_(quantized.to(weight.dtype))
                except Exception as exc:  # noqa: BLE001 - fall back to the host path
                    _mark(f"device-qdq-fallback {prefix} {exc}")
                else:
                    from . import trace

                    module._fq_injected = True
                    trace.record(prefix, axis, lay.name, getattr(codec, "describe", lambda: "?")(), weight.numel())
                    trace.record_timing(prefix, axis, lay.name, weight.numel(),
                                        _time.perf_counter() - _t0, path="device")
                    logger.info(
                        "[fq] injected(device) %s layer=%s layout=%s weights=%d",
                        getattr(codec, "describe", lambda: "?")(),
                        prefix,
                        lay.name,
                        weight.numel(),
                    )
                    return True
        import time as _time

        _t0 = _time.perf_counter()
        with torch.no_grad():
            _write_back(module, wname, weight, codec.fake_quant(_cpu(weight)))
        from . import trace

        module._fq_injected = True
        trace.record_timing(prefix, axis, lay.name, weight.numel(),
                            _time.perf_counter() - _t0, path="cpu")
        trace.record(prefix, axis, lay.name, getattr(codec, "describe", lambda: "?")(), weight.numel())
        logger.info(
            "[fq] injected %s layer=%s layout=%s weights=%d",
            getattr(codec, "describe", lambda: "?")(),
            prefix,
            lay.name,
            weight.numel(),
        )
        return True
    if scale is None:
        return False
    import time as _time

    _t0 = _time.perf_counter()
    with torch.no_grad():
        try:
            decoded = (
                lay.decode(_cpu(weight), _cpu(scale), _cpu(offset), lay.block_size)
                if offset is not None
                else lay.decode(_cpu(weight), _cpu(scale), lay.block_size)
            )
        except Exception as exc:  # noqa: BLE001 - unknown runtime shape: skip, do not break the model
            # Unknown/absorbed layouts (e.g. grouped attn projections in V4.1) are
            # skipped with their shapes recorded instead of aborting the whole run.
            detail = (
                f"layout={lay.name} weight={tuple(weight.shape)} "
                f"scale={None if scale is None else tuple(scale.shape)}: {exc}"
            )
            _mark(f"skip-shape {prefix} {detail}")
            _skip_file(prefix, detail)
            return False
        #: The re-encode grid actually in effect: an explicit declaration wins; otherwise
        #: each layout keeps its implicit default (runtime shapes arrive post-prepare with
        #: the host grid already applied -> on_grid; checkpoint shapes -> fresh). work-34 M2.
        grid_effective = grid or ("on_grid" if lay.name == "int8_per_channel_rt" else "fresh")
        if grid_effective == "fresh" and offset is not None and bool(_cpu(offset).any()):
            raise ValueError(
                f"[fq] {prefix}: grid='fresh' would silently drop the asymmetric zero point; "
                "'on_grid' is the only legal grid for a layer with a nonzero weight_offset")
        if lay.name == "int8_per_channel_rt":
            # Target weight codecs group the logical input dimension (last axis).
            logical = decoded.t().contiguous()
            target_logical = codec.fake_quant(logical)
            if target_logical.shape != logical.shape or not torch.isfinite(target_logical).all():
                raise ValueError(f"[fq] {prefix}: invalid runtime target QDQ result")
            target = target_logical.t().contiguous()
            if grid_effective == "on_grid":
                from .codecs import encode_int8_runtime_on_grid

                encoded = encode_int8_runtime_on_grid(target, _cpu(scale))
            else:
                from .codecs import encode_int8_fresh

                # fresh derives its scale per logical row: encode in the logical
                # orientation, then bring the codes back to the physical shape.
                codes_logical, scale_logical = encode_int8_fresh(target_logical)[:2]
                encoded = (codes_logical.t().contiguous(), scale_logical)
        else:
            target = codec.fake_quant(decoded)
            if grid_effective == "on_grid":
                from .codecs import encode_int8_on_grid

                host_off = _cpu(offset) if offset is not None else torch.zeros_like(_cpu(scale))
                encoded = encode_int8_on_grid(target, _cpu(scale), host_off)
            else:
                encoded = lay.encode(target, lay.block_size)
        requant, new_scale = encoded[0], encoded[1]
        new_offset = encoded[2] if len(encoded) > 2 else None
        if requant.shape != weight.shape:
            raise RuntimeError(
                f"[fq] {prefix}: re-encoded shape {tuple(requant.shape)} != {tuple(weight.shape)}"
            )
        if new_scale.dtype == torch.float8_e8m0fnu and scale.dtype == torch.uint8:
            # The host stores the E8M0 *bytes* (uint8). A numeric cast of the e8m0 float to
            # uint8 turns every 2**e into 0/1/2/4... (2**-7 -> 0) and silently zeroes the
            # scale - which is exactly what broke the V4.1 attn/shared mxfp8_in injection.
            scale_value = new_scale.reshape(scale.shape).contiguous().view(torch.uint8)
        elif new_scale.dtype == torch.uint8 and scale.dtype == torch.float8_e8m0fnu:
            scale_value = new_scale.reshape(scale.shape).contiguous().view(torch.float8_e8m0fnu)
        else:
            scale_value = new_scale.reshape(scale.shape).to(scale.dtype)
        scale_fp32 = None
        if lay.name == "int8_per_channel_rt":
            if not torch.isfinite(scale_value).all() or not (scale_value > 0).all():
                raise ValueError(f"[fq] {prefix}: runtime scale is not representable in {scale.dtype}")
            scale_fp32 = getattr(module, "weight_scale_fp32", None)
            if scale_fp32 is not None and (
                not isinstance(scale_fp32, torch.Tensor)
                or scale_fp32.shape != scale.shape
                or scale_fp32.dtype != torch.float32
            ):
                raise ValueError(f"[fq] {prefix}: malformed native FP32 scale mirror")
        strict_format = lay.name in _STRICT_FORMAT_LAYOUTS
        _write_back(module, wname, weight, requant, strict_format=strict_format)
        _write_back(module, sname, scale, scale_value, strict_format=strict_format)
        if scale_fp32 is not None:
            _write_back(module, None, scale_fp32, scale_value.float(), strict_format=True)
        if offset is not None and new_offset is not None:
            _write_back(module, None, offset, new_offset.reshape(offset.shape))

    if os.environ.get("FQ_VERIFY_ROUNDTRIP") == "1":
        # Read the tensors back the way the kernel will and compare: if the re-encoded
        # triple does not decode to the target, our layout/encode convention is wrong.
        with torch.no_grad():
            w_now, s_now, _, _ = _pick(module, lay)
            back = (
                lay.decode(_cpu(w_now), _cpu(s_now), _cpu(offset), lay.block_size)
                if offset is not None
                else lay.decode(_cpu(w_now), _cpu(s_now), lay.block_size)
            )
        rel = (
            (target.float() - back.float()).abs().mean() / target.float().abs().mean().clamp_min(1e-9)
        )
        _skip_file(prefix, f"roundtrip rel={float(rel):.5f}")

    if os.environ.get("FQ_DEBUG") == "1":
        # H1 carrier observation: what the host had prepared (dtype/shape/device/contiguity)
        # and what was stored after write-back. A "copy_ rejected" failure would raise above.
        import sys as _sys

        _w_now = getattr(module, wname, None)
        _s_now = getattr(module, sname, None) if sname else None
        print(
            f"[fq] injected {prefix}: layout={lay.name} "
            f"weight={tuple(weight.shape)} {weight.dtype} dev={weight.device} "
            f"contig={weight.is_contiguous()} "
            f"scale={None if scale is None else (tuple(scale.shape), str(scale.dtype))} "
            f"stored_w={None if _w_now is None else (str(_w_now.dtype), tuple(_w_now.shape))} "
            f"stored_s={None if _s_now is None else (str(_s_now.dtype), tuple(_s_now.shape))}",
            file=_sys.stderr,
            flush=True,
        )
    module._fq_injected = True
    _FQ_INJECTED_COUNT += 1
    from . import trace

    trace.record(prefix, axis, lay.name, getattr(codec, "describe", lambda: "?")(), weight.numel(),
                 grid=grid_effective)
    trace.record_timing(prefix, axis, lay.name, weight.numel(), _time.perf_counter() - _t0, path="cpu")
    logger.info(
        "[fq] injected %s layer=%s layout=%s weights=%d",
        getattr(codec, "describe", lambda: "?")(),
        prefix,
        lay.name,
        weight.numel(),
    )
    return True
