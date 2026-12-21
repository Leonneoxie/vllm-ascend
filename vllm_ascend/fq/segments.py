"""Segment planning for fused (merged) linear layers.

vLLM instantiates **one** module for a fused weight (``QKVParallelLinear`` /
``MergedColumnParallelLinear``, and on Ascend their ``Ascend*`` subclasses) and records how the
checkpoint's parts map onto it in ``output_sizes`` / ``output_partition_sizes``. There is no
per-part submodule at runtime, so a spec that names the checkpoint parts (``in_proj_qkv`` /
``in_proj_z``) can never match; the fused axis is what exists.

This module answers the two questions the injection path needs:

* **which rows does each declared segment cover** (:func:`segment_rows`) — and it raises when the
  declared segments do not add up to the module's row count, because silently quantising the wrong
  rows is exactly the failure class this project refuses;
* **do all segments share one layout** (:func:`single_layout`) — a fused module whose parts have
  different host layouts (e.g. int8 qkv plus bf16 z) must not be quantised with one codec.

Nothing here touches a device or a codec: the caller keeps that policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Segment:
    label: str
    layout: str
    rows: int


def module_rows(module: Any) -> list[int] | None:
    """Return the fused parts' row counts, or ``None`` when the module is not fused."""
    for attr in ("output_sizes", "output_partition_sizes"):
        sizes = getattr(module, attr, None)
        if sizes:
            try:
                rows = [int(size) for size in sizes]
            except (TypeError, ValueError):
                continue
            if rows and all(row > 0 for row in rows):
                return rows
    return None


def declares_segments(layout_spec: Any) -> bool:
    return isinstance(layout_spec, dict) and bool(layout_spec.get("segments"))


def segment_rows(module: Any, layout_spec: dict) -> list[Segment]:
    """Pair the declared segments with the module's row counts.

    Raises ``ValueError`` when the counts cannot be established or do not add up: a mismatch means
    the spec is describing a different module than the one being loaded.
    """
    declared = layout_spec.get("segments") or []
    if not declared:
        raise ValueError("segment spec is empty")
    rows = module_rows(module)
    if rows is None:
        raise ValueError(
            "the module does not expose output_sizes/output_partition_sizes, so the declared "
            "segments cannot be located"
        )
    if len(rows) != len(declared):
        raise ValueError(
            f"module has {len(rows)} fused part(s) {rows} but the spec declares "
            f"{len(declared)} segment(s) {[seg.get('label') for seg in declared]}"
        )
    segments = [
        Segment(label=str(seg.get("label") or index), layout=str(seg["layout"]), rows=rows[index])
        for index, seg in enumerate(declared)
    ]
    total = sum(seg.rows for seg in segments)
    weight = getattr(module, "weight", None)
    if weight is not None and int(weight.shape[0]) != total:
        raise ValueError(
            f"declared segments cover {total} row(s) but the fused weight has {int(weight.shape[0])}"
        )
    return segments


def single_layout(segments: list[Segment]) -> str | None:
    """The shared layout, or ``None`` when the segments genuinely differ."""
    layouts = {seg.layout for seg in segments}
    return next(iter(layouts)) if len(layouts) == 1 else None


def describe(segments: list[Segment]) -> str:
    return ", ".join(f"{seg.label}={seg.layout}({seg.rows})" for seg in segments)

def row_ranges(segments: list[Segment], block_size: int = 0) -> list[tuple[int, int, int, int]]:
    """Row ranges for weight and scale, one per segment.

    ``block_size`` is the layout's quantisation block; a blocked host stores one scale per block, so
    the scale slice is expressed in blocks and each segment must start on a block boundary. Raises
    ``ValueError`` when a segment is not block aligned: quantising a partial block would silently
    use the neighbouring segment's scale.
    """
    ranges: list[tuple[int, int, int, int]] = []
    start = 0
    for seg in segments:
        end = start + seg.rows
        if block_size and start % block_size:
            raise ValueError(
                f"segment {seg.label!r} starts at row {start}, which is not a multiple of the "
                f"block size {block_size}: its scale block is shared with the previous segment"
            )
        scale_start = start // block_size if block_size else start
        scale_end = ((end + block_size - 1) // block_size) if block_size else end
        ranges.append((start, end, scale_start, scale_end))
        start = end
    return ranges


def needs_per_segment_qdq(segments: list[Segment]) -> bool:
    """True when the parts do not share one host layout and must be quantised separately."""
    return single_layout(segments) is None

def apply_segments(weight, scale, planned: list[Segment], layouts: dict, codecs: dict,
                   block_size: int = 0):
    """Fake-quantise each fused part with **its own** codec and return the re-encoded pieces.

    ``layouts``/``codecs`` are looked up by the segment's layout name; the caller owns the
    decode/encode pair (this module stays free of torch specifics beyond slicing). Returns
    ``[(segment, encoded_tensor, (row_start, row_end))]`` so the caller can write the slices back
    and the trace can record one entry per part.

    The pieces are re-encoded **in place of** the original rows: a caller that writes them back
    gets a fused weight whose every row went through the codec its part declared. A segment whose
    layout has no codec raises ``KeyError`` -- refusing is the point, because silently skipping it
    would leave un-injected rows inside an axis the trace claims was injected.
    """
    ranges = row_ranges(planned, block_size)
    out = []
    for (row_start, row_end, scale_start, scale_end), seg in zip(ranges, planned):
        layout = layouts[seg.layout]
        codec = codecs[seg.layout]
        part = weight[row_start:row_end]
        part_scale = None if scale is None else scale[scale_start:scale_end]
        decoded = layout.decode(part, part_scale, block_size) if part_scale is not None \
            else layout.decode(part, block_size)
        encoded = codec.encode(codec.fake_quant(decoded), part_scale, block_size) \
            if part_scale is not None else codec.encode(codec.fake_quant(decoded), block_size)
        out.append((seg, encoded, (row_start, row_end)))
    return out
