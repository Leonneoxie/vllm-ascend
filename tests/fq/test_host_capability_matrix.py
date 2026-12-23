"""The host-format capability matrix, checked against the code instead of trusted from prose.

Why this file exists: the two injection families do not cover the same hosts, and where they
overlap they do not always mean the same thing. Assuming equivalence is how a cross-route
comparison quietly stops comparing anything.

* the carrier / host-inline family names hosts by **layout** (``codecs.LAYOUTS``) and decodes
  them itself;
* the overlay family names hosts by **strategy** (a ``HostProfile``), and for formats it does
  not own it delegates to the vendor scheme - whose weight axis then refuses loudly.

The int8 re-encode grid is declared data, not a layout-name side effect (work-34 M2/M3):
both families must consume the declaration, and the int8-specific encoders must stay
walled off from layouts that have no grid.

The matrix below is the contract. Every cell is asserted against the real code so the table
cannot rot into folklore.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
if not (ROOT / "vllm_ascend" / "fq" / "codecs.py").is_file():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)

_spec = importlib.util.spec_from_file_location(
    "fq_codecs_matrix", str(ROOT / "vllm_ascend" / "fq" / "codecs.py"))
codecs = importlib.util.module_from_spec(_spec)
sys.modules["fq_codecs_matrix"] = codecs
_spec.loader.exec_module(codecs)

HOST = (ROOT / "vllm_ascend" / "fq" / "host.py").read_text(encoding="utf-8")

#: host storage format -> (layout the hook family decodes, overlay profile that handles it)
#: ``None`` on either side means "this family does not own the weight axis for that host".
MATRIX: dict[str, tuple[str | None, str | None]] = {
    "bf16":            ("bf16",              "IdentityHostProfile"),
    "int8 per-channel": ("int8_per_channel",  "Int8DynamicHostProfile"),
    "int8 per-channel (post-prepare)": ("int8_per_channel_rt", "Int8DynamicHostProfile"),
    "int8 per-group":  ("int8_per_group",     "Int8GroupHostProfile"),
    "int8 compressed-tensors": ("int8_per_channel_asym", "CompressedTensorsHostProfile"),
    "int4":            (None,                 "IntHostProfile"),
    "fp8 block":       ("fp8_block32",        "FP8BlockHostProfile"),
    "mxfp8":           ("mxfp8",              None),
    "mxfp8 (input-grouped)": ("mxfp8_in",     None),
    "mxfp4 packed":    ("mxfp4_packed",       None),
    "mxfp4 packed (input-grouped)": ("mxfp4_packed_in", None),
}


def test_every_layout_named_by_the_matrix_exists():
    missing = [lay for lay, _ in MATRIX.values() if lay is not None and lay not in codecs.LAYOUTS]
    assert not missing, f"matrix names layouts the codec table does not have: {missing}"


def test_every_overlay_profile_named_by_the_matrix_exists():
    missing = [p for _, p in MATRIX.values() if p is not None and f"class {p}" not in HOST]
    assert not missing, f"matrix names host profiles host.py does not define: {missing}"


def test_the_matrix_covers_every_layout_the_hook_family_supports():
    """No layout may exist without a row, or the matrix understates what route C can do."""
    declared = {lay for lay, _ in MATRIX.values() if lay is not None}
    real = set(codecs.LAYOUTS)
    # *_w2 variants address the same storage format through a different parameter name
    aliases = {name for name in real if name.endswith("_w2")}
    assert real - declared - aliases == set(), (
        f"codecs.LAYOUTS grew layouts the matrix does not document: {sorted(real - declared - aliases)}")


def test_int4_is_overlay_only():
    """The one host the hook family cannot decode at all - stated, not discovered at runtime."""
    assert MATRIX["int4"][0] is None
    assert "int4" not in codecs.LAYOUTS
    assert not any(name.startswith("int4") for name in codecs.LAYOUTS)


def test_mx_formats_are_hook_only_for_the_weight_axis():
    """Overlay delegates MX to the vendor scheme, whose weight axis refuses by design."""
    for host in ("mxfp8", "mxfp8 (input-grouped)", "mxfp4 packed"):
        assert MATRIX[host][1] is None, host
    # the refusal is explicit in the delegating profile, not an AttributeError
    assert "does not decode weights yet" in HOST
    assert "cannot re-encode weights yet" in HOST


def test_the_delegating_profile_is_the_documented_reason_mx_is_hook_only():
    assert 'name = "delegating"' in HOST
    assert "class DelegatingHostProfile" in HOST


def test_overlapping_hosts_share_one_decoder_and_a_declared_encoder():
    """Where both families decode int8, the encode grid is declared data (work-34 M2/M3).

    ``int8 per-channel`` is the overlap: one decoder, and one encoder *family* selected by the
    grid declaration - fresh (new symmetric grid) or on_grid (host calibration grid).
    Undeclared defaults stay historical (ckpt=fresh, rt=on_grid, scheme=on_grid); under the
    same explicit declaration both families land on the same function, bit for bit (pinned
    by test_grid_wiring.py and test_grid_scheme_side.py).
    """
    assert MATRIX["int8 per-channel"] == ("int8_per_channel", "Int8DynamicHostProfile")
    assert hasattr(codecs, "encode_int8_fresh")
    assert hasattr(codecs, "encode_int8_on_grid")
    assert hasattr(codecs, "encode_int8_runtime_on_grid")


def test_grid_declaration_is_wired_and_walled_on_both_families():
    """M2/M3 wiring, asserted against source: the carrier consumes grids via
    ``grid_effective`` behind a layout whitelist; the scheme consumes the ``hosts`` grid via
    the profile's ``_grid``; the whitelist keeps int8-specific math off other layouts."""
    proxy_src = (ROOT / "vllm_ascend" / "fq" / "proxy.py").read_text(encoding="utf-8")
    runtime_src = (ROOT / "vllm_ascend" / "fq" / "injection.py").read_text(encoding="utf-8")
    assert "_GRID_LAYOUTS" in proxy_src and "grid_effective" in proxy_src
    assert "int8_per_channel_rt" in proxy_src
    assert "def resolve_grid" in runtime_src
    assert "self._grid" in HOST and "encode_int8_fresh" in HOST
