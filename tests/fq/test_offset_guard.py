"""The offset guard is the only thing making the symmetric INT8 re-encoder safe.

``codecs.encode_int8_fresh`` has no zero-point term. If a layer stores a non-zero
``weight_offset`` and the chosen layout does not model it, re-encoding symmetrically and
letting the kernel dequantise without that offset shifts every weight systematically - the
failure mode documented in ``host.py`` as a served model collapsing from mean logprob -1.78
to -11.50. ``proxy._check_offset`` is what refuses that case instead.

This file exists because the guard had no coverage: deleting it changed nothing in the suite,
so the narrow encoder's safety argument was unenforced.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
if not (ROOT / "vllm_ascend" / "fq" / "proxy.py").is_file():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)

FQ = ROOT / "vllm_ascend" / "fq"


def _load_package():
    """Load ``proxy`` with just enough package context for its ``from . import segments``."""
    from types import ModuleType

    pkg_name = "fq_offset_guard_pkg"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(FQ)]
    sys.modules[pkg_name] = pkg
    for mod in ("codecs", "segments", "proxy"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod}", FQ / f"{mod}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{mod}"] = module
        spec.loader.exec_module(module)
    return (sys.modules[f"{pkg_name}.proxy"], sys.modules[f"{pkg_name}.codecs"])


proxy, codecs = _load_package()


class _Layer(torch.nn.Module):
    def __init__(self, offset=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.int8), requires_grad=False)
        if offset is not None:
            self.weight_offset = torch.nn.Parameter(offset, requires_grad=False)


def test_nonzero_offset_is_refused_not_silently_dropped():
    layer = _Layer(offset=torch.tensor([3.0, 0.0, -2.0, 1.0]))
    with pytest.raises(NotImplementedError, match="asymmetric int8"):
        proxy._check_offset(layer, "model.layers.0.mlp.down_proj")


def test_zero_offset_passes():
    """A stored-but-inert offset tensor is not an asymmetric checkpoint."""
    proxy._check_offset(_Layer(offset=torch.zeros(4)), "layers.0")


def test_absent_offset_passes():
    proxy._check_offset(_Layer(), "layers.0")


def test_empty_offset_passes():
    proxy._check_offset(_Layer(offset=torch.zeros(0)), "layers.0")


def test_the_error_names_the_fix_instead_of_just_refusing():
    """The message must point at codecs.py, or the next reader re-implements it locally."""
    layer = _Layer(offset=torch.tensor([1.0]))
    with pytest.raises(NotImplementedError) as exc:
        proxy._check_offset(layer, "layers.0")
    assert "fq/codecs.py" in str(exc.value)


def test_only_the_asym_layout_models_an_offset():
    """The guard fires exactly for layouts that cannot represent the offset themselves."""
    for name in codecs.LAYOUTS:
        layout = proxy.build_layout(name)
        if name == "int8_per_channel_asym":
            assert layout.offset_params, "the asym layout must declare offset params"
        else:
            assert not layout.offset_params, (
                f"{name} gained offset_params; _check_offset will stop guarding it")
