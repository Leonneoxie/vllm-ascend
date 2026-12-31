"""A static W8A8 host is not a dynamic W8A8 host with a different name.

Both store int8 codes plus a per-output-channel scale, so the *weight layout* is shared and
the encode/decode math is the same. What differs is where the scale is authoritative:

* ``W8A8_DYNAMIC`` stores ``weight_scale`` and the kernel consumes it directly;
* ``W8A8`` (static, ModelSlim) stores ``deq_scale = input_scale * weight_scale`` and **need
  not store** ``weight_scale`` - ``process_weights_after_loading`` recovers it from
  ``deq_scale / input_scale`` (``w8a8_static.py:156``).

Injection runs *before* that recovery, so decoding a static layer through ``weight_scale``
reads an empty placeholder. This file pins the two consequences:

1. ``layer_hosts`` maps the two quant types 1:1 (collapsing them is what shipped the dynamic
   parameter set to a static checkpoint);
2. the static profile decodes through ``deq_scale`` and keeps ``input_scale * weight_scale ==
   deq_scale`` across a re-encode - the invariant the producer's fused
   ``quant_bias = round(bias / deq_scale)`` depends on.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
FQ = ROOT / "vllm_ascend" / "fq"
if not (FQ / "host.py").is_file():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)


def _load(pkg_name: str = "_fq_static_contract"):
    """Import ``host.py`` (and its siblings) under a throwaway package."""
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(FQ)]
    sys.modules[pkg_name] = pkg
    sub = ModuleType(f"{pkg_name}.quantizers")
    sub.__path__ = [str(FQ / "quantizers")]
    sys.modules[f"{pkg_name}.quantizers"] = sub
    for rel in ("codecs", "quantizers.axis", "host"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{rel}", FQ / f"{rel.replace('.', '/')}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{rel}"] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{pkg_name}.host"]


host_mod = _load()


def _load_description():
    spec = importlib.util.spec_from_file_location("_fq_static_description", FQ / "description.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_fq_static_description"] = module
    spec.loader.exec_module(module)
    return module


description = _load_description()


def _static_layer(*, deq_dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """A static ModelSlim layer: codes + ``deq_scale`` + ``input_scale``, no real weight_scale."""
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.tensor([[-100, 50], [-20, 10]], dtype=torch.int8), requires_grad=False)
    layer.input_scale = torch.nn.Parameter(torch.tensor([0.5], dtype=torch.bfloat16), requires_grad=False)
    scale = torch.tensor([0.02, 0.05], dtype=torch.float32)
    deq = (scale * 0.5).to(torch.float32)
    if deq_dtype == torch.int64:
        # the FP16 quant_matmul convention: fp32 bits carried in the low 32 bits
        stored = deq.view(torch.int32).to(torch.int64)
    else:
        stored = deq
    layer.deq_scale = torch.nn.Parameter(stored.clone(), requires_grad=False)
    # Deliberately not a real scale: a static checkpoint need not store one, and the
    # profile must never read it. The sentinel also proves we leave it alone on a round trip.
    layer.weight_scale = torch.nn.Parameter(
        torch.full((2, 1), -12345.0, dtype=torch.bfloat16), requires_grad=False
    )
    return layer


def _implied_weight_scale(layer: torch.nn.Module) -> torch.Tensor:
    return (layer.deq_scale.data.to(torch.float32).reshape(-1) / 0.5).reshape(-1, 1)


# ----------------------------------------------------------------------
# 1. the mapping must not collapse
# ----------------------------------------------------------------------


def test_static_and_dynamic_quant_types_map_to_different_hosts():
    hosts = description.layer_hosts(
        {
            "model.layers.0.mlp.down_proj": "W8A8",
            "model.layers.1.mlp.down_proj": "W8A8_DYNAMIC",
            "model.layers.2.mlp.down_proj": "FLOAT",
        }
    )
    assert hosts["model.layers.0.mlp.down_proj"] == "int8_static"
    assert hosts["model.layers.1.mlp.down_proj"] == "int8_dynamic"
    assert hosts["model.layers.2.mlp.down_proj"] == "bf16"


def test_unknown_quant_types_still_fail_loudly():
    hosts = description.layer_hosts({"m.0": "W4A4_MXFP4"})
    assert hosts["m.0"] == "unsupported:W4A4_MXFP4"


# ----------------------------------------------------------------------
# 2. the static profile reads deq_scale, not weight_scale
# ----------------------------------------------------------------------


def test_decode_reads_the_scale_the_checkpoint_actually_stores():
    layer = _static_layer()
    profile = host_mod.Int8StaticHostProfile(base=object())

    decoded = profile.decode_weight(layer)

    expected = (layer.weight.data.to(torch.float32) * _implied_weight_scale(layer).to(torch.float32)).to(torch.bfloat16)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def test_int64_packed_deq_scale_is_unpacked():
    layer = _static_layer(deq_dtype=torch.int64)
    profile = host_mod.Int8StaticHostProfile(base=object())

    decoded = profile.decode_weight(layer)

    plain = _static_layer()
    torch.testing.assert_close(decoded, profile.decode_weight(plain), rtol=0, atol=0)


def test_a_layer_without_input_scale_is_refused():
    layer = _static_layer()
    del layer.input_scale
    profile = host_mod.Int8StaticHostProfile(base=object())
    with pytest.raises(ValueError, match="input_scale"):
        profile.decode_weight(layer)


# ----------------------------------------------------------------------
# 3. the invariant every fused quantity hangs off
# ----------------------------------------------------------------------


def test_reencode_preserves_input_scale_times_weight_scale():
    layer = _static_layer()
    profile = host_mod.Int8StaticHostProfile(base=object())
    deq_before = layer.deq_scale.data.clone()
    scale_before = layer.weight_scale.data.clone()

    decoded = profile.decode_weight(layer)
    profile.encode_weight(layer, decoded)

    torch.testing.assert_close(layer.deq_scale.data.float(), deq_before.float(), rtol=0, atol=0)
    assert torch.equal(layer.weight_scale.data, scale_before), (
        "`input_scale * weight_scale` must survive injection untouched: the producer folds the "
        "layer bias into quant_bias = round(bias / deq_scale), which nothing here can recompute"
    )


def test_reencode_keeps_the_int64_packing_convention():
    layer = _static_layer(deq_dtype=torch.int64)
    profile = host_mod.Int8StaticHostProfile(base=object())
    unpacked_before = layer.deq_scale.data.to(torch.int32).view(torch.float32).clone()

    profile.encode_weight(layer, profile.decode_weight(layer))

    assert layer.deq_scale.dtype == torch.int64
    torch.testing.assert_close(
        layer.deq_scale.data.to(torch.int32).view(torch.float32), unpacked_before, rtol=0, atol=0
    )


def test_the_round_trip_is_idempotent():
    layer = _static_layer()
    profile = host_mod.Int8StaticHostProfile(base=object())

    first = profile.decode_weight(layer)
    profile.encode_weight(layer, first)
    codes = layer.weight.data.clone()
    second = profile.decode_weight(layer)
    profile.encode_weight(layer, second)

    assert torch.equal(layer.weight.data, codes)
    torch.testing.assert_close(second, first, rtol=0, atol=0)


# ----------------------------------------------------------------------
# 4. a compressed-tensors static base whose branch key was renamed away
# ----------------------------------------------------------------------


def test_a_static_base_from_a_renamed_config_is_refused():
    """`AscendW8A8LinearMethod` recovers its scale from the *live* config name.

    Overlay the pipeline and that name is ours, so a compressed-tensors static checkpoint
    would take ModelSlim's `weight_scale = deq_scale / input_scale` recovery - rewriting
    `weight_scale` from a `deq_scale` placeholder that no checkpoint tensor loaded. The
    parameter exists, so nothing raises; this guard is what makes it loud.
    """

    class RenamedStaticBase:
        quant_method = "fake_quant_pipeline"

        def process_weights_after_loading(self, layer):
            raise AssertionError("must not run the ModelSlim recovery")

    profile = host_mod.CompressedTensorsHostProfile(base=RenamedStaticBase())
    with pytest.raises(NotImplementedError, match="deq_scale"):
        profile.prepare_weights_after_loading(torch.nn.Module(), None)


def test_a_correctly_named_static_base_still_prepares():
    class StaticBase:
        quant_method = "compressed-tensors"

        def __init__(self):
            self.prepared = 0

        def process_weights_after_loading(self, layer):
            self.prepared += 1

    base = StaticBase()
    profile = host_mod.CompressedTensorsHostProfile(base=base)
    profile.prepare_weights_after_loading(torch.nn.Module(), None)
    assert base.prepared == 1
