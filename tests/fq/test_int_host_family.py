"""int4 is a *sibling* of int8, not a kind of int8.

The two hosts share a storage-only skeleton: decode the stored weight so the target QDQ runs
on real values, re-encode into the host's own layout, and delegate declaration/preparation/
compute to the host's scheme (``base``). What they must not share is a *default* base:
this vllm-ascend version registers ``W4A16`` for ``moe`` only, so an int4 linear host has no
scheme to own storage/compute. Falling back to the int8 dynamic scheme would drive an int4
packed weight through an int8 kernel - silently wrong, which is why the refusal is loud.

This file pins the three consequences:

1. ``IntHostProfile`` is not a subclass of ``Int8DynamicHostProfile`` (composition, not
   inheritance), so "int4 is an int8 with a different bit width" cannot be re-introduced by
   accident;
2. ``bits=8`` still behaves like int8 (it composes one and shares its base);
3. ``bits=4`` without the checkpoint's own scheme refuses by name instead of guessing.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
FQ = ROOT / "vllm_ascend" / "fq"
if not (FQ / "host.py").is_file():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)


def _load(pkg_name: str = "_fq_int_host_family"):
    """Import ``host.py`` (and the modules it needs) under a throwaway package."""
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


class _VendorScheme:
    """Stand-in for a checkpoint's own linear scheme (only identity matters here)."""

    def process_weights_after_loading(self, layer) -> None:  # pragma: no cover - never called
        return None


def test_int4_is_not_a_subclass_of_int8() -> None:
    assert not issubclass(host_mod.IntHostProfile, host_mod.Int8DynamicHostProfile)
    assert issubclass(host_mod.IntHostProfile, host_mod._DelegatingWeightProfile)
    assert issubclass(host_mod.Int8DynamicHostProfile, host_mod._DelegatingWeightProfile)


def test_bits_8_composes_the_int8_profile_instead_of_inheriting_it() -> None:
    # A base is supplied because the int8 default base imports vllm's w8a8 scheme, which is
    # not installed in the offline test environment; composition is what this pins.
    vendor = _VendorScheme()
    profile = host_mod.IntHostProfile(bits=8, base=vendor)
    assert profile.name == "int8"
    inner = profile._int8
    assert type(inner) is host_mod.Int8DynamicHostProfile
    # the delegate is the int8 profile's own base, not a second scheme
    assert profile.base is inner.base is vendor


def test_bits_4_without_the_checkpoints_scheme_refuses_by_name() -> None:
    with pytest.raises(ValueError) as excinfo:
        host_mod.IntHostProfile(bits=4)
    message = str(excinfo.value)
    assert "W4A16" in message
    assert "moe" in message


def test_bits_4_with_a_supplied_scheme_does_not_build_an_int8_base() -> None:
    vendor = _VendorScheme()
    profile = host_mod.IntHostProfile(bits=4, base=vendor)
    assert profile.bits == 4
    assert profile.name == "int4"
    assert profile.base is vendor
    assert profile._int8 is None
