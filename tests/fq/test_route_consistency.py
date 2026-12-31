"""Offline consistency audit of the terminal route (no vllm needed, ast-based).

The terminal route is: ``--quantization fake_quant_pipeline`` → registered scheme →
``fq/{pipeline,host,codecs}`` + named structural hooks. This file pins the seams that a
refactor can silently break, because nothing at runtime complains until a checkpoint hits
the exact combination:

1. every host kind ``HOST_SCHEME_PAIRS`` can produce has a dispatch branch in the scheme
   (this is precisely how ``host='int4'`` shipped an unreachable path);
2. every *wired* structural hook name exists in the hook registry;
3. the removed entry-point plugin is not referenced anywhere in the package;
4. the scheme is registered for both ``linear`` and ``moe``.

Everything is parsed with :mod:`ast`, so the audit runs in the offline test environment.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("FQ_ROOT") or Path(__file__).resolve().parents[2])
PKG = ROOT / "vllm_ascend"
CONFIG = PKG / "quantization" / "configs" / "fake_quant_pipeline_config.py"
LINEAR = PKG / "quantization" / "methods" / "fake_quant_pipeline" / "linear_scheme.py"
MOE = PKG / "quantization" / "methods" / "fake_quant_pipeline" / "moe_scheme.py"
HOOKS = PKG / "quantization" / "methods" / "fake_quant_pipeline" / "structural_hooks.py"
PIPELINE = PKG / "fq" / "pipeline.py"

if not LINEAR.is_file():
    pytest.skip(f"framework tree not available at {ROOT}", allow_module_level=True)


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8-sig"))  # UTF-8 BOM is legal in Python source


def _assigned_value(tree: ast.Module, name: str) -> ast.expr | None:
    """The right-hand side of ``name = ...``, including annotated ``name: T = ...``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == name and node.value is not None:
            return node.value
    return None


def _str_tuple(tree: ast.Module, name: str) -> set[str]:
    value = _assigned_value(tree, name)
    if isinstance(value, (ast.Tuple, ast.List)):
        return {e.value for e in value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    raise AssertionError(f"{name} not found as a string tuple")


def _str_dict_values(tree: ast.Module, name: str) -> set[str]:
    value = _assigned_value(tree, name)
    if isinstance(value, ast.Dict):
        return {v.value for v in value.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)}
    raise AssertionError(f"{name} not found as a string dict")


def _host_literals(tree: ast.Module) -> set[str]:
    """Every ``host == "<literal>"`` the scheme compares against."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "host":
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                    out.add(comp.value)
    return out


def _host_in_tuple_names(tree: ast.Module) -> set[str]:
    """``host in SOME_TUPLE`` — the other way the dispatch admits a family of names."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "host":
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, ast.In) and isinstance(comp, ast.Name):
                    out.add(comp.id)
    return out


def _hook_names(tree: ast.Module) -> set[str]:
    """``name = "<literal>"`` declared inside each hook class."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                target = None
                value = None
                if isinstance(item, ast.Assign) and any(
                    getattr(t, "id", None) == "name" for t in item.targets
                ):
                    value = item.value
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) \
                        and item.target.id == "name":
                    value = item.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    out.add(value.value)
    return out


LINEAR_TREE = _tree(LINEAR)


def test_every_host_kind_from_the_pair_table_has_a_dispatch_branch() -> None:
    reachable = _str_dict_values(_tree(CONFIG), "HOST_SCHEME_PAIRS")
    reachable |= _str_tuple(LINEAR_TREE, "INT8_DYNAMIC_HOSTS")
    branched = _host_literals(LINEAR_TREE)
    for tuple_name in _host_in_tuple_names(LINEAR_TREE):
        branched |= _str_tuple(LINEAR_TREE, tuple_name)
    missing = sorted(reachable - branched)
    assert not missing, (
        "these host kinds can be produced by HOST_SCHEME_PAIRS but the scheme has no branch "
        f"for them (they would fail as 'unknown host'): {missing}"
    )


def test_wired_structural_hooks_are_all_registered() -> None:
    wired = _str_tuple(_tree(PIPELINE), "WIRED_STRUCTURAL_HOOKS")
    registered = _hook_names(_tree(HOOKS))
    unknown = sorted(wired - registered)
    assert not unknown, f"WIRED_STRUCTURAL_HOOKS names hooks that do not exist: {unknown}"


def test_the_entry_point_plugin_is_gone() -> None:
    offenders = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in PKG.rglob("*.py")
        if "vllm_ascend_fq" in (text := p.read_text(encoding="utf-8", errors="ignore"))
        for i, line in enumerate(text.splitlines(), 1)
        if "vllm_ascend_fq" in line
    ]
    assert not offenders, f"the removed plugin package is still referenced: {offenders}"


def test_the_scheme_is_registered_for_linear_and_moe() -> None:
    for path, layer_type in ((LINEAR, "linear"), (MOE, "moe")):
        source = path.read_text(encoding="utf-8")
        assert f'@register_scheme(SCHEME_NAME, "{layer_type}")' in source, (
            f"{path.name} must register SCHEME_NAME for {layer_type!r}; the terminal route is "
            "selected by --quantization, so an unregistered scheme is unreachable"
        )


def test_the_vllm_required_quant_method_key_is_tolerated() -> None:
    """A checkpoint's own config.json must be able to select the registered scheme.

    vLLM requires ``quant_method`` inside ``quantization_config``; the pipeline parser must
    ignore that key instead of rejecting it as an unknown setting.
    """
    meta = _str_tuple(_tree(PIPELINE), "_META_BODY_KEYS")
    assert "quant_method" in meta, "_META_BODY_KEYS must list quant_method"
    assert "if key not in _META_BODY_KEYS" in PIPELINE.read_text(encoding="utf-8"), (
        "parse_pipeline_config must filter the metadata keys before validating"
    )


def _declared_extensions() -> set[str]:
    """Compiled modules declared in setup.py.

    They are built at install time, so a source checkout has no ``.py`` for them; inside the
    container the ``.so`` travels with the copied workspace, which is why the copy works out
    of the box. Reading the declaration keeps this audit truthful instead of guessing.
    """
    tree = _tree(ROOT / "setup.py")
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("CMakeExtension", "Extension"):
            for keyword in node.keywords:
                value = keyword.value
                if keyword.arg == "name" and isinstance(value, ast.Constant) and isinstance(value.value, str):
                    found.add(value.value)
    return found


def test_every_import_target_exists() -> None:
    """A dead import hides behind a branch no test walks — exactly how int4 stayed dead."""
    missing: list[str] = []
    extensions = _declared_extensions()
    for path in PKG.rglob("*.py"):
        tree = _tree(path)
        pkg = path.relative_to(ROOT).with_suffix("").parts[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module.split(".") if node.module else []
                if node.level:
                    base = pkg[: len(pkg) - (node.level - 1)]
                    module = list(base) + module
                # only the module must exist; imported names may be symbols
                targets = [".".join(module)]
            else:
                continue
            for target in targets:
                if not target.startswith("vllm_ascend") or target in extensions:
                    continue
                module = ROOT.joinpath(*target.split("."))
                if module.with_suffix(".py").is_file() or (module / "__init__.py").is_file():
                    continue
                if module.parent.is_dir() and any(
                    c.suffix in (".so", ".pyd") for c in module.parent.glob(module.name + ".*")
                ):
                    continue  # compiled extension module
                missing.append(f"{path.relative_to(ROOT)}: {target}")
    assert not missing, "imports point at modules that do not exist: " + "; ".join(sorted(set(missing))[:5])
