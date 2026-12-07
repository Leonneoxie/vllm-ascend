"""Version/API compatibility probes.

The fake-quant overlay has to survive vllm-ascend moving under it: config class
names, Linear base classes and hook signatures all drift between releases.
Every probe here returns ``None``/``False`` instead of raising, so a caller can
degrade with an explicit message rather than a traceback at import time.
"""

from __future__ import annotations

import importlib
from typing import Any


def vllm_ascend_version() -> str:
    try:
        from vllm_ascend import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001 - version is informational only
        return "unknown"


def import_attr(dotted: str) -> Any | None:
    """``"pkg.mod:Attr"`` or ``"pkg.mod.Attr"`` -> object, or ``None`` if absent."""
    if not dotted:
        return None
    module_path, _, attr = dotted.partition(":")
    if not attr:
        module_path, _, attr = dotted.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except Exception:  # noqa: BLE001 - optional dependency
        return None
    return getattr(module, attr, None)


def native_quant_config_class(method: str) -> type | None:
    """The registered config class for ``method`` in *this* tree, or ``None``."""
    try:
        from vllm.model_executor.layers.quantization import get_quantization_config

        return get_quantization_config(method)
    except Exception:  # noqa: BLE001 - method may not exist in this version
        return None


def linear_base_types() -> tuple[type, ...]:
    """Accepted Linear base classes (vLLM's plus any Ascend-specific ones)."""
    types: list[type] = []
    for dotted in (
        "vllm.model_executor.layers.linear:LinearBase",
        "vllm_ascend.ops.linear:AscendLinearBase",
        "vllm_ascend.ops.linear:AscendLinear",
    ):
        cls = import_attr(dotted)
        if isinstance(cls, type) and cls not in types:
            types.append(cls)
    if not types:  # last resort: anything with a weight attribute is treated as Linear
        return ()
    return tuple(types)


def module_available(module_path: str) -> bool:
    """Cheap existence check so optional hooks do not raise on import."""
    import importlib.util

    try:
        return importlib.util.find_spec(module_path) is not None
    except (ImportError, ValueError):
        return False


def resolve_hook(spec: str) -> tuple[type, str]:
    """``"pkg.mod:Class.method"`` -> ``(Class, "method")``; raises with a clear message."""
    if not spec:
        raise ValueError("empty hook spec")
    module_path, _, tail = spec.partition(":")
    if not tail:
        module_path, _, tail = spec.rpartition(".")
    if "." not in tail:
        raise ValueError(f"hook {spec!r} must name 'Class.method'")
    class_name, _, method = tail.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except Exception as exc:  # noqa: BLE001 - surface the real reason
        raise ImportError(f"hook module {module_path!r} is not importable: {exc}") from exc
    cls = getattr(module, class_name, None)
    if not isinstance(cls, type):
        raise ImportError(f"hook class {module_path}:{class_name} not found")
    if not hasattr(cls, method):
        raise AttributeError(f"hook method {class_name}.{method} not found")
    return cls, method


def has_method(obj: Any, name: str) -> bool:
    return callable(getattr(obj, name, None))


def probe_module(module_path: str) -> tuple[str, str | None]:
    """Decide whether a hook target exists by *importing* it, not by guessing.

    ``find_spec`` is unreliable for lazily registered packages (vLLM resolves some model
    modules through a package ``__getattr__``), so it reported "absent" for a module that
    imports fine. Importing gives three honest outcomes:

    ``("ok", None)``      module imports; the hook can be installed
    ``("absent", None)``  the module or its package genuinely is not in this tree
    ``("error", detail)`` it exists but is not ready (or broken); retry is meaningful
    """
    import importlib

    try:
        importlib.import_module(module_path)
        return "ok", None
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if (missing == module_path or missing.startswith(module_path + ".")
                or missing == module_path.split(".")[0]):
            return "absent", None
        return "error", f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - any import-time failure is "not ready"
        return "error", f"{type(exc).__name__}: {exc}"

