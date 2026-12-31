"""Generic name -> class registry (mirrors AMCT's Registry for dtypes/algorithms)."""

from __future__ import annotations

from typing import Any


class Registry:
    """Tiny name->class registry with explicit, fail-fast lookup."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, type[Any]] = {}

    def register(self, key: str):
        def _wrap(cls: type[Any]) -> type[Any]:
            if key in self._items:
                raise ValueError(f"{self.name} {key!r} is already registered by {self._items[key]!r}.")
            self._items[key] = cls
            return cls

        return _wrap

    def get(self, key: str) -> type[Any]:
        if key not in self._items:
            raise KeyError(
                f"Unknown {self.name} {key!r}. Registered: {sorted(self._items)}."
            )
        return self._items[key]

    def names(self) -> list[str]:
        return sorted(self._items)


DTYPE_REGISTRY = Registry("dtype")
ALGO_REGISTRY = Registry("algorithm")


def register_dtypes() -> None:
    """Import every dtype module for registration side effects (idempotent)."""
    from .dtypes import hifp, identity, int as int_dtype, mxfp  # noqa: F401
