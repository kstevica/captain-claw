"""A module alias that imports its module the first time it is used.

Every agent imports every tool module at startup, used or not. A tool that
keeps its helper module under an alias (``from captain_claw import docx_ops as
D``) pulled the helper's libraries in with it: python-docx, python-pptx,
openpyxl, xlsxwriter and numpy, ~15 MB in a process that may never touch an
Office file. ``D = lazy_module("captain_claw.docx_ops")`` gives the same alias,
and the import happens at the first ``D.something``.

Setting or deleting an attribute on the alias does it on the real module, so
``monkeypatch.setattr(docx_tool.D, ...)`` and ``patch.object`` keep working.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


class _LazyModule:
    __slots__ = ("_lazy_name", "_lazy_module")

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_lazy_name", name)
        object.__setattr__(self, "_lazy_module", None)

    def _lazy_load(self) -> ModuleType:
        module = object.__getattribute__(self, "_lazy_module")
        if module is None:
            # import_module holds the import system's per-module lock, so two
            # threads arriving at once get one module.
            module = importlib.import_module(object.__getattribute__(self, "_lazy_name"))
            object.__setattr__(self, "_lazy_module", module)
        return module

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._lazy_load(), attr)

    def __setattr__(self, attr: str, value: Any) -> None:
        setattr(self._lazy_load(), attr, value)

    def __delattr__(self, attr: str) -> None:
        delattr(self._lazy_load(), attr)

    def __dir__(self) -> list[str]:
        return dir(self._lazy_load())

    def __repr__(self) -> str:
        name = object.__getattribute__(self, "_lazy_name")
        loaded = object.__getattribute__(self, "_lazy_module") is not None
        return f"<lazy module {name!r}{'' if loaded else ' (not loaded yet)'}>"


def lazy_module(name: str) -> Any:
    """An alias for module *name* that imports it on first attribute use."""
    return _LazyModule(name)
