"""An agent process doesn't load what it may never use.

Every agent imports every tool module at startup. Libraries those modules
imported with them (desktop control, OpenCV, the global hotkey listener, the
Office libraries) and the embedding model loaded by the startup re-embed check
made an idle agent ~275 MB on a Mac; each is now loaded the first time it is
needed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import captain_claw

REPO = Path(captain_claw.__file__).resolve().parent.parent

# Libraries an idle agent must not hold. numpy is left out: a core dependency
# some modules may reasonably import.
HEAVY = ("pyautogui", "pynput", "cv2", "docx", "pptx", "openpyxl", "xlsxwriter", "model2vec", "litellm")


def test_importing_the_agent_loads_none_of_the_heavy_libraries():
    code = (
        "import json, sys\n"
        "import captain_claw.web_server, captain_claw.tools, captain_claw.web.hotkey_daemon\n"
        f"print(json.dumps(sorted(m for m in {HEAVY!r} if m in sys.modules)))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         cwd=str(REPO), timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


# ── lazy_module ──────────────────────────────────────────────────────────────


def test_lazy_module_imports_on_first_use_and_forwards_writes(monkeypatch):
    from captain_claw.lazy_module import lazy_module

    name = "captain_claw.office_op_names"
    monkeypatch.delitem(sys.modules, name, raising=False)
    alias = lazy_module(name)
    assert name not in sys.modules
    assert "not loaded yet" in repr(alias)

    assert alias.DOCX_OPS[0] == "replace"
    real = sys.modules[name]

    monkeypatch.setattr(alias, "DOCX_OPS", ("x",))
    assert real.DOCX_OPS == ("x",)  # set on the module, not on the alias
    monkeypatch.undo()
    assert real.DOCX_OPS[0] == "replace"


def test_office_tools_keep_their_schemas_without_loading_the_helpers():
    from captain_claw.office_op_names import DOCX_OPS, PPTX_OPS, PPTX_POSITIONS, XLSX_OPS
    from captain_claw.tools.docx_tool import DocxTool
    from captain_claw.tools.pptx_tool import PptxTool
    from captain_claw.tools.xlsx_tool import XlsxTool

    assert json.dumps(DocxTool.parameters).count('"comment"') >= 1
    assert list(DOCX_OPS) in _enums(DocxTool.parameters)
    assert list(XLSX_OPS) in _enums(XlsxTool.parameters)
    assert list(PPTX_OPS) in _enums(PptxTool.parameters)
    assert list(PPTX_POSITIONS) in _enums(PptxTool.parameters)

    # The helper modules still answer under their old names.
    from captain_claw import docx_ops, pptx_ops, xlsx_ops

    assert docx_ops.OPS is DOCX_OPS and xlsx_ops.OPS is XLSX_OPS and pptx_ops.OPS is PPTX_OPS
    assert pptx_ops._POSITIONS is PPTX_POSITIONS


def _enums(schema) -> list[list]:
    found = []
    if isinstance(schema, dict):
        if isinstance(schema.get("enum"), list):
            found.append(schema["enum"])
        for value in schema.values():
            found.extend(_enums(value))
    elif isinstance(schema, list):
        for value in schema:
            found.extend(_enums(value))
    return found


# ── desktop control ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_desktop_action_reports_a_missing_pyautogui_at_first_use(monkeypatch):
    from captain_claw.tools import desktop_action as da

    monkeypatch.setattr(da, "_HAS_PYAUTOGUI", None)
    monkeypatch.setattr(da, "pyautogui", None)
    monkeypatch.setitem(sys.modules, "pyautogui", None)  # import raises ImportError

    result = await da.DesktopActionTool().execute(action="mouse_position")
    assert not result.success and "pyautogui" in (result.error or "")
    assert da._HAS_PYAUTOGUI is False  # tried once, remembered


# ── hotkey listener ──────────────────────────────────────────────────────────


def test_a_deck_agent_listens_only_when_its_config_sets_the_hotkey(monkeypatch):
    from captain_claw.config import ScreenCaptureToolConfig
    from captain_claw.web.hotkey_daemon import _deck_agent_without_own_hotkey

    default = ScreenCaptureToolConfig()
    explicit = ScreenCaptureToolConfig(hotkey_enabled=True)
    assigned = ScreenCaptureToolConfig()
    assigned.hotkey_enabled = True  # how Old Man turns it on (old_man.py)

    monkeypatch.delenv("FD_AGENT_SLUG", raising=False)
    assert not _deck_agent_without_own_hotkey(default)  # run on its own: the default stands

    monkeypatch.setenv("FD_AGENT_SLUG", "some-agent")
    assert _deck_agent_without_own_hotkey(default)
    assert not _deck_agent_without_own_hotkey(explicit)
    assert not _deck_agent_without_own_hotkey(assigned)


def test_importing_the_hotkey_daemon_does_not_import_pynput():
    code = (
        "import sys\n"
        "import captain_claw.web.hotkey_daemon as h\n"
        "print('pynput' in sys.modules, h._HAS_PYNPUT)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         cwd=str(REPO), timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False None"


# ── embedding model ──────────────────────────────────────────────────────────


class _CountingProvider:
    provider_id = "fake"
    model = "m"

    def __init__(self) -> None:
        self.calls = 0

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0, 0.0, 0.0] for _ in texts]


def _index(tmp_path: Path, provider: _CountingProvider):
    from captain_claw.semantic_memory import SemanticMemoryIndex, _EmbeddingProviderChain

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session_db = tmp_path / "sessions.db"
    session_db.touch()
    index = SemanticMemoryIndex(
        db_path=tmp_path / "memory.db", session_db_path=session_db, workspace_path=workspace,
        index_workspace=False, index_sessions=False, auto_sync_on_search=False, layered_summaries=False,
        embedding_chain=_EmbeddingProviderChain([provider]),
    )
    deadline = time.time() + 10
    while index._sync_running and time.time() < deadline:  # the startup sync
        time.sleep(0.02)
    assert not index._sync_running
    return index


def test_startup_check_loads_no_model_when_nothing_is_stale(tmp_path):
    provider = _CountingProvider()
    index = _index(tmp_path, provider)
    try:
        assert provider.calls == 0  # empty index: the startup pass didn't probe

        index.upsert_text(source="workspace", reference="r1", path="notes.md", text="the harbour opens at six")
        assert provider.calls >= 1
        provider.calls = 0
        assert index._reembed_stale_chunks() == 0
        assert provider.calls == 0  # every vector is the active provider's: no probe

        with index._db_lock:
            index._conn.execute("UPDATE memory_embeddings SET provider_key = 'other:x'")
            index._conn.commit()
        assert index._reembed_stale_chunks() >= 1  # a stale vector: probe and re-embed
        assert provider.calls >= 2
        assert index._embeddings_current()

        with index._db_lock:
            index._conn.execute("DELETE FROM memory_embeddings")
            index._conn.commit()
        assert not index._embeddings_current()  # a chunk without a vector is stale too
    finally:
        index.close()
