"""The process registry is saved through a temp file of its own per write.

With one shared ".tmp" name, two saves at once truncated each other's file;
one rename put a half-written registry in place and the other failed with
"No such file or directory". Each save now has its own temp file."""

from __future__ import annotations

import json
import threading

import pytest

from captain_claw.flight_deck import server


@pytest.fixture()
def registry_file(tmp_path, monkeypatch):
    path = tmp_path / ".processes.json"
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", path)
    return path


def test_saves_and_leaves_no_temp_file(registry_file):
    server._save_process_registry({"a": {"port": 1}})
    assert json.loads(registry_file.read_text()) == {"a": {"port": 1}}
    assert [p.name for p in registry_file.parent.iterdir()] == [".processes.json"]


def test_many_saves_at_once_all_succeed_and_the_file_is_whole(registry_file):
    errors: list[BaseException] = []
    big = {f"agent-{i}": {"port": 20000 + i, "note": "x" * 2000} for i in range(40)}

    def save(n: int) -> None:
        try:
            for _ in range(15):
                server._save_process_registry({**big, "writer": {"n": n}})
        except BaseException as exc:     # noqa: BLE001 — the test reports it
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    data = json.loads(registry_file.read_text())
    assert data["writer"]["n"] in range(8) and len(data) == 41
    assert [p.name for p in registry_file.parent.iterdir()] == [".processes.json"]


def test_a_failed_save_cleans_its_temp_file(registry_file, monkeypatch):
    def boom(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr(server.os, "replace", boom)
    with pytest.raises(OSError):
        server._save_process_registry({"a": {}})
    assert list(registry_file.parent.iterdir()) == []
