"""Captain for Firefox: the Chrome extension's code with Firefox's manifest
(browser_firefox.py), and the signed build a deck hands out."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pytest

from captain_claw.flight_deck import browser_firefox as bf

# What Firefox has no use for: Chrome's side panel, its debugger and pageCapture.
CHROME_ONLY = {"sidePanel", "debugger", "pageCapture"}


def _chrome_manifest() -> dict:
    return json.loads((bf.chrome_dir() / "manifest.json").read_text("utf-8"))


def test_firefoxs_manifest_takes_chromes_version_and_its_own_keys():
    m = bf.manifest()
    assert m is not None and m["manifest_version"] == 3
    assert m["version"] == _chrome_manifest()["version"] == bf.version()
    gecko = m["browser_specific_settings"]["gecko"]
    assert gecko["id"] == "captain-for-firefox@captain-claw.com"
    assert tuple(int(p) for p in gecko["strict_min_version"].split(".")[:1]) >= (140,)
    assert {"websiteContent", "websiteActivity"} <= set(gecko["data_collection_permissions"]["required"])
    assert m["sidebar_action"]["default_panel"] == "sidepanel.html"
    assert m["background"] == {"scripts": ["background.js"], "type": "module"}
    assert "_execute_sidebar_action" in m["commands"]
    # addons.mozilla.org refuses a longer one.
    assert len(m["description"]) <= 250
    # Its own policy: Firefox's default adds upgrade-insecure-requests, which
    # turns a deck's ws:// (and LAN http://) into wss:// / https:// that fail.
    csp = m["content_security_policy"]["extension_pages"]
    assert "upgrade-insecure-requests" not in csp and "script-src 'self'" in csp and "unsafe" not in csp


def test_firefox_asks_for_what_chrome_does_save_chromes_own():
    """A permission added to Chrome's manifest has to be added to Firefox's
    too (or named here as Chrome's own)."""
    chrome, firefox = _chrome_manifest(), bf.manifest()
    missing = set(chrome["permissions"]) - set(firefox["permissions"]) - CHROME_ONLY
    assert not missing, f"Firefox's manifest lacks {sorted(missing)}"
    assert not set(firefox["permissions"]) & CHROME_ONLY
    assert firefox["optional_host_permissions"] == chrome["optional_host_permissions"]
    assert "host_permissions" not in firefox


def test_a_build_is_chromes_files_with_firefoxs_manifest_and_readme():
    files = dict(bf.files())
    chrome = bf.chrome_dir()
    assert json.loads(files["manifest.json"]) == bf.manifest()
    assert files["README.md"] == (bf.firefox_dir() / "README.md").read_bytes()
    assert files["hands.js"] == (chrome / "hands.js").read_bytes()
    assert {"background.js", "sidepanel.html", "sidepanel.js", "lib/browser.js", "lib/snapshot.js"} <= set(files)
    assert not any(p.startswith(".") or "/." in p for p in files)


def test_every_file_firefox_loads_is_in_the_build():
    files = dict(bf.files())
    m = json.loads(files["manifest.json"])
    wanted = {*m["background"]["scripts"], m["sidebar_action"]["default_panel"], *m["icons"].values()}
    for page in [p for p in wanted if p.endswith(".html")]:
        wanted |= set(re.findall(r'(?:src|href)="([^":#?]+)"', files[page].decode()))
    todo, seen = [p for p in wanted if p.endswith(".js")], set()
    while todo:
        rel = todo.pop()
        if rel in seen or rel not in files:
            continue
        seen.add(rel)
        text = files[rel].decode()
        found = re.findall(r"""\bfrom\s*['"](\.{1,2}/[^'"]+)['"]""", text)
        found += re.findall(r"""\bimport\s*\(\s*['"](\.{1,2}/[^'"]+)['"]""", text)
        found += re.findall(r"""\bfiles:\s*\[\s*['"]([^'"]+\.js)['"]""", text)
        for f in found:
            target = (Path(rel).parent / f).as_posix() if f.startswith(".") else f
            parts: list[str] = []
            for part in target.split("/"):
                if part == "..":
                    parts.pop()
                elif part not in ("", "."):
                    parts.append(part)
            todo.append("/".join(parts))
        wanted |= set(todo)
    assert {"lib/browser.js", "lib/snapshot.js", "hands-page.js"} <= wanted
    missing = sorted(p for p in wanted if p not in files)
    assert not missing, f"Firefox would load files the build lacks: {missing}"


def test_build_writes_a_folder_and_never_one_it_didnt_make(tmp_path):
    out = bf.build(tmp_path / "ff")
    assert json.loads((out / "manifest.json").read_text())["browser_specific_settings"]["gecko"]["id"]
    (out / "stale.js").write_text("old")
    bf.build(out)   # over an earlier build: emptied first
    assert not (out / "stale.js").exists() and (out / "sidepanel.js").is_file()
    other = tmp_path / "mine"
    other.mkdir()
    (other / "notes.txt").write_text("keep")
    with pytest.raises(RuntimeError):
        bf.build(other)
    assert (other / "notes.txt").read_text() == "keep"


def test_the_zip_is_an_add_on_with_its_files_at_the_root():
    names = zipfile.ZipFile(io.BytesIO(bf.zip_bytes())).namelist()
    assert "manifest.json" in names and "lib/browser.js" in names
    assert all(not n.startswith("captain-for-") for n in names)
    assert "captain-for-firefox/manifest.json" in zipfile.ZipFile(io.BytesIO(bf.zip_bytes("captain-for-firefox"))).namelist()


def _signed(tmp_path: Path, monkeypatch, *names: str) -> Path:
    ff = tmp_path / "firefox"
    (ff / "signed").mkdir(parents=True)
    (ff / "manifest.json").write_text("{}")
    for n in names:
        (ff / "signed" / n).write_bytes(b"PK " + n.encode())
    monkeypatch.setattr(bf, "firefox_dir", lambda: ff)
    return ff


def test_the_newest_signed_build_is_picked_by_its_number(tmp_path, monkeypatch):
    ff = _signed(tmp_path, monkeypatch, "captain_for_firefox-0.9.0.xpi", "captain-for-firefox-0.10.0.xpi",
                 "captain-for-firefox.xpi", "notes-0.99.0.txt")
    assert bf.signed_xpi() == (ff / "signed" / "captain-for-firefox-0.10.0.xpi", "0.10.0")
    assert bf.signed_version() == "0.10.0"


def test_no_signed_build_no_version(tmp_path, monkeypatch):
    _signed(tmp_path, monkeypatch)
    assert bf.signed_xpi() is None and bf.signed_version() == ""
    monkeypatch.setattr(bf, "firefox_dir", lambda: None)
    assert bf.signed_version() == ""


def test_a_browser_is_firefox_by_its_name():
    assert bf.is_firefox("Firefox on macOS") and bf.is_firefox("firefox")
    assert not bf.is_firefox("Chrome on Windows") and not bf.is_firefox("") and not bf.is_firefox(None)  # type: ignore[arg-type]
