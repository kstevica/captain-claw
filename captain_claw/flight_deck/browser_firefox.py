"""Captain for Firefox: the Chrome extension's files with Firefox's manifest.

There is one extension. ``browser-extension/chrome`` holds its code, and
``browser-extension/firefox`` holds only what Firefox needs of its own: the
manifest (a sidebar instead of the side panel, no debugger or pageCapture,
webRequest for the network log, its add-on id) and its README. The code
decides what differs at run time (``lib/browser.js``).

A build is the Chrome folder's files, Firefox's manifest — with the Chrome
manifest's version, so a release bumps one file — and Firefox's README.

Release Firefox installs only add-ons Mozilla signed. A signed build
(``scripts/firefox-extension.sh sign``) lands in
``browser-extension/firefox/signed/``; Flight Deck hands out the newest one
(``/fd/clip/extension.xpi``: clicking it in Firefox installs it). The
unsigned build (``/fd/clip/extension-firefox.zip``) is for trying a change:
``about:debugging`` → Load Temporary Add-on, gone when Firefox restarts.

    python -m captain_claw.flight_deck.browser_firefox build <folder>
"""

from __future__ import annotations

import io
import json
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath

# Kept out of a build: the Chrome manifest (Firefox's replaces it) and the
# Chrome README (Firefox's replaces it).
_REPLACED = {"manifest.json", "README.md"}

_SIGNED_RE = re.compile(r"(\d+(?:\.\d+){0,3})\.xpi$", re.IGNORECASE)


def _roots() -> list[Path]:
    here = Path(__file__).resolve()
    return [here.parents[2], here.parents[1]]


def chrome_dir() -> Path | None:
    for base in _roots():
        cand = base / "browser-extension" / "chrome"
        if (cand / "manifest.json").is_file():
            return cand
    return None


def firefox_dir() -> Path | None:
    for base in _roots():
        cand = base / "browser-extension" / "firefox"
        if (cand / "manifest.json").is_file():
            return cand
    return None


def _version_key(version: str) -> tuple[int, ...]:
    parts = str(version or "").strip().split(".")
    if not parts or not all(p.isdigit() for p in parts) or len(parts) > 4:
        return ()
    return tuple(int(p) for p in parts)


def manifest() -> dict | None:
    """Firefox's manifest for this checkout: its own keys, the Chrome manifest's version."""
    chrome, firefox = chrome_dir(), firefox_dir()
    if chrome is None or firefox is None:
        return None
    try:
        base = json.loads((chrome / "manifest.json").read_text("utf-8"))
        own = json.loads((firefox / "manifest.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    own["version"] = str(base.get("version") or own.get("version") or "0.0.0")
    return own


def version() -> str:
    """The version a build of this checkout has ("" = it can't be built)."""
    m = manifest()
    return str(m.get("version") or "") if m else ""


def files() -> list[tuple[str, bytes]]:
    """Every file of a build: (path inside the add-on, its bytes), sorted."""
    chrome, firefox, m = chrome_dir(), firefox_dir(), manifest()
    if chrome is None or firefox is None or m is None:
        return []
    out: dict[str, bytes] = {}
    for p in sorted(chrome.rglob("*")):
        rel = p.relative_to(chrome)
        if not p.is_file() or any(part.startswith(".") for part in rel.parts) or rel.as_posix() in _REPLACED:
            continue
        out[rel.as_posix()] = p.read_bytes()
    out["manifest.json"] = (json.dumps(m, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    readme = firefox / "README.md"
    if readme.is_file():
        out["README.md"] = readme.read_bytes()
    return sorted(out.items())


def zip_bytes(folder: str = "") -> bytes:
    """The unsigned build as a zip (under *folder*/ when given; an add-on
    itself — what Firefox and web-ext take — has its files at the root)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, data in files():
            zf.writestr(str(PurePosixPath(folder, rel)) if folder else rel, data)
    return buf.getvalue()


def build(target: Path) -> Path:
    """Write the unsigned build into *target* (emptied of an earlier build first)."""
    target = Path(target)
    got = files()
    if not got:
        raise RuntimeError("No browser-extension/chrome and browser-extension/firefox here to build from.")
    if target.exists():
        if not (target / "manifest.json").is_file() and any(target.iterdir()):
            raise RuntimeError(f"{target} isn't empty and isn't an earlier build — not touching it.")
        for p in sorted(target.rglob("*"), reverse=True):
            p.unlink() if p.is_file() or p.is_symlink() else p.rmdir()
    target.mkdir(parents=True, exist_ok=True)
    for rel, data in got:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return target


def signed_xpi() -> tuple[Path, str] | None:
    """The newest build Mozilla signed (``firefox/signed/*-<version>.xpi``) and its version."""
    firefox = firefox_dir()
    if firefox is None or not (firefox / "signed").is_dir():
        return None
    best: tuple[tuple[int, ...], Path, str] | None = None
    for p in (firefox / "signed").glob("*.xpi"):
        m = _SIGNED_RE.search(p.name)
        key = _version_key(m.group(1)) if m else ()
        if key and (best is None or key > best[0]):
            best = (key, p, m.group(1))
    return (best[1], best[2]) if best else None


def signed_version() -> str:
    """The version of the signed build this deck hands out ("" = none)."""
    got = signed_xpi()
    return got[1] if got else ""


def is_firefox(browser: str) -> bool:
    """Whether a browser's name ("Firefox on macOS") is Firefox's."""
    return "firefox" in str(browser or "").lower()


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "build":
        out = build(Path(argv[1]))
        print(f"Captain for Firefox {version()} → {out}")
        return 0
    if argv == ["version"]:
        print(version())
        return 0
    print("usage: python -m captain_claw.flight_deck.browser_firefox build <folder> | version", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
