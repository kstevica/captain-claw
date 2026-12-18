"""Playbooks for Mac apps: short notes, written ahead of time, on how one app
is laid out and worked — for an agent using the ``mac`` tool (tools/mac.py).

One file per app in ``instructions/mac_playbooks/``::

    ---
    name: Keynote
    bundle: com.apple.Keynote
    aliases: Apple Keynote
    ---
    What the window holds, the routes that work, what to watch for.

The tool adds an app's playbook to the first answer that comes back from that
app in a run, and gives it again when asked (``action="playbook"``). Which app
it was is the Mac's own word (the app's id there), never a guess from what the
agent typed.

A playbook is a hint, not a fact about the person's Mac: versions, languages
and settings differ, and nothing here was read off their screen. It is given
with that said, and the window is right when the two differ. It changes no
rule: what needs the person's yes, and what is never worked, stays the Mac's
to decide (Consent.swift), whatever a playbook says.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DIR = Path(__file__).parent / "instructions" / "mac_playbooks"
AFTER_COPIED = frozenset({"escape"})        # the only keys a playbook may ask for there
CELL_BOX_CHARS = 40
MAX_CHARS = 1500            # one playbook: read at a glance, not a manual
HINT = ("hints written ahead of time, not read off this Mac: when they and the window differ, the window is right; "
        "they change nothing about what the person is asked before, or what is never done")


@dataclass(frozen=True)
class Playbook:
    slug: str
    name: str
    bundles: tuple[str, ...]
    aliases: tuple[str, ...]
    text: str
    # A key to send once what is selected was copied and read (``copied``): Excel keeps the cells marked as
    # copied, and a Return would paste them, until Escape.
    after_copied: str = ""
    # A sheet app: what the outline calls the box a cell is gone to by name ("name box"), lowercase. Its
    # cells themselves are not in the outline (see tools/mac.py, the cells of a sheet).
    cell_box: str = ""

    def note(self) -> str:
        """The playbook as an answer carries it."""
        return f"Playbook for {self.name} ({HINT}):\n{self.text}"


def _norm(name: str) -> str:
    """A name as it is compared: no case, no ".app", and not the year or "(Beta)" some
    apps carry in it ("Adobe Photoshop 2026"). Other numbers stay: they can be the name."""
    out = " ".join(str(name or "").lower().split())
    out = out[:-4] if out.endswith(".app") else out
    return re.sub(r"(?<=\S) (?:20\d\d|\(beta\))$", "", re.sub(r"(?<=\S) \(beta\)$", "", out))


def _unversioned(bundle: str) -> str:
    """An app's id without the version some carry at its end ("com.adobe.PremierePro.25",
    "com.captureone.captureone16", "org.gimp.gimp-3.2")."""
    return re.sub(r"[.-]?\d+(?:\.\d+)*$", "", bundle)


def _parse(path: Path) -> Playbook | None:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        return None
    head, _, body = raw[3:].partition("\n---")
    fields: dict[str, str] = {}
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip().lower()] = value.strip()
    name, text = fields.get("name", ""), body.strip()
    if not name or not text:
        return None

    def many(key: str) -> tuple[str, ...]:
        return tuple(v.strip() for v in fields.get(key, "").split(",") if v.strip())

    return Playbook(slug=path.stem, name=name, bundles=tuple(b.lower() for b in many("bundle")),
                    aliases=many("aliases"), text=text,
                    after_copied=fields.get("after_copied", "") if fields.get("after_copied") in AFTER_COPIED else "",
                    cell_box=" ".join(fields.get("cell_box", "").lower().split())[:CELL_BOX_CHARS])


@lru_cache(maxsize=1)
def every() -> tuple[Playbook, ...]:
    """All playbooks, by name. A file that can't be read as one is left out."""
    found = []
    if DIR.is_dir():
        for path in sorted(DIR.glob("*.md")):
            try:
                book = _parse(path)
            except (OSError, UnicodeDecodeError):
                book = None
            if book is not None:
                found.append(book)
    return tuple(sorted(found, key=lambda b: b.name.lower()))


def names() -> list[str]:
    return [b.name for b in every()]


def for_app(*, bundle: str = "", name: str = "") -> Playbook | None:
    """The playbook for the app the Mac worked: by its id there, else by its name as the Mac gave it."""
    bundle = str(bundle or "").strip().lower()
    for one in dict.fromkeys((bundle, _unversioned(bundle))) if bundle else ():
        for book in every():
            if one in book.bundles:
                return book
    want = _norm(name)
    if want:
        for book in every():
            if want == _norm(book.name) or want in (_norm(a) for a in book.aliases):
                return book
    return None


def asked_for(name: str) -> Playbook | None:
    """The playbook an agent asks for by name: the app's name or another name for it,
    else the one playbook whose name holds what was typed."""
    book = for_app(name=name)
    if book is not None:
        return book
    want = _norm(name)
    if len(want) < 3:
        return None
    close = [b for b in every() if want in _norm(b.name) or any(want in _norm(a) for a in b.aliases)]
    return close[0] if len(close) == 1 else None
