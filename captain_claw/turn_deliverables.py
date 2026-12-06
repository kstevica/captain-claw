"""Which files a chat turn may send back to the user: its deliverables.

A turn's tool outputs are untrusted text. A Drive download, a web page, an
email body or a vision model's description of a page can carry a line like
``Path: /Users/me/secret.pdf``, and a bridge that sends every file named on a
``Path:`` line sends that file into the chat. Channel bridges (Telegram, the
CLI bridges, WhatsApp) therefore send only files that are:

* inside the agent's own ``saved/`` area: never ``scripts/``, ``tools/`` or
  ``skills/`` (working code), never ``downloads/`` (inputs the agent fetched),
  never a hidden folder, never reached through a link leaving the area;
* created or changed during this turn;
* and, unless a file-making tool reported them (image_gen, termux,
  pocket_tts, a browser screenshot), named by the reply ("here's report.docx")
  — :func:`named_new_files` walks the folder itself, so no text can name a
  file into it.
"""

from __future__ import annotations

import os
import re
import stat
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# saved/ folders that never hold deliverables: working code, and inputs the
# agent fetched (a Drive file it summarises isn't sent back unasked).
WORKING_DIRS = ("scripts", "tools", "skills", "downloads")
# Tools whose "Path:" MP3 is speech made FOR the user (sent / played on every
# chat surface): local pocket_tts and the Soniox audio tool's speak action.
# (audio transcribe prints "Source:", never "Path:" — the input stays put.)
SPEECH_TOOLS: frozenset[str] = frozenset({"pocket_tts", "audio"})


def saved_root_of(agent: Any) -> Path | None:
    """The agent's ``saved/`` folder, or None when it can't be told."""
    try:
        return Path(agent.tools.get_saved_base_path(create=False)).resolve()
    except Exception:
        return None


def has_file_named(agent: Any, name: str, *, scan_limit: int = 20_000) -> bool:
    """Whether the agent has the file a reply names: the path as written
    (workspace- or saved-relative, or absolute), else a file of that name
    anywhere under ``saved/``. True when it can't tell — no ``saved/``, a
    vfs: or ~ path, more than *scan_limit* files to look through — so a
    caller asking "is it missing?" never acts on a guess
    (fabrication_guard.missing_files)."""
    raw = str(name or "").strip().replace("\\", "/")
    root = saved_root_of(agent)
    if not raw or root is None or not root.is_dir() or raw.startswith(("vfs:", "~")):
        return True
    given = Path(raw)
    try:
        if given.is_absolute():
            if given.exists():
                return True
        elif (root.parent / given).exists() or (root / given).exists():
            return True
    except OSError:
        return True
    wanted = given.name.lower()
    looked = 0
    for _dirpath, _dirs, files in os.walk(root):
        if any(f.lower() == wanted for f in files):
            return True
        looked += len(files)
        if looked > scan_limit:
            return True
    return False


def turn_started_at(session: Any, turn_start_idx: int) -> float:
    """Epoch seconds the turn began: the timestamp of its first message (the
    user's), or 0.0 when unknown."""
    try:
        msg = session.messages[max(0, int(turn_start_idx))]
        stamp = datetime.fromisoformat(str(msg.get("timestamp") or "").replace("Z", "+00:00"))
    except Exception:
        return 0.0
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.timestamp()


def _is_working_dir(root: Path, name: str, dirs: tuple[str, ...] = WORKING_DIRS) -> bool:
    """Is ``root/name`` one of *dirs* (the WORKING_DIRS)? By spelling (NFC,
    casefold) and by identity: a case-insensitive file system opens
    "Downloads/" or "downloadſ/" (long s) as downloads/, and realpath keeps
    the spelling."""
    if unicodedata.normalize("NFC", name).casefold() in dirs:
        return True
    try:
        st = (root / name).stat()
    except OSError:
        return True  # can't tell: not a deliverable
    for wd in dirs:
        try:
            wst = (root / wd).stat()
        except OSError:
            continue
        if (st.st_dev, st.st_ino) == (wst.st_dev, wst.st_ino):
            return True
    return False


def is_deliverable(path: Any, saved_root: Any, *, since: float = 0.0) -> bool:
    """A regular file inside ``saved_root`` (links resolved), in a folder that
    holds deliverables (not a working dir, nothing hidden), modified at or
    after ``since`` when given."""
    try:
        root = Path(os.path.realpath(os.fspath(saved_root)))
        real = Path(os.path.realpath(os.fspath(path)))
        rel = real.relative_to(root)
    except (ValueError, OSError, TypeError):
        return False
    parts = rel.parts
    if len(parts) < 2 or any(p.startswith(".") for p in parts) or _is_working_dir(root, parts[0]):
        return False
    try:
        st = real.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    return not since or st.st_mtime >= since


def keep_deliverables(paths: list[Path], saved_root: Path | None, *, since: float = 0.0) -> list[Path]:
    """The paths that are deliverables (all of them dropped without a root)."""
    if saved_root is None:
        return []
    return [p for p in paths if is_deliverable(p, saved_root, since=since)]


def named_new_files(agent: Any, reply: str, since: float, extensions: set[str]) -> list[Path]:
    """Files this session wrote during the turn (under
    ``saved/<category>/<session>/``, modified at or after *since*) that the
    reply names by their whole file name — "here's report.docx". Not
    scripts, tools, skills or downloads; only the given extensions."""
    text = str(reply or "").lower()
    if not text or since <= 0:
        return []
    ext_re = re.compile(
        r"\.(?:" + "|".join(sorted(re.escape(e.lstrip(".")) for e in extensions)) + r")\b", re.IGNORECASE)
    if not ext_re.search(text):
        return []
    try:
        base = Path(agent.tools.get_saved_base_path(create=False))
        slug = agent._current_session_slug()
    except Exception:
        return []
    if not base.is_dir() or not slug:
        return []
    found: list[tuple[float, Path]] = []
    for category in base.iterdir():
        folder = category / slug
        if category.name.startswith(".") or _is_working_dir(base, category.name) or not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            try:
                if path.suffix.lower() not in extensions or not path.is_file():
                    continue
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if mtime < since or not is_deliverable(path, base, since=since):
                continue
            if re.search(r"(?<![\w.-])" + re.escape(path.name.lower()) + r"(?![\w-])", text):
                found.append((mtime, path))
    found.sort()
    return [p for _m, p in found]


# saved/ folders whose new files get no card in the web chat: working code and
# inputs (WORKING_DIRS), scratch (tmp/), video frames, and media/ — the user's
# uploads and the browser's screenshots land there; the tools that make
# pictures there show them themselves.
CARD_SKIP_DIRS = WORKING_DIRS + ("tmp", "media", "video_frames")
# A turn that wrote more than this gets cards for its newest files only.
TURN_FILES_MAX = 12

# What a document tool says when it made or saved a file: docx, xlsx and pptx
# ("Created <path> (N bytes…", "Saved: <path>", "Saved in place: <path>") and
# write ("Written N chars (M lines) to <path>").
_MADE_LINE_RES = (
    re.compile(r"^Created (.+?) \(\d[\d,]* bytes"),
    re.compile(r"^Saved(?: in place)?: (.+?)(?: \(the original .* is unchanged\))?$"),
    re.compile(r"^Written \d+ chars \(\d+ lines?\) to (.+?)(?: \(requested: .*\))?$"),
)
DOCUMENT_TOOLS = frozenset({"docx", "xlsx", "pptx"})
# write also makes scripts and working data: a card only for what reads as a
# document.
WRITE_CARD_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".csv", ".tsv", ".html", ".htm"})


def tool_made_files(messages: list[dict], saved_root: Path | None, since: float, *,
                    session_slug: str = "", limit: int = TURN_FILES_MAX) -> list[Path]:
    """Files this turn's document tools said they made or saved (docx, xlsx,
    pptx; write for documents), in ``saved/`` and modified at or after
    *since* — tmp/ included: a document written under a bare name lands in
    ``saved/tmp/<session>/`` and is the person's file all the same, though
    :func:`new_files_this_turn` passes tmp/ over as scratch.

    *messages*: the turn's session messages (only ``role: tool`` ones are
    read). *session_slug*: only that session's own folders
    (``saved/<category>/<slug>/``) — a member's or a public session's turn.
    Oldest report first, each file once, at most *limit* (the newest)."""
    if since <= 0 or saved_root is None or limit <= 0:
        return []
    root = Path(os.path.realpath(os.fspath(saved_root)))
    base = root.parent
    found: list[Path] = []
    seen: set[str] = set()
    for msg in messages:
        if str(msg.get("role", "")) != "tool":
            continue
        tool = str(msg.get("tool_name", "")).strip().lower()
        if tool not in DOCUMENT_TOOLS and tool != "write":
            continue
        content = str(msg.get("content", "") or "")
        if content.lstrip().lower().startswith("error"):
            continue
        for line in content.splitlines()[:3]:
            raw = next((m.group(1).strip() for rx in _MADE_LINE_RES if (m := rx.match(line.strip()))), "")
            if not raw or raw.startswith(("vfs:", "~")):
                continue
            path = Path(raw)
            if not path.is_absolute():
                path = base / path
            if tool == "write" and path.suffix.lower() not in WRITE_CARD_EXTENSIONS:
                continue
            try:
                real = Path(os.path.realpath(path))
                rel = real.relative_to(root)
            except (ValueError, OSError):
                continue
            if session_slug and (len(rel.parts) < 3 or rel.parts[1] != session_slug):
                continue
            if str(real) in seen or not is_deliverable(real, root, since=since):
                continue
            seen.add(str(real))
            found.append(real)
    return found[-limit:]
# Bound on the entries one scan looks at (a saved/ folder of months of work).
_SCAN_MAX_ENTRIES = 20000


def new_files_this_turn(
    agent: Any, since: float, *, own_session_only: bool = False, limit: int = TURN_FILES_MAX,
) -> list[Path]:
    """Every file the turn made or changed in the agent's ``saved/`` area —
    by any tool, a shell command or a script — oldest first, at most *limit*
    (the newest). Not in CARD_SKIP_DIRS, nothing hidden, nothing reached
    through a link leaving the area, modified at or after *since*.

    *own_session_only* (a shared agent's member, a public session): only the
    session's own folders (``saved/<category>/<session>/``), never what
    another person's turn wrote meanwhile."""
    if since <= 0:
        return []
    root = saved_root_of(agent)
    if root is None or not root.is_dir():
        return []
    slug = ""
    if own_session_only:
        try:
            slug = str(agent._current_session_slug() or "")
        except Exception:
            slug = ""
        if not slug:
            return []
    found: list[tuple[float, Path]] = []
    seen = 0
    try:
        categories = sorted(root.iterdir())
    except OSError:
        return []
    for category in categories:
        name = category.name
        if name.startswith(".") or _is_working_dir(root, name, CARD_SKIP_DIRS):
            continue
        base = category / slug if slug else category
        try:
            if not base.is_dir():
                continue
        except OSError:
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                seen += 1
                if seen > _SCAN_MAX_ENTRIES:
                    break
                if fname.startswith("."):
                    continue
                path = Path(dirpath) / fname
                try:
                    st = path.lstat()
                except OSError:
                    continue
                if st.st_mtime < since or not is_deliverable(path, root, since=since):
                    continue
                found.append((st.st_mtime, path))
            if seen > _SCAN_MAX_ENTRIES:
                break
    found.sort(key=lambda item: (item[0], str(item[1])))
    return [p for _m, p in found[-max(0, int(limit)):]] if limit else []
