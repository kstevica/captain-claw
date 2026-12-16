"""Files an agent's answer names, checked before the agent that asked counts on them.

A child given a task answered that its CSV "was delivered" to its parent's
folder, with a size and a checksum, and never wrote it there: the parent kept
looking for a file that never came, and the work went when the child did.
Flight Deck can look. The files an answer names inside the deck's agent
folders are checked, and the asker is told which ones are not there. A path
outside those folders is left alone: the deck can't vouch for it, and a check
would tell an agent what exists on the machine.

The files an answer names in the answering agent's OWN folder also travel
with it: an agent asked for a file used to have no way to hand it back but a
new task the other way, which landed in the asker's background lane instead
of the conversation that asked (seen 2026-12-17: a report never reached the
person's Mac). Flight Deck brings them over (server ``_carry_answer_files``);
:func:`own_files` picks them and :func:`carried_note` tells the asker where
they are now.
"""

from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path

MAX_CHECKED = 20  # paths looked at in one answer
MAX_CARRIED = 5  # files brought over with one answer
MAX_CARRY_BYTES = 25 * 1024 * 1024  # each

# An absolute path, or one under an agent's own saved/ or workspace/, ending in
# a file name with an extension. Not a URL's path (``://``) or a word's tail.
_PATH_RE = re.compile(
    r"(?<![\w./~:@-])((?:/|saved/|workspace/)[^\s`'\"<>|*?()\[\]{},;]+\.[A-Za-z0-9]{1,8})(?![\w/])"
)


def named_paths(answer: str) -> list[str]:
    """The file paths *answer* names, in order, each once."""
    seen: dict[str, None] = {}
    for m in _PATH_RE.finditer(answer or ""):
        seen.setdefault(m.group(1), None)
        if len(seen) >= MAX_CHECKED:
            break
    return list(seen)


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def missing(answer: str, *, data_dir: Path, workspace: Path | None = None) -> list[str]:
    """The paths *answer* names, inside *data_dir* (every agent's folder),
    that aren't there. A relative one is the answering agent's own:
    under *workspace* (skipped without one)."""
    roots = {data_dir, data_dir.resolve()}
    out: list[str] = []
    for named in named_paths(answer):
        if named.startswith("/"):
            path = Path(posixpath.normpath(named))
        elif workspace is not None:
            path = Path(posixpath.normpath(str(workspace / named)))
            if not _under(path, workspace) and not _under(path, workspace.resolve()):
                continue
        else:
            continue
        if not any(_under(path, root) for root in roots):
            continue
        if not os.path.exists(path):
            out.append(named)
    return out


def note(answer: str, *, who: str, data_dir: Path, workspace: Path | None = None) -> str:
    """*answer*, with a line after it naming the files it names that aren't
    there (unchanged when there are none)."""
    gone = missing(answer, data_dir=data_dir, workspace=workspace)
    if not gone:
        return answer
    listed = ", ".join(f"`{p}`" for p in gone)
    return (f"{answer}\n\n[Flight Deck checked the files this answer names. Not there: {listed}. "
            f"Don't count on them, whatever {who} says it wrote or sent: ask {who} to write them "
            "where you can read them, or do that part yourself.]")


def own_files(answer: str, *, workspace: Path) -> list[tuple[str, tuple[str, ...]]]:
    """The paths *answer* names inside the answering agent's own *workspace*,
    each file once, as ``(as named, its components below the workspace)``: an
    absolute path under the workspace, or a relative one (an agent's own paths
    start there). Only named — whether each is a regular file is the read's to
    find out (server ``_read_regular_file_under`` follows no symlink)."""
    ws = Path(workspace)
    prefixes = list(dict.fromkeys(str(p).rstrip("/") for p in (ws, ws.resolve())))
    out: list[tuple[str, tuple[str, ...]]] = []
    seen: set[tuple[str, ...]] = set()
    for named in named_paths(answer):
        if named.startswith("/"):
            path = posixpath.normpath(named)
            rest = next((path[len(p):] for p in prefixes if path.startswith(p + "/")), None)
            if rest is None:
                continue
        else:
            rest = posixpath.normpath(named)
        parts = tuple(p for p in rest.split("/") if p and p != ".")
        if not parts or ".." in parts or parts in seen:
            continue
        seen.add(parts)
        out.append((named, parts))
    return out


def carried_note(brought: list[tuple[str, str, int]], left: list[tuple[str, str]], *, who: str) -> str:
    """The lines after an answer on its files: *brought* ``(as named, the
    asker's own path now, bytes)`` and *left* ``(as named, why not)``; "" for none."""
    if not brought and not left:
        return ""
    lines: list[str] = []
    if brought:
        lines.append(f"[Files from {who}, brought over by Flight Deck. They are among your own files now: use "
                     f"these paths (the ones in the answer are {who}'s, and you can't open them):")
        lines += [f"- `{named}` → `{mine}` ({size:,} bytes)" for named, mine, size in brought]
    if left:
        why = "; ".join(f"`{named}` ({reason})" for named, reason in left)
        lines.append(("Not brought: " if brought else f"[Flight Deck could not bring over the files {who} names: ")
                     + f"{why}. Ask {who} to put them in a shared folder (vfs:) instead.")
    return "\n".join(lines) + "]"
