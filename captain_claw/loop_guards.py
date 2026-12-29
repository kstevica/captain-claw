"""What the per-turn loop guards count as a repeat.

Two guards keep a weak model from spinning inside one turn:

* the write-loop STOP (``agent_orchestration_mixin``): the same whole file
  written again and again;
* the duplicate-call guard (``agent_tool_loop_mixin``): the same call, with the
  same answer, again and again.

Both used to refuse ordinary iterative work, and the agent then stopped early
and claimed work it never finished: two targeted edits to a script fired the
STOP ("PDF built" before the script ran), a re-run after the script was fixed
was a "duplicate", and a second line range of the same file was a "duplicate"
too (a 496-page report read only as far as its front matter).

The rules here keep the loops caught and let the work through:

* only a whole-file write counts toward the STOP — an edit or an append is
  progress, not a rewrite;
* a read's range is part of its signature, so the next section is a new call;
* a call is new again once a file it touches has changed — an edit or a write
  through the tools zeroes the matching counts, and a change made any other
  way (a script, ``sed -i``) shows in the file's mtime and size.
"""

from __future__ import annotations

import difflib
import json
import os
import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# Tools that write a file whole (unless asked to append).
FULL_WRITE_TOOLS = frozenset({"write", "file_write"})
# Tools that change a file on disk.
FILE_CHANGE_TOOLS = frozenset({"write", "file_write", "edit", "file_edit"})
# Tools that run a command whose answer depends on the files it runs.
RUN_TOOLS = frozenset({"shell", "termux"})
# Arguments that pick a section of a file. One counts in a signature only when
# the tool declares it: an argument the tool ignores returns the same text, so
# it must not make a repeat look like a new call.
RANGE_ARGS = ("offset", "limit", "pages", "page", "start_page", "end_page")
# How many words of a command are checked for file names.
_MAX_COMMAND_FILES = 32


def _args_dict(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (json.JSONDecodeError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


# ── Write-loop STOP ───────────────────────────────────────────────────────


def full_rewrite_path(tool_name: str, arguments: Any) -> str:
    """The path a call writes whole, or "" when it doesn't.

    An ``edit`` changes part of a file and an append adds to it: neither is a
    rewrite, and a few of them in a row is how a script gets debugged.
    """
    if str(tool_name or "").strip().lower() not in FULL_WRITE_TOOLS:
        return ""
    args = _args_dict(arguments)
    if _truthy(args.get("append")):
        return ""
    return str(args.get("path", "") or args.get("file_path", "") or "").strip()


def write_loop_paths(tool_calls: Iterable[Any], counts: dict[str, int], loop_at: int,
                     refused_ids: Iterable[str] = ()) -> list[str]:
    """Count this iteration's whole-file rewrites into ``counts``.

    Returns the rewritten paths when the STOP should fire: every call in the
    iteration rewrote a whole file that has now been written ``loop_at`` times
    or more this turn. Otherwise returns [].

    A write refused (``refused_ids``) before the file was saved once this turn
    doesn't count: nothing is on disk yet, and the STOP would tell the model
    the file "is saved and complete" while it fixes what the refusal named
    (a CSV's 8-field rows were refused twice; the STOP came on the second).
    Refusals after a save still count, so re-sending a file already written
    keeps stopping.
    """
    calls = list(tool_calls)
    refused = {str(i) for i in refused_ids}
    paths: list[str] = []
    for tc in calls:
        path = full_rewrite_path(getattr(tc, "name", ""), getattr(tc, "arguments", None))
        if path and not (str(getattr(tc, "id", "")) in refused and not counts.get(path)):
            paths.append(path)
    for path in paths:
        counts[path] = counts.get(path, 0) + 1
    if paths and len(paths) == len(calls) and all(counts.get(p, 0) >= loop_at for p in paths):
        return paths
    return []


# ── Duplicate-call guard ──────────────────────────────────────────────────


def _norm_range_value(key: str, value: Any) -> str:
    """A range argument as it appears in a signature; "" when it is the default."""
    if value is None or value == "":
        return ""
    if key in ("offset", "limit", "page", "start_page", "end_page"):
        try:
            number = int(float(value))
        except (TypeError, ValueError):
            return str(value).strip()
        # offset 0 and 1 both start at the first line.
        if key == "offset" and number <= 1:
            return ""
        return str(number)
    return str(value).strip()


def range_signature(arguments: Any, declared: Iterable[str]) -> str:
    """The section part of a path tool's duplicate signature, e.g. ``|offset=200|limit=100``.

    Only range arguments in ``declared`` (the tool's own parameters) count.
    A whole-file read has no range part, so its signature is unchanged.
    """
    args = _args_dict(arguments)
    declared_set = set(declared)
    parts = []
    for key in RANGE_ARGS:
        if key not in declared_set:
            continue
        norm = _norm_range_value(key, args.get(key))
        if norm:
            parts.append(f"|{key}={norm}")
    return "".join(parts)


#: How often in a row a tool whose answers change by themselves may be called with the very same arguments.
LIVE_REPEATS = 4


def answers_change(registry: Any, tool_name: str) -> bool:
    """Does this tool read or act on something that changes by itself (a screen)?

    Its answer to the same call differs from one moment to the next, so the same call later in a turn is a new
    look, not a repeat. The tool says so itself (``answers_change = True``).
    """
    try:
        return bool(getattr(registry.get(tool_name), "answers_change", False))
    except Exception:  # noqa: BLE001 — a guard must never break a call
        return False


def declared_params(registry: Any, tool_name: str) -> set[str]:
    """The parameter names a registered tool declares (empty when unknown)."""
    try:
        tool = registry.get(tool_name)
        props = (getattr(tool, "parameters", None) or {}).get("properties") or {}
        return set(props)
    except Exception:  # noqa: BLE001 — a signature must never break a call
        return set()


def _resolve(raw: str, base: Path | None) -> Path | None:
    """An existing file a path argument names (workspace root first, then CWD)."""
    raw = str(raw or "").strip().strip("'\"")
    if not raw or raw.startswith("-") or "://" in raw or raw.startswith("vfs:"):
        return None
    try:
        p = Path(raw).expanduser()
        # The office tools take a path under saved/ without the prefix too.
        candidates = [p] if p.is_absolute() else [
            *([base / p, base / "saved" / p] if base is not None else []), Path.cwd() / p,
        ]
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
    # RuntimeError: a word like "~1.5" or "~March" in a command's text reads
    # as the home of a user who doesn't exist ("Could not determine home
    # directory"). It is not a file, and it must not end the turn.
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def _command_words(command: str) -> list[str]:
    try:
        words = shlex.split(command, posix=True)
    except ValueError:
        words = command.split()
    out: list[str] = []
    for word in words:
        # `a;b`, `x&&y`, `--input=data.csv`: look at each piece.
        for sep in (";", "&&", "||", "|", ">", "<", "="):
            word = word.replace(sep, " ")
        out.extend(w for w in word.split() if "." in w or "/" in w)
    return out


def touched_files(tool_lower: str, arguments: Any, base: Path | None, *, path_tools: Iterable[str]) -> list[Path]:
    """The existing files whose content decides a call's answer.

    A path tool: the file it reads. A shell command: the files it names
    (``python build_pdf.py``). Any other call but a write or an edit naming an
    existing file in ``path`` / ``file_path`` (``xlsx check``, ``pptx check``):
    that file — so a check after the file was edited is a new call, not "the
    content has not changed". Anything else: none.
    """
    args = _args_dict(arguments)
    if tool_lower in set(path_tools):
        found = _resolve(str(args.get("path", "") or ""), base)
        return [found] if found is not None else []
    if tool_lower in RUN_TOOLS:
        command = str(args.get("command", "") or "")
        files: list[Path] = []
        for word in _command_words(command)[:_MAX_COMMAND_FILES]:
            found = _resolve(word, base)
            if found is not None and found not in files:
                files.append(found)
        return files
    raw = args.get("path") or args.get("file_path")
    # Not the write/edit tools: the same edit twice stays a repeat even when
    # the file was reverted behind its back (forget_repeats_after_change).
    if tool_lower not in FILE_CHANGE_TOOLS and isinstance(raw, str) and raw.strip():
        found = _resolve(raw, base)
        return [found] if found is not None else []
    return []


def fingerprint(files: Iterable[Path]) -> tuple:
    """The state of ``files``: mtime and size, or None for one that is gone."""
    state = []
    for f in files:
        try:
            st = f.stat()
            state.append((str(f), st.st_mtime_ns, st.st_size))
        except OSError:
            state.append((str(f), None, None))
    return tuple(sorted(state, key=lambda s: s[0]))


def forget_repeats_after_change(counts: dict[str, int], changed_path: str, *, path_tools: Iterable[str]) -> list[str]:
    """A file just changed: re-running a command, or re-reading that file, is a new call.

    Zeroes the counts of every shell call (it may run the changed file, as
    ``make`` or ``pytest`` do without naming it) and of every path-tool call on
    a file with the changed file's name (the write may have landed under
    ``saved/`` while the read named the bare path). Counts are zeroed, not
    dropped: the keys also record which tools ran this turn. The count of the
    edit or write itself stays, so the same edit twice is still a repeat.
    """
    name = os.path.basename(str(changed_path or "").strip().rstrip("/\\"))
    tools = {t.lower() for t in path_tools}
    zeroed: list[str] = []
    for sig in list(counts):
        tool, _, rest = sig.partition("|")
        tool = tool.lower()
        hit = tool in RUN_TOOLS
        if not hit and name and tool in tools and rest.startswith("path="):
            hit = os.path.basename(rest[len("path="):].split("|", 1)[0]) == name
        if hit and counts[sig]:
            counts[sig] = 0
            zeroed.append(sig)
    return zeroed


# ── The browser: a page is live ───────────────────────────────────────

# Browser actions that only look. Anything else (a click, typing, a
# navigation, a key, a scroll, a wait for the page) may leave another page
# behind it, so the same look afterwards is a new call.
BROWSER_LOOK_ACTIONS = frozenset({
    "read_page", "find", "page_text", "page_files", "screenshot", "zoom", "observe", "accessibility_tree",
    "find_element", "status", "tabs", "console", "network_requests", "network_list", "list_sessions",
    "credentials_list", "workflow_list", "workflow_show", "extension_list",
})


# Listing the deck's agents: flight_deck list_agents and the colleagues list
# (tool prefix, action as the duplicate signature writes it).
_FLEET_LOOKS = (("flight_deck|", '"action": "list_agents"'), ("colleagues|", '"action": "list"'))
# flight_deck actions that only look (or talk to the owner) — anything else
# spawns an agent or sets one to work, waking it.
_FLEET_QUIET_ACTIONS = frozenset({"list_agents", "report"})


def forget_fleet_looks_after_change(counts: dict[str, int], action: str) -> None:
    """After a flight_deck call that changed the fleet (an agent spawned, work
    handed out), listing the agents again is a new look: a spawned agent comes
    up seconds later, and the list is how its maker sees it running. An agent
    that made seven and then listed them was told the call "already ran".
    Back-to-back lists with nothing done in between still count up."""
    if str(action or "").strip().lower() in _FLEET_QUIET_ACTIONS:
        return
    for key in [k for k in counts if any(k.startswith(tool) and act in k for tool, act in _FLEET_LOOKS)]:
        counts.pop(key, None)


def forget_browser_looks_after_act(counts: dict[str, int], action: str) -> None:
    """After a browser call that acted on the page, the looks counted so far
    this turn are forgotten: read → click → read again is how a page is
    worked, and the second read is of another page. Back-to-back looks with
    nothing done in between still count up."""
    if str(action or "").strip().lower() in BROWSER_LOOK_ACTIONS:
        return
    for key in [k for k in counts if k.lower().startswith("browser|")]:
        counts.pop(key, None)


# `mac` actions that only look at the Mac (nothing on it is changed by them).
MAC_LOOK_ACTIONS = frozenset({"status", "apps", "look", "find", "see", "shot"})


def forget_mac_looks_after_act(counts: dict[str, int], action: str) -> None:
    """After a `mac` call that did something on the Mac, or waited for something
    there, the looks counted so far this turn are forgotten: look → act → look
    again is how a window is worked, and the second look is of a changed
    window. Whether the act succeeded doesn't matter: a batch that stopped at
    its third step did the first two. Back-to-back looks with nothing done in
    between still count up."""
    if str(action or "").strip().lower() in MAC_LOOK_ACTIONS:
        return
    for key in [k for k in counts if k.lower().startswith("mac|")]:
        counts.pop(key, None)



def unknown_tool_message(name: str, available: Iterable[str], seen: int) -> str:
    """What to answer when the model calls a tool that does not exist.

    A weak model invents a tool it expects to be there (``powershell`` on a
    Linux deck, because the person runs things on Windows) and the bare
    ``Tool not found: <name>`` the registry raises doesn't tell it the tool
    will never appear, so it calls the same made-up name again the next turn.
    This names the closest real tools instead — and, once the model has
    repeated the invented name (*seen* ≥ 2), says plainly that it is not a
    real tool and to stop, since a soft note alone didn't land.
    """
    near = difflib.get_close_matches(name, sorted(set(available)), n=3, cutoff=0.6)
    near_list = ", ".join(f"`{n}`" for n in near)
    if seen >= 2:
        use = f"use {near_list}" if near else "use one of the tools you already have"
        return (
            f"STOP — `{name}` is not a real tool and will not appear, however many times "
            f"you call it. Do not call `{name}` again: {use}, or answer with what you "
            "already have."
        )
    if near:
        tail = f"the closest tools here are {near_list}"
    else:
        tail = "call `search_tools` to find one, or use the tools you already have"
    return (
        f"No tool named `{name}` exists in this session — {tail}. "
        f"Don't call `{name}` again unless `search_tools` turns it up."
    )
