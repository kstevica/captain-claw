"""Admin tool for the shared cross-agent virtual filesystem (VFS).

The file *contents* of the VFS are reached with the ordinary ``read`` /
``write`` / ``edit`` / ``glob`` / ``grep`` tools using ``vfs:<project>/...``
paths. This tool covers the operations those don't: discovering projects,
listing/inspecting the tree, moving/removing/creating entries, and copying
a file between the agent's own files and the shared folders (``copy``: any
file type, without passing its contents through the model — before it, an
agent handing a report on had to re-write it with ``write`` or copy it with
the shell, after finding the folders on disk).
"""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import Any

from captain_claw import pack_access
from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult
from captain_claw.vfs import (
    default_project,
    is_vfs_path,
    list_projects,
    project_root,
    resolve_project_name,
    resolve_vfs_path,
    split_scheme,
    to_display,
    user_root,
    vfs_base,
    vfs_user,
)

log = get_logger(__name__)

_ACTIONS = ("info", "list_projects", "ls", "tree", "stat", "mkdir", "mv", "copy", "rm")
COPY_MEMBER_REFUSED = ("copy isn't available in a shared chat: read the file, then write it "
                       "where it should go.")
_TREE_MAX = 500


def _as_vfs(path: str) -> str:
    """Accept either ``vfs:proj/x`` or a bare ``proj/x`` and normalise."""
    p = (path or "").strip()
    if not p:
        return f"vfs:{default_project()}"
    return p if is_vfs_path(p) else f"vfs:{p}"


class VfsTool(Tool):
    """Manage the shared virtual filesystem (discovery + directory ops)."""

    name = "vfs"
    description = (
        "Manage the SHARED cross-agent virtual filesystem — a persistent file "
        "tree that every agent (and every run) can see, addressed as "
        "vfs:<project>/<path>. Use it to share a working file context across "
        "agents collaborating on the same task (e.g. a coding project) without "
        "losing it between sessions. Read/write/edit/glob/grep file CONTENTS "
        "with those tools using vfs: paths; use THIS tool for: "
        "info (show the active user/project/root); list_projects; "
        "ls (one level); tree (recursive); stat; mkdir; mv (path -> to); "
        "rm (recursive optional); copy (path -> to: ONE file between your own files "
        "and the shared folders, any type, e.g. path='saved/showcase/<session>/report.pdf' "
        "to='vfs:reports/' — for copy a vfs: path is a shared folder and any other path "
        "is one of your own files; to ending in '/' keeps the name). "
        "Paths may be 'vfs:proj/sub' or just 'proj/sub' (except for copy)."
    )
    timeout_seconds = 60.0   # copy moves a whole file (15 s was enough before it)
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(_ACTIONS)},
            "path": {
                "type": "string",
                "description": "Target path, 'vfs:<project>/<sub>' or '<project>/<sub>'. Omit for list_projects/info.",
            },
            "to": {
                "type": "string",
                "description": "Destination path for mv and copy.",
            },
            "overwrite": {
                "type": "boolean",
                "description": "For copy: replace a file already at `to`.",
            },
            "recursive": {
                "type": "boolean",
                "description": "For rm: remove a non-empty directory.",
            },
        },
        "required": ["action"],
    }

    async def execute(
        self,
        action: str,
        path: str = "",
        to: str = "",
        recursive: bool = False,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> ToolResult:
        try:
            if action not in _ACTIONS:
                return ToolResult(success=False, error=f"Unknown action: {action}. Valid: {', '.join(_ACTIONS)}")

            if action == "copy":
                return await self._copy(path, to, overwrite=bool(overwrite), kwargs=kwargs)

            if action == "info":
                from captain_claw import speaker as _speaker

                if _speaker.member_bound():
                    # A shared-agent member: their own folders only — no user
                    # id, root, base, env names or host paths.
                    projects = list_projects()
                    return ToolResult(success=True, content=(
                        "Your VFS folders (shared chat)\n"
                        f"  default project: {default_project()}\n"
                        f"  projects ({len(projects)}): {', '.join(projects) or '(none yet)'}\n"
                        "Address files as vfs:<project>/<path> with read/write/edit/glob/grep."
                    ))

                import os as _os

                root = user_root()
                projects = list_projects()
                drivers = [f"{k}={_os.environ[k]}" for k in
                           ("CLAW_VFS_ROOT", "CLAW_VFS_USER", "FD_OWNER_ID", "FD_DATA_DIR")
                           if _os.environ.get(k)]
                drivers_line = ", ".join(drivers) or '(none set → user defaults to "local")'
                exists = "exists" if root.is_dir() else "MISSING"
                return ToolResult(success=True, content=(
                    f"Shared VFS\n"
                    f"  user:            {vfs_user()}\n"
                    f"  default project: {default_project()}\n"
                    f"  root:            {root}  ({exists})\n"
                    f"  base:            {vfs_base()}\n"
                    f"  resolved from:   {drivers_line}\n"
                    f"  projects ({len(projects)}):    {', '.join(projects) or '(none here)'}\n"
                    f"Address files as vfs:<project>/<path> with read/write/edit/glob/grep.\n"
                    f"If a folder shown in the Flight Deck panel is missing above, this "
                    f"agent's root differs from the panel's — align CLAW_VFS_USER to the "
                    f"owner id and restart this agent."
                ))

            if action == "list_projects":
                projects = list_projects()
                # Shared folders (context packs) live under other people's
                # roots: listed by alias, never by host path.
                packs = await pack_access.list_vfs_packs(kwargs.get("_agent"))
                pack_lines = [
                    f"  vfs:@{p['alias']}  ·  folder “{p['project']}” shared by {p['owner_name']}"
                    for p in (packs or [])
                ]
                pack_section = (
                    "\n\nShared on this agent (read-only):\n"
                    + "\n".join(pack_lines)
                ) if pack_lines else ""
                if not projects:
                    return ToolResult(
                        success=True,
                        content="No projects yet. Writing vfs:<project>/<file> creates one."
                        + pack_section,
                    )
                from captain_claw.vfs import read_links

                links = read_links()
                lines = []
                for proj in projects:
                    root_p = project_root(proj)
                    # Count real files, skipping Drive mount internals
                    # (.drive-cache, .drive-manifest.json) so the number matches
                    # what the user sees.
                    n = 0
                    for p in root_p.rglob("*"):
                        if not p.is_file():
                            continue
                        try:
                            first = p.relative_to(root_p).parts[0]
                        except (ValueError, IndexError):
                            first = ""
                        if first.startswith(".drive"):
                            continue
                        n += 1
                    # Surface a Drive mount's full source path so the agent can
                    # connect a request ("performance reports") to the right
                    # folder — a short name like "VC" alone is ambiguous.
                    note = ""
                    ent = links.get(proj)
                    if isinstance(ent, dict) and ent.get("kind") in ("gdrive", "onedrive"):
                        label = "OneDrive" if ent.get("kind") == "onedrive" else "Google Drive"
                        sp = str((ent.get("drive") or {}).get("source_path", "")).strip()
                        note = (f"  ·  {label}: {sp.replace('/', ' / ')}"
                                if sp else f"  ·  {label}")
                    lines.append(f"  {proj}  ({n} file{'s' if n != 1 else ''}){note}")
                return ToolResult(success=True, content="Projects:\n" + "\n".join(lines) + pack_section)

            # Shared folders are read-only (belt: the registry refused already).
            if action in ("mkdir", "mv", "rm") and (
                    pack_access.is_pack_value(_as_vfs(path))
                    or (action == "mv" and pack_access.is_pack_value(_as_vfs(to)))):
                return ToolResult(success=False, error=pack_access.PACKS_READ_ONLY_MESSAGE)

            # So is a read-only linked folder, and a working run's folder.
            if action in ("mkdir", "mv", "rm"):
                from captain_claw.vfs import readonly_reason
                for shown in ([path, to] if action == "mv" else [path]):
                    proj = split_scheme(_as_vfs(shown))[0]
                    why = readonly_reason(proj)
                    if why:
                        return ToolResult(success=False, error=f"'{proj or default_project()}' cannot be changed: "
                                                               f"{why.rstrip('.')}.")

            # Remaining actions need a resolved path.
            target = resolve_vfs_path(_as_vfs(path))
            in_pack = pack_access.pack_of_path(target) is not None if target is not None else False
            if target is None:
                return ToolResult(success=False, error=f"Invalid vfs path (escapes user root): {path}")

            if action == "ls":
                if not target.exists():
                    return ToolResult(success=False, error=self._not_found(path, target))
                if target.is_file():
                    return ToolResult(success=True, content=self._fmt_entry(target))
                entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
                if in_pack:
                    # Hidden / bookkeeping names and symlinks leading out of
                    # the shared folder (or onto a hidden file) aren't shared.
                    entries = [e for e in entries if pack_access.result_ok(e)]
                if not entries:
                    return ToolResult(success=True, content=f"{to_display(target)} is empty.")
                body = "\n".join(self._fmt_entry(e) for e in entries)
                return ToolResult(success=True, content=f"{to_display(target)}:\n{body}")

            if action == "tree":
                if not target.exists():
                    return ToolResult(success=False, error=self._not_found(path, target))
                lines: list[str] = []
                self._tree(target, target, lines, pack=in_pack)
                more = "\n  … (truncated)" if len(lines) >= _TREE_MAX else ""
                return ToolResult(success=True, content=f"{to_display(target)}:\n" + "\n".join(lines[:_TREE_MAX]) + more)

            if action == "stat":
                if not target.exists():
                    return ToolResult(success=False, error=self._not_found(path, target))
                return ToolResult(success=True, content=self._fmt_entry(target, verbose=True))

            if action == "mkdir":
                target.mkdir(parents=True, exist_ok=True)
                return ToolResult(success=True, content=f"Created directory {to_display(target)}")

            if action == "mv":
                if not target.exists():
                    return ToolResult(success=False, error=f"Source not found: {to_display(target)}")
                dest = resolve_vfs_path(_as_vfs(to))
                if dest is None:
                    return ToolResult(success=False, error=f"Invalid destination: {to}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(dest))
                return ToolResult(success=True, content=f"Moved {to_display(target)} -> {to_display(dest)}")

            if action == "rm":
                if not target.exists():
                    return ToolResult(success=False, error=self._not_found(path, target))
                # Guard against removing a whole project/user root by accident.
                if target.resolve() == user_root().resolve():
                    return ToolResult(success=False, error="Refusing to remove the VFS user root.")
                if target.is_dir():
                    if not recursive and any(target.iterdir()):
                        return ToolResult(success=False, error=f"{to_display(target)} is a non-empty directory; pass recursive=true.")
                    shutil.rmtree(target)
                else:
                    target.unlink()
                return ToolResult(success=True, content=f"Removed {to_display(target)}")

            return ToolResult(success=False, error=f"Unhandled action: {action}")

        except Exception as e:
            log.error("vfs tool failed", action=action, path=path, error=str(e))
            if pack_access.is_pack_value(_as_vfs(path)) or pack_access.is_pack_value(_as_vfs(to)):
                # Never str(e) for a shared folder: it can carry a host path.
                return ToolResult(success=False, error=pack_access.PACK_PATH_MESSAGE)
            return ToolResult(success=False, error=str(e))

    # ── copy ─────────────────────────────────────────────────────────

    async def _copy(self, path: str, to: str, *, overwrite: bool, kwargs: dict[str, Any]) -> ToolResult:
        """Copy ONE file between the agent's own files and the shared folders.

        Here a ``vfs:`` value is a shared folder and anything else one of the
        agent's own files (as its file tools show them), so at least one side
        is ``vfs:``. On a sign-in deck deck_confine already ruled ``path`` as
        a read and ``to`` as a write. A shared-agent member never copies:
        speaker.py's rules for their own files and their folders don't map onto
        one call that crosses them. Shared folders (``vfs:@…``) and read-only
        folders are never written."""
        from captain_claw import speaker as _speaker
        from captain_claw.vfs import readonly_reason

        if _speaker.member_bound():
            return ToolResult(success=False, error=COPY_MEMBER_REFUSED)
        src_raw, dst_raw = (path or "").strip(), (to or "").strip()
        if not src_raw or not dst_raw:
            return ToolResult(success=False, error="copy needs path (the file) and to (where the copy goes).")
        src_vfs, dst_vfs = is_vfs_path(src_raw), is_vfs_path(dst_raw)
        if not (src_vfs or dst_vfs):
            return ToolResult(success=False, error=(
                "copy goes to or from a shared folder, so one side is a vfs: path "
                "(e.g. to='vfs:reports/'). Between your own files use read and write."))

        # The file.
        if src_vfs:
            src = resolve_vfs_path(src_raw)
            if src is not None and pack_access.pack_of_path(src) is not None and not pack_access.result_ok(src):
                src = None
        else:
            from captain_claw.tools.flight_deck import _resolve_local_file

            src = _resolve_local_file(kwargs, src_raw)
        if src is None or not src.is_file():
            return ToolResult(success=False, error=f"No such file: {src_raw}. Copy takes one file "
                                                   "(as your file tools show its path).")

        # Where it goes.
        if dst_vfs:
            if pack_access.is_pack_value(dst_raw):
                return ToolResult(success=False, error=pack_access.PACKS_READ_ONLY_MESSAGE)
            proj, rel = split_scheme(dst_raw)
            why = readonly_reason(proj)
            if why:
                return ToolResult(success=False, error=f"'{proj or default_project()}' cannot be changed: "
                                                       f"{why.rstrip('.')}.")
            dest = resolve_vfs_path(dst_raw)
            if dest is None:
                return ToolResult(success=False, error=f"Invalid vfs path (escapes user root): {dst_raw}")
            if not rel or dst_raw.endswith("/") or dest.is_dir():
                # A folder (vfs:reports is the folder, never a file of that name).
                dest = dest / src.name
        else:
            from captain_claw.tools.write import WriteTool

            into_dir = dst_raw.endswith("/")
            dest = WriteTool.resolve_local_target(dst_raw.rstrip("/") + (f"/{src.name}" if into_dir else ""),
                                                  kwargs)
        shown_dst = to_display(dest) if dst_vfs else self._own_display(dest, kwargs)
        if dest.is_dir():
            return ToolResult(success=False, error=f"{shown_dst} is a folder: end `to` with '/' to copy into it.")
        if dest.exists() and dest.resolve() == src.resolve():
            return ToolResult(success=False, error="That is the file itself: copy it to another place or name.")
        if dest.exists() and not overwrite:
            return ToolResult(success=False, error=(
                f"{shown_dst} is already there: pass overwrite=true to replace it, or copy to another name."))
        await asyncio.to_thread(self._copy_file, src, dest)
        size = dest.stat().st_size
        registry = kwargs.get("_file_registry")
        if not dst_vfs and registry is not None:
            # Like write: later reads find it by the name it was asked for.
            try:
                registry.register(logical_path=dst_raw, physical_path=str(dest),
                                  task_id=str(kwargs.get("_task_id", "")))
            except Exception:
                pass
        shown_src = to_display(src) if src_vfs else self._own_display(src, kwargs)
        log.info("vfs copy", src=shown_src, dest=shown_dst, size=size)
        return ToolResult(success=True, content=f"Copied {shown_src} -> {shown_dst} ({size:,} bytes)")

    @staticmethod
    def _copy_file(src: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    @staticmethod
    def _own_display(p: Path, kwargs: dict[str, Any]) -> str:
        """One of the agent's own files as its file tools show it (saved/…)."""
        for base in (kwargs.get("_runtime_base_path"),):
            if base:
                try:
                    return str(Path(p).resolve().relative_to(Path(base).resolve()))
                except (ValueError, OSError):
                    pass
        return str(p)

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _not_found(path: str, target: Path) -> str:
        """A not-found error that helps the caller recover: name the closest
        real project (if the typed name folds onto one) and list what exists —
        so an agent that guessed 'claude skills' learns the folder is
        'CLAUDE-SKILLS' instead of concluding it doesn't exist."""
        msg = f"Not found: {to_display(target)}."
        try:
            proj = split_scheme(_as_vfs(path))[0]
            canon = resolve_project_name(proj)
            projects = list_projects()
            if canon and canon != proj:
                msg += f" Did you mean project '{canon}'?"
            elif projects:
                msg += f" Known projects: {', '.join(projects)}."
        except Exception:
            pass
        return msg

    @staticmethod
    def _fmt_entry(p: Path, *, verbose: bool = False) -> str:
        try:
            st = p.stat()
        except OSError:
            return f"  {p.name}"
        if p.is_dir():
            return f"  {p.name}/"
        size = st.st_size
        label = f"  {p.name}  ({size} bytes)"
        if verbose:
            mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
            label += f"  modified {mtime}\n  path: {to_display(p)}"
        return label

    def _tree(self, base: Path, node: Path, out: list[str], prefix: str = "",
              *, pack: bool = False) -> None:
        if len(out) >= _TREE_MAX:
            return
        try:
            entries = sorted(node.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
            return
        for e in entries:
            if len(out) >= _TREE_MAX:
                return
            if pack:
                # A shared folder: hidden / bookkeeping names and symlinks
                # leading out aren't listed, and a symlinked directory is
                # never descended into (nor shown as one).
                if not pack_access.result_ok(e):
                    continue
                is_dir = e.is_dir() and not e.is_symlink()
            else:
                is_dir = e.is_dir()
            out.append(f"  {prefix}{e.name}{'/' if is_dir else ''}")
            if is_dir:
                self._tree(base, e, out, prefix + "  ", pack=pack)
