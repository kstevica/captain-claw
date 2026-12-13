"""Edit tool for surgically modifying existing text files."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from captain_claw import research_images
from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult
from captain_claw.vfs import is_vfs_path, resolve_vfs_path

log = get_logger(__name__)

# A backup _create_backup made: "<name>.<ext>.<UTC time>.bak".
_BACKUP_NAME = re.compile(r"^(?P<name>.+(?P<ext>\.[A-Za-z0-9]+))\.\d{8}T\d{6}\.bak$")


def backup_of(path: Path) -> tuple[str, str] | None:
    """For a backup this tool made, the original's file name and its
    extension (lowercase): ("budget.xlsx", ".xlsx"). None for any other file.

    The office tools read such a backup as what it is a copy of: an agent that
    broke two columns of a workbook couldn't read the backup it was told about
    ("Not an .xlsx workbook: ….bak") and so couldn't put them back (cohort001)."""
    m = _BACKUP_NAME.match(Path(path).name)
    return (m.group("name"), m.group("ext").lower()) if m else None


def backup_refused(found: Path, original: str, tool: str) -> str:
    """Why a backup isn't changed in place, and what to do instead."""
    return (f"{found.name} is a backup of {original}: read it ({tool} action=read), then change "
            f"{original} itself — or put the newest backup back with edit(path='<the {original} "
            "you were editing>', action='undo').")

_ACTIONS = (
    "replace_string",
    "insert_after",
    "insert_before",
    "delete_string",
    "insert_at_line",
    "delete_lines",
    "replace_lines",
    "undo",
)

# Parameters required per action (beyond the always-required path + action).
_ACTION_REQUIRED: dict[str, list[str]] = {
    "replace_string": ["old_string", "new_string"],
    "insert_after": ["old_string", "new_string"],
    "insert_before": ["old_string", "new_string"],
    "delete_string": ["old_string"],
    "insert_at_line": ["start_line", "new_string"],
    "delete_lines": ["start_line", "end_line"],
    "replace_lines": ["start_line", "end_line", "new_string"],
    "undo": [],
}


class EditTool(Tool):
    """Edit an existing file with string-match or line-based operations."""

    name = "edit"
    description = (
        "Edit an existing text file. Actions (prefer string-match for accuracy): "
        "replace_string — find exact text and replace it; "
        "insert_after / insert_before — insert text relative to an anchor string; "
        "delete_string — remove exact text; "
        "insert_at_line — insert at line number; "
        "delete_lines / replace_lines — line-range operations; "
        "undo — restore most recent backup. "
        "MULTIPLE CHANGES: pass an 'edits' array to apply many edits to the same "
        "file in ONE call (read once, write once) instead of calling edit repeatedly — "
        "much faster and cheaper. Each item is {action?, old_string?, new_string?, "
        "start_line?, end_line?}; action defaults to replace_string."
    )
    timeout_seconds = 40.0  # local edit; an HTML report may fetch pictures it now names
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to edit (relative to workspace root, absolute, or vfs:<project>/<path> for the shared cross-agent filesystem)",
            },
            "action": {
                "type": "string",
                "enum": list(_ACTIONS),
                "description": "The editing action to perform",
            },
            "old_string": {
                "type": "string",
                "description": (
                    "The exact string to find in the file. Must match exactly "
                    "one location. Include enough surrounding context (2-3 lines) "
                    "to ensure uniqueness. Used by: replace_string, insert_after, "
                    "insert_before, delete_string."
                ),
            },
            "new_string": {
                "type": "string",
                "description": (
                    "The replacement or insertion text. "
                    "For replace_string: replaces old_string. "
                    "For insert_after: inserted after old_string. "
                    "For insert_before: inserted before old_string. "
                    "For insert_at_line / replace_lines: the content to insert."
                ),
            },
            "start_line": {
                "type": "integer",
                "description": "Starting line number (1-indexed). Used by: insert_at_line, delete_lines, replace_lines.",
            },
            "end_line": {
                "type": "integer",
                "description": "Ending line number, inclusive (1-indexed). Used by: delete_lines, replace_lines.",
            },
            "edits": {
                "type": "array",
                "description": (
                    "Apply MANY edits to this file in a single call (preferred over "
                    "repeated edit calls). Each item: {action?, old_string?, new_string?, "
                    "start_line?, end_line?}. action defaults to 'replace_string'. Edits "
                    "are applied in order; one that fails to match does NOT block the "
                    "others — the result lists per-edit success/failure so you can re-issue "
                    "only the misses. When 'edits' is given, the top-level action is ignored."
                ),
                "items": {"type": "object"},
            },
        },
        "required": ["path"],
    }

    # ── Public API ──────────────────────────────────────────────────

    async def execute(
        self,
        path: str,
        action: str | None = None,
        old_string: str | None = None,
        new_string: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        edits: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        try:
            # A Word file is a zip of XML, not text: a text edit would break it
            # and leave no tracked change.
            if Path(str(path)).suffix.lower() in (".docx", ".docm", ".dotx"):
                return ToolResult(
                    success=False,
                    error="edit changes text files. For a Word document use the docx "
                          "tool (action=edit) — its changes are tracked in Word.",
                )
            suffix = Path(str(path)).suffix.lower()
            if suffix in (".xlsx", ".xlsm", ".xltx", ".xltm", ".xls", ".xlsb"):
                return ToolResult(
                    success=False,
                    error="edit changes text files. For a workbook use the xlsx tool "
                          "(action=edit) — it keeps formulas and recalculates them.",
                )
            if suffix in (".pptx", ".pptm", ".potx", ".ppt"):
                return ToolResult(
                    success=False,
                    error="edit changes text files. For a deck use the pptx tool "
                          "(action=edit) — it says what doesn't fit.",
                )
            # Read-only linked folders (e.g. Google Drive mounts) refuse edits
            # up front — before action/param validation — so a ro mount is
            # rejected the same way regardless of what edit was attempted.
            if is_vfs_path(path):
                from captain_claw.vfs import project_is_readonly, split_scheme

                if project_is_readonly(split_scheme(path)[0]):

                    from captain_claw.vfs import readonly_reason

                    return ToolResult(

                        success=False,

                        error=(

                            f"'{split_scheme(path)[0]}' cannot be edited: "

                            f"{readonly_reason(split_scheme(path)[0]) or 'it is read-only'}."

                        ),

                    )

            batch_mode = bool(edits)
            if not batch_mode:
                # Single-edit mode needs an action. If it's omitted but
                # old_string + new_string are present, infer the common case
                # (replace_string) so a natural "edit old→new" call just works
                # instead of erroring and sending the model into a retry loop.
                if action is None:
                    if old_string is not None and new_string is not None:
                        action = "replace_string"
                    else:
                        return ToolResult(success=False, error="Provide 'action' (or an 'edits' array for multiple changes).")
                # Validate action
                if action not in _ACTIONS:
                    return ToolResult(success=False, error=f"Unknown action: {action}. Valid: {', '.join(_ACTIONS)}")
                # Validate action-specific required params
                _provided = {
                    "old_string": old_string, "new_string": new_string,
                    "start_line": start_line, "end_line": end_line,
                }
                missing = [p for p in _ACTION_REQUIRED[action] if _provided.get(p) is None]
                if missing:
                    return ToolResult(success=False, error=f"Action '{action}' requires: {', '.join(missing)}")

            # Resolve file path (same logic as ReadTool)
            file_path = self._resolve_path(path, kwargs)
            if file_path is None:
                return ToolResult(success=False, error=f"File not found: {path}")
            if not file_path.is_file():
                return ToolResult(success=False, error=f"Not a file: {path}")

            # Size check — an HTML report's inline pictures don't count: they
            # are edited as short placeholders (research_images).
            from captain_claw.config import get_config
            max_bytes = get_config().tools.edit.max_file_bytes
            file_size = file_path.stat().st_size
            if file_size > max_bytes and research_images.collapsed_size(file_path) > max_bytes:
                return ToolResult(success=False, error=(
                    f"File too large to edit: {file_size} bytes (edit takes up to {max_bytes}). "
                    "Make the change with a short script run by the shell tool (python3 reading "
                    "and rewriting the file), or keep the data in smaller files."))

            # Handle undo specially (doesn't need to read the file first)
            if action == "undo":
                from captain_claw import speaker as _speaker

                if _speaker.member_bound():
                    return ToolResult(success=False, error=_speaker.EDIT_UNDO_MESSAGE)
                return self._undo(file_path, kwargs)

            # Read current contents — newline="" keeps "\r\n" as it is, so the
            # line-ending detection below sees the file's real endings and
            # _atomic_write puts them back (read_text() turned CRLF into LF,
            # so an edited Windows file came back all-LF).
            try:
                content = self._read_text(file_path, "utf-8")
            except UnicodeDecodeError:
                try:
                    content = self._read_text(file_path, "latin-1")
                    log.warning("File not UTF-8, fell back to latin-1", path=str(file_path))
                except Exception:
                    return ToolResult(success=False, error=f"Cannot read file (binary or unknown encoding): {path}")

            # Binary check: null bytes in first 8KB
            sample = content[:8192]
            if "\x00" in sample:
                return ToolResult(success=False, error=f"File appears to be binary: {path}")

            # Inline base64 pictures are edited as the placeholders `read`
            # shows; _commit puts them back.
            content, inline_images = research_images.collapse_inline_images(content)

            # Detect line ending style: the one most lines use. A file with
            # both is made all that one, so the model's old_string (normalized
            # to it below) matches every line.
            from captain_claw import write_guard

            line_ending = write_guard.eol_of(content) or "\n"
            if "\r\n" in content and content.count("\r\n") != content.count("\n"):
                content = write_guard.to_eol(content, line_ending)

            # Normalize old_string / new_string line endings to match file
            if old_string is not None:
                old_string = self._normalize_line_endings(old_string, line_ending)
            if new_string is not None:
                new_string = self._normalize_line_endings(new_string, line_ending)

            # Create backup — never for a shared-agent member: backups of every
            # user share one folder per file name in the owner's workspace (and
            # pruning could drop the owner's); undo is refused for members.
            from captain_claw import speaker as _speaker

            member = _speaker.member_bound()
            backup_path = None if member else self._create_backup(file_path, kwargs)
            shown = self._member_display(file_path) if member else str(file_path)

            commit_ctx = {"inline_images": inline_images, "member": member, "kwargs": kwargs}

            # Batch mode: apply every edit in one read/write cycle.
            if batch_mode:
                return await self._apply_batch(
                    file_path, content, line_ending, edits, backup_path, shown=shown,
                    commit_ctx=commit_ctx,
                )

            # Dispatch to action handler
            result = self._dispatch(action, content, line_ending, old_string, new_string, start_line, end_line)

            if result.error:
                return ToolResult(success=False, error=result.error)

            # Atomic write
            images_note = await self._commit(file_path, result.content, commit_ctx)

            # Build response
            summary = result.summary
            if backup_path:
                summary += f"\nBackup: {backup_path}"
            summary += f"\nFile: {shown}"
            if images_note:
                summary += f"\n{images_note}"

            return ToolResult(success=True, content=summary)

        except Exception as e:
            log.error("Edit failed", path=path, action=action, error=str(e))
            return ToolResult(success=False, error=str(e))

    @staticmethod
    def _member_display(file_path: Path) -> str:
        """A shared-agent member's view of *file_path*: ``vfs:<project>/…`` for
        a VFS file, else relative to the saved/ base — never a host path."""
        from captain_claw import speaker as _speaker
        from captain_claw.vfs import to_display, user_root

        real = Path(file_path).resolve()
        try:
            real.relative_to(Path(user_root()).resolve())
            return to_display(real)
        except (ValueError, PermissionError, OSError):
            pass
        roots = _speaker.current_roots()
        if roots is not None:
            try:
                return "saved/" + real.relative_to(roots.saved_base).as_posix()
            except ValueError:
                pass
        return Path(file_path).name

    # ── Path resolution (mirrors ReadTool) ──────────────────────────

    @staticmethod
    def _resolve_path(path: str, kwargs: dict[str, Any]) -> Path | None:
        """Resolve file path using the same logic as ReadTool."""
        # Shared VFS paths resolve into the cross-agent tree.
        if is_vfs_path(path):
            target = resolve_vfs_path(path)
            return target if (target is not None and target.exists()) else None

        raw_path = Path(path).expanduser()

        if raw_path.is_absolute():
            file_path = raw_path.resolve()
        else:
            runtime_base = kwargs.get("_runtime_base_path")
            if runtime_base is not None:
                file_path = (Path(runtime_base) / raw_path).resolve()
            else:
                file_path = raw_path.resolve()

        if not file_path.exists():
            # Try workflow-run directory
            workflow_run_dir = kwargs.get("_workflow_run_dir")
            if workflow_run_dir is not None:
                wrd = Path(workflow_run_dir)
                _rel = Path(path).expanduser()
                if _rel.is_absolute():
                    _rel = Path(*_rel.parts[1:])
                candidate = (wrd / _rel).resolve()
                if not candidate.exists():
                    candidate = wrd / Path(path).name
                if candidate.exists():
                    file_path = candidate

        if not file_path.exists():
            # File registry resolution
            file_registry = kwargs.get("_file_registry")
            if file_registry is not None:
                try:
                    resolved = file_registry.resolve(path)
                except Exception:
                    resolved = None
                if resolved is not None:
                    candidate = Path(resolved).expanduser().resolve()
                    if candidate.exists():
                        return candidate
            return None

        return file_path

    # ── Line ending helpers ─────────────────────────────────────────

    @staticmethod
    def _normalize_line_endings(text: str, target: str) -> str:
        """Normalize line endings in text to match the target style."""
        # First normalize everything to \n, then convert to target
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if target == "\r\n":
            return normalized.replace("\n", "\r\n")
        return normalized

    # ── Backup logic ────────────────────────────────────────────────

    @staticmethod
    def _backup_dir_for(file_path: Path, kwargs: dict[str, Any]) -> Path:
        """Compute the backup directory for a file."""
        from captain_claw.config import get_config
        cfg = get_config().tools.edit
        runtime_base = kwargs.get("_runtime_base_path")
        if runtime_base:
            base = Path(runtime_base)
        else:
            base = Path.cwd()

        # Build a safe directory name from the relative path
        try:
            rel = file_path.resolve().relative_to(base.resolve())
        except ValueError:
            rel = Path(file_path.name)

        safe_dir = str(rel).replace("/", "_").replace("\\", "_")
        return (base / cfg.backup_dir / safe_dir).resolve()

    def _create_backup(self, file_path: Path, kwargs: dict[str, Any]) -> str | None:
        """Create a backup of the file. Returns backup path or None if disabled."""
        from captain_claw.config import get_config
        cfg = get_config().tools.edit
        if not cfg.backup_enabled:
            return None

        backup_dir = self._backup_dir_for(file_path, kwargs)
        backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        backup_name = f"{file_path.name}.{timestamp}.bak"
        backup_path = backup_dir / backup_name

        shutil.copy2(str(file_path), str(backup_path))
        self._prune_backups(backup_dir, cfg.max_backups)

        return str(backup_path)

    @staticmethod
    def _prune_backups(backup_dir: Path, max_backups: int) -> None:
        """Keep only the N most recent backups in a directory."""
        backups = sorted(backup_dir.glob("*.bak"), key=lambda p: p.stat().st_mtime)
        while len(backups) > max_backups:
            oldest = backups.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

    def _get_latest_backup(self, file_path: Path, kwargs: dict[str, Any]) -> Path | None:
        """Return the path to the most recent backup for a file."""
        backup_dir = self._backup_dir_for(file_path, kwargs)
        if not backup_dir.exists():
            return None
        backups = sorted(backup_dir.glob("*.bak"), key=lambda p: p.stat().st_mtime)
        return backups[-1] if backups else None

    def _undo(self, file_path: Path, kwargs: dict[str, Any]) -> ToolResult:
        """Restore the most recent backup of a file."""
        latest = self._get_latest_backup(file_path, kwargs)
        if latest is None:
            return ToolResult(success=False, error=f"No backup found for: {file_path}")

        # Back up the current file first (so undo is itself undoable)
        self._create_backup(file_path, kwargs)

        # Restore
        shutil.copy2(str(latest), str(file_path))
        return ToolResult(success=True, content=f"Restored from backup: {latest}\nFile: {file_path}")

    # ── Atomic write ────────────────────────────────────────────────

    @staticmethod
    def _read_text(file_path: Path, encoding: str) -> str:
        """The file's text with its line endings as they are on disk."""
        with open(file_path, encoding=encoding, newline="") as f:
            return f.read()

    @staticmethod
    def _atomic_write(file_path: Path, content: str) -> None:
        """Write content atomically via temp file + rename — the bytes as given
        (newline=""), never os.linesep, so a file keeps its own line endings."""
        # Write to temp file in the same directory (ensures same filesystem)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(file_path.parent),
            prefix=f".{file_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(content)
            # Preserve original file permissions
            shutil.copymode(str(file_path), tmp_path)
            # The replace makes a new inode: carry the saved/ creator over
            # (PR C; a no-op outside saved/).
            from captain_claw import saved_attribution, written_by_agent
            prior = saved_attribution.prior_creator(file_path)
            # An edit keeps the agent's own file its own; someone else's file
            # stays theirs (the write tool's foreign-file guard).
            was_own = written_by_agent.is_own(file_path)
            os.replace(tmp_path, str(file_path))
            saved_attribution.note_write(file_path, prior)
            if was_own:
                written_by_agent.note(file_path)
            # Record authorship for shared VFS files (self-guards on non-VFS paths).
            from captain_claw.vfs import record_author
            record_author(file_path)
        except Exception:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    # ── Batch application ───────────────────────────────────────────

    async def _commit(self, file_path: Path, content: str, ctx: dict[str, Any] | None) -> str:
        """Write edited *content*: inline pictures put back from their
        placeholders, then (an HTML report) new ``<img>`` pictures embedded as
        base64 or (a Markdown report) saved pictures linked by their original
        URL. Returns a note on what was done with them ('' for none)."""
        ctx = ctx or {}
        member = bool(ctx.get("member"))
        kwargs = ctx.get("kwargs") or {}
        stores = None if member else research_images.lookup_stores(kwargs)
        content, _, missing = research_images.restore_inline_images(
            content, ctx.get("inline_images") or {}, stores)
        report = research_images.ReportImages()
        report.failed.extend((f"[inline image {sha}]", "picture not found") for sha in missing)
        suffix = file_path.suffix.lower()
        if not member and not research_images.code_mode():
            if suffix in research_images.HTML_SUFFIXES:
                content, embedded = await research_images.embed_html_images(
                    content, kwargs, file_path=file_path)
                report.embedded, report.embedded_bytes = embedded.embedded, embedded.embedded_bytes
                report.failed.extend(embedded.failed)
            elif suffix in research_images.MD_SUFFIXES:
                content, linked = research_images.link_markdown_images(content, kwargs, file_path)
                report.linked = linked.linked
        self._atomic_write(file_path, content)
        return report.note()

    async def _apply_batch(
        self,
        file_path: Path,
        content: str,
        line_ending: str,
        edits: list[dict[str, Any]],
        backup_path: str | None,
        *,
        shown: str | None = None,
        commit_ctx: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Apply many edits to one file in a single read/write cycle.

        Edits are applied in order against the evolving content. A failed match
        leaves the content unchanged and does NOT block later edits — the
        summary reports each edit's outcome so the model can re-issue only the
        ones that missed, instead of re-reading or rewriting the whole file."""
        cur = content
        outcomes: list[tuple[int, bool, str]] = []
        any_ok = False

        for i, spec in enumerate(edits, 1):
            if not isinstance(spec, dict):
                outcomes.append((i, False, "edit must be an object"))
                continue
            act = spec.get("action") or "replace_string"
            if act not in _ACTIONS or act == "undo":
                outcomes.append((i, False, f"invalid action '{act}'"))
                continue
            missing = [p for p in _ACTION_REQUIRED.get(act, []) if spec.get(p) is None]
            if missing:
                outcomes.append((i, False, f"requires: {', '.join(missing)}"))
                continue

            os_ = spec.get("old_string")
            ns_ = spec.get("new_string")
            if os_ is not None:
                os_ = self._normalize_line_endings(os_, line_ending)
            if ns_ is not None:
                ns_ = self._normalize_line_endings(ns_, line_ending)

            res = self._dispatch(
                act, cur, line_ending, os_, ns_, spec.get("start_line"), spec.get("end_line"),
            )
            if res.error:
                outcomes.append((i, False, res.error))
            else:
                cur = res.content
                any_ok = True
                first_line = res.summary.splitlines()[0] if res.summary else "ok"
                outcomes.append((i, True, first_line))

        images_note = ""
        if any_ok:
            images_note = await self._commit(file_path, cur, commit_ctx)

        ok_n = sum(1 for _, ok, _ in outcomes if ok)
        fail_n = len(outcomes) - ok_n
        lines = [f"Batch edit: {ok_n} applied, {fail_n} failed (of {len(outcomes)})."]
        for i, ok, msg in outcomes:
            lines.append(f"  [{i}] {'OK  ' if ok else 'FAIL'} {msg}")
        if backup_path:
            lines.append(f"Backup: {backup_path}")
        lines.append(f"File: {shown if shown is not None else file_path}")
        if images_note:
            lines.append(images_note)
        summary = "\n".join(lines)

        # Success when at least one edit applied; failures are surfaced in the
        # content so the model can fix and re-issue just those. Total failure
        # (nothing applied) returns an error so the agent retries.
        if any_ok:
            return ToolResult(success=True, content=summary)
        return ToolResult(success=False, error=summary)

    # ── Action dispatch ─────────────────────────────────────────────

    def _dispatch(
        self,
        action: str,
        content: str,
        line_ending: str,
        old_string: str | None,
        new_string: str | None,
        start_line: int | None,
        end_line: int | None,
    ) -> _EditResult:
        """Dispatch to the appropriate action handler."""
        if action == "replace_string":
            return self._act_replace_string(content, old_string, new_string)  # type: ignore[arg-type]
        elif action == "insert_after":
            return self._act_insert_after(content, old_string, new_string, line_ending)  # type: ignore[arg-type]
        elif action == "insert_before":
            return self._act_insert_before(content, old_string, new_string, line_ending)  # type: ignore[arg-type]
        elif action == "delete_string":
            return self._act_delete_string(content, old_string)  # type: ignore[arg-type]
        elif action == "insert_at_line":
            return self._act_insert_at_line(content, line_ending, start_line, new_string)  # type: ignore[arg-type]
        elif action == "delete_lines":
            return self._act_delete_lines(content, line_ending, start_line, end_line)  # type: ignore[arg-type]
        elif action == "replace_lines":
            return self._act_replace_lines(content, line_ending, start_line, end_line, new_string)  # type: ignore[arg-type]
        else:
            return _EditResult(error=f"Unknown action: {action}")

    # ── String-match actions ────────────────────────────────────────

    def _act_replace_string(self, content: str, old_string: str, new_string: str) -> _EditResult:
        if not old_string:
            return _EditResult(error="old_string cannot be empty")
        if old_string == new_string:
            return _EditResult(error="old_string and new_string are identical — nothing to change")

        count = content.count(old_string)
        if count == 0:
            return _EditResult(error=(
                "String not found in file. Make sure old_string matches the file content "
                "exactly (including whitespace and indentation)."
                + self._not_found_hint(content, old_string)
            ))
        if count > 1:
            # Find line numbers of each occurrence for helpful error
            lines = content.splitlines(keepends=True)
            match_lines = []
            pos = 0
            for i, line in enumerate(lines, 1):
                idx = content.find(old_string, pos)
                if idx is not None and idx < pos + len(line):
                    # Check if this line contains a match start
                    pass
                pos += len(line)
            # Simpler approach: find all occurrences
            match_positions = []
            start = 0
            while True:
                idx = content.find(old_string, start)
                if idx == -1:
                    break
                line_num = content[:idx].count("\n") + 1
                match_positions.append(line_num)
                start = idx + 1
            lines_str = ", ".join(str(ln) for ln in match_positions)
            return _EditResult(error=f"old_string matches {count} locations (at lines: {lines_str}). Include more surrounding context to make it unique.")

        new_content = content.replace(old_string, new_string, 1)
        # Find the line where replacement happened
        idx = content.find(old_string)
        line_num = content[:idx].count("\n") + 1
        old_lines = old_string.count("\n") + 1
        new_lines = new_string.count("\n") + 1

        # Context around edit
        context = self._context_around(new_content, line_num, new_lines)

        return _EditResult(
            content=new_content,
            summary=f"replace_string: replaced {old_lines} line(s) with {new_lines} line(s) at line {line_num}\n{context}",
        )

    def _act_insert_after(self, content: str, old_string: str, new_string: str, line_ending: str) -> _EditResult:
        if not old_string:
            return _EditResult(error="old_string (anchor) cannot be empty")

        count = content.count(old_string)
        if count == 0:
            return _EditResult(error="Anchor string not found in file.")
        if count > 1:
            return _EditResult(error=f"Anchor string matches {count} locations. Include more context to make it unique.")

        idx = content.find(old_string)
        insert_pos = idx + len(old_string)

        # Ensure new_string starts on a new line if the anchor doesn't end with one
        insertion = new_string
        if not old_string.endswith(line_ending) and not new_string.startswith(line_ending):
            insertion = line_ending + new_string

        new_content = content[:insert_pos] + insertion + content[insert_pos:]
        line_num = content[:insert_pos].count("\n") + 1
        inserted_lines = new_string.count("\n") + 1

        context = self._context_around(new_content, line_num, inserted_lines + 2)

        return _EditResult(
            content=new_content,
            summary=f"insert_after: inserted {inserted_lines} line(s) after line {line_num}\n{context}",
        )

    def _act_insert_before(self, content: str, old_string: str, new_string: str, line_ending: str) -> _EditResult:
        if not old_string:
            return _EditResult(error="old_string (anchor) cannot be empty")

        count = content.count(old_string)
        if count == 0:
            return _EditResult(error="Anchor string not found in file.")
        if count > 1:
            return _EditResult(error=f"Anchor string matches {count} locations. Include more context to make it unique.")

        idx = content.find(old_string)

        # Ensure new_string ends with a line ending if it doesn't
        insertion = new_string
        if not new_string.endswith(line_ending) and not old_string.startswith(line_ending):
            insertion = new_string + line_ending

        new_content = content[:idx] + insertion + content[idx:]
        line_num = content[:idx].count("\n") + 1
        inserted_lines = new_string.count("\n") + 1

        context = self._context_around(new_content, line_num, inserted_lines + 2)

        return _EditResult(
            content=new_content,
            summary=f"insert_before: inserted {inserted_lines} line(s) before line {line_num}\n{context}",
        )

    def _act_delete_string(self, content: str, old_string: str) -> _EditResult:
        if not old_string:
            return _EditResult(error="old_string cannot be empty")

        count = content.count(old_string)
        if count == 0:
            return _EditResult(error="String not found in file.")
        if count > 1:
            return _EditResult(error=f"String matches {count} locations. Include more context to make it unique.")

        idx = content.find(old_string)
        line_num = content[:idx].count("\n") + 1
        deleted_lines = old_string.count("\n") + 1

        new_content = content.replace(old_string, "", 1)

        context = self._context_around(new_content, line_num, 3)

        return _EditResult(
            content=new_content,
            summary=f"delete_string: removed {deleted_lines} line(s) at line {line_num}\n{context}",
        )

    # ── Line-based actions ──────────────────────────────────────────

    def _act_insert_at_line(self, content: str, line_ending: str, start_line: int, new_string: str) -> _EditResult:
        lines = content.split(line_ending)
        if start_line < 1:
            return _EditResult(error="start_line must be >= 1")
        if start_line > len(lines) + 1:
            return _EditResult(error=f"start_line {start_line} is past end of file ({len(lines)} lines)")

        new_lines = new_string.split(line_ending) if new_string else [""]
        # Insert at position (0-indexed)
        insert_idx = start_line - 1
        lines[insert_idx:insert_idx] = new_lines

        new_content = line_ending.join(lines)
        context = self._context_around(new_content, start_line, len(new_lines) + 2, line_ending)

        return _EditResult(
            content=new_content,
            summary=f"insert_at_line: inserted {len(new_lines)} line(s) at line {start_line}\n{context}",
        )

    def _act_delete_lines(self, content: str, line_ending: str, start_line: int, end_line: int) -> _EditResult:
        lines = content.split(line_ending)
        if start_line < 1 or end_line < start_line:
            return _EditResult(error=f"Invalid line range: {start_line}-{end_line}")
        if start_line > len(lines):
            return _EditResult(error=f"start_line {start_line} is past end of file ({len(lines)} lines)")
        end_line = min(end_line, len(lines))

        deleted = lines[start_line - 1 : end_line]
        del lines[start_line - 1 : end_line]

        new_content = line_ending.join(lines)
        context = self._context_around(new_content, start_line, 3, line_ending)

        return _EditResult(
            content=new_content,
            summary=f"delete_lines: removed lines {start_line}-{end_line} ({len(deleted)} line(s))\n{context}",
        )

    def _act_replace_lines(self, content: str, line_ending: str, start_line: int, end_line: int, new_string: str) -> _EditResult:
        lines = content.split(line_ending)
        if start_line < 1 or end_line < start_line:
            return _EditResult(error=f"Invalid line range: {start_line}-{end_line}")
        if start_line > len(lines):
            return _EditResult(error=f"start_line {start_line} is past end of file ({len(lines)} lines)")
        end_line = min(end_line, len(lines))

        new_lines = new_string.split(line_ending) if new_string else [""]
        old_count = end_line - start_line + 1
        lines[start_line - 1 : end_line] = new_lines

        new_content = line_ending.join(lines)
        context = self._context_around(new_content, start_line, len(new_lines) + 2, line_ending)

        return _EditResult(
            content=new_content,
            summary=f"replace_lines: replaced {old_count} line(s) with {len(new_lines)} line(s) at lines {start_line}-{end_line}\n{context}",
        )

    # ── Helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _not_found_hint(content: str, old_string: str) -> str:
        """When an exact match fails, point the model at the closest file line so
        it can fix old_string in one shot (usual cause: whitespace / HTML
        entities / a guessed string) rather than retrying blindly or rewriting
        the whole file."""
        import difflib

        first = ""
        for ln in (old_string or "").splitlines():
            if ln.strip():
                first = ln.strip()
                break
        if not first:
            return ""
        best_ratio = 0.0
        best_no = 0
        best_text = ""
        for i, line in enumerate(content.splitlines(), 1):
            ratio = difflib.SequenceMatcher(None, first, line.strip()).ratio()
            if ratio > best_ratio:
                best_ratio, best_no, best_text = ratio, i, line
        if best_no and best_ratio >= 0.6:
            snippet = best_text.strip()
            if len(snippet) > 160:
                snippet = snippet[:160] + "…"
            return f" Closest match is line {best_no}: {snippet!r} — copy it verbatim."
        return ""

    @staticmethod
    def _context_around(content: str, target_line: int, span: int = 3, line_ending: str | None = None) -> str:
        """Return a few lines of context around the edit point, with line numbers."""
        if line_ending is None:
            line_ending = "\r\n" if "\r\n" in content else "\n"
        lines = content.split(line_ending)
        start = max(0, target_line - 2)
        end = min(len(lines), target_line + span)
        context_lines = []
        for i in range(start, end):
            prefix = ">>>" if i + 1 == target_line else "   "
            context_lines.append(f"{prefix} {i + 1:4d} | {lines[i]}")
        return "\n".join(context_lines)


class _EditResult:
    """Internal result from an action handler."""

    __slots__ = ("content", "summary", "error")

    def __init__(
        self,
        content: str = "",
        summary: str = "",
        error: str = "",
    ):
        self.content = content
        self.summary = summary
        self.error = error
