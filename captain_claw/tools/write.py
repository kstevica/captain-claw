"""Write tool for writing file contents."""

import html
import os
import re
from pathlib import Path
from typing import Any

from captain_claw import line_records, research_images, saved_attribution, write_guard, written_by_agent
from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult
from captain_claw.vfs import is_vfs_path, project_is_readonly, resolve_vfs_path, split_scheme

# Heuristic markers that indicate a "status confirmation" message rather
# than substantive deliverable content. Used by the deliverable-protection
# guard below — leading markdown decoration (#, *, >, -, ✅) is stripped,
# then we look for any of the canonical "I'm done" phrasings.
_STATUS_CONFIRMATION_PATTERNS = re.compile(
    r"^[\s#*>\-]*(?:✅|✓|☑)?\s*(?:#+\s*)?"
    r"(?:"
    r"task\s+complete"
    r"|task\s+finished"
    r"|task\s+done"
    r"|task\s+accomplished"
    r"|task\s+successful"
    r"|completed\s+successfully"
    r"|done[\s\.\!\:]"
    r"|i(?:'ve|\s+have)\s+(?:successfully\s+)?(?:saved|written|created|finished|completed|synthes)"
    r"|i(?:'ll|\s+will)\s+now\s+confirm"
    r"|here(?:'s|\s+is)\s+(?:a\s+)?(?:summary|confirmation)"
    r"|summary\s+of\s+(?:what|the\s+work|completion)"
    r")",
    re.IGNORECASE,
)

# Late-import guard: FileRegistry is imported inside execute() to avoid
# circular imports when the module is loaded before the registry module.

log = get_logger(__name__)

def _keep_foreign_files() -> bool:
    try:
        from captain_claw.config import get_config

        return bool(get_config().guards.safety.keep_foreign_files)
    except Exception:  # noqa: BLE001
        return True


def _foreign_overwrite_refusal(path: str, file_path: Path, prev_text: str, content: str) -> str:
    """A refusal when a write would replace a file this agent didn't write
    with unrelated content (the old file would be lost), else ""."""
    import difflib

    if len(prev_text.strip()) < 200:
        return ""
    old_lines = [ln.strip() for ln in prev_text.splitlines() if ln.strip()]
    new_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not old_lines or not new_lines:
        return ""
    if difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).ratio() >= 0.2:
        return ""   # a revision of the same document
    # The agent's own file, as it last wrote it (remembered across restarts):
    # replacing it is its own work.
    if written_by_agent.is_own(file_path):
        return ""
    first = next((ln for ln in old_lines if ln), "")[:120]
    return (
        f"Not written: {path} already exists and holds different content that you didn't write "
        f"(it starts: \"{first}\"). Writing would replace it, and that content would be lost. Keep it: "
        "write yours under a new name in the same folder, and tell the person which file is which. "
        "Only if the person asked for this very file to be replaced, call write again with "
        f"overwrite=true: the old content is then kept beside it as {_aside_name(file_path, 1)}, "
        "so don't copy it anywhere yourself."
    )


def _aside_name(file_path: Path, n: int) -> str:
    """summary.md → summary.previous.md (n=1), summary.previous-2.md (n=2) …"""
    tag = ".previous" if n == 1 else f".previous-{n}"
    return f"{file_path.stem}{tag}{file_path.suffix}"


def _keep_aside(file_path: Path) -> Path | None:
    """Copy someone else's file that is about to be replaced to a
    `.previous` name in its own folder, where the person will look for it
    (not a scratch folder). An identical copy already there is reused.
    None when no copy could be made: the replace must not go ahead then."""
    import shutil

    try:
        data = file_path.read_bytes()
        for n in range(1, 100):
            aside = file_path.with_name(_aside_name(file_path, n))
            if aside.exists():
                if aside.is_file() and aside.read_bytes() == data:
                    return aside
                continue
            shutil.copy2(file_path, aside)
            return aside
    except OSError as exc:
        log.warning("WriteTool could not keep the old file aside", path=str(file_path), error=str(exc))
    return None

# The refusal a `_keep_existing` write gets when its file is already there.
KEEP_EXISTING_ERROR = "exists_kept"


class WriteTool(Tool):
    """Write content to files."""

    name = "write"
    description = "Create or overwrite a file with content."
    # Local file write; an HTML report may fetch the remote pictures it names.
    timeout_seconds = 40.0
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Path to the file to write. A vfs:<project>/<path> path writes "
                    "to the shared cross-agent filesystem — persistent and visible "
                    "to other agents (see the vfs tool)."
                ),
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file",
            },
            "append": {
                "type": "boolean",
                "description": "Append to file instead of overwriting",
            },
            "overwrite": {
                "type": "boolean",
                "description": (
                    "Explicitly allow replacing an existing file with much "
                    "shorter content, or a file you didn't write with "
                    "unrelated content. Without it, both are refused — use "
                    "the edit tool for targeted changes, or a new file name."
                ),
            },
        },
        "required": ["path", "content"],
    }

    @staticmethod
    def _normalize_session_id(raw: str | None) -> str:
        """Return filesystem-safe session identifier for path scoping."""
        value = (raw or "").strip()
        if not value:
            return "default"
        safe_parts = [c if c.isalnum() or c in "._-" else "-" for c in value]
        normalized = "".join(safe_parts).strip("-")
        return normalized or "default"

    @staticmethod
    def _resolve_saved_root(kwargs: dict[str, Any]) -> Path:
        """Resolve `<runtime_base>/saved` for tool-managed outputs."""
        saved_root_raw = kwargs.get("_saved_base_path")
        runtime_base_raw = kwargs.get("_runtime_base_path")
        if saved_root_raw is not None:
            saved_root = Path(saved_root_raw).expanduser().resolve()
        elif runtime_base_raw is not None:
            saved_root = (Path(runtime_base_raw).expanduser().resolve() / "saved").resolve()
        else:
            saved_root = (Path.cwd().resolve() / "saved").resolve()
        saved_root.mkdir(parents=True, exist_ok=True)
        return saved_root

    @staticmethod
    def _normalize_under_saved(path: str, saved_root: Path, session_id: str) -> Path:
        """Map any requested path into the saved root and enforce session scoping.

        Paths under ``<workspace>/output/`` (the workspace root's ``output/``
        directory, parallel to ``saved/``) are passed through directly so that
        the scale micro-loop and other internal framework code can write to a
        well-known output directory outside the ``saved/`` hierarchy.
        """
        requested = Path(path).expanduser()

        # ── Passthrough for <workspace>/output/ paths ──
        # saved_root is typically <workspace>/saved.  The workspace root is
        # its parent.  If the requested absolute path falls under
        # <workspace>/output/ we allow it directly (still within the
        # workspace sandbox).
        if requested.is_absolute():
            absolute = requested.resolve()
            workspace_root = saved_root.parent
            output_root = (workspace_root / "output").resolve()
            try:
                absolute.relative_to(output_root)
                # Path is under <workspace>/output/ — allow it directly.
                return absolute
            except ValueError:
                pass

        if requested.is_absolute():
            absolute = requested.resolve()
            try:
                absolute.relative_to(saved_root)
                relative_hint = absolute.relative_to(saved_root)
            except ValueError:
                relative_hint = Path(*absolute.parts[1:])
        else:
            relative_hint = requested

        safe_parts = [part for part in relative_hint.parts if part not in ("", ".", "..")]
        if not safe_parts:
            safe_parts = ["output.txt"]
        # Accept "saved/<category>/..." inputs and normalize from category root.
        if safe_parts and safe_parts[0].lower() == "saved":
            safe_parts = safe_parts[1:] or ["output.txt"]

        categories = {"downloads", "media", "output", "scripts", "showcase", "skills", "summaries", "tmp", "tools"}
        scoped_parts: list[str]
        if safe_parts[0] in categories:
            if len(safe_parts) >= 2 and safe_parts[1] == session_id:
                scoped_parts = safe_parts
            else:
                scoped_parts = [safe_parts[0], session_id, *safe_parts[1:]]
        else:
            scoped_parts = ["tmp", session_id, *safe_parts]

        candidate = (saved_root.joinpath(*scoped_parts)).resolve()
        try:
            candidate.relative_to(saved_root)
            return candidate
        except ValueError:
            fallback = (saved_root / "tmp" / session_id / safe_parts[-1]).resolve()
            return fallback

    @classmethod
    def resolve_local_target(cls, path: str, kwargs: dict[str, Any]) -> Path:
        """Where a write of *path* (not a vfs: path) lands: the workflow run's
        folder, the workspace repo in code mode, else the session's saved/ area.
        Other tools that create files (docx) use this so they land alike."""
        # Workflow-run override: bypass session scoping entirely,
        # preserving relative structure but stripping prefixes/traversals.
        workflow_run_dir = kwargs.get("_workflow_run_dir")
        if workflow_run_dir is not None:
            requested = Path(path).expanduser()
            # Strip absolute root so we keep only the relative parts.
            if requested.is_absolute():
                parts = list(requested.parts[1:])  # drop "/"
            else:
                parts = list(requested.parts)
            # Remove ".." traversals for safety.
            parts = [p for p in parts if p not in ("", ".", "..")]
            # Strip any leading "saved/<category>/<session-id>" prefix
            # the LLM might have added from observed tool output.
            _categories = {"downloads", "media", "output", "scripts",
                           "showcase", "skills", "summaries", "tmp", "tools", "saved"}
            while parts and parts[0].lower() in _categories:
                parts = parts[1:]
            # Strip a UUID-shaped segment (session id) if it leads.
            if parts and len(parts[0]) >= 32 and parts[0].count("-") >= 4:
                parts = parts[1:]
            if not parts:
                parts = [Path(path).name or "output.txt"]
            return Path(workflow_run_dir).joinpath(*parts)
        if os.environ.get("CLAW_WRITE_DIRECT") and kwargs.get("_runtime_base_path") is not None:
            # Code mode: write straight into the workspace repo (no saved/
            # scoping), matching shell/read/glob which anchor on the
            # workspace root. This is what makes an agent's `write index.html`
            # land in the project folder instead of saved/tmp/<session>/.
            base = Path(kwargs["_runtime_base_path"]).expanduser().resolve()
            requested = Path(path).expanduser()

            def _strip_saved_prefix(parts: list[str]) -> list[str]:
                # The generic agent instructions teach a
                # saved/<category>/<session>/ output convention; in code
                # mode `saved/` is GITIGNORED runtime scratch, so a
                # deliverable written there would silently vanish from
                # git/history/review. Strip that prefix so the file lands
                # in the real repo tree instead.
                if not parts or parts[0].lower() != "saved":
                    return parts
                parts = parts[1:]
                _categories = {"downloads", "media", "output", "scripts",
                               "showcase", "skills", "summaries", "tmp", "tools"}
                if parts and parts[0].lower() in _categories:
                    parts = parts[1:]
                # Session-ish segment: uuid-shaped, 8+ hex chars, or a
                # literal "<session>"-style placeholder from a plan.
                if parts:
                    seg = parts[0]
                    if (
                        (len(seg) >= 32 and seg.count("-") >= 4)
                        or re.fullmatch(r"[0-9a-fA-F]{8,}", seg)
                        or (seg.startswith("<") and seg.endswith(">"))
                    ):
                        parts = parts[1:]
                return parts

            if requested.is_absolute():
                cand = requested.resolve()
                try:
                    rel_parts = list(cand.relative_to(base).parts)
                except ValueError:
                    rel_parts = [p for p in requested.parts[1:] if p not in ("", ".", "..")]
            else:
                rel_parts = [p for p in requested.parts if p not in ("", ".", "..")]
            rel_parts = _strip_saved_prefix(rel_parts)
            file_path = base.joinpath(*rel_parts) if rel_parts else base / "output.txt"
            # Never escape the workspace.
            try:
                file_path.resolve().relative_to(base)
            except ValueError:
                file_path = base / (requested.name or "output.txt")
            return file_path
        saved_root = cls._resolve_saved_root(kwargs)
        session_id = cls._normalize_session_id(str(kwargs.get("_session_id", "")))
        return cls._normalize_under_saved(path, saved_root, session_id)

    @staticmethod
    async def _report_images(content: str, file_path: Path, suffix: str,
                             kwargs: dict[str, Any]) -> tuple[str, str]:
        """``(content, note)`` with a report's pictures handled (see research_images).

        Placeholders a `read` showed are put back from the file being replaced
        (any text file); embedding and linking are for reports only — never for
        a code agent's repo files or a shared-agent member's writes.
        """
        from captain_claw import speaker as _speaker

        if "[inline image " not in content and suffix not in (
                research_images.HTML_SUFFIXES | research_images.MD_SUFFIXES):
            return content, ""
        member = _speaker.member_bound()
        previous = ""
        if file_path.is_file() and "[inline image " in content:
            try:
                previous = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                previous = ""
        if member or research_images.code_mode():
            _, mapping = research_images.collapse_inline_images(previous)
            content, _, _ = research_images.restore_inline_images(content, mapping)
            return content, ""
        if suffix in research_images.HTML_SUFFIXES:
            content, report = await research_images.embed_html_images(
                content, kwargs, file_path=file_path, previous=previous)
            return content, report.note()
        stores = research_images.lookup_stores(kwargs)
        _, mapping = research_images.collapse_inline_images(previous)
        content, _, _ = research_images.restore_inline_images(content, mapping, stores)
        if suffix in research_images.MD_SUFFIXES:
            content, report = research_images.link_markdown_images(content, kwargs, file_path)
            return content, report.note()
        return content, ""

    async def execute(self, path: str, content: str, append: bool = False,
                      overwrite: bool = False, **kwargs: Any) -> ToolResult:
        """Write content to a file.

        Args:
            path: Path to file
            content: Content to write
            append: Whether to append instead of overwrite
            overwrite: Explicitly allow a destructive shrink-rewrite of an
                existing file (see the shrink guard below)

        Returns:
            ToolResult with status
        """
        try:
            # write puts text in a file; a ".docx" made that way is not a Word
            # document and won't open.
            if Path(str(path)).suffix.lower() in (".docx", ".docm", ".dotx"):
                return ToolResult(
                    success=False,
                    error="docx_needs_docx_tool",
                    content=(
                        "❌ Refused: write makes text files — a .docx written this way "
                        "won't open in Word. Use the docx tool: action=create with the "
                        "document as Markdown (or action=edit to change an existing one)."
                    ),
                )
            # The same goes for workbooks and decks, which are zips of XML too.
            suffix = Path(str(path)).suffix.lower()
            if suffix in (".xlsx", ".xlsm", ".xltx", ".xltm", ".xls", ".xlsb"):
                return ToolResult(
                    success=False,
                    error="xlsx_needs_xlsx_tool",
                    content=(
                        "❌ Refused: write makes text files — a workbook written this way won't "
                        "open in Excel. Use the xlsx tool: action=create with `sheets` (or "
                        "action=edit to change an existing one)."
                    ),
                )
            if suffix in (".pptx", ".pptm", ".potx", ".ppt"):
                return ToolResult(
                    success=False,
                    error="pptx_needs_pptx_tool",
                    content=(
                        "❌ Refused: write makes text files — a deck written this way won't open "
                        "in PowerPoint. Use the pptx tool: action=create with `slides` (or "
                        "action=edit to change an existing one)."
                    ),
                )
            _guard = write_guard.guard_config()

            # ── Tier 1 (default-on) — refuse junk content at the boundary ──
            # A weak model that re-issues a write from its own compacted history
            # sends the acknowledgement marker ("[written to disk: …]") AS the
            # file body; an empty body is almost always a dropped argument. Refuse
            # both loudly so the model re-issues real content, rather than
            # silently persisting an 88-byte stub. (CLAW_WRITE_GUARD=0 disables.)
            if _guard.reject_placeholder:
                if write_guard.is_placeholder_content(content):
                    return ToolResult(
                        success=False,
                        error="placeholder_content_rejected",
                        content=(
                            "❌ Refused: the content is a tool acknowledgement/"
                            "compaction marker (e.g. '[written to disk: …]'), not "
                            "file text. Your history may show a past write that "
                            "way — that is a display marker, NOT the file's "
                            "content. Re-issue `write` with the FULL text; for a "
                            "long file write the first part, then call `write` "
                            "again with append=true for the rest."
                        ),
                    )
                if write_guard.is_empty_content(content):
                    _bn = write_guard.basename_of(path)
                    if _bn not in write_guard.EMPTY_ALLOW:
                        return ToolResult(
                            success=False,
                            error="empty_content_rejected",
                            content=(
                                "❌ Refused: no content to write. If you meant to "
                                "create an intentionally empty file, that is only "
                                "allowed for conventional empties (e.g. "
                                "__init__.py). Otherwise re-issue `write` with the "
                                "file's full text."
                            ),
                        )

            _repair_note = ""
            # Shared VFS write (vfs:<project>/...) — real file in the
            # cross-agent tree, bypassing per-session saved/ scoping.
            if is_vfs_path(path):
                if project_is_readonly(split_scheme(path)[0]):
                    from captain_claw.vfs import readonly_reason
                    return ToolResult(
                        success=False,
                        error=(
                            f"'{split_scheme(path)[0]}' cannot be written to: "
                            f"{readonly_reason(split_scheme(path)[0]) or 'it is read-only'}."
                        ),
                    )

                # ── Tier 2 (worker-only, CLAW_WRITE_STRICT) — deliverable name/size ──
                # In a Vatra run each part has a code-assigned filename. Repair a
                # model-shortened basename against the declared set, require an
                # extension so an extensionless stub can't be created silently, and
                # enforce a byte floor so a "summary as the deliverable" fails at
                # write time instead of at the run gate.
                if _guard.require_extension_vfs and write_guard.strict_worker():
                    _declared = write_guard.declared_files()
                    if write_guard.requires_extension(path):
                        _fixed = write_guard.repair_declared_name(
                            write_guard.basename_of(path), _declared)
                        if _fixed:
                            _given = write_guard.basename_of(path)
                            path = path[: len(path) - len(_given)] + _fixed
                            _repair_note = f" (repaired from {_given})"
                        else:
                            return ToolResult(
                                success=False,
                                error="path_missing_extension",
                                content=(
                                    f"❌ Refused: '{write_guard.basename_of(path)}' "
                                    "has no file extension. Write the deliverable "
                                    "with its full declared name, e.g. "
                                    "vfs:<project>/<name>.md."
                                ),
                            )
                    _floor = write_guard.min_bytes_floor()
                    if (
                        _floor
                        and not append
                        and write_guard.basename_of(path) in
                        [write_guard.basename_of(d) for d in _declared]
                        and len(content.encode("utf-8", errors="replace")) < _floor
                    ):
                        return ToolResult(
                            success=False,
                            error="content_below_floor",
                            content=(
                                f"❌ Refused: '{write_guard.basename_of(path)}' is a "
                                f"declared deliverable part but the content is only "
                                f"{len(content.encode('utf-8', errors='replace'))} "
                                f"bytes (floor {_floor}). A summary or outline is "
                                "not acceptable — write the part IN FULL "
                                "(chapter-by-chapter with append=true if long)."
                            ),
                        )

                file_path = resolve_vfs_path(path, create_parents=True)
                if file_path is None:
                    return ToolResult(
                        success=False,
                        error=f"Invalid vfs path (escapes user root): {path}",
                    )

            if not is_vfs_path(path):  # a vfs file_path was resolved above
                file_path = self.resolve_local_target(path, kwargs)

            # The agent's own auto-save (a reply saved to the file the person
            # named) passes `_keep_existing`: it may make a file, never replace
            # one — that file is earlier work, not this reply's. Checked here,
            # where the path resolves exactly as the write would land.
            if kwargs.get("_keep_existing") and not append and file_path.exists():
                return ToolResult(
                    success=False,
                    error=KEEP_EXISTING_ERROR,
                    content=(
                        f"Not written: {path} already exists, so it was left as it "
                        "was (an auto-save never replaces an existing file)."
                    ),
                )

            # A CSV or TSV whose rows don't all have the header's number of
            # fields (an unquoted comma, two rows run together) is refused
            # before anything is written: repairing it later took a script.
            _rows_off = line_records.row_mismatch(file_path, content, append=append)
            if _rows_off:
                log.warning("WriteTool refused table rows", path=str(file_path), append=append)
                return ToolResult(success=False, error="table_rows_mismatch", content=_rows_off)

            # Ensure parent directory exists
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Detect overwrite — track pre-existing file size so we can
            # warn the LLM that it's overwriting (and suggest edit instead).
            #
            # Deliverable-protection guard: when the new content is much
            # shorter than what's already on disk AND looks like a status
            # confirmation ("Task Complete ✅", "Done!", "I've successfully
            # saved...", etc.), refuse the write. This catches the failure
            # mode where an LLM correctly saves a deliverable in one tool
            # call, then makes a second write_file call to "narrate" the
            # completion — destroying the actual deliverable.
            _overwrite_info: str | None = None
            _kept_aside: Path | None = None
            if not append and file_path.exists():
                try:
                    _prev_size = file_path.stat().st_size
                    _prev_text = file_path.read_text(encoding="utf-8", errors="replace")
                    _prev_lines = _prev_text.count("\n") + 1
                    if file_path.suffix.lower() in research_images.HTML_SUFFIXES:
                        # Inline pictures don't count: a rewrite carries them
                        # as the placeholders `read` showed.
                        _prev_size = len(research_images.collapse_inline_images(
                            _prev_text)[0].encode("utf-8"))
                    new_size = len(content.encode("utf-8"))
                    # Someone else's file with unrelated content (safety_guard
                    # setting keep_foreign_files): never replaced silently, and
                    # never lost — overwrite=true first keeps the old content
                    # beside it (a model left alone kept it in saved/tmp/).
                    if _keep_foreign_files() and not any(
                            p in {".plans", ".reports"} for p in file_path.parts):
                        _foreign = _foreign_overwrite_refusal(path, file_path, _prev_text, content)
                        if _foreign and not overwrite:
                            log.warning("WriteTool refused foreign overwrite", path=str(file_path))
                            return ToolResult(success=False, content=_foreign,
                                              error="foreign_overwrite_refused")
                        if _foreign:
                            _kept_aside = _keep_aside(file_path)
                            if _kept_aside is None:
                                return ToolResult(
                                    success=False, error="foreign_keep_failed",
                                    content=(
                                        f"Not written: {path} holds content you didn't write, and "
                                        "no copy of it could be kept beside it, so replacing it "
                                        "would lose it. Write yours under a new name in the same "
                                        "folder and tell the person which file is which."
                                    ),
                                )
                            log.info("WriteTool kept the old file aside", path=str(file_path),
                                     aside=str(_kept_aside))
                    # Only fire on substantive shrinks (50%+ reduction) and
                    # only when the previous file was meaningful (>= 1 KB).
                    # The pattern check confines us to obvious confirmation
                    # text — refinement rewrites that happen to be shorter
                    # do NOT match.
                    if (
                        _prev_size >= 1024
                        and new_size < _prev_size // 2
                        and _STATUS_CONFIRMATION_PATTERNS.match(content[:160] or "")
                    ):
                        log.warning(
                            "WriteTool refused deliverable overwrite",
                            path=str(file_path),
                            prev_size=_prev_size,
                            new_size=new_size,
                        )
                        return ToolResult(
                            success=False,
                            content=(
                                f"❌ Refused to overwrite {path}: the existing "
                                f"file is {_prev_size} bytes (your new content "
                                f"is only {new_size} bytes and starts with a "
                                f"completion-confirmation phrase). The file you "
                                f"already wrote IS your deliverable — narrate "
                                f"completion in your text response, NOT by "
                                f"writing back to the same file. If you really "
                                f"need to revise, use the edit_file tool for "
                                f"targeted changes."
                            ),
                            error="deliverable_overwrite_refused",
                        )
                    # ── Shrink guard ──────────────────────────────────
                    # Refuse ANY write that would replace a substantial
                    # existing file with drastically shorter content,
                    # regardless of what the content looks like. This is
                    # the failure mode where a model intends "two targeted
                    # fixes" but emits only a fragment of the file —
                    # silently destroying the rest (a 1815-line game was
                    # once replaced by 14 lines this way). `edit` is the
                    # right tool for changes; `overwrite=true` is the
                    # explicit, auditable escape hatch for an intentional
                    # full rewrite.
                    # Plans and reports are regenerable process docs, not
                    # deliverables — rewriting one shorter is legitimate, and
                    # refusing it derails weak models into plan bookkeeping
                    # instead of building (SW10 run).
                    _doc_dirs = {".plans", ".reports"}
                    _is_process_doc = any(p in _doc_dirs for p in file_path.parts)
                    if (
                        not overwrite
                        and not _is_process_doc
                        and _prev_size >= 1024
                        and new_size < _prev_size // 2
                    ):
                        log.warning(
                            "WriteTool refused shrink overwrite",
                            path=str(file_path),
                            prev_size=_prev_size,
                            new_size=new_size,
                        )
                        return ToolResult(
                            success=False,
                            content=(
                                f"❌ Refused to overwrite {path}: the existing file has "
                                f"{_prev_lines} lines ({_prev_size} bytes) but your new "
                                f"content is only {new_size} bytes — writing it would "
                                f"DESTROY most of the file. The write tool replaces the "
                                f"ENTIRE file; it is not for partial changes. For targeted "
                                f"changes, use the `edit` tool (old_string → new_string). "
                                f"If you truly intend to replace the whole file with this "
                                f"shorter version, read the current file first, then call "
                                f"write again with overwrite=true."
                            ),
                            error="shrink_overwrite_refused",
                        )
                    _overwrite_info = (
                        f"⚠️ Overwrote existing file (was {_prev_lines} lines, "
                        f"{_prev_size} bytes). Consider using the edit tool "
                        f"for targeted changes instead of rewriting the entire file."
                    )
                except Exception:
                    _overwrite_info = "⚠️ Overwrote existing file."

            # Sanitize content: strip C0/C1 control characters that the LLM
            # may emit when it fails to reproduce Unicode (e.g. £→\x00a3,
            # €→\x01, '→\x02).  Preserve normal whitespace (\t \n \r).
            content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', content)

            # Unescape HTML entities for markup files.  LLMs sometimes emit
            # &lt; / &gt; / &amp; / &quot; instead of literal < > & " when
            # generating HTML/SVG/XML, which produces broken output.
            suffix = file_path.suffix.lower()
            if suffix in ('.html', '.htm', '.svg', '.xml', '.xhtml'):
                content = html.unescape(content)

            # Pictures in a report (research_images): an HTML report gets them
            # inline as base64 so it stands alone; a Markdown report links each
            # saved picture by its original URL.
            content, _images_note = await self._report_images(content, file_path, suffix, kwargs)

            # Line endings (write_guard.eol_for_write): the file keeps its own,
            # a new .bat/.cmd gets CRLF, anything else lands exactly as sent.
            # newline="" below writes these bytes on every OS — text mode on
            # Windows turned each "\n" into "\r\n", so the readback saw a size
            # mismatch and the model re-issued the same write, again and again.
            content = write_guard.to_eol(
                content, write_guard.eol_for_write(file_path, exists=file_path.is_file()))

            # One record per line (CSV, TSV, JSON Lines, logs): the text ends
            # with a newline, and appended after a last line that has none it
            # starts on a new one — it used to join the file's last row.
            if suffix in line_records.RECORD_SUFFIXES:
                content = line_records.on_own_lines(
                    file_path, content, append=append,
                    eol=write_guard.eol_of(content)
                    or (write_guard.file_eol(file_path) if file_path.is_file() else None) or "\n")

            # Write file
            mode = "a" if append else "w"

            def _write_once() -> None:
                with open(file_path, mode, encoding="utf-8", newline="") as f:
                    f.write(content)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except Exception:
                        pass  # fsync best-effort (some filesystems/pipes reject it)

            # Byte count already on disk when appending, so readback can verify
            # prev + new rather than re-hashing the prior content.
            _append_prev = 0
            if append:
                try:
                    _append_prev = file_path.stat().st_size if file_path.exists() else 0
                except Exception:
                    _append_prev = 0

            # Who created this saved/ file before this write (PR C); a no-op
            # outside saved/ (vfs, Code-agent repo writes).
            _prior = saved_attribution.prior_creator(file_path)
            # The file is the agent's own after this write when the agent
            # wrote all of it: a new file or a full rewrite, or an append to a
            # file that was already its own (written_by_agent).
            _own_after = (not append or not file_path.exists()
                          or written_by_agent.is_own(file_path))
            _write_once()

            # ── Write-then-readback verify (default-on) ──
            # Re-open the file and confirm it holds what was sent, so a silently
            # truncated or dropped write becomes an error the caller must act on
            # instead of a reported success. Overwrites re-write on mismatch;
            # appends verify once (a blind re-append would double the content).
            _verify_receipt = ""
            if _guard.verify_readback:
                rb = write_guard.verify_readback(file_path, content, append, _append_prev)
                _retries = 0 if append else _guard.verify_retries
                while not rb["ok"] and _retries > 0:
                    log.warning("Write readback mismatch — retrying",
                                path=str(file_path), reason=rb.get("reason"))
                    _write_once()
                    rb = write_guard.verify_readback(file_path, content, append, _append_prev)
                    _retries -= 1
                if not rb["ok"]:
                    log.error("Write verify failed", path=str(file_path), reason=rb.get("reason"))
                    # Already re-written verify_retries times: the same write
                    # again lands the same way, so say what to do instead.
                    return ToolResult(
                        success=False,
                        error="write_verify_failed",
                        content=(
                            f"❌ The write to {path} could not be verified on disk "
                            f"({rb.get('reason', 'unknown')}) — it was re-written and "
                            "checked again with the same result. The file may be "
                            "truncated or missing. Do not repeat this write unchanged: "
                            "read the file to see what landed, or tell the user the "
                            "disk may be full or the folder not writable."
                        ),
                    )
                if rb.get("note"):
                    log.warning("Write readback: line endings differ", path=str(file_path),
                                note=rb.get("note"))
                _verify_receipt = f" · verified {rb['bytes']} bytes"
                if rb.get("sha8"):
                    _verify_receipt += f" sha={rb['sha8']}"

            if _own_after:
                written_by_agent.note(file_path)

            # Record who authored this shared file (best-effort, VFS writes only).
            if is_vfs_path(path):
                from captain_claw.vfs import record_author
                record_author(file_path)
            # ...and who created a saved/ file (the commons on a shared agent).
            saved_attribution.note_write(file_path, _prior)

            # result_msg stays byte-identical in shape (path then an optional
            # "(requested: …)" the tool-output parser strips) — the repair note
            # and verify receipt ride in system_hint so they never leak into
            # _parse_written_path_from_tool_output's captured path.
            redirect_note = ""
            requested = Path(path).expanduser()
            if str(requested) != str(file_path):
                redirect_note = f" (requested: {path})"

            # Register the logical -> physical mapping so other tasks /
            # later reads can find this file by its original requested path.
            file_registry = kwargs.get("_file_registry")
            if file_registry is not None:
                try:
                    file_registry.register(
                        logical_path=path,
                        physical_path=str(file_path),
                        task_id=str(kwargs.get("_task_id", "")),
                    )
                except Exception:
                    pass  # Best-effort; don't fail writes on registry errors

            _line_count = content.count("\n") + 1
            result_msg = f"Written {len(content)} chars ({_line_count} lines) to {file_path}{redirect_note}"
            if _overwrite_info:
                result_msg = f"{result_msg}\n{_overwrite_info}"
            if _kept_aside is not None:
                result_msg = (
                    f"{result_msg}\nThe content that was there (not yours) was kept at "
                    f"{_kept_aside}. Tell the person both names: which file is theirs and which is new."
                )
            # Hint: prevent read-after-write waste (LLM sometimes reads
            # back a file it just wrote, wasting an iteration) and
            # second-guess rewrites (regenerating the whole file from
            # scratch right after a successful write).
            _saved = f"Saved and verified ({rb['bytes']} bytes" + (
                f", sha {rb['sha8']})" if rb.get("sha8") else ")"
            ) if (_guard.verify_readback and _verify_receipt) else "Saved."
            _compaction_note = (
                " Your history may later show this write as '[written to disk: "
                "…]' — that is a compaction marker, NOT file content; never pass "
                "it back as `content`, and never rewrite the file because you see "
                "it."
            )
            if append:
                _hint = (
                    f"{_saved} Do NOT read this file back — you already know its "
                    "contents. Proceed to the next item." + _compaction_note
                )
            else:
                _hint = (
                    f"{_saved} Do NOT read this file back — you already know its "
                    "contents. The file is saved and complete; do NOT "
                    "rewrite it from scratch. If it needs changes, use the "
                    "edit tool for targeted modifications. If you are done, "
                    "provide your final text response." + _compaction_note
                )
            if _repair_note:
                _hint = f"Wrote the declared name{_repair_note}. {_hint}"
            if _images_note:
                result_msg = f"{result_msg}\n{_images_note}"
            return ToolResult(
                success=True,
                content=result_msg,
                system_hint=_hint,
            )

        except Exception as e:
            log.error("Write failed", path=path, error=str(e))
            return ToolResult(
                success=False,
                error=str(e),
            )
