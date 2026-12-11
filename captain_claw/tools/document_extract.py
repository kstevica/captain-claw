"""Document extraction tools (PDF/DOCX/XLSX/PPTX) with Markdown output."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
import io
import math
from pathlib import Path
import posixpath
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult

log = get_logger(__name__)


def _escape_md_cell(value: str) -> str:
    """Escape markdown table cell separators."""
    return (value or "").replace("|", "\\|").replace("\n", "<br>")


def _normalize_text(value: str) -> str:
    """Normalize whitespace while preserving line boundaries."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in (value or "").splitlines()]
    return "\n".join(line for line in lines if line)


def _truncate_markdown(markdown: str, max_chars: int) -> str:
    """Trim markdown output to `max_chars` while keeping response explicit."""
    if len(markdown) <= max_chars:
        return markdown
    suffix = "\n\n... [truncated]"
    keep = max(0, max_chars - len(suffix))
    return markdown[:keep] + suffix


# ── Reading bytes under their own name ───────────────────────────────
#
# Every extractor here starts its Markdown with ``# <file name>``, and the
# model and the UI's section lists see that heading. Bytes that arrive without
# a file of their own (an upload, a Drive download, an attachment) are written
# under the name they came with, so the heading is "Refund policy.docx", not
# a temp name like "tmph5n1x2i6.docx".

_UNSAFE_IN_NAME = re.compile(r'[\x00-\x1f\x7f:*?"<>|]')
_MAX_NAME_BYTES = 200


def safe_file_name(name: str, suffix: str) -> str:
    """*name* — a file's name as the person, the agent or the source gave it —
    fit to be written in a folder of its own: just its last part, without
    characters a file system refuses, not too long, ending in *suffix* (what
    decides how it is read). "" when nothing of it is left."""
    base = _UNSAFE_IN_NAME.sub("_", Path(str(name or "").replace("\\", "/")).name)
    if base.lower().endswith(suffix.lower()):   # as it was written: "Policy.DOCX"
        stem, suffix = base[: len(base) - len(suffix)], base[len(base) - len(suffix):]
    else:
        stem = base
    budget = _MAX_NAME_BYTES - len(suffix.encode("utf-8"))
    stem = stem.strip(" .").encode("utf-8")[:budget].decode("utf-8", errors="ignore").rstrip(" .")
    return f"{stem}{suffix}" if stem else ""


@contextmanager
def named_copy(data: bytes, suffix: str, name: str = "") -> Iterator[Path]:
    """*data* as a file in a temporary folder of its own, named after *name*
    (see :func:`safe_file_name`) — or a temporary name when nothing of *name*
    is usable. The folder and the file are removed on exit."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (safe_file_name(name, suffix) or f"{Path(folder).name}{suffix}")
        path.write_bytes(data)
        yield path


_DEFAULT_EXTRACT_CHARS = 120_000


def _extract_char_limit(max_chars: Any, *, tool_loop: bool = False) -> int:
    """Characters an extract keeps: the model's max_chars when given; else, for a
    call through the agent's tool loop under the in-turn context governor, the
    whole document (the loop's spill decides what stays inline and saves the
    rest to a file); else 120k. Callers outside the loop (google_drive,
    microsoft_onedrive) have no spill behind them and keep the 120k default."""
    if max_chars is not None:
        try:
            return max(1, int(max_chars))
        except (TypeError, ValueError):
            pass
    from captain_claw import context_spill

    if tool_loop and context_spill.governor_enabled():
        return context_spill.SPILL_SOURCE_MAX
    return _DEFAULT_EXTRACT_CHARS


def _require_existing_file(
    path: str,
    runtime_base_path: str | Path | None = None,
) -> tuple[Path | None, str | None]:
    """Validate path points to an existing file and return resolved path.

    Relative paths are resolved against *runtime_base_path* (the workspace
    root) when provided, falling back to the process CWD otherwise.
    """
    try:
        raw = Path(path).expanduser()
        if raw.is_absolute():
            file_path = raw.resolve()
        elif runtime_base_path is not None:
            file_path = (Path(runtime_base_path) / raw).resolve()
        else:
            file_path = raw.resolve()
    except Exception as e:
        return None, f"Invalid path '{path}': {e}"

    if not file_path.exists():
        return None, f"File not found: {path}"
    if not file_path.is_file():
        return None, f"Not a file: {path}"
    return file_path, None


async def _resolve_readable_file(
    path: str,
    runtime_base_path: str | Path | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve a tool path to a real, readable local file — vfs- and Drive-aware.

    The superset of :func:`_require_existing_file` that every binary reader
    should use so a remote file behaves like a local one:

    - a ``vfs:<project>/…`` path resolves into the shared cross-agent tree (as
      the ``read`` tool does), instead of being looked up literally and missing;
    - a Google Drive placeholder is materialised to its real bytes on demand and
      the cached real file (same extension) is returned, so a parser opens the
      actual document/image rather than the "not cloned" marker text;
    - a Drive fetch failure becomes a clear message here, not an "invalid ZIP" or
      utf-8 decode error three layers down.

    Returns ``(path, None)`` on success or ``(None, error)``. Non-Drive paths
    pay only a couple of stat calls (the mount probe short-circuits).
    """
    from captain_claw.vfs import is_vfs_path, resolve_vfs_path

    if is_vfs_path(str(path)):
        target = resolve_vfs_path(str(path))
        if target is None:
            return None, f"Invalid vfs path (escapes user root): {path}"
        if not target.exists():
            return None, f"File not found: {path}"
        if not target.is_file():
            return None, f"Not a file: {path}"
        file_path: Path = target
    else:
        file_path_opt, error = _require_existing_file(path, runtime_base_path=runtime_base_path)
        if error:
            return None, error
        assert file_path_opt is not None
        file_path = file_path_opt

    # Google Drive mount: fetch the real bytes for a placeholder and hand back the
    # cached real file. A non-Drive path returns None (used unchanged). The Drive
    # subsystem is imported lazily so a deployment without it still resolves
    # ordinary files. Never for a shared folder's file or another user's: those
    # are always parsed as the plain local file (no fetch, no cache written).
    from captain_claw import pack_access

    if not pack_access.drive_hooks_ok(file_path):
        return file_path, None
    try:
        from captain_claw.drive_client import DriveError
        from captain_claw.vfs_drive import materialize
    except Exception:
        return file_path, None
    try:
        real = await materialize(file_path)
    except DriveError as exc:
        return None, (
            f"'{file_path.name}' lives in Google Drive and its content could not "
            f"be fetched: {exc}"
        )
    except Exception as exc:  # never turn a resolver hiccup into a hard failure
        log.debug("Drive materialize skipped", path=str(path), error=str(exc))
        return file_path, None
    return (real or file_path), None


def _with_pack_header(file_path: Path, content: str) -> str:
    """Prefix what was extracted from a shared folder's file (vfs:@alias) — or
    from a saved/ file someone other than the caller created (PR C, J12) —
    with the attribution line; any other file's text is returned unchanged."""
    from captain_claw import pack_access, saved_attribution

    header = pack_access.read_header(file_path) or saved_attribution.read_header(file_path)
    return f"{header}\n{content}" if header else content


def _pack_error(path: str, exc: Exception) -> str:
    """``str(exc)``, but never a host path for a shared folder's file."""
    from captain_claw import pack_access

    if pack_access.is_pack_value(path):
        return pack_access.scrub_roots(str(exc))
    return str(exc)


def _local_name(tag: str) -> str:
    """Return XML local name for namespaced tags."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _extract_docx_paragraph_text(paragraph: ET.Element, ns: dict[str, str]) -> str:
    """Extract concatenated text from a DOCX paragraph element."""
    chunks: list[str] = []
    for text_node in paragraph.findall(".//w:t", ns):
        if text_node.text:
            chunks.append(text_node.text)
    return _normalize_text("".join(chunks))


def _extract_docx_table_markdown(table_el: ET.Element, ns: dict[str, str]) -> list[str]:
    """Convert a DOCX table element to Markdown table lines."""
    rows: list[list[str]] = []
    for row_el in table_el.findall("./w:tr", ns):
        cells: list[str] = []
        for cell_el in row_el.findall("./w:tc", ns):
            cell_lines: list[str] = []
            for para in cell_el.findall(".//w:p", ns):
                text = _extract_docx_paragraph_text(para, ns)
                if text:
                    cell_lines.append(text)
            cells.append(" ".join(cell_lines).strip())
        if any(cell.strip() for cell in cells):
            rows.append(cells)

    if not rows:
        return []

    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    header = normalized[0]
    separator = ["---"] * width
    body = normalized[1:]

    lines = [
        "| " + " | ".join(_escape_md_cell(cell) for cell in header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |")
    return lines


def _extract_docx_markdown(path: Path) -> str:
    """Extract DOCX content as markdown."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path, "r") as archive:
        raw = archive.read("word/document.xml")
    root = ET.fromstring(raw)
    body = root.find("w:body", ns)
    if body is None:
        return f"# {path.name}\n\n_(No document body found.)_"

    lines: list[str] = [f"# {path.name}", ""]
    for child in list(body):
        child_name = _local_name(child.tag)
        if child_name == "p":
            text = _extract_docx_paragraph_text(child, ns)
            if not text:
                continue
            style = child.find("./w:pPr/w:pStyle", ns)
            style_val = ""
            if style is not None:
                style_val = str(style.get(f"{{{ns['w']}}}val", "")).strip().lower()
            if style_val.startswith("heading"):
                digits = "".join(ch for ch in style_val if ch.isdigit())
                level = min(6, max(1, int(digits) if digits else 1))
                lines.append(f"{'#' * level} {text}")
            elif child.find("./w:pPr/w:numPr", ns) is not None:
                lines.append(f"- {text}")
            else:
                lines.append(text)
            lines.append("")
            continue
        if child_name == "tbl":
            table_lines = _extract_docx_table_markdown(child, ns)
            if table_lines:
                lines.extend(table_lines)
                lines.append("")

    rendered = "\n".join(lines).strip()
    return rendered if rendered else f"# {path.name}\n\n_(No extractable text found.)_"


def _xlsx_col_to_index(cell_ref: str) -> int:
    """Convert cell reference column letters (e.g. 'AB12') to zero-based index."""
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    if not letters:
        return 0
    idx = 0
    for ch in letters:
        idx = (idx * 26) + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _xlsx_index_to_col(idx: int) -> str:
    """Convert zero-based column index to Excel column letters."""
    n = idx + 1
    letters: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters)) or "A"


# Built-in number formats (by id) that show a date, a date and time, or a time.
_XLSX_DATE_IDS = {14, 15, 16, 17}
_XLSX_DATETIME_IDS = {22}
_XLSX_TIME_IDS = {18, 19, 20, 21, 45, 46, 47}


def _xlsx_format_kind(code: str) -> str:
    """What a custom number format shows: "date", "datetime", "time" or ""."""
    # Quoted text, escaped characters, [colours / locales / elapsed], padding.
    c = re.sub(r'"[^"]*"|\\.|\[[^\]]*\]|_.|\*.', "", code or "").lower()
    if re.search(r"\[(h+|m+|s+)\]", (code or "").lower()):
        return "time"  # an elapsed time ([h]:mm)
    if not c or "general" in c or "@" in c:
        return ""
    time = bool(re.search(r"[hs]", c))
    date = bool(re.search(r"[dy]", c)) or ("m" in c and not time)
    return "datetime" if date and time else "date" if date else "time" if time else ""


def _xlsx_styles(archive: zipfile.ZipFile, ns: dict[str, str]) -> list[str]:
    """For each cell style (a cell's ``s``), what its number format shows."""
    if "xl/styles.xml" not in archive.namelist():
        return []
    try:
        root = ET.fromstring(archive.read("xl/styles.xml"))
    except ET.ParseError:
        return []
    custom: dict[int, str] = {}
    for fmt in root.findall("./x:numFmts/x:numFmt", ns):
        try:
            custom[int(fmt.get("numFmtId", ""))] = fmt.get("formatCode", "")
        except ValueError:
            continue
    out: list[str] = []
    for xf in root.findall("./x:cellXfs/x:xf", ns):
        try:
            fid = int(xf.get("numFmtId", "0"))
        except ValueError:
            fid = 0
        out.append(_xlsx_format_kind(custom[fid]) if fid in custom
                   else "date" if fid in _XLSX_DATE_IDS else "datetime" if fid in _XLSX_DATETIME_IDS
                   else "time" if fid in _XLSX_TIME_IDS else "")
    return out


def _xlsx_number(raw: str, kind: str = "", date1904: bool = False) -> str:
    """A number cell as Excel shows it, near enough: a date as a date
    (2017-10-23), a time as a time, other numbers to 15 significant digits
    (Excel stores 1102.84 as 1102.8399999999999)."""
    try:
        value = float(raw)
    except ValueError:
        return raw
    if not math.isfinite(value):
        return raw
    if kind and 0 <= value < 2958466:  # up to 9999-12-31
        seconds = round(value * 86400)
        if kind == "time":
            h, rest = divmod(seconds % 86400 if value < 1 else seconds, 3600)
            m, s = divmod(rest, 60)
            return f"{h}:{m:02d}:{s:02d}" if s else f"{h}:{m:02d}"
        when = (datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)) + timedelta(seconds=seconds)
        if kind == "date" or not seconds % 86400:
            return when.strftime("%Y-%m-%d")
        return when.strftime("%Y-%m-%d %H:%M:%S" if when.second else "%Y-%m-%d %H:%M")
    if abs(value) >= 1e15:
        return raw
    if value.is_integer():
        return str(int(value))
    return format(value, ".15g")


def _xlsx_part(target: str) -> str:
    """A workbook relationship's target as a member of the package: relative
    to ``xl/`` (Excel), or absolute from the package root (openpyxl writes
    ``/xl/worksheets/sheet1.xml``)."""
    if target.startswith("/"):
        return posixpath.normpath(target.lstrip("/"))
    if target.startswith("xl/"):
        return posixpath.normpath(target)
    return posixpath.normpath(posixpath.join("xl", target))


def _xlsx_rows(data: bytes, main: str) -> Iterator[ET.Element]:
    """A sheet's rows one at a time, each let go once read: a sheet that hides
    every row below its table would otherwise sit in memory as a million elements."""
    row_tag, data_tag = f"{{{main}}}row", f"{{{main}}}sheetData"
    sheet_data = None
    for event, el in ET.iterparse(io.BytesIO(data), events=("start", "end")):
        if event == "start":
            if el.tag == data_tag:
                sheet_data = el
        elif el.tag == row_tag and sheet_data is not None:
            yield el
            sheet_data.remove(el)


def _extract_xlsx_markdown(path: Path, max_rows: int) -> str:
    """Extract XLSX sheets as markdown tables."""
    ns_main = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ns_rel = {"r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    rel_ns = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}

    with zipfile.ZipFile(path, "r") as archive:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for si in root.findall(".//x:si", ns_main):
                chunks: list[str] = []
                for text_node in si.findall(".//x:t", ns_main):
                    if text_node.text:
                        chunks.append(text_node.text)
                shared_strings.append(_normalize_text("".join(chunks)))

        workbook_root = ET.fromstring(archive.read("xl/workbook.xml"))
        styles = _xlsx_styles(archive, ns_main)
        props = workbook_root.find("./x:workbookPr", ns_main)
        date1904 = props is not None and str(props.get("date1904", "")).lower() in ("1", "true")
        rel_root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_map: dict[str, str] = {}
        for rel in rel_root.findall(".//rel:Relationship", rel_ns):
            rel_id = str(rel.get("Id", "")).strip()
            target = str(rel.get("Target", "")).strip()
            if rel_id and target:
                rel_map[rel_id] = target

        lines: list[str] = [f"# {path.name}", ""]
        sheets = workbook_root.findall(".//x:sheets/x:sheet", ns_main)
        for sheet in sheets:
            name = str(sheet.get("name", "Sheet")).strip() or "Sheet"
            rel_id = str(sheet.get(f"{{{ns_rel['r']}}}id", "")).strip()
            target = rel_map.get(rel_id, "")
            if not target:
                continue
            sheet_path = _xlsx_part(target)
            if sheet_path not in archive.namelist():
                continue

            rows: list[list[str]] = []
            max_col = 0
            for row_el in _xlsx_rows(archive.read(sheet_path), ns_main["x"]):
                if len(rows) >= max_rows:
                    break
                row_values: dict[int, str] = {}
                col_idx = -1
                for cell in row_el.findall("./x:c", ns_main):
                    cell_ref = str(cell.get("r", "")).strip()
                    # A cell without a reference is the one after the last.
                    col_idx = _xlsx_col_to_index(cell_ref) if cell_ref else col_idx + 1
                    max_col = max(max_col, col_idx)
                    cell_type = str(cell.get("t", "")).strip()
                    value = ""
                    if cell_type == "inlineStr":
                        # Plain (<is><t>) or rich text (<is><r><t>…</t></r>…).
                        value = "".join(node.text or "" for node in cell.findall("./x:is//x:t", ns_main))
                    else:
                        node = cell.find("./x:v", ns_main)
                        raw = node.text.strip() if node is not None and node.text else ""
                        if not raw and cell_type != "str":
                            # A file from a script stores formulas with no result:
                            # show the formula rather than lose the cell (or its row).
                            formula = cell.find("./x:f", ns_main)
                            if formula is not None:
                                raw = "=" + formula.text if formula.text else "(formula)"
                        if cell_type == "s" and raw.isdigit():
                            idx = int(raw)
                            value = shared_strings[idx] if 0 <= idx < len(shared_strings) else raw
                        elif cell_type == "b":
                            value = "TRUE" if raw == "1" else "FALSE"
                        elif cell_type in ("", "n") and raw and not raw.startswith("="):
                            try:
                                kind = styles[int(cell.get("s", "0"))]
                            except (ValueError, IndexError):
                                kind = ""
                            value = _xlsx_number(raw, kind, date1904)
                        else:
                            value = raw
                    row_values[col_idx] = _normalize_text(value)

                width = max_col + 1 if max_col >= 0 else 1
                row = [row_values.get(col, "") for col in range(width)]
                if any(cell.strip() for cell in row):
                    rows.append(row)

            lines.append(f"## Sheet: {name}")
            lines.append("")
            if not rows:
                lines.append("_(empty sheet)_")
                lines.append("")
                continue

            width = max(len(row) for row in rows)
            normalized = [row + [""] * (width - len(row)) for row in rows]
            header_raw = normalized[0]
            header = [
                header_raw[idx] if header_raw[idx].strip() else _xlsx_index_to_col(idx)
                for idx in range(width)
            ]
            lines.append("| " + " | ".join(_escape_md_cell(cell) for cell in header) + " |")
            lines.append("| " + " | ".join(["---"] * width) + " |")
            for row in normalized[1:]:
                lines.append("| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |")
            lines.append("")

    rendered = "\n".join(lines).strip()
    return rendered if rendered else f"# {path.name}\n\n_(No extractable content found.)_"


def _extract_pptx_markdown(path: Path, max_slides: int) -> str:
    """Extract PPTX slide text as markdown."""
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    slide_re = re.compile(r"^ppt/slides/slide(\d+)\.xml$")

    with zipfile.ZipFile(path, "r") as archive:
        slide_entries: list[tuple[int, str]] = []
        for name in archive.namelist():
            match = slide_re.match(name)
            if match:
                slide_entries.append((int(match.group(1)), name))
        slide_entries.sort(key=lambda item: item[0])

        lines: list[str] = [f"# {path.name}", ""]
        for index, entry in slide_entries[:max_slides]:
            root = ET.fromstring(archive.read(entry))
            para_lines: list[str] = []
            for para in root.findall(".//a:p", ns):
                chunks: list[str] = []
                for node in para.findall(".//a:t", ns):
                    if node.text:
                        chunks.append(node.text)
                text = _normalize_text("".join(chunks))
                if text:
                    para_lines.append(text)

            lines.append(f"## Slide {index}")
            lines.append("")
            if not para_lines:
                lines.append("_(no text)_")
            else:
                for item in para_lines:
                    lines.append(f"- {item}")
            lines.append("")

    rendered = "\n".join(lines).strip()
    return rendered if rendered else f"# {path.name}\n\n_(No extractable text found.)_"


def _extract_pdf_markdown(path: Path, max_pages: int) -> tuple[str | None, str | None]:
    """Extract PDF text as markdown. Returns (content, error)."""
    try:
        from pypdf import PdfReader
    except Exception:
        return None, (
            "PDF extraction requires optional dependency 'pypdf'. "
            "Install it with: ./venv/bin/pip install pypdf"
        )

    reader = PdfReader(str(path))
    lines: list[str] = [f"# {path.name}", ""]
    pages = list(reader.pages)[:max_pages]
    if not pages:
        lines.append("_(empty PDF)_")
        return "\n".join(lines), None

    extracted_any = False
    textless: list[int] = []
    for idx, page in enumerate(pages, start=1):
        try:
            text = _normalize_text(page.extract_text() or "")
        except Exception:  # noqa: BLE001 — one broken page must not lose the rest
            text = ""
        lines.append(f"## Page {idx}")
        lines.append("")
        if text:
            lines.append(text)
            extracted_any = True
        else:
            lines.append("_(no extractable text)_")
        if len(re.sub(r"\s+", "", text)) < 25:
            textless.append(idx)
        lines.append("")

    if not extracted_any:
        lines.append("_(No extractable text found in selected pages.)_")
    if textless:
        # A scan: say how to read it, so the model doesn't render pages and OCR
        # them with a script (or guess the contents).
        which = "Every page" if len(textless) == len(pages) else (
            f"Page{'s' if len(textless) > 1 else ''} {', '.join(map(str, textless[:30]))}"
            + ("…" if len(textless) > 30 else ""))
        lines.append("")
        verb = "have" if 1 < len(textless) < len(pages) else "has"
        lines.append(
            f"> {which} of this PDF {verb} little or no text layer — it looks scanned. Read it with "
            f"the ocr_pdf tool (local OCR, the same text every time); never OCR with scripts, and "
            f"never guess what those pages say.")
    return "\n".join(lines).strip(), None


class PdfExtractTool(Tool):
    """Extract PDF text and return markdown."""

    name = "pdf_extract"
    description = "Extract text from a single .pdf file and return Markdown. ONLY for .pdf files. For processing multiple files in a folder, use summarize_files instead."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the PDF file"},
            "max_chars": {"type": "number", "description": "Maximum markdown characters to return"},
            "max_pages": {"type": "number", "description": "Maximum pages to extract (default 100)"},
        },
        "required": ["path"],
    }

    async def execute(
        self,
        path: str,
        max_chars: int | None = None,
        max_pages: int = 100,
        **kwargs: Any,
    ) -> ToolResult:
        """Execute PDF extraction."""
        _runtime_base = kwargs.get("_runtime_base_path")
        file_path, error = await _resolve_readable_file(path, runtime_base_path=_runtime_base)
        if error:
            return ToolResult(success=False, error=error)
        ext = file_path.suffix.lower()
        if ext != ".pdf":
            return ToolResult(
                success=False,
                error=f"Wrong tool: pdf_extract only handles .pdf files, got '{ext}'. "
                      f"Use the correct tool for this extension, or use summarize_files for batch processing.",
            )
        try:
            content, pdf_error = await asyncio.to_thread(
                _extract_pdf_markdown,
                file_path,
                max(1, int(max_pages)),
            )
            if pdf_error:
                return ToolResult(success=False, error=pdf_error)
            assert content is not None
            return ToolResult(success=True, content=_with_pack_header(
                file_path, _truncate_markdown(content, _extract_char_limit(max_chars, tool_loop="_agent" in kwargs))))
        except Exception as e:
            log.error("PDF extraction failed", path=path, error=str(e))
            return ToolResult(success=False, error=_pack_error(path, e))


class DocxExtractTool(Tool):
    """Extract DOCX text and return markdown."""

    name = "docx_extract"
    description = "Extract text from a single .docx file and return Markdown. ONLY for .docx files — do NOT use on .pdf, .xlsx, or .pptx. For processing multiple files in a folder, use summarize_files instead."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the DOCX file"},
            "max_chars": {"type": "number", "description": "Maximum markdown characters to return"},
        },
        "required": ["path"],
    }

    async def execute(self, path: str, max_chars: int | None = None, **kwargs: Any) -> ToolResult:
        """Execute DOCX extraction."""
        _runtime_base = kwargs.get("_runtime_base_path")
        file_path, error = await _resolve_readable_file(path, runtime_base_path=_runtime_base)
        if error:
            return ToolResult(success=False, error=error)
        ext = file_path.suffix.lower()
        if ext != ".docx":
            return ToolResult(
                success=False,
                error=f"Wrong tool: docx_extract only handles .docx files, got '{ext}'. "
                      f"Use the correct tool for this extension, or use summarize_files for batch processing.",
            )
        try:
            content = await asyncio.to_thread(_extract_docx_markdown, file_path)
            return ToolResult(success=True, content=_with_pack_header(
                file_path, _truncate_markdown(content, _extract_char_limit(max_chars, tool_loop="_agent" in kwargs))))
        except KeyError:
            return ToolResult(success=False, error="Invalid DOCX: missing word/document.xml")
        except zipfile.BadZipFile:
            return ToolResult(success=False, error="Invalid DOCX: file is not a valid ZIP package")
        except Exception as e:
            log.error("DOCX extraction failed", path=path, error=str(e))
            return ToolResult(success=False, error=_pack_error(path, e))


class XlsxExtractTool(Tool):
    """Extract XLSX sheets and return markdown."""

    name = "xlsx_extract"
    description = "Extract worksheet content from a single .xlsx file and return Markdown tables. ONLY for .xlsx files — do NOT use on .pdf, .docx, or .pptx. For processing multiple files in a folder, use summarize_files instead."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the XLSX file"},
            "max_chars": {"type": "number", "description": "Maximum markdown characters to return"},
            "max_rows": {"type": "number", "description": "Maximum rows per sheet (default 200)"},
        },
        "required": ["path"],
    }

    async def execute(
        self,
        path: str,
        max_chars: int | None = None,
        max_rows: int = 200,
        **kwargs: Any,
    ) -> ToolResult:
        """Execute XLSX extraction."""
        _runtime_base = kwargs.get("_runtime_base_path")
        file_path, error = await _resolve_readable_file(path, runtime_base_path=_runtime_base)
        if error:
            return ToolResult(success=False, error=error)
        ext = file_path.suffix.lower()
        if ext not in (".xlsx", ".xls"):
            return ToolResult(
                success=False,
                error=f"Wrong tool: xlsx_extract only handles .xlsx/.xls files, got '{ext}'. "
                      f"Use the correct tool for this extension, or use summarize_files for batch processing.",
            )
        try:
            content = await asyncio.to_thread(
                _extract_xlsx_markdown,
                file_path,
                max(1, int(max_rows)),
            )
            return ToolResult(success=True, content=_with_pack_header(
                file_path, _truncate_markdown(content, _extract_char_limit(max_chars, tool_loop="_agent" in kwargs))))
        except KeyError as e:
            return ToolResult(success=False, error=f"Invalid XLSX: missing required part ({e})")
        except zipfile.BadZipFile:
            return ToolResult(success=False, error="Invalid XLSX: file is not a valid ZIP package")
        except Exception as e:
            log.error("XLSX extraction failed", path=path, error=str(e))
            return ToolResult(success=False, error=_pack_error(path, e))


class PptxExtractTool(Tool):
    """Extract PPTX slides and return markdown."""

    name = "pptx_extract"
    description = "Extract slide text from a single .pptx file and return Markdown. ONLY for .pptx files — do NOT use on .pdf, .docx, or .xlsx. For processing multiple files in a folder, use summarize_files instead."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the PPTX file"},
            "max_chars": {"type": "number", "description": "Maximum markdown characters to return"},
            "max_slides": {"type": "number", "description": "Maximum slides to extract (default 200)"},
        },
        "required": ["path"],
    }

    async def execute(
        self,
        path: str,
        max_chars: int | None = None,
        max_slides: int = 200,
        **kwargs: Any,
    ) -> ToolResult:
        """Execute PPTX extraction."""
        _runtime_base = kwargs.get("_runtime_base_path")
        file_path, error = await _resolve_readable_file(path, runtime_base_path=_runtime_base)
        if error:
            return ToolResult(success=False, error=error)
        ext = file_path.suffix.lower()
        if ext != ".pptx":
            return ToolResult(
                success=False,
                error=f"Wrong tool: pptx_extract only handles .pptx files, got '{ext}'. "
                      f"Use the correct tool for this extension, or use summarize_files for batch processing.",
            )
        try:
            content = await asyncio.to_thread(
                _extract_pptx_markdown,
                file_path,
                max(1, int(max_slides)),
            )
            return ToolResult(success=True, content=_with_pack_header(
                file_path, _truncate_markdown(content, _extract_char_limit(max_chars, tool_loop="_agent" in kwargs))))
        except zipfile.BadZipFile:
            return ToolResult(success=False, error="Invalid PPTX: file is not a valid ZIP package")
        except Exception as e:
            log.error("PPTX extraction failed", path=path, error=str(e))
            return ToolResult(success=False, error=_pack_error(path, e))
