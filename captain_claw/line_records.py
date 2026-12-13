"""Files of one record per line (CSV, TSV, JSON Lines, logs) written with `write`.

From a Pi run (2026-12-13): an agent added judged rows to a CSV a hundred at a
time with ``write append=true``. Appended text landed exactly as sent, so when
the file didn't end with a newline the first new row joined the last one; and a
field holding an unquoted comma split into extra columns. About half the
scripts it wrote in that run repaired or checked that one file. Now:

* text written to a record file ends with a newline, and text appended to one
  that doesn't starts on a new line (:func:`on_own_lines`);
* CSV and TSV rows are checked against the header before anything is written,
  and a row with a different number of fields is refused with its line and the
  quoting rule (:func:`row_mismatch`).
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

RECORD_SUFFIXES = frozenset({".csv", ".tsv", ".jsonl", ".ndjson", ".log"})
TABLE_SUFFIXES = frozenset({".csv", ".tsv"})

_HEAD_BYTES = 64 * 1024
_SHOWN = 3
_ROW_PREVIEW = 70


def _ends_with_newline(path: Path) -> bool | None:
    """Whether *path* ends with a newline; ``None`` when it is missing or empty."""
    try:
        if path.stat().st_size == 0:
            return None
        with open(path, "rb") as f:
            f.seek(-1, 2)
            return f.read(1) == b"\n"
    except OSError:
        return None


def on_own_lines(path: Path, content: str, *, append: bool, eol: str = "\n") -> str:
    """*content* for a record file: ending with a newline, and, appended to a
    file whose last line has none, starting on a new line."""
    if not content:
        return content
    if append and _ends_with_newline(path) is False and not content.startswith(("\n", "\r\n")):
        content = eol + content
    if not content.endswith("\n"):
        content += eol
    return content


def _delimiter(suffix: str, header_line: str) -> str:
    """TSV is tab-separated; a CSV's separator is the one its header uses most
    (``;`` and ``|`` exports are common), a comma when it uses none."""
    if suffix == ".tsv":
        return "\t"
    counts = {d: header_line.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] else ","


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line
    return ""


def _file_head(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            return f.read(_HEAD_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return ""


def row_mismatch(path: Path, content: str, *, append: bool) -> str | None:
    """Why *content* would leave the CSV/TSV at *path* with rows that don't
    have the header's number of fields, or ``None`` when every row fits (or the
    file isn't a table this can judge: one column, or unreadable as CSV)."""
    suffix = path.suffix.lower()
    if suffix not in TABLE_SUFFIXES or not content.strip():
        return None
    head = _file_head(path) if append else ""
    against_file = bool(head.strip())
    header_line = _first_line(head if against_file else content)
    delimiter = _delimiter(suffix, header_line)
    try:
        reader = csv.reader(io.StringIO(content), delimiter=delimiter)
        if against_file:
            header = next((r for r in csv.reader(io.StringIO(head), delimiter=delimiter) if r), [])
        else:
            header = next((r for r in reader if r), [])
        width = len(header)
        if width < 2:
            return None
        bad: list[tuple[int, int, list[str]]] = []
        for row in reader:
            if row and len(row) != width:
                bad.append((reader.line_num, len(row), row))
    except csv.Error:
        return None
    if not bad:
        return None
    shown = "; ".join(
        f"line {line} has {n}: {_preview(delimiter.join(row))}"
        for line, n, row in bad[:_SHOWN])
    more = f"; and {len(bad) - _SHOWN} more" if len(bad) > _SHOWN else ""
    sep = "a tab" if delimiter == "\t" else f"'{delimiter}'"
    where = "of the text you appended " if against_file else ""
    header_of = "the file's header" if against_file else "the header"
    left = ("Nothing was appended; the file is as it was." if against_file
            else "Nothing was written.")
    example = "Acme, Inc." if delimiter == "," else f"Acme{delimiter} Inc."
    return (
        f"❌ Not written: {len(bad)} row(s) {where}don't have the {width} fields of "
        f"{header_of} (fields split by {sep}) — {shown}{more}. A field that holds {sep}, "
        f"a double quote or a line break must be wrapped in double quotes, with any "
        f"quote inside doubled: {example} → \"{example}\". Rows that ran together need "
        f"a line break between them. Fix those rows and write again. {left}"
    )


def _preview(text: str) -> str:
    text = text.replace("\n", " ").strip()
    return f"\"{text[:_ROW_PREVIEW]}…\"" if len(text) > _ROW_PREVIEW else f"\"{text}\""
