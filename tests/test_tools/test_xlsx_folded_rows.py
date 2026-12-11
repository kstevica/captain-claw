"""Sheets that hide every row below their table.

Excel writes such a sheet as a million empty ``<row hidden="1"/>`` elements:
held as an XML tree that is over a gigabyte, for no cell at all, and a few reads
of one upload took a whole server down. Long runs of empty rows are kept out of
the tree as folds, and must come back exactly as they were. These tests run the
same reads and edits with folding off and on and require the same workbook.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from lxml import etree

from captain_claw import xlsx_formula as F
from captain_claw import xlsx_ops as X
from captain_claw.tools.document_extract import _extract_xlsx_markdown
from captain_claw.tools.xlsx_tool import XlsxTool

X14AC = "http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac"
MAIN_PART = "xl/worksheets/sheet1.xml"
TABLE = [["Name", "Qty", "Price"], ["alpha", 10, 1], ["beta", 12, 2], ["gamma", 15, 3],
         ["delta", 20, 4], ["Total", "=SUM(B2:B5)", "=SUM(C2:C5)"]]
FIRST_EMPTY = len(TABLE) + 1  # row 7
ODD_ROW = 1000                # hidden too, but taller: it breaks the run
SPANS = range(2000, 2101)     # these carry a spans hint


def _row(r: int) -> str:
    if r == ODD_ROW:
        return f'<row r="{r}" ht="35.5" hidden="1" customHeight="1" x14ac:dyDescent="0.25"/>'
    if r in SPANS:
        return f'<row r="{r}" spans="1:3" ht="15" hidden="1" x14ac:dyDescent="0.25"/>'
    return f'<row r="{r}" ht="15" hidden="1" x14ac:dyDescent="0.25"/>'


def _parts(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {n: archive.read(n) for n in archive.namelist()}


def _hidden_rows_workbook(last: int = 3000) -> bytes:
    """A small table, then every row to *last* empty and hidden, as Excel writes it."""
    book, _ = X.build_workbook([{"name": "Main", "rows": TABLE}, {"name": "Second", "rows": [["x", 1]]}])
    parts = _parts(book.to_bytes())
    sheet = parts[MAIN_PART].decode()
    sheet = sheet.replace("<worksheet ", f'<worksheet xmlns:x14ac="{X14AC}" ', 1)
    sheet = sheet.replace("</sheetData>", "".join(_row(r) for r in range(FIRST_EMPTY, last + 1)) + "</sheetData>", 1)
    parts[MAIN_PART] = sheet.encode()
    return _rezip(parts)


def _rezip(parts: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, data)
    return out.getvalue()


@pytest.fixture
def folding(monkeypatch):
    """Switch folding on (small thresholds) or off, for the same workbook."""
    def set_on(on: bool) -> None:
        monkeypatch.setattr(X, "FOLD_SCAN_BYTES", 0 if on else 10**12)
        monkeypatch.setattr(X, "FOLD_MIN_ROWS", 16)
    return set_on


def _canonical(data: bytes) -> dict[str, bytes]:
    out = {}
    for name, raw in _parts(data).items():
        if name.endswith((".xml", ".rels")):
            raw = etree.tostring(etree.fromstring(raw), method="c14n")
        out[name] = raw
    return out


def _rows(data: bytes) -> list[etree._Element]:
    root = etree.fromstring(_parts(data)[MAIN_PART])
    return root.findall(f"{{{X.MAIN}}}sheetData/{{{X.MAIN}}}row")


# ── Folding ───────────────────────────────────────────────────────────


def test_runs_of_empty_rows_fold_and_the_rest_stays(folding):
    folding(True)
    book = X.Book(_hidden_rows_workbook())
    sheet = book.sheet("Main")
    runs = [(f.first, f.last) for f in sheet.folds]
    assert runs == [(FIRST_EMPTY, ODD_ROW - 1), (ODD_ROW + 1, SPANS.start - 1), (SPANS.start, SPANS.stop - 1),
                    (SPANS.stop, 3000)]
    # Only the table and the odd row are elements.
    assert sheet.row_numbers == [*range(1, FIRST_EMPTY), ODD_ROW]
    assert sheet.used() == (len(TABLE), 3)
    assert sheet.hidden_row_count() == 3000 - FIRST_EMPTY + 1
    assert sheet.row_attr(500, "hidden") == "1" and sheet.row_attr(500, "ht") == "15"
    assert sheet.row_attr(ODD_ROW, "ht") == "35.5"
    assert sheet.row_attr(3001, "hidden") is None
    assert X.Calc(book).row_hidden("Main", 500)


def test_short_runs_and_rows_with_cells_stay_in_the_tree(folding):
    folding(True)
    raw = (b'<worksheet xmlns="' + X.MAIN.encode() + b'"><sheetData>'
           + b"".join(b'<row r="%d" ht="15"/>' % r for r in range(1, 11))        # 10: too short
           + b'<row r="11"><c r="A11"><v>1</v></c></row>'                        # has a cell
           + b"".join(b'<row r="%d" ht="15"/>' % r for r in range(12, 40))       # 28: folds
           + b'<row r="40" ht="15"/> '                                           # space: run ends here
           + b"".join(b'<row r="%d" ht="15"/>' % r for r in range(41, 45))       # 4: too short
           + b"</sheetData></worksheet>")
    reduced, folds = X.fold_empty_rows(raw)
    assert [(f.first, f.last) for f in folds] == [(12, 40)]
    assert reduced.count(b"<row ") == 10 + 1 + 4
    assert b'</row> <row r="41"' in reduced
    assert folds[0].xml(12) == b'<row r="12" ht="15"/>'


def test_rows_whose_prefix_is_declared_elsewhere_are_not_folded(folding):
    folding(True)
    parts = _parts(_hidden_rows_workbook())
    sheet = parts[MAIN_PART].decode()
    # The prefix declared on <sheetData> rather than the root: a fold couldn't read its rows alone.
    sheet = sheet.replace(f' xmlns:x14ac="{X14AC}"', "", 1).replace("<sheetData>", f'<sheetData xmlns:x14ac="{X14AC}">', 1)
    book = X.Book(_rezip(parts | {MAIN_PART: sheet.encode()}))
    main = book.sheet("Main")
    assert main.folds == [] and len(main.row_numbers) == 3000


def test_reads_are_the_same_folded_or_not(folding):
    data = _hidden_rows_workbook()
    seen = []
    for on in (False, True):
        folding(on)
        book = X.Book(data)
        sheet = book.sheet("Main")
        calc = X.calc_for_read(book)
        body, next_row = X.render_range(book, sheet, F.Box(None, 1, 1, F.MAX_ROW, F.MAX_COL), calc=calc)
        seen.append((X.overview(book), body, next_row, X.find_text(book, "gamma")))
    assert seen[0] == seen[1]
    assert "2,994 hidden rows" in seen[1][0][0]


# ── Saving exactly ────────────────────────────────────────────────────


def test_an_untouched_folded_sheet_is_saved_byte_for_byte(folding):
    folding(True)
    data = _hidden_rows_workbook()
    book = X.Book(data)
    book.sheet("Main")
    X.Editor(book).apply([{"op": "set", "sheet": "Second", "cell": "A2", "value": 2}])
    assert _parts(book.to_bytes())[MAIN_PART] == _parts(data)[MAIN_PART]


def test_a_touched_folded_sheet_writes_every_row_back(folding):
    data = _hidden_rows_workbook()
    saved = []
    for on in (False, True):
        folding(on)
        book = X.Book(data)
        book.sheet("Main").touch()
        saved.append(_canonical(book.to_bytes()))
    assert saved[0] == saved[1]
    assert saved[1][MAIN_PART].count(b"<row ") == 3000


@pytest.mark.parametrize("ops", [
    [{"op": "set", "sheet": "Main", "cell": "B500", "value": 7}],
    [{"op": "set", "sheet": "Main", "cell": "A2", "value": "changed"}],
    [{"op": "insert_rows", "sheet": "Main", "at": 3, "count": 2}],
    [{"op": "insert_rows", "sheet": "Main", "at": 600, "count": 3}],
    [{"op": "delete_rows", "sheet": "Main", "at": 4}],
    [{"op": "delete_rows", "sheet": "Main", "at": 990, "count": 20}],
    [{"op": "insert_columns", "sheet": "Main", "at": "B"}],
    [{"op": "set", "sheet": "Main", "cell": "C2050", "value": 1}, {"op": "delete_rows", "sheet": "Main", "at": 2049}],
], ids=["set-in-fold", "set-in-table", "insert-above", "insert-in-fold", "delete-above", "delete-across-odd-row",
        "insert-column", "set-then-delete"])
def test_edits_give_the_same_workbook_folded_or_not(folding, ops):
    data = _hidden_rows_workbook()
    saved = []
    for on in (False, True):
        folding(on)
        book = X.Book(data)
        X.Editor(book).apply(ops)
        out = book.to_bytes()
        X.verify_saved(out, data)
        saved.append(_canonical(out))
    assert saved[0] == saved[1]


def test_a_cell_written_into_a_fold_keeps_its_row_hidden(folding):
    folding(True)
    book = X.Book(_hidden_rows_workbook())
    X.Editor(book).apply([{"op": "set", "sheet": "Main", "cell": "B500", "value": 7}])
    assert [(f.first, f.last) for f in book.sheet("Main").folds][:2] == [(FIRST_EMPTY, 499), (501, ODD_ROW - 1)]
    out = book.to_bytes()
    row = next(r for r in _rows(out) if r.get("r") == "500")
    assert (row.get("hidden"), row.get("ht"), row.get(f"{{{X14AC}}}dyDescent")) == ("1", "15", "0.25")
    assert row[0].get("r") == "B500"
    assert b'<row xmlns' not in _parts(out)[MAIN_PART]  # no stray namespace declarations


def test_folds_follow_inserted_and_deleted_rows(folding):
    folding(True)
    book = X.Book(_hidden_rows_workbook())
    sheet = book.sheet("Main")
    sheet.shift_folds(500, 10)    # inserted inside the first run: it splits around the new rows
    assert [(f.first, f.last) for f in sheet.folds][:3] == [(FIRST_EMPTY, 499), (510, ODD_ROW + 9),
                                                            (ODD_ROW + 11, SPANS.start + 9)]
    sheet.shift_folds(500, -10)   # and deleted again: the two pieces join
    assert [(f.first, f.last) for f in sheet.folds][0] == (FIRST_EMPTY, ODD_ROW - 1)


# ── The real shape: hidden to the last row ────────────────────────────


@pytest.fixture(scope="module")
def to_the_bottom() -> bytes:
    return _hidden_rows_workbook(F.MAX_ROW)


def test_hidden_to_the_last_row_reads_without_a_million_elements(to_the_bottom, tmp_path: Path):
    book = X.Book(to_the_bottom)  # default thresholds
    sheet = book.sheet("Main")
    # The table, the odd row and the spans rows (a run too short to fold by default).
    assert len(sheet.row_els) == FIRST_EMPTY + len(SPANS)
    assert sheet.folds[-1].last == F.MAX_ROW
    source = tmp_path / "upload.xlsx"
    source.write_bytes(to_the_bottom)
    result = XlsxTool()._read(source, {})
    assert result.success and "1,048,570 hidden rows" in result.content and "gamma" in result.content


def test_rows_inserted_above_push_empty_rows_off_the_bottom(to_the_bottom, monkeypatch):
    import openpyxl

    calls = []
    real = openpyxl.load_workbook
    monkeypatch.setattr(openpyxl, "load_workbook", lambda *a, **k: calls.append(k) or real(*a, **k))
    book = X.Book(to_the_bottom)
    X.Editor(book).apply([{"op": "insert_rows", "sheet": "Main", "at": 3, "count": 2},
                          {"op": "set", "sheet": "Main", "cell": "A3", "value": "new"}])
    out = book.to_bytes()
    X.verify_saved(out, to_the_bottom)
    # Two megabytes zipped, ~40 MB unpacked: openpyxl opens it read-only, never as ~800 MB.
    assert calls and all(k.get("read_only") for k in calls)
    numbers = [int(r.get("r")) for r in _rows(out)]
    assert numbers == sorted(set(numbers)) and numbers[-1] == F.MAX_ROW
    assert len(numbers) == F.MAX_ROW  # two empty rows fell off, two came in


def test_close_lets_go_of_the_trees(folding):
    folding(True)
    book = X.Book(_hidden_rows_workbook())
    sheet = book.sheet("Main")
    book.close()
    assert book.sheets == [] and book._parsed == {} and book._folds == {} and sheet.root is None


def test_extracting_streams_the_rows(tmp_path: Path):
    source = tmp_path / "upload.xlsx"
    source.write_bytes(_hidden_rows_workbook())
    text = _extract_xlsx_markdown(source, 100)
    assert "| alpha | 10 | 1 |" in text and "## Sheet: Second" in text
    assert text.count("\n| ") == (len(TABLE) + 1) + 2  # each sheet: header, rule, rows; no empty rows
