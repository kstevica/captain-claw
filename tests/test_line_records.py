"""CSV/TSV/JSONL written with `write`: rows stay on their own lines and match the header.

From a Pi run (2026-12-13): an agent added judged rows to a CSV a hundred at a
time with ``write append=true``. When the file didn't end with a newline, the
first appended row joined the last one; a field holding an unquoted comma
split into extra columns; and once the CSV passed 500 KB the edit tool refused
it, so each one-row fix became a script. About half the scripts of that run
repaired or checked the one file.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from captain_claw import line_records
from captain_claw.config import get_config, set_config
from captain_claw.tools.edit import EditTool
from captain_claw.tools.write import WriteTool

HEADER = "name,country,date,reason_1,reason_2,reason_3,reason_4,reason_5,note"


def _kw(tmp_path: Path) -> dict:
    return {"_runtime_base_path": tmp_path, "_saved_base_path": tmp_path / "saved",
            "_session_id": "s1"}


def _row(i: int, note: str = "plain note") -> str:
    return f"Company {i},Country,2026-01-{i % 28 + 1:02d},r1,r2,r3,r4,r5,{note}"


def _found(tmp_path: Path, name: str) -> Path:
    hits = list(tmp_path.rglob(name))
    assert len(hits) == 1, hits
    return hits[0]


def _rows(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))


# ── appended rows start on their own line ────────────────────────────


async def test_an_append_after_a_last_row_without_a_newline_starts_on_a_new_line(tmp_path):
    first = "\n".join([HEADER, _row(1), _row(2)])               # no newline at the end
    res = await WriteTool().execute(path="showcase/judged.csv", content=first, **_kw(tmp_path))
    assert res.success, res.content
    target = _found(tmp_path, "judged.csv")
    target.write_bytes(target.read_bytes().rstrip(b"\n"))      # as a script or shell left it
    res = await WriteTool().execute(path="showcase/judged.csv", content=_row(3), append=True,
                                    **_kw(tmp_path))
    assert res.success, res.content
    rows = _rows(target)
    assert len(rows) == 4 and all(len(r) == 9 for r in rows)  # it used to make one 17-field row
    assert target.read_bytes().endswith(b"\n")


async def test_text_written_to_a_record_file_ends_with_a_newline(tmp_path):
    res = await WriteTool().execute(path="showcase/events.jsonl", content='{"a": 1}',
                                    **_kw(tmp_path))
    assert res.success, res.content
    target = _found(tmp_path, "events.jsonl")
    await WriteTool().execute(path="showcase/events.jsonl", content='{"a": 2}', append=True,
                              **_kw(tmp_path))
    assert target.read_text() == '{"a": 1}\n{"a": 2}\n'


async def test_prose_appends_are_left_as_sent(tmp_path):
    await WriteTool().execute(path="showcase/story.md", content="It was a dark", **_kw(tmp_path))
    await WriteTool().execute(path="showcase/story.md", content=" and stormy night.",
                              append=True, **_kw(tmp_path))
    assert _found(tmp_path, "story.md").read_text() == "It was a dark and stormy night."


def test_a_crlf_file_gets_a_crlf_break(tmp_path):
    target = tmp_path / "rows.csv"
    target.write_bytes(b"a,b\r\n1,2")
    assert line_records.on_own_lines(target, "3,4", append=True, eol="\r\n") == "\r\n3,4\r\n"


# ── rows that don't fit the header are refused ───────────────────────


async def test_an_unquoted_comma_is_refused_with_its_line_and_the_quoting_rule(tmp_path):
    body = "\n".join([HEADER, _row(1), _row(2, "Acme, Inc. sells shoes"), _row(3)]) + "\n"
    res = await WriteTool().execute(path="showcase/judged.csv", content=body, **_kw(tmp_path))
    assert not res.success and res.error == "table_rows_mismatch"
    assert "line 3 has 10" in res.content
    assert "the 9 fields of the header" in res.content
    assert '"Acme, Inc."' in res.content and "Nothing was written." in res.content
    assert not list(tmp_path.rglob("judged.csv"))


async def test_an_append_that_does_not_fit_the_files_header_leaves_the_file_alone(tmp_path):
    body = "\n".join([HEADER, _row(1)]) + "\n"
    assert (await WriteTool().execute(path="showcase/judged.csv", content=body,
                                      **_kw(tmp_path))).success
    target = _found(tmp_path, "judged.csv")
    before = target.read_bytes()
    two_rows_run_together = _row(2) + _row(3)
    res = await WriteTool().execute(path="showcase/judged.csv",
                                    content=f"{_row(4)}\n{two_rows_run_together}\n",
                                    append=True, **_kw(tmp_path))
    assert not res.success
    assert "line 2 has 17" in res.content and "of the text you appended" in res.content
    assert "the file's header" in res.content and "Nothing was appended" in res.content
    assert target.read_bytes() == before


async def test_quoted_fields_and_blank_lines_pass(tmp_path):
    body = "\n".join([HEADER, _row(1, '"Acme, Inc. sells ""good"" shoes"'), "",
                      _row(2, '"two\nlines"')]) + "\n"
    res = await WriteTool().execute(path="showcase/judged.csv", content=body, **_kw(tmp_path))
    assert res.success, res.content


def test_a_semicolon_export_and_a_tsv_are_read_by_their_own_separator(tmp_path):
    semi = tmp_path / "export.csv"
    assert line_records.row_mismatch(semi, "a;b;c\n1;2,5;3\n4;5;6\n", append=False) is None
    assert "line 2 has 4" in line_records.row_mismatch(semi, "a;b;c\n1;2;3;4\n", append=False)
    tsv = tmp_path / "rows.tsv"
    assert line_records.row_mismatch(tsv, "a\tb\n1, 2\t3\n", append=False) is None
    assert "a tab" in line_records.row_mismatch(tsv, "a\tb\n1\t2\t3\n", append=False)


def test_a_one_column_file_is_not_judged(tmp_path):
    assert line_records.row_mismatch(tmp_path / "names.csv", "name\nAcme, Inc.\n",
                                     append=False) is None


# ── edit takes files as big as read does ─────────────────────────────


@pytest.fixture()
def edit_limit():
    old = get_config().model_copy(deep=True)

    def _set(limit: int) -> None:
        cfg = old.model_copy(deep=True)
        cfg.tools.edit.max_file_bytes = limit
        set_config(cfg)

    yield _set
    set_config(old)


async def test_edit_changes_one_row_of_a_csv_past_500_kb(tmp_path):
    target = tmp_path / "judged.csv"
    target.write_text("\n".join([HEADER] + [_row(i) for i in range(1, 10_001)]) + "\n")
    assert target.stat().st_size > 500_000
    res = await EditTool().execute(path=str(target), old_string=_row(4_000),
                                   new_string=_row(4_000, "checked"), **_kw(tmp_path))
    assert res.success, res.error
    assert _row(4_000, "checked") in target.read_text()


async def test_a_file_past_the_limit_is_refused_with_what_to_do_instead(tmp_path, edit_limit):
    edit_limit(1_000)
    target = tmp_path / "judged.csv"
    target.write_text("\n".join([HEADER] + [_row(i) for i in range(1, 50)]) + "\n")
    res = await EditTool().execute(path=str(target), old_string=_row(4), new_string=_row(4, "x"),
                                   **_kw(tmp_path))
    assert not res.success
    assert "File too large to edit" in res.error and "script" in res.error
