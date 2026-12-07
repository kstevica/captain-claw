"""The app check (``app_check.py``): what an app build's test command reports.

The file checks always run. The browser checks run when Playwright and
Chromium are installed here, and are skipped otherwise (the check itself then
says it only read the file).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from captain_claw.flight_deck import app_check

GOOD = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<script type="application/json" id="captain-app">
{"name": "Workout log", "icon": "🏃", "table": "workouts",
 "fields": {"day": "date", "activity": "text", "minutes": "integer"}}
</script></head>
<body><h1>Workouts</h1>
<form id="f"><input name="activity" required><input name="minutes" type="number">
<input name="day" type="date"><button type="submit">Save</button></form>
<ul id="list"></ul><p id="empty">No workouts yet.</p>
<script>
const list = document.getElementById('list');
function show(rows) { list.innerHTML = ''; document.getElementById('empty').hidden = rows.length > 0;
  rows.forEach(r => { const li = document.createElement('li');
    li.textContent = (r.activity || '') + (r.minutes != null ? ' ' + r.minutes + ' min' : ''); list.appendChild(li) }) }
async function load() { const { rows } = await captain.list(); show(rows) }
document.getElementById('f').addEventListener('submit', async e => { e.preventDefault();
  const d = new FormData(e.target);
  await captain.save({ activity: d.get('activity'), minutes: +d.get('minutes') || null, day: d.get('day') || null });
  load() });
load();
</script></body></html>"""

# Reads a field a record from the chat may not have, and saves one it never declared.
BROKEN = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<script type="application/json" id="captain-app">
{"name": "Notes", "table": "notes", "fields": {"title": "text", "body": "text"}}
</script></head>
<body><p>Notes</p><input id="t"><button onclick="add()">Add</button><ul id="l"></ul>
<script>
function add() { captain.save({ title: document.getElementById('t').value, mood: 'ok' }) }
captain.list().then(r => r.rows.forEach(x => {
  const li = document.createElement('li'); li.textContent = x.body.toUpperCase();
  document.getElementById('l').append(li) }));
</script></body></html>"""


def _file(html: str) -> app_check.Report:
    report = app_check.Report()
    app_check.check_file(html, report)
    return report


def _browser_here() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as pw:
            pw.chromium.launch(headless=True).close()
        return True
    except Exception:  # noqa: BLE001
        return False


needs_browser = pytest.mark.skipif(not _browser_here(), reason="no Playwright Chromium here")


class TestTheFile:
    def test_a_sound_app_passes(self):
        report = _file(GOOD)
        assert report.ok and report.errors == [] and report.warnings == []

    def test_what_the_frame_blocks_is_an_error(self):
        html = GOOD.replace("load();\n</script>",
                            "load(); fetch('/x'); localStorage.setItem('a', 1);\n</script>")
        errors = " ".join(_file(html).errors)
        assert "fetch()" in errors and "localStorage" in errors

    def test_words_in_the_manifest_are_not_code(self):
        html = GOOD.replace('"name": "Workout log"', '"name": "No localStorage. here"')
        assert _file(html).ok

    def test_the_manifest(self):
        assert any("No manifest" in e for e in _file("<html><body>hi</body></html>").errors)
        bad_json = GOOD.replace('"table": "workouts",', '"table": "workouts"')
        assert any("isn't valid JSON" in e for e in _file(bad_json).errors)
        bad_field = GOOD.replace('"minutes": "integer"', '"Minutes!": "integer"')
        assert any("fields can't be used" in e for e in _file(bad_field).errors)
        no_fields = GOOD.replace('"fields": {"day": "date", "activity": "text", "minutes": "integer"}', '"x": 1')
        assert no_fields != GOOD
        assert any("fields can't be used" in e for e in _file(no_fields).errors)

    def test_records_must_be_loaded(self):
        html = GOOD.replace("await captain.list()", "await Promise.resolve({rows: []})")
        assert any("never calls captain.list()" in e for e in _file(html).errors)

    def test_warnings_do_not_fail_it(self):
        html = GOOD.replace('<meta name="viewport" content="width=device-width, initial-scale=1">', "")
        report = _file(html)
        assert report.ok and any("viewport" in w for w in report.warnings)

    def test_plain_http_assets(self):
        html = GOOD.replace("</head>", '<script src="http://cdn.example/x.js"></script></head>')
        assert any("plain http://" in e for e in _file(html).errors)

    def test_too_large(self, monkeypatch):
        monkeypatch.setattr(app_check.apps, "HTML_MAX", 100)
        assert any("at most" in e for e in _file(GOOD).errors)

    def test_no_file(self, tmp_path: Path):
        report = asyncio.run(app_check.check(tmp_path / "index.html", browser=False))
        assert not report.ok and "There's no index.html" in report.errors[0]

    def test_the_command(self, tmp_path: Path, capsys):
        (tmp_path / "index.html").write_text(GOOD)
        assert app_check.main([str(tmp_path / "index.html"), "--no-browser"]) == 0
        assert capsys.readouterr().out.startswith("App check: PASSED")
        (tmp_path / "index.html").write_text(BROKEN.replace("captain.list()", "Promise.resolve({rows:[]})"))
        assert app_check.main([str(tmp_path / "index.html"), "--no-browser", "--json"]) == 1
        assert '"ok": false' in capsys.readouterr().out

    def test_sample_records_include_one_missing_fields(self):
        rows = app_check.sample_rows([{"name": "day", "type": "date"}, {"name": "n", "type": "integer"}])
        assert len(rows) == 3 and set(rows[2]) == {"_id", "saved_at", "day"}
        assert all(isinstance(r["n"], int) for r in rows[:2])

    def test_the_stand_in_bridge_is_filled_in(self):
        page = app_check.page_html(GOOD, {"name": "Log", "columns": [{"name": "a", "type": "text"}]}, [])
        assert "__FIELDS__" not in page and "__ROWS__" not in page and "__APP__" not in page
        assert page.index("window.captain=c") < page.index('id="captain-app"')   # before the app's scripts


@needs_browser
class TestInABrowser:
    def test_a_sound_app_passes(self, tmp_path: Path):
        (tmp_path / "index.html").write_text(GOOD)
        report = asyncio.run(app_check.check(tmp_path / "index.html"))
        assert report.ok, report.text()
        assert any("phone size" in n for n in report.notes)

    def test_faults_only_a_browser_finds(self, tmp_path: Path):
        (tmp_path / "index.html").write_text(BROKEN)
        report = asyncio.run(app_check.check(tmp_path / "index.html"))
        text = report.text()
        assert not report.ok
        assert "toUpperCase" in text                                  # a record without "body"
        assert "didn't declare a field named mood" in text            # the save the server refuses

    def test_blocked_storage_fails_in_the_frame(self, tmp_path: Path):
        html = GOOD.replace("load();\n</script>", "load(); window['local' + 'Storage'].getItem('x');\n</script>")
        (tmp_path / "index.html").write_text(html)
        report = asyncio.run(app_check.check(tmp_path / "index.html"))
        assert any("sandboxed" in e for e in report.errors), report.text()

    def test_a_page_wider_than_a_phone(self, tmp_path: Path):
        (tmp_path / "index.html").write_text(GOOD.replace("<h1>", '<h1 style="width:900px">'))
        report = asyncio.run(app_check.check(tmp_path / "index.html"))
        assert report.ok and any("wider than a phone" in w for w in report.warnings)
