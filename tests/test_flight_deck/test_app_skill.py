"""The skill an owner downloads for their own coding agent (``app_skill``).

What matters: the checker in it says what the deck's own check says (its
rules are copied from this deck, never retyped), the harness runs the real
bridge under the frame's own sandbox and policy, and the example passes.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile

import pytest

from captain_claw.flight_deck import agent_apps as apps
from captain_claw.flight_deck import app_check, app_skill

MANIFEST = ('<script type="application/json" id="captain-app">'
            '{"name": "Log", "table": "log", "fields": {"activity": "text"}}</script>')
GOOD = ('<!doctype html><html><head><meta name="viewport" content="width=device-width">' + MANIFEST
        + '<style>@media (prefers-color-scheme: dark){body{color:#fff}}</style></head>'
        '<body><script>captain.list().then(function(){})</script></body></html>')

SAMPLES = {
    "good": GOOD,
    "example": app_skill.EXAMPLE_HTML,
    "empty": "   ",
    "no manifest": GOOD.replace(MANIFEST, ""),
    "bad json": GOOD.replace('"fields"', "fields"),
    "bad field": GOOD.replace('"activity"', '"Activity!"'),
    "no fields": GOOD.replace('{"activity": "text"}', "{}"),
    "only saved_at": GOOD.replace('{"activity": "text"}', '{"saved_at": "datetime"}'),
    "unknown type": GOOD.replace('"text"', '"money"'),
    "network and storage": GOOD.replace("captain.list()", "fetch('/x');localStorage.a=1;captain.list()"),
    "never lists": GOOD.replace("captain.list()", "captain.me()"),
    "plain http": GOOD.replace("</head>", '<script src="http://cdn.example/x.js"></script></head>'),
    "too large": GOOD.replace("</body>", "<!--" + "x" * apps.HTML_MAX + "--></body>"),
    "form action": GOOD.replace("<body>", '<body><form action="/send"></form>'),
}


def _run_check(tmp_path, text: str) -> tuple[int, str]:
    script = tmp_path / "check_app.py"
    if not script.exists():
        script.write_text(app_skill.check_py(), encoding="utf-8")
    page = tmp_path / "app.html"
    page.write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", str(script), str(page)], capture_output=True, text=True,
                         timeout=60)
    return out.returncode, out.stdout


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_the_skills_checker_says_what_the_deck_says(tmp_path, name):
    text = SAMPLES[name]
    deck = app_check.Report()
    app_check.check_file(text, deck)
    code, out = _run_check(tmp_path, text)
    assert code == (1 if deck.errors else 0), (name, out, deck.errors)
    errors = out.split("Errors (must fix):\n", 1)[1].split("\n\n", 1)[0].splitlines() if deck.errors else []
    assert len(errors) == len(deck.errors), (name, out, deck.errors)


def test_the_checker_carries_this_decks_rules():
    text = app_skill.check_py()
    compile(text, "check_app.py", "exec")
    assert "__" + "HTML_MAX__" not in text and "__BLOCKED__" not in text
    assert f"HTML_MAX = {apps.HTML_MAX}" in text and repr(tuple(apps.TYPES)) in text
    for pattern, _what in app_check._BLOCKED:
        assert repr(pattern.pattern) in text


def test_the_example_is_a_clean_app():
    report = app_check.Report()
    manifest = app_check.check_file(app_skill.EXAMPLE_HTML, report)
    assert report.errors == [] and report.warnings == []
    assert manifest["table"] == "app_workouts"
    assert [c["name"] for c in manifest["columns"]] == ["day", "activity", "minutes", "notes"]


def test_the_harness_runs_the_real_bridge_under_the_frames_rules():
    page = app_skill.harness_html()
    assert apps._js(apps.BRIDGE_JS) in page
    assert f'sandbox="{apps.FRAME_SANDBOX}"' in page and "allow-same-origin" not in page
    for left in ("__BRIDGE__", "__CSP__", "__SANDBOX__", "__LIMITS__"):
        assert left not in page
    csp = app_skill._meta_csp()
    assert "connect-src 'none'" in csp and "frame-ancestors" not in csp and "sandbox" not in csp
    assert apps._js(csp) in page
    # A raw line separator would end a JS regex or string mid-way.
    assert "\u2028" not in page and "\u2029" not in page


def test_skill_md_and_the_zip():
    rows = [{"id": "a" * 16, "name": "Reading list", "icon": "", "description": "Books to read",
             "table_name": "app_reading", "columns": json.dumps([{"name": "title", "type": "text"}]),
             "visitors": 0, "members": 1, "enabled": 0, "html": "<p>app</p>"}]
    md = app_skill.skill_md("Helper", rows)
    head, body = md.split("\n---\n", 1)
    assert head.startswith("---\nname: captain-app\ndescription: ")
    assert apps.GUIDE in body and f"{apps.HTML_MAX // 1000:,} KB" in body
    assert "- **Reading list**: `apps/app_reading.html`, table `app_reading`, off, for members." in body
    assert "has no apps yet" in app_skill.skill_md("Helper", [])

    z = zipfile.ZipFile(io.BytesIO(app_skill.build_zip("Helper", rows)))
    assert z.read("captain-app/apps/app_reading.html") == b"<p>app</p>"
    assert (z.getinfo("captain-app/check_app.py").external_attr >> 16) & 0o111
    assert all(n.startswith("captain-app/") for n in z.namelist())
