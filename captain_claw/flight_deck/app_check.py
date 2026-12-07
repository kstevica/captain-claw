"""Checks an agent app's ``index.html`` the way it will run (``agent_apps.py``).

An app build (``agent_app_builds.py``) runs this as its test command, so the
build's review loop gets real faults, not opinions:

* **The file**: there, not too large, a ``captain-app`` manifest whose JSON
  parses and whose record fields can be used, records loaded with
  ``captain.list()``, nothing the frame blocks (network calls, browser storage,
  plain-http scripts).
* **In a browser** (when Playwright and Chromium are here): the app is opened
  under the frame's own policy with a stand-in ``window.captain`` that keeps
  records in memory, at phone size: first with no records, then with sample
  ones (one of them missing fields, as records from the chat can be), then its
  form is filled in and sent. Script errors, a field the app didn't declare,
  a page wider than the phone and an app that never loads its records are
  reported.

``python -m captain_claw.flight_deck.app_check [index.html]`` prints the report
and exits 1 when there are errors (warnings don't fail it). No browser here →
only the file is checked, and the report says so.
"""

from __future__ import annotations

import asyncio
import html as html_mod
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from captain_claw.flight_deck import agent_apps as apps

ENTRY = "index.html"
PAGE_URL = "https://app.check/index.html"
PHONE = {"width": 390, "height": 844}
LOAD_TIMEOUT_MS = 20_000
SETTLE_MS = 1_500
REPORT_MAX = 40          # findings of each kind in a report

# What the frame refuses (its policy allows no network calls from script and
# gives the page an opaque origin, so browser storage throws).
_BLOCKED = (
    (re.compile(r"\bfetch\s*\("), "fetch()"),
    (re.compile(r"\bnew\s+XMLHttpRequest\b"), "XMLHttpRequest"),
    (re.compile(r"\bnew\s+WebSocket\b"), "WebSocket"),
    (re.compile(r"\bnew\s+EventSource\b"), "EventSource"),
    (re.compile(r"\.sendBeacon\s*\("), "navigator.sendBeacon()"),
    (re.compile(r"\blocalStorage\s*[.\[]"), "localStorage"),
    (re.compile(r"\bsessionStorage\s*[.\[]"), "sessionStorage"),
    (re.compile(r"\bindexedDB\s*\."), "indexedDB"),
    (re.compile(r"\bdocument\.cookie\b"), "document.cookie"),
)
_HTTP_ASSET = re.compile(r"<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=\s*[\"']http://", re.I)
_VIEWPORT = re.compile(r"<meta\b[^>]*name\s*=\s*[\"']viewport[\"']", re.I)
_FORM_ACTION = re.compile(r"<form\b[^>]*\baction\s*=\s*[\"'](?!#|[\"'])", re.I)
_LIST_CALL = re.compile(r"captain\s*\.\s*list\s*\(")

# The frame's window.captain, minus the parent page: records live in memory,
# every call is logged in window.__captainCheck. ES5 like the real one.
STUB_JS = r"""(function(){
var F=__FIELDS__,names={},i;for(i=0;i<F.length;i++)names[F[i].name]=F[i].type;
var rows=__ROWS__,next=rows.length+1,calls=[],refused=[];
window.__captainCheck={calls:calls,refused:refused,rows:rows};
function copy(r){return JSON.parse(JSON.stringify(r))}
function later(v){return new Promise(function(ok){setTimeout(function(){ok(v)},5)})}
function no(op,m){calls.push(op);refused.push(op+": "+m);return Promise.reject(new Error(m))}
function bad(r){if(!r||typeof r!=="object"||r instanceof Array)return "a record is an object of fields";
for(var k in r){if(k==="_id"||k==="saved_at")return k+" is set for you, don't write it";
if(!(k in names))return "the app didn't declare a field named "+k}return ""}
function find(id){for(var j=0;j<rows.length;j++)if(rows[j]._id===id)return j;return -1}
function add(r){var x=copy(r);x._id=next++;x.saved_at=new Date().toISOString();rows.push(x);return copy(x)}
var c={app:__APP__,fields:F,
me:function(){calls.push("me");return later({name:"Check",kind:"preview"})},
list:function(o){o=o||{};calls.push("list");var r=rows.slice();if(o.order!=="oldest")r.reverse();
var off=Math.max(0,+o.offset||0),lim=Math.min(500,Math.max(1,+o.limit||100));
return later({rows:r.slice(off,off+lim).map(copy),total:rows.length})},
save:function(r){var e=bad(r);if(e)return no("save",e);calls.push("save");return later(add(r))},
saveMany:function(l){if(!(l instanceof Array)||!l.length||l.length>50)return no("saveMany","give 1 to 50 records");
for(var j=0;j<l.length;j++){var e=bad(l[j]);if(e)return no("saveMany",e)}calls.push("saveMany");return later(l.map(add))},
update:function(id,v){var j=find(id);if(j<0)return no("update","no record "+id);var e=bad(v);if(e)return no("update",e);
calls.push("update");for(var k in v)rows[j][k]=v[k];return later(copy(rows[j]))},
remove:function(id){var j=find(id);if(j<0)return no("remove","no record "+id);calls.push("remove");rows.splice(j,1);return later(true)},
send:function(t){calls.push("send");return later(true)},
close:function(){calls.push("close");return later(true)}};
try{Object.freeze(c)}catch(e){}
window.captain=c;
})();"""

# Fill each visible field by its kind, then press the button most likely to save.
FILL_JS = r"""() => {
const pad = n => String(n).padStart(2, '0'); const d = new Date();
const day = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
const seen = el => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0 && !el.disabled && !el.readOnly };
const set = (el, v) => { const p = Object.getPrototypeOf(el); const s = Object.getOwnPropertyDescriptor(p, 'value');
  if (s && s.set) s.set.call(el, v); else el.value = v;
  el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })) };
let filled = 0;
for (const el of document.querySelectorAll('input, textarea, select')) {
  if (!seen(el)) continue; const t = (el.type || '').toLowerCase();
  if (['hidden', 'button', 'submit', 'reset', 'file', 'image', 'password'].includes(t)) continue;
  if (el.tagName === 'SELECT') { const o = [...el.options].find(o => o.value); if (o) { set(el, o.value); filled++ } continue }
  if (t === 'checkbox' || t === 'radio') { if (!el.checked) el.click(); filled++; continue }
  const v = t === 'number' || t === 'range' ? String(el.min && +el.min > 3 ? el.min : 3)
    : t === 'date' ? day : t === 'datetime-local' ? `${day}T10:00` : t === 'time' ? '10:00'
    : t === 'month' ? day.slice(0, 7) : t === 'email' ? 'check@example.com' : t === 'url' ? 'https://example.com'
    : t === 'tel' ? '+10000000000' : t === 'color' ? '#336699' : 'Check entry';
  set(el, v); filled++ }
const words = /save|add|log|submit|create|record|done|track|keep|enter/i;
const buttons = [...document.querySelectorAll('button, input[type=submit], [role=button]')].filter(seen);
const pick = buttons.find(b => (b.type || '').toLowerCase() === 'submit' && b.closest('form'))
  || buttons.find(b => words.test(b.textContent || b.value || b.getAttribute('aria-label') || ''));
if (pick) pick.click();
return { filled, pressed: pick ? (pick.textContent || pick.value || pick.getAttribute('aria-label') || '').trim().slice(0, 40) : '' };
}"""


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.notes: list[str] = []
        self.seen: set[str] = set()    # browser errors already reported (each pass repeats them)

    def error(self, text: str) -> None:
        if text not in self.errors and len(self.errors) < REPORT_MAX:
            self.errors.append(text)

    def warn(self, text: str) -> None:
        if text not in self.warnings and len(self.warnings) < REPORT_MAX:
            self.warnings.append(text)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "notes": self.notes}

    def text(self) -> str:
        lines = ["App check: " + ("PASSED" if self.ok else f"FAILED ({len(self.errors)} error(s))")]
        for title, items in (("Errors (must fix)", self.errors), ("Warnings", self.warnings),
                             ("Notes", self.notes)):
            if items:
                lines += ["", title + ":"] + [f"- {x}" for x in items]
        return "\n".join(lines)


# ── the file ──────────────────────────────────────────────────────────────


def _code_only(html: str) -> str:
    """The HTML without its manifest block (whose text isn't code)."""
    return apps._MANIFEST_RE.sub("", html)


def check_file(html: str, report: Report) -> dict:
    """Static checks; returns the manifest (``{}`` when there's none usable)."""
    size = len(html.encode("utf-8"))
    if not html.strip():
        report.error(f"{ENTRY} is empty: the whole app goes in this one file.")
        return {}
    if size > apps.HTML_MAX:
        report.error(f"{ENTRY} is {size // 1000:,} KB; an app can be {apps.HTML_MAX // 1000:,} KB at most.")
    block = apps._MANIFEST_RE.search(html)
    manifest: dict = {}
    if not block:
        report.error('No manifest: put <script type="application/json" id="captain-app">{...}</script> '
                     "in <head> with the app's name, description, icon, table and fields.")
    else:
        try:
            raw = json.loads(html_mod.unescape(block.group(1)).strip() or "{}")
        except ValueError as exc:
            raw = None
            report.error(f"The captain-app manifest isn't valid JSON: {exc}.")
        if isinstance(raw, dict):
            fields = raw.get("fields", raw.get("columns"))
            try:
                apps.clean_columns(fields)
            except apps.AppError as exc:
                report.error(f"The manifest's fields can't be used: {exc}.")
            if not str(raw.get("name") or "").strip():
                report.warn("The manifest has no name.")
            manifest = apps.read_manifest(html)
        elif raw is not None:
            report.error("The captain-app manifest must be a JSON object.")
    code = _code_only(html)
    for pattern, what in _BLOCKED:
        if pattern.search(code):
            report.error(f"The app uses {what}, which the app's frame blocks. Keep data with "
                         "window.captain (list/save/update/remove) and make no network calls.")
    if _HTTP_ASSET.search(code):
        report.error("A script, style or picture loads over plain http://; the frame only allows https.")
    if manifest.get("columns") and not _LIST_CALL.search(code):
        report.error("The app never calls captain.list(): load the person's records when it opens "
                     "(records also arrive from the chat).")
    if not _VIEWPORT.search(html):
        report.warn('No <meta name="viewport" content="width=device-width, initial-scale=1">: '
                    "on phones the app will show zoomed out.")
    if _FORM_ACTION.search(code):
        report.warn("A <form> has an action; the frame sends forms nowhere. Handle submit in script "
                    "(event.preventDefault()) and save with captain.save().")
    return manifest


# ── in a browser ──────────────────────────────────────────────────────────


def sample_value(kind: str, n: int) -> Any:
    today = datetime.now(UTC)
    return {
        "text": f"Sample {n}", "integer": n * 3, "real": n * 2.5, "boolean": n % 2 == 1,
        "date": today.strftime("%Y-%m-%d"),
        "datetime": today.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "json": {"sample": n},
    }.get(kind, f"Sample {n}")


def sample_rows(columns: list[dict]) -> list[dict]:
    """Two full records and one with only its first field, as the chat may leave it."""
    stamp = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    rows = []
    for n in (1, 2):
        rows.append({"_id": n, "saved_at": stamp, **{c["name"]: sample_value(c["type"], n) for c in columns}})
    if columns:
        first = columns[0]
        rows.append({"_id": 3, "saved_at": stamp, first["name"]: sample_value(first["type"], 3)})
    return rows


def page_html(html: str, manifest: dict, rows: list[dict]) -> str:
    """The app as the frame serves it, with the stand-in bridge in front."""
    columns = manifest.get("columns") or []
    stub = (STUB_JS.replace("__FIELDS__", apps._js(apps.table_columns(columns)))
            .replace("__ROWS__", apps._js(rows))
            .replace("__APP__", apps._js({"name": manifest.get("name") or "", "id": "0" * 16})))
    tag = "<script>" + stub + "</script>"
    for pattern in (r"<head\b[^>]*>", r"<html\b[^>]*>", r"<!doctype[^>]*>"):
        m = re.search(pattern, html, re.I)
        if m:
            return html[:m.end()] + tag + html[m.end():]
    return tag + html


async def _open(browser, html: str, manifest: dict, rows: list[dict], report: Report,
                label: str, *, interact: bool = False) -> dict | None:
    page = await browser.new_page(viewport=PHONE)
    problems: list[tuple[str, str]] = []
    page.on("pageerror", lambda exc: problems.append(("Script error", str(exc)[:300])))

    def _console(msg) -> None:
        if msg.type == "error":
            problems.append(("Console error", msg.text[:300]))

    page.on("console", _console)
    page.on("requestfailed", lambda req: report.warn(
        f"Couldn't load {req.url[:120]} ({(req.failure or 'failed')[:80]})."))
    served = page_html(html, manifest, rows)

    async def _serve(route) -> None:
        await route.fulfill(status=200, body=served, content_type="text/html; charset=utf-8",
                            headers={"Content-Security-Policy": apps.FRAME_CSP})

    await page.route(PAGE_URL, _serve)
    try:
        await page.goto(PAGE_URL, wait_until="load", timeout=LOAD_TIMEOUT_MS)
        await page.wait_for_timeout(SETTLE_MS)
        state = await page.evaluate("""() => ({
            calls: window.__captainCheck ? window.__captainCheck.calls.slice() : [],
            refused: window.__captainCheck ? window.__captainCheck.refused.slice() : [],
            wide: document.documentElement.scrollWidth - window.innerWidth,
            text: document.body ? document.body.innerText.trim().length : 0 })""")
        if interact:
            pressed = await page.evaluate(FILL_JS)
            await page.wait_for_timeout(SETTLE_MS)
            after = await page.evaluate("() => window.__captainCheck.calls.slice()")
            state["pressed"] = pressed
            state["saved"] = any(c in ("save", "saveMany") for c in after[len(state["calls"]):])
            state["refused"] = await page.evaluate("() => window.__captainCheck.refused.slice()")
    except Exception as exc:  # noqa: BLE001 — a page that won't load is a finding
        report.error(f"The app didn't load {label}: {str(exc).splitlines()[0][:200]}")
        return None
    finally:
        await page.close()
    for kind, text in problems:
        if text not in report.seen:
            report.seen.add(text)
            report.error(f"{kind} {label}: {text}")
    for r in state.get("refused") or []:
        if r not in report.seen:
            report.seen.add(r)
            report.error(f"window.captain refused a call {label}: {r}.")
    return state


async def check_in_browser(html: str, manifest: dict, report: Report) -> None:
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        report.notes.append("No browser check: Playwright isn't installed here, so only the file was checked.")
        return
    try:
        async with async_playwright() as pw:
            try:
                browser = await pw.chromium.launch(headless=True)
            except Exception as exc:  # noqa: BLE001
                report.notes.append("No browser check: Chromium couldn't start here "
                                    f"({str(exc).splitlines()[0][:120]}), so only the file was checked.")
                return
            try:
                columns = manifest.get("columns") or []
                empty = await _open(browser, html, manifest, [], report, "with no records")
                if empty is not None:
                    if columns and "list" not in empty["calls"]:
                        report.error("The app didn't call captain.list() when it opened, so it won't "
                                     "show anyone's records.")
                    if empty["text"] == 0:
                        report.error("The app shows no text when there are no records: show an empty state.")
                    if empty["wide"] > 2:
                        report.warn(f"The page is {int(empty['wide'])} px wider than a phone screen "
                                    f"({PHONE['width']} px): it scrolls sideways.")
                if columns:
                    await _open(browser, html, manifest, sample_rows(columns), report,
                                "with sample records (one missing fields)")
                    form = await _open(browser, html, manifest, [], report,
                                       "after filling the form and pressing its button", interact=True)
                    if form is not None:
                        pressed = form.get("pressed") or {}
                        if not pressed.get("pressed"):
                            report.warn("Couldn't find a button to add a record (Save / Add / Log …).")
                        elif not form.get("saved") and not form.get("refused"):
                            report.warn(f"Filling the form and pressing “{pressed['pressed']}” "
                                        "didn't save a record.")
                report.notes.append(f"Opened in a browser at phone size ({PHONE['width']}×{PHONE['height']}).")
            finally:
                await browser.close()
    except Exception as exc:  # noqa: BLE001 — never let the checker itself fail the build
        report.notes.append(f"The browser check stopped early: {str(exc).splitlines()[0][:160]}")


async def check_html(html: str, *, browser: bool = True, timeout: float | None = None) -> Report:
    """The file, then (when *browser*) the app in a browser. A browser check
    that outlasts *timeout* stops; what the file check found is kept."""
    report = Report()
    manifest = check_file(html, report)
    if browser and html.strip() and len(html.encode("utf-8")) <= apps.HTML_MAX:
        try:
            await asyncio.wait_for(check_in_browser(html, manifest, report), timeout)
        except TimeoutError:
            report.notes.append("The browser check took too long and stopped; the file was checked.")
    return report


async def check(path: Path, *, browser: bool = True) -> Report:
    if not path.is_file():
        report = Report()
        report.error(f"There's no {path.name}: the whole app goes in this one file at the top of the folder.")
        return report
    return await check_html(path.read_text(encoding="utf-8", errors="replace"), browser=browser)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    browser = "--no-browser" not in args
    args = [a for a in args if not a.startswith("--")]
    report = asyncio.run(check(Path(args[0] if args else ENTRY), browser=browser))
    print(json.dumps(report.as_dict()) if as_json else report.text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
