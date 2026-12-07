"""A skill an owner downloads to build agent apps with another coding agent.

The deck builds apps itself ("Build it", ``agent_app_builds``), but an owner
may rather have their own coding agent (Claude Code, or any agent that reads
a SKILL.md) write one. This makes that agent a ``captain-app/`` folder, zipped:

* ``SKILL.md`` — when to use it, how to work (write → check → try → hand over),
  and the rules: the same ``agent_apps.GUIDE`` the deck's own builders follow,
  plus the limits, and this agent's current apps (name, table, fields);
* ``check_app.py`` — the deck's file checks (``app_check.check_file``), standalone:
  stdlib only, its patterns and limits copied in from this deck when the zip is
  made, so they never drift from what the deck enforces;
* ``harness.html`` — the app under the frame's own sandbox and policy, with the
  real ``window.captain`` (``agent_apps.BRIDGE_JS``) answered from memory as the
  deck answers it: records per person, the same refusals, every call logged;
* ``example/index.html`` — a complete app that passes the checks;
* ``apps/<table>.html`` — this agent's apps as they are now, to change one.

Nothing in it reaches the deck: no address, no token. The owner uploads the
finished file in Apps → HTML themselves.
"""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime

from captain_claw import app_records
from captain_claw.flight_deck import agent_apps as apps
from captain_claw.flight_deck import app_check

FOLDER = "captain-app"
ZIP_NAME = "captain-app-skill.zip"
EXAMPLE_TABLE = "workouts"

# ── SKILL.md ──────────────────────────────────────────────────────────────

SKILL_MD = """---
name: captain-app
description: Build, change or fix an app for a Captain Claw agent — one self-contained HTML file that runs in Flight Deck's sandboxed frame and keeps each person's records through window.captain. Use when asked to make or edit a Captain app (an HTML file with a "captain-app" manifest, window.captain calls, an app for an agent's visitors, team members or owner).
---

# Captain app

A Captain app is one HTML file an agent's owner adds to their agent on Captain Claw.
The people who use the agent open it beside their chat: its public page's visitors,
the team members it is shared with, and the owner. Each person's records go to the
app's table in the agent's datastore, and the agent reads and adds them from the chat too.

## How to work

1. **Start** from `example/index.html` (a complete app), or from the app you were asked
   to change: this agent's current apps are in `apps/` (see the list at the end).
2. **Write** the whole app in one `.html` file, following the rules below.
3. **Check** it, and fix every error (warnings are worth fixing too):

   ```bash
   python3 check_app.py path/to/app.html
   ```

4. **Try** it the way it will run: serve the folder that holds both `harness.html` and
   your app, and open the harness with your app's path:

   ```bash
   python3 -m http.server 8765
   ```

   then `http://localhost:8765/harness.html?app=path/to/app.html` (a path from that
   folder). The harness runs the app under the frame's own sandbox and content policy
   with the real `window.captain`, answered in memory as the deck answers it (the same
   refusals). It logs every call, shows the records, and can add sample records, one of
   them missing fields as records from the chat can be. It switches who's using the app,
   phone or wide, and light or dark. **Reload** after each change. Try it empty, with
   records, on a phone, and in dark mode.
5. **Hand it over**: give the owner the file. They open the agent's **Apps**, then the app
   (or **New app**), then **HTML**, and **Upload .html** or **Open in editor** and paste.
   Then **Save**. Don't claim the app is live: only the owner can add it.

## The rules (the deck's own)

{guide}

## Limits

- The file: {html_kb:,} KB at most. Record fields: {fields_max} at most. Apps per agent: {apps_max}.
- `captain.saveMany`: {rows_max} records per call. `captain.list`: {list_max} records per call (page with `offset`).
- A text value: {value_max:,} characters at most. `captain.send`: 4,000 characters at most.
- A `json` field comes back from `list()` as JSON text, so `JSON.parse` it (in a `try`).
  Save objects and arrays as they are.
- `captain.me().kind` says who's using the app: `visitor` (the agent's public page),
  `member` (a team member it is shared with), `owner` (the agent's owner using it), or
  `preview` (the owner's preview while editing, where records stay in memory).
- Each person sees only their own records. The owner sees everyone's in the app's **Entries**
  (and as CSV). Don't build "everyone's records" views: `list()` never returns them.
- The table: the manifest's `table`, which the deck prefixes with `app_` once (`workouts`
  becomes `app_workouts`). **When changing an app, keep its table**, or its records stay
  behind. Add fields freely. Don't rename or retype one: the old column stays, and old
  records keep their values there.

## This agent's apps

{agent_apps}
"""


def _apps_section(agent_name: str, rows: list[dict]) -> str:
    when = datetime.now(UTC).strftime("%Y-%m-%d")
    if not rows:
        return f"{agent_name or 'This agent'} has no apps yet (as of {when})."
    lines = [f"As of {when}, {agent_name or 'this agent'} has these apps. Each one's HTML is in `apps/`."]
    for app in rows:
        cols = apps.columns_of(app)
        fields = ", ".join(f"`{c.get('name')}` ({c.get('type')})" for c in cols if isinstance(c, dict))
        who = [w for w, on in (("visitors", app.get("visitors")), ("members", app.get("members"))) if on]
        state = "on" if app.get("enabled") else "off"
        icon = (app.get("icon") or "").strip()
        lines.append(
            f"- {icon + ' ' if icon else ''}**{app.get('name') or 'App'}**: `apps/{app['table_name']}.html`, "
            f"table `{app['table_name']}`, {state}, for {' and '.join(who) or 'nobody yet'}. "
            f"Fields: {fields or 'none'}."
            + (f" {str(app.get('description') or '').strip()}" if app.get("description") else ""))
    return "\n".join(lines)


def skill_md(agent_name: str, rows: list[dict]) -> str:
    return SKILL_MD.format(
        guide=apps.GUIDE, html_kb=apps.HTML_MAX // 1000, fields_max=apps.COLUMNS_MAX,
        apps_max=apps.APPS_PER_AGENT, rows_max=app_records.ROWS_MAX, list_max=app_records.LIST_MAX,
        value_max=app_records.VALUE_MAX, agent_apps=_apps_section(agent_name, rows))


# ── check_app.py ──────────────────────────────────────────────────────────

CHECK_PY = r'''#!/usr/bin/env python3
"""Check a Captain app (one HTML file) before handing it over. Python 3, stdlib only.

    python3 check_app.py path/to/app.html

Errors must be fixed (the deck refuses the app, or it breaks in its frame);
warnings are worth fixing. Exits 1 when there are errors. The rules and limits
below were copied from the deck when this skill was downloaded.
"""

import html
import json
import re
import sys

HTML_MAX = __HTML_MAX__
FIELDS_MAX = __FIELDS_MAX__
NAME_MAX = __NAME_MAX__
DESCRIPTION_MAX = __DESCRIPTION_MAX__
ICON_MAX = __ICON_MAX__
TYPES = __TYPES__
STAMP = "saved_at"
TABLE_PREFIX = "app_"

MANIFEST_RE = re.compile(__MANIFEST_RE__, re.I | re.S)
FIELD_RE = re.compile(__FIELD_RE__)
TABLE_RE = re.compile(__TABLE_RE__)
BLOCKED = [(re.compile(p), what) for p, what in __BLOCKED__]
HTTP_ASSET = re.compile(__HTTP_ASSET__, re.I)
VIEWPORT = re.compile(__VIEWPORT__, re.I)
FORM_ACTION = re.compile(__FORM_ACTION__, re.I)
LIST_CALL = re.compile(__LIST_CALL__)
DARK = re.compile(r"prefers-color-scheme\s*:\s*dark", re.I)
PASSWORD = re.compile(r"<input\b[^>]*\btype\s*=\s*[\"']?password", re.I)


def table_name(text):
    """The table the deck keeps the app's records in."""
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    if s and not s[0].isalpha():
        s = "t_" + s
    s = s[:40] or "records"
    return s if s.startswith(TABLE_PREFIX) else (TABLE_PREFIX + s)[:60]


def field_errors(raw):
    if isinstance(raw, dict):
        raw = [{"name": k, "type": v} for k, v in raw.items()]
    if not isinstance(raw, list) or not raw:
        return ["give the app at least one record field"], []
    out, seen, errors = [], set(), []
    for item in raw:
        if not isinstance(item, dict):
            errors.append("a record field has a name and a type")
            continue
        name = str(item.get("name") or "").strip()
        kind = str(item.get("type") or "text").strip().lower()
        if not FIELD_RE.fullmatch(name):
            errors.append(f"“{name[:40]}” can't be a field name: lowercase letters, digits and _, "
                          "starting with a letter")
        elif kind not in TYPES:
            errors.append(f"“{name}” has an unknown type “{kind[:20]}” ({', '.join(TYPES)})")
        elif name in seen:
            errors.append(f"“{name}” is there twice")
        else:
            seen.add(name)
            if name != STAMP:
                out.append({"name": name, "type": kind})
    if not errors and not out:
        errors.append("give the app at least one record field (saved_at is set for you)")
    if len(out) > FIELDS_MAX:
        errors.append(f"{FIELDS_MAX} record fields at most")
    return errors, out


def check(text):
    errors, warnings, notes = [], [], []
    if not text.strip():
        return ["The file is empty: the whole app goes in this one file."], warnings, notes
    size = len(text.encode("utf-8"))
    if size > HTML_MAX:
        errors.append(f"The file is {size // 1000:,} KB; an app can be {HTML_MAX // 1000:,} KB at most.")
    block = MANIFEST_RE.search(text)
    fields = []
    if not block:
        errors.append('No manifest: put <script type="application/json" id="captain-app">{...}</script> '
                      "in <head> with the app's name, description, icon, table and fields.")
    else:
        try:
            raw = json.loads(html.unescape(block.group(1)).strip() or "{}")
        except ValueError as exc:
            raw = None
            errors.append(f"The captain-app manifest isn't valid JSON: {exc}.")
        if isinstance(raw, dict):
            bad, fields = field_errors(raw.get("fields", raw.get("columns")))
            errors += [f"The manifest's fields can't be used: {b}." for b in bad]
            name = " ".join(str(raw.get("name") or "").split())
            if not name:
                warnings.append("The manifest has no name.")
            elif len(name) > NAME_MAX:
                warnings.append(f"The name is cut to {NAME_MAX} characters.")
            if len(str(raw.get("description") or "").strip()) > DESCRIPTION_MAX:
                warnings.append(f"The description is cut to {DESCRIPTION_MAX} characters.")
            if len(" ".join(str(raw.get("icon") or "").split())) > ICON_MAX:
                warnings.append(f"The icon is cut to {ICON_MAX} characters: use one emoji.")
            table = table_name(raw.get("table") or raw.get("name") or "")
            if not TABLE_RE.fullmatch(table):
                errors.append("The manifest's table name can't be used.")
            else:
                notes.append(f"Records go to the table {table}"
                             + ("" if raw.get("table") else " (from the name: give a table to choose it)") + ".")
            if fields:
                notes.append("Fields: " + ", ".join(f"{f['name']} ({f['type']})" for f in fields) + ".")
        elif raw is not None:
            errors.append("The captain-app manifest must be a JSON object.")
    code = MANIFEST_RE.sub("", text)
    for pattern, what in BLOCKED:
        if pattern.search(code):
            errors.append(f"The app uses {what}, which the app's frame blocks. Keep data with "
                          "window.captain (list/save/update/remove) and make no network calls.")
    if HTTP_ASSET.search(code):
        errors.append("A script, style or picture loads over plain http://; the frame only allows https.")
    if fields and not LIST_CALL.search(code):
        errors.append("The app never calls captain.list(): load the person's records when it opens "
                      "(records also arrive from the chat).")
    if not VIEWPORT.search(text):
        warnings.append('No <meta name="viewport" content="width=device-width, initial-scale=1">: '
                        "on phones the app will show zoomed out.")
    if FORM_ACTION.search(code):
        warnings.append("A <form> has an action; the frame sends forms nowhere. Handle submit in script "
                        "(event.preventDefault()) and save with captain.save().")
    if not DARK.search(code):
        warnings.append("No dark mode: add @media (prefers-color-scheme: dark) styles.")
    if PASSWORD.search(code):
        warnings.append("A password field: an app must never ask for passwords or other secrets.")
    return errors, warnings, notes


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip())
        return 2
    try:
        with open(argv[1], encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as exc:
        print(f"Can't read {argv[1]}: {exc}")
        return 2
    errors, warnings, notes = check(text)
    print("App check: " + ("PASSED" if not errors else f"FAILED ({len(errors)} error(s))"))
    for title, items in (("Errors (must fix)", errors), ("Warnings", warnings), ("Notes", notes)):
        if items:
            print(f"\n{title}:")
            for item in items:
                print(f"- {item}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def check_py() -> str:
    values = {
        "__HTML_MAX__": repr(apps.HTML_MAX),
        "__FIELDS_MAX__": repr(apps.COLUMNS_MAX),
        "__NAME_MAX__": repr(apps.NAME_MAX),
        "__DESCRIPTION_MAX__": repr(apps.DESCRIPTION_MAX),
        "__ICON_MAX__": repr(apps.ICON_MAX),
        "__TYPES__": repr(tuple(apps.TYPES)),
        "__MANIFEST_RE__": repr(apps._MANIFEST_RE.pattern),
        "__FIELD_RE__": repr(apps._COLUMN_RE.pattern),
        "__TABLE_RE__": repr(apps._TABLE_RE.pattern),
        "__BLOCKED__": repr([(p.pattern, what) for p, what in app_check._BLOCKED]),
        "__HTTP_ASSET__": repr(app_check._HTTP_ASSET.pattern),
        "__VIEWPORT__": repr(app_check._VIEWPORT.pattern),
        "__FORM_ACTION__": repr(app_check._FORM_ACTION.pattern),
        "__LIST_CALL__": repr(app_check._LIST_CALL.pattern),
    }
    text = CHECK_PY
    for key, value in values.items():
        text = text.replace(key, value)
    return text


# ── harness.html ──────────────────────────────────────────────────────────

# A meta policy can't carry frame-ancestors or sandbox (the iframe's own
# sandbox attribute does that part here).
def _meta_csp() -> str:
    keep = [d.strip() for d in apps.FRAME_CSP.split(";")
            if d.strip() and not d.strip().startswith(("frame-ancestors", "sandbox"))]
    return "; ".join(keep)


HARNESS_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Captain app harness</title>
<style>
:root{color-scheme:dark;--bg:#0b0b10;--panel:#14141c;--line:#262633;--ink:#e7e7ee;--muted:#8b8ba0;--accent:#a78bfa;--bad:#f87171;--good:#4ade80}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--ink);font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:10px 14px;border-bottom:1px solid var(--line);background:var(--panel)}
header strong{font-size:14px}
label{display:inline-flex;gap:6px;align-items:center;color:var(--muted)}
input,select,button{font:inherit;color:var(--ink);background:#1c1c27;border:1px solid var(--line);border-radius:8px;padding:5px 8px}
button{cursor:pointer} button:hover{border-color:var(--accent)}
#appname{font-weight:600;color:var(--accent)}
main{flex:1;min-height:0;display:grid;grid-template-columns:1fr 380px}
#stage{min-width:0;overflow:auto;display:flex;flex-direction:column;align-items:center;padding:18px;gap:10px}
#device{background:#fff;border:1px solid var(--line);border-radius:22px;overflow:hidden;box-shadow:0 10px 40px #0008;flex:none}
#device.full{width:100%!important;height:100%!important;border-radius:10px}
iframe{display:block;width:100%;height:100%;border:0;background:#fff}
#msg{color:var(--muted);text-align:center;max-width:560px}
#msg.bad{color:var(--bad)}
aside{border-left:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;min-height:0}
.tabs{display:flex;border-bottom:1px solid var(--line)}
.tabs button{flex:1;border:0;border-radius:0;background:none;padding:9px 0;color:var(--muted)}
.tabs button.on{color:var(--ink);box-shadow:inset 0 -2px var(--accent)}
.pane{flex:1;min-height:0;overflow:auto;padding:10px;display:none}
.pane.on{display:block}
.bar{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.rec,.call{border:1px solid var(--line);border-radius:10px;padding:8px;margin-bottom:8px;background:#101018}
.rec pre,.call pre{margin:4px 0 0;white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,Menlo,monospace;color:#c9c9d6}
.call b{color:var(--accent)} .call .bad{color:var(--bad)} .call .ok{color:var(--good)}
.muted{color:var(--muted)}
.rec .top{display:flex;justify-content:space-between;align-items:center}
@media (max-width:900px){main{grid-template-columns:1fr;grid-template-rows:1fr 45%}aside{border-left:0;border-top:1px solid var(--line)}}
</style>
</head>
<body>
<header>
  <strong>Captain app harness</strong>
  <span id="appname">No app yet</span>
  <label>File <input id="file" type="file" accept=".html,.htm,text/html"></label>
  <button id="reload" type="button" title="Read the app again and restart it">Reload</button>
  <label>Using it <select id="kind">
    <option value="visitor">a visitor</option><option value="member">a team member</option>
    <option value="owner">the owner</option><option value="preview">the owner's preview</option></select></label>
  <label>Name <input id="name" value="Sam" size="8"></label>
  <label>Size <select id="size"><option value="390x844">Phone</option><option value="820x1100">Tablet</option>
    <option value="full">Wide</option></select></label>
  <label title="Light or Dark switch the app's own prefers-color-scheme CSS rules (its script's matchMedia keeps following the system)">Theme <select id="theme"><option value="">System</option><option value="light">Light</option>
    <option value="dark">Dark</option></select></label>
  <label title="Whether the owner lets this app write in the chat"><input id="chat" type="checkbox" checked> Chat</label>
</header>
<main>
  <section id="stage">
    <div id="device"><iframe id="frame" title="The app" sandbox="__SANDBOX__" referrerpolicy="no-referrer"></iframe></div>
    <p id="msg">Open this page as <code>harness.html?app=your-app.html</code> from a local server, or pick the file above.</p>
  </section>
  <aside>
    <div class="tabs">
      <button type="button" data-tab="records" class="on">Records <span id="count">0</span></button>
      <button type="button" data-tab="calls">Calls <span id="ncalls">0</span></button>
      <button type="button" data-tab="chat">Chat <span id="nchat">0</span></button>
    </div>
    <div class="pane on" id="records">
      <div class="bar">
        <button id="samples" type="button" title="Two full records and one with only its first field, as the chat can leave one">Add sample records</button>
        <button id="clear" type="button">Clear this person's records</button>
      </div>
      <div id="reclist"></div>
    </div>
    <div class="pane" id="calls"><div class="bar"><button id="clearlog" type="button">Clear</button></div><div id="log"></div></div>
    <div class="pane" id="chatpane"><p class="muted">What the app put in the person's chat (captain.send):</p><div id="said"></div></div>
  </aside>
</main>
<script>
(function () {
  "use strict";
  var BRIDGE = __BRIDGE__;
  var CSP = __CSP__;
  var LIMITS = __LIMITS__;
  var BAD_RECORD = "A record is an object of field names and plain values";
  var $ = function (id) { return document.getElementById(id); };
  var frame = $("frame");
  var source = null;          // {text, from}
  var file = null;            // the picked File
  var manifest = {name: "", table: "", fields: []};
  var known = {};
  var store = {};             // person kind -> records
  var next = 1;
  var calls = 0, said = 0;

  function js(v) {
    return JSON.stringify(v).replace(/<\//g, "<\\/").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
  }
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function unescapeHtml(s) { var t = document.createElement("textarea"); t.innerHTML = s; return t.value; }
  function tableName(text) {
    var s = String(text || "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
    if (s && !/^[a-z]/.test(s)) s = "t_" + s;
    s = s.slice(0, 40) || "records";
    return s.indexOf("app_") === 0 ? s : ("app_" + s).slice(0, 60);
  }
  function readManifest(text) {
    var m = /<script\b[^>]*\bid\s*=\s*["']captain-app["'][^>]*>([\s\S]*?)<\/script\s*>/i.exec(text);
    var out = {name: "", table: "", fields: [], problem: ""};
    if (!m) { out.problem = "No captain-app manifest: run check_app.py."; return out; }
    var data;
    try { data = JSON.parse(unescapeHtml(m[1]).trim() || "{}"); } catch (e) { out.problem = "The manifest isn't valid JSON: " + e.message; return out; }
    if (!data || typeof data !== "object") { out.problem = "The manifest must be a JSON object."; return out; }
    out.name = String(data.name || "").trim();
    out.table = tableName(data.table || data.name || "");
    var raw = data.fields || data.columns || {};
    if (Array.isArray(raw)) raw.forEach(function (f) { if (f && f.name) out.fields.push({name: String(f.name), type: String(f.type || "text")}); });
    else Object.keys(raw).forEach(function (k) { out.fields.push({name: k, type: String(raw[k])}); });
    out.fields = out.fields.filter(function (f) { return f.name !== "saved_at"; });
    return out;
  }
  function key() { return "captain-harness:" + (manifest.table || "none"); }
  function load() {
    try { store = JSON.parse(localStorage.getItem(key()) || "{}") || {}; } catch (e) { store = {}; }
    next = 1;
    Object.keys(store).forEach(function (k) { (store[k] || []).forEach(function (r) { if (r._id >= next) next = r._id + 1; }); });
  }
  function keep() { try { localStorage.setItem(key(), JSON.stringify(store)); } catch (e) { /* full */ } renderRecords(); }
  function person() { return $("kind").value; }
  function mine() { var k = person(); return store[k] || (store[k] = []); }
  function stamp() { return new Date().toISOString().slice(0, 19) + "+00:00"; }
  function copy(r) { return JSON.parse(JSON.stringify(r)); }

  // What the agent keeps (app_records.clean_values), and the deck's bridge checks.
  function clean(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error(BAD_RECORD);
    var out = {}, n = 0;
    Object.keys(raw).forEach(function (k) {
      if (k === "saved_at") return;
      if (!known[k]) throw new Error("Unknown field: " + k.slice(0, 60));
      var v = raw[k];
      if (v && typeof v === "object") v = JSON.stringify(v);
      else if (v !== null && v !== undefined && ["string", "number", "boolean"].indexOf(typeof v) < 0) throw new Error(BAD_RECORD);
      if (v === undefined) v = null;
      if (typeof v === "string" && v.length > LIMITS.value) throw new Error("“" + k + "” is too long (" + LIMITS.value.toLocaleString() + " characters at most)");
      out[k] = v; n++;
    });
    if (!n) throw new Error(BAD_RECORD);
    return out;
  }
  var handlers = {
    ready: function () { return true; },
    me: function () { return {name: $("name").value || "Sam", kind: person()}; },
    list: function (a) {
      var limit = Math.max(1, Math.min(LIMITS.list, Number(a.limit) || 100));
      var offset = Math.max(0, Number(a.offset) || 0);
      var rows = mine().slice();
      if (a.order !== "oldest") rows.reverse();
      return {rows: rows.slice(offset, offset + limit).map(copy), total: rows.length};
    },
    save: function (a) {
      var rows = Array.isArray(a.rows) ? a.rows : [];
      if (!rows.length || rows.length > LIMITS.rows) throw new Error("Save 1 to " + LIMITS.rows + " records at a time");
      var when = stamp();
      var saved = rows.map(function (r) { var x = clean(r); if (known.saved_at) x.saved_at = when; return x; })
        .map(function (x) { x._id = next++; return x; });
      Array.prototype.push.apply(mine(), saved);
      keep();
      return saved.map(copy);
    },
    update: function (a) {
      var id = Number(a.id), rows = mine(), at = -1;
      for (var i = 0; i < rows.length; i++) if (rows[i]._id === id) at = i;
      if (!(id >= 1) || at < 0) throw new Error("No such record");
      var v = clean(a.values);
      Object.keys(v).forEach(function (k) { rows[at][k] = v[k]; });
      keep();
      return copy(rows[at]);
    },
    remove: function (a) {
      var id = Number(a.id), rows = mine(), before = rows.length;
      store[person()] = rows.filter(function (r) { return r._id !== id; });
      if (!(id >= 1) || store[person()].length === before) throw new Error("No such record");
      keep();
      return true;
    },
    send: function (a) {
      var text = String(a.text == null ? "" : a.text).trim();
      if (!text) throw new Error("Nothing to send");
      if (text.length > 4000) throw new Error("4,000 characters at most");
      if (!$("chat").checked) throw new Error("This app can’t write in the chat");
      said++; $("nchat").textContent = said;
      var d = document.createElement("div"); d.className = "rec"; d.innerHTML = "<pre>" + esc(text) + "</pre>";
      $("said").appendChild(d);
      return true;
    },
    close: function () { note("The app asked to close (captain.close()); the deck would close it here."); return true; }
  };

  function logCall(op, args, ok, out) {
    calls++; $("ncalls").textContent = calls;
    var d = document.createElement("div"); d.className = "call";
    var shown = JSON.stringify(args); if (shown.length > 600) shown = shown.slice(0, 600) + "…";
    var res = ok ? JSON.stringify(out) : out; if (res && res.length > 600) res = res.slice(0, 600) + "…";
    d.innerHTML = "<b>" + esc(op) + "</b> <span class=muted>" + new Date().toLocaleTimeString() + "</span>"
      + (op === "ready" || op === "me" ? "" : "<pre>" + esc(shown) + "</pre>")
      + "<pre class=" + (ok ? "ok" : "bad") + ">" + (ok ? "→ " : "✗ ") + esc(res) + "</pre>";
    $("log").insertBefore(d, $("log").firstChild);
  }
  window.addEventListener("message", function (e) {
    if (!frame.contentWindow || e.source !== frame.contentWindow) return;
    var d = e.data;
    if (!d || d.cc !== "captain-app" || typeof d.id !== "number") return;
    var args = d.args && typeof d.args === "object" ? d.args : {};
    var reply = {cc: "captain-app", n: d.n, re: d.id};
    try {
      var h = handlers[d.op];
      if (!h) throw new Error("Unknown request");
      reply.ok = true; reply.data = h(args);
      if (reply.data === undefined) reply.data = null;
    } catch (err) {
      reply.ok = false; reply.error = String(err && err.message || "That didn’t work").slice(0, 300);
    }
    logCall(d.op, args, reply.ok, reply.ok ? reply.data : reply.error);
    frame.contentWindow.postMessage(reply, "*");
  });

  function renderRecords() {
    var rows = mine();
    $("count").textContent = rows.length;
    var box = $("reclist"); box.innerHTML = "";
    if (!rows.length) { box.innerHTML = "<p class=muted>No records for " + esc($("kind").selectedOptions[0].text) + " yet.</p>"; return; }
    rows.slice().reverse().forEach(function (r) {
      var d = document.createElement("div"); d.className = "rec";
      d.innerHTML = "<div class=top><b>#" + r._id + "</b><button type=button>Delete</button></div><pre>" + esc(JSON.stringify(r, null, 1)) + "</pre>";
      d.querySelector("button").onclick = function () {
        store[person()] = mine().filter(function (x) { return x._id !== r._id; }); keep();
        note("Deleted #" + r._id + " here. Reload to see the app pick it up.");
      };
      box.appendChild(d);
    });
  }
  function note(text, bad) { $("msg").textContent = text; $("msg").className = bad ? "bad" : ""; }
  function sample(type, n) {
    var now = new Date(), day = now.toISOString().slice(0, 10);
    return {text: "Sample " + n, integer: n * 3, real: n * 2.5, boolean: n % 2 === 1, date: day,
            datetime: now.toISOString().slice(0, 19) + "Z", json: JSON.stringify({sample: n})}[type] || "Sample " + n;
  }
  $("samples").onclick = function () {
    var f = manifest.fields; if (!f.length) return note("The app declares no fields.", true);
    [1, 2, 3].forEach(function (n) {
      var r = {_id: next++, saved_at: stamp()};
      (n === 3 ? f.slice(0, 1) : f).forEach(function (c) { r[c.name] = sample(c.type, n); });
      mine().push(r);
    });
    keep(); note("Added 3 sample records (the last with only its first field). Reload to see the app list them.");
  };
  $("clear").onclick = function () { store[person()] = []; keep(); note("Cleared. Reload to start the app empty."); };
  $("clearlog").onclick = function () { $("log").innerHTML = ""; calls = 0; $("ncalls").textContent = 0; };
  Array.prototype.forEach.call(document.querySelectorAll(".tabs button"), function (b) {
    b.onclick = function () {
      Array.prototype.forEach.call(document.querySelectorAll(".tabs button"), function (x) { x.classList.toggle("on", x === b); });
      ["records", "calls", "chatpane"].forEach(function (id) { $(id).classList.toggle("on", id === (b.dataset.tab === "chat" ? "chatpane" : b.dataset.tab)); });
    };
  });

  function size() {
    var v = $("size").value, dev = $("device");
    if (v === "full") { dev.className = "full"; dev.style.width = ""; dev.style.height = ""; }
    else { var p = v.split("x"); dev.className = ""; dev.style.width = p[0] + "px"; dev.style.height = p[1] + "px"; }
    frame.style.colorScheme = $("theme").value || "normal";
  }
  // A frame's prefers-color-scheme follows the system, not the page: for Light or
  // Dark the app's own (prefers-color-scheme: …) rules are switched on or off.
  function themed(text) {
    var on = $("theme").value;
    if (!on) return text;
    var off = on === "dark" ? "light" : "dark";
    var rule = function (s) { return new RegExp("\\(\\s*prefers-color-scheme\\s*:\\s*" + s + "\\s*\\)", "gi"); };
    return text.replace(rule(on), "(min-width: 0px)").replace(rule(off), "(max-width: 0px)");
  }
  function framed(text) {
    text = themed(text);
    var fields = manifest.fields.concat([{name: "saved_at", type: "datetime"}]);
    // Function replacements: a "$" in the app's name must not act as a pattern.
    var bridge = BRIDGE.replace("__APP__", function () { return js({name: manifest.name, id: "0000000000000000"}); })
      .replace("__FIELDS__", function () { return js(fields); });
    var tag = '<meta http-equiv="Content-Security-Policy" content="' + esc(CSP) + '"><script>' + bridge + "<\/script>";
    var pats = [/<head\b[^>]*>/i, /<html\b[^>]*>/i, /<!doctype[^>]*>/i];
    for (var i = 0; i < pats.length; i++) {
      var m = pats[i].exec(text);
      if (m) return text.slice(0, m.index + m[0].length) + tag + text.slice(m.index + m[0].length);
    }
    return tag + text;
  }
  function start(text, from) {
    source = {text: text, from: from};
    manifest = readManifest(text);
    known = {saved_at: true};
    manifest.fields.forEach(function (f) { known[f.name] = true; });
    load(); renderRecords();
    $("appname").textContent = (manifest.name || "Untitled app") + " · " + manifest.table;
    document.title = (manifest.name || "App") + " — Captain app harness";
    frame.srcdoc = framed(text);
    if (manifest.problem) note(manifest.problem, true);
    else note("Running " + from + " as " + $("kind").selectedOptions[0].text + ". Records stay in this browser (per person); Reload after each change.");
  }
  function fromUrl() {
    var path = new URLSearchParams(location.search).get("app");
    if (!path) return false;
    fetch(path, {cache: "no-store"}).then(function (r) {
      if (!r.ok) throw new Error(r.status + " " + r.statusText);
      return r.text();
    }).then(function (t) { start(t, path); }, function (e) {
      note("Couldn't read " + path + " (" + e.message + "). Serve this folder (python3 -m http.server) and give a path from it.", true);
    });
    return true;
  }
  function reload() {
    if (file) file.text().then(function (t) { start(t, file.name); }, function () { note("Pick the file again: the browser won't read a changed file twice.", true); });
    else if (!fromUrl() && source) start(source.text, source.from);
  }
  $("file").onchange = function () { file = this.files && this.files[0]; if (file) reload(); };
  $("reload").onclick = reload;
  $("kind").onchange = function () { renderRecords(); if (source) reload(); };
  $("size").onchange = size;
  $("theme").onchange = function () { size(); if (source) reload(); };
  $("name").onchange = function () { if (source) reload(); };
  size();
  fromUrl();
})();
</script>
</body>
</html>
"""


def harness_html() -> str:
    limits = {"rows": app_records.ROWS_MAX, "list": app_records.LIST_MAX, "value": app_records.VALUE_MAX}
    return (HARNESS_HTML.replace("__SANDBOX__", apps.FRAME_SANDBOX)
            .replace("__BRIDGE__", apps._js(apps.BRIDGE_JS))
            .replace("__CSP__", apps._js(_meta_csp()))
            .replace("__LIMITS__", apps._js(limits)))


# ── example/index.html ────────────────────────────────────────────────────

EXAMPLE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workout log</title>
<script type="application/json" id="captain-app">
{"name": "Workout log", "description": "Log workouts and see your week", "icon": "\U0001f3c3",
 "table": "workouts",
 "fields": {"day": "date", "activity": "text", "minutes": "integer", "notes": "text"}}
</script>
<style>
:root { color-scheme: light dark; --bg: #fafafa; --card: #fff; --ink: #18181b; --muted: #71717a;
  --line: #e4e4e7; --accent: #6d28d9; --on-accent: #fff; --danger: #dc2626; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #09090b; --card: #18181b; --ink: #f4f4f5; --muted: #a1a1aa; --line: #27272a;
    --accent: #a78bfa; --on-accent: #18181b; --danger: #f87171; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 640px; margin: 0 auto; padding: 16px 16px 40px; }
h1 { font-size: 22px; margin: 4px 0 2px; }
h2 { font-size: 15px; margin: 0 0 8px; }
.sub { color: var(--muted); font-size: 14px; margin: 0 0 16px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 16px; margin-bottom: 16px; }
.stats { display: flex; gap: 12px; }
.stat { flex: 1; }
.stat b { display: block; font-size: 26px; line-height: 1.1; }
.stat span { color: var(--muted); font-size: 13px; }
form { display: grid; gap: 12px; grid-template-columns: 1fr 1fr; }
label { display: grid; gap: 4px; font-size: 13px; color: var(--muted); }
.wide { grid-column: 1 / -1; }
input, textarea { font: inherit; color: inherit; background: transparent; border: 1px solid var(--line);
  border-radius: 10px; padding: 10px 12px; min-height: 44px; width: 100%; }
textarea { resize: vertical; }
button { font: inherit; min-height: 44px; border-radius: 12px; border: 0; padding: 0 16px; cursor: pointer; }
.primary { background: var(--accent); color: var(--on-accent); font-weight: 600; }
.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); }
.delete { background: transparent; color: var(--danger); min-height: 40px; padding: 0 10px; }
ul { list-style: none; margin: 0; padding: 0; }
li { display: flex; gap: 12px; align-items: center; padding: 12px 0; border-top: 1px solid var(--line); }
li:first-child { border-top: 0; }
.grow { flex: 1; min-width: 0; }
.grow b, .grow span { display: block; overflow: hidden; text-overflow: ellipsis; }
.muted { color: var(--muted); font-size: 13px; }
.empty { color: var(--muted); text-align: center; padding: 20px 0; margin: 0; }
.error { color: var(--danger); font-size: 14px; margin: 10px 0 0; }
.error:empty { display: none; }
@media (max-width: 420px) { form { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <h1>Workout log</h1>
  <p class="sub" id="hello">Log a workout and see your week.</p>

  <section class="card stats" aria-label="This week">
    <div class="stat"><b id="week-count">0</b><span>workouts this week</span></div>
    <div class="stat"><b id="week-minutes">0</b><span>minutes this week</span></div>
  </section>

  <section class="card">
    <h2>Add a workout</h2>
    <form id="add">
      <label>Day <input type="date" name="day" required></label>
      <label>Minutes <input type="number" name="minutes" min="1" max="1440" inputmode="numeric" required></label>
      <label class="wide">Activity <input name="activity" maxlength="80" placeholder="Run, swim, yoga…" required></label>
      <label class="wide">Notes <textarea name="notes" rows="2" maxlength="500"></textarea></label>
      <button class="primary wide" type="submit" id="save">Save workout</button>
    </form>
    <p class="error" id="error" role="alert"></p>
  </section>

  <section class="card">
    <h2>Recent</h2>
    <p class="empty" id="loading">Loading…</p>
    <p class="empty" id="empty" hidden>No workouts yet. Add one above, or tell the agent in the chat.</p>
    <ul id="list"></ul>
  </section>

  <button class="ghost" type="button" id="ask" hidden>Ask the agent about my week</button>
</main>
<script>
(function () {
  "use strict";
  var rows = [];
  var $ = function (id) { return document.getElementById(id); };
  var form = $("add");

  function pad(n) { return String(n).padStart(2, "0"); }
  function iso(d) { return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()); }
  function today() { return iso(new Date()); }
  function weekStart() {
    var d = new Date(); d.setHours(0, 0, 0, 0);
    d.setDate(d.getDate() - ((d.getDay() + 6) % 7));   // Monday
    return iso(d);
  }
  // Records also come from the chat: any field may be missing.
  function dayOf(r) { return r.day || String(r.saved_at || "").slice(0, 10); }
  function minutesOf(r) { var n = Number(r.minutes); return isFinite(n) && n > 0 ? n : 0; }
  function show(err) { $("error").textContent = err ? err.message : ""; }

  function render() {
    var start = weekStart(), count = 0, minutes = 0;
    rows.forEach(function (r) { if (dayOf(r) >= start) { count++; minutes += minutesOf(r); } });
    $("week-count").textContent = count;
    $("week-minutes").textContent = minutes;
    $("loading").hidden = true;
    $("empty").hidden = rows.length > 0;
    $("ask").hidden = rows.length === 0;
    var list = $("list");
    list.textContent = "";
    rows.forEach(function (r) {
      var li = document.createElement("li");
      var text = document.createElement("div");
      text.className = "grow";
      var title = document.createElement("b");
      title.textContent = r.activity || "Workout";
      var meta = document.createElement("span");
      meta.className = "muted";
      meta.textContent = [dayOf(r), minutesOf(r) ? minutesOf(r) + " min" : "", r.notes || ""]
        .filter(Boolean).join(" · ");
      text.appendChild(title);
      text.appendChild(meta);
      var del = document.createElement("button");
      del.className = "delete";
      del.type = "button";
      del.textContent = "Delete";
      del.setAttribute("aria-label", "Delete " + (r.activity || "workout") + " on " + dayOf(r));
      del.addEventListener("click", function () {
        del.disabled = true;
        captain.remove(r._id).then(function () {
          rows = rows.filter(function (x) { return x._id !== r._id; });
          render();
        }, function (err) { del.disabled = false; show(err); });
      });
      li.appendChild(text);
      li.appendChild(del);
      list.appendChild(li);
    });
  }

  function load() {
    return captain.list({ limit: 200 }).then(function (r) { rows = r.rows || []; render(); },
      function (err) { $("loading").hidden = true; show(err); });
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    show(null);
    var data = new FormData(form);
    var record = {
      day: data.get("day") || today(),
      activity: String(data.get("activity") || "").trim(),
      minutes: parseInt(data.get("minutes"), 10) || null,
      notes: String(data.get("notes") || "").trim() || null
    };
    $("save").disabled = true;
    captain.save(record).then(function (saved) {
      rows.unshift(saved);
      form.reset();
      form.elements.day.value = today();
      render();
    }, show).then(function () { $("save").disabled = false; });
  });

  $("ask").addEventListener("click", function () {
    captain.send("How did my workouts go this week?").catch(show);
  });

  form.elements.day.value = today();
  captain.me().then(function (me) {
    if (me && me.name) $("hello").textContent = "Hi " + me.name + ". Log a workout and see your week.";
  }, function () {});
  load();
})();
</script>
</body>
</html>
"""


# ── the zip ───────────────────────────────────────────────────────────────


def build_zip(agent_name: str, rows: list[dict]) -> bytes:
    """The ``captain-app/`` skill folder, zipped. *rows*: the agent's apps, with
    their HTML (``list_agent_apps(..., with_html=True)``)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name: str, text: str, mode: int = 0o644) -> None:
            info = zipfile.ZipInfo(f"{FOLDER}/{name}", date_time=datetime.now(UTC).timetuple()[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (mode & 0xFFFF) << 16
            z.writestr(info, text)

        put("SKILL.md", skill_md(agent_name, rows))
        put("check_app.py", check_py(), 0o755)
        put("harness.html", harness_html())
        put("example/index.html", EXAMPLE_HTML)
        for app in rows:
            if app.get("html") and app.get("table_name"):
                put(f"apps/{app['table_name']}.html", str(app["html"]))
    return buf.getvalue()
