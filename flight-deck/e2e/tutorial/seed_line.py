"""A few days of Line for Maya, written straight into the deck's databases (the
Line has no route that creates items; the onboarding rig seeds the same way).
Times are backdated so the Line shows Today, Yesterday and an earlier day.

    python seed_line.py RUN_DIR MAYA_ID

Writes: line_items in flight-deck.db (fleet items moved back three days, about
ten new items, one thread), and one proposal waiting for approval in
autonomy.db, with its Line item. autonomy.db must exist (any autonomy call as
Maya creates it).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timedelta, timezone

run, maya = sys.argv[1], sys.argv[2]
now = datetime.now(timezone.utc)
ago = lambda **kw: (now - timedelta(**kw)).isoformat()
new_id = lambda: uuid.uuid4().hex

db = sqlite3.connect(os.path.join(run, "fd-data", "flight-deck.db"))
db.execute("UPDATE line_items SET created_at = ? WHERE kind = 'fleet' AND user_id = ?", (ago(days=3, hours=4), maya))

ACT = "act_" + uuid.uuid4().hex[:16]
DIGEST = ("Three new emails overnight:\n\n- **Lindqvist** asked to move Thursday's call to Friday.\n"
          "- **Brightline** sent the October invoice.\n- A newsletter, nothing to do.\n\nNo replies needed today.")

items = [
    # (minutes ago, kind, type, title, body, source, needs_you, ref_type, ref_id, read, trust, thread)
    (3 * 1440 + 420, "result", "scheduled_task", 'Scheduled task "Inbox digest"', DIGEST, "Inbox Assistant", 0, "scheduled_task", "job_digest", True, "deck", ""),
    (3 * 1440 + 150, "mail", "email_sent", "Inbox Assistant sent an email from maya@northwind.example.com",
     "To: accounts@brightline.example.com\nSubject: Re: October invoice\n\nThanks, received. We'll pay it this week.", "Inbox Assistant", 0, "", "", True, "deck", ""),
    (1440 + 420, "result", "scheduled_task", 'Scheduled task "Inbox digest"', "Two new emails overnight, both newsletters. Nothing to do.", "Inbox Assistant", 0, "scheduled_task", "job_digest", True, "deck", ""),
    (1440 + 300, "nudge", "autonomy_nudge", "Nudge from Research Assistant",
     "Dance now offers students a three-month minimum. Worth a look before Thursday's pricing review.", "Research Assistant", 0, "", "", True, "agent", ""),
    (1440 + 120, "result", "autonomy_done", "Done: Hand to Inbox Assistant: Reply to Brightline about the invoice",
     "Replied that the invoice is approved and will be paid this week.", "Inbox Assistant", 0, "", "", True, "agent", ""),
    (1440 - 30, "result", "scheduled_task_error", 'Scheduled task "Weekly invoice check" failed',
     "Problem: no-reply\n\nagent produced no reply within timeout", "Inbox Assistant", 1, "scheduled_task", "job_invoices", False, "deck", ""),
    (360, "result", "scheduled_task", 'Scheduled task "Inbox digest"', DIGEST, "Inbox Assistant", 0, "scheduled_task", "job_digest", False, "deck", ""),
    (50, "proposal", "autonomy_proposal", "Waiting for your approval",
     "Update the open tenders table with this week's deadlines\nTwo clients moved their deadlines in emails this week; the table still has the old dates.",
     "", 1, "autonomy_action", ACT, False, "agent", ""),
]
for mins, kind, typ, title, body, source, needs, rtype, rid, read, trust, thread in items:
    at = ago(minutes=mins)
    db.execute(
        "INSERT INTO line_items (id, user_id, kind, type, title, body, source, needs_you, ref_type, ref_id, trust,"
        " read_at, resolved_at, created_at, thread_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (new_id(), maya, kind, typ, title, body, source, needs, rtype, rid, trust, at if read else "", "", at, thread))

# A question asked on the Line this afternoon, and its answer, as one thread.
q = new_id()
db.execute(
    "INSERT INTO line_items (id, user_id, kind, type, title, body, source, needs_you, ref_type, ref_id, trust,"
    " read_at, resolved_at, created_at, thread_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    (q, maya, "talk", "talk", "You asked Research Assistant", "Did any competitor change prices this week?",
     "Research Assistant", 0, "", "", "deck", ago(minutes=180), "", ago(minutes=180), q))
db.execute(
    "INSERT INTO line_items (id, user_id, kind, type, title, body, source, needs_you, ref_type, ref_id, trust,"
    " read_at, resolved_at, created_at, thread_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    (new_id(), maya, "talk", "talk", "Research Assistant answered",
     "Only Dance: a three-month minimum for students, same €69 a month. Swapfiets and Rebike are unchanged.",
     "Research Assistant", 0, "line_item", q, "agent", ago(minutes=178), "", ago(minutes=178), q))
db.commit()

auto = sqlite3.connect(os.path.join(run, "fd-data", "autonomy.db"))
auto.execute(
    "INSERT INTO autonomous_actions (id, user_id, source, kind, title, rationale, risk, domain, score, status,"
    " target, ref_id, payload, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    (ACT, maya, "heartbeat", "run_prompt", "Update the open tenders table with this week's deadlines",
     "Two clients moved their deadlines in emails this week; the table still has the old dates.",
     "low", "general", 0.8, "awaiting_approval", "proposal-writer", "",
     json.dumps({"target_agent": "proposal-writer"}), ago(minutes=50)))
auto.commit()
print(f"line seeded: {len(items) + 2} items, proposal {ACT}")
