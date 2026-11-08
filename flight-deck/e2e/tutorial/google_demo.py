"""The demo Google account's inbox and calendar for Chapter 17, put there off camera.

    uv run python google_demo.py <fd-data/flight-deck.db> <client.json> [maya@northwind.example.com]

Uses the token the demo deck stored when Maya connected the demo account
(Connections → Google) and the OAuth client's JSON (TUTORIAL_GOOGLE_FILE), so
it needs the gmail.modify and calendar scopes run.sh asks for:

- three emails into the inbox, by Gmail's import (nothing is sent);
- three events today and Anna Holm's call on Thursday, the one her email asks
  to move, in the calendar's own time zone (a new account's is UTC; its
  settings are left alone);
- tidying from a take before: its draft replies to these emails go to Trash,
  its stale events are removed, and Google's own account emails (security
  alerts, recovery contacts) are archived, out of the agent's way.

Run again, it adds nothing twice: emails by Message-ID, events by their fixed
ids. Everything it removes can be restored (Trash, All Mail). Prints what it
did, never a token.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import format_datetime
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

TZ = "Europe/Berlin"  # the recordings' time zone (lib.cjs), for the emails' dates

EMAILS = [
    {
        "id": "route-planning-call",
        # The email the agent answers: a new copy each run, its old thread (with
        # an earlier take's reply) to Trash, so no take sees another's draft.
        "fresh": True,
        "from": "Anna Holm <anna.holm@aarhus-kommune.example>",
        "subject": "Route planning tender: can we move Thursday's call?",
        "hours_ago": 2,
        "body": (
            "Hi Maya,\n\n"
            "Something has come up on our side on Thursday. Could we move our call about the route "
            "planning tender to Friday at 14:00 instead? It should still take about 30 minutes.\n\n"
            "If Friday doesn't work, please suggest another time early next week.\n\n"
            "Best regards,\nAnna Holm\nProcurement, Aarhus Kommune"
        ),
    },
    {
        "id": "fleet-study-clarifications",
        "from": "Region Midtjylland Procurement <udbud@rm.example>",
        "subject": "Fleet study tender: clarification answers published",
        "hours_ago": 5,
        "body": (
            "Dear bidder,\n\n"
            "The answers to the clarification questions for the fleet study tender are now published "
            "on the tender portal. The deadline for submissions is unchanged: 4 December 2026, 12:00.\n\n"
            "This is an automatic message. Please don't reply.\n\n"
            "Region Midtjylland, Procurement"
        ),
    },
    {
        "id": "lindqvist-day-rates",
        "from": "Jonas Berg <jonas@northwind.example.com>",
        "subject": "Day rates for the Lindqvist review",
        "hours_ago": 20,
        "body": (
            "Hi Maya,\n\n"
            "I've put the day rates for the Lindqvist warehouse review in the shared folder. Senior "
            "consultant at the framework rate, as we agreed. Nothing for you to do: just so you know "
            "where they are.\n\nJonas"
        ),
    },
]

# (fixed id, day, start, minutes, title, description). Ids: base32hex, a-v and
# 0-9 only, and the date is added. day: "today", or "thursday" (the next one).
EVENTS = [
    ("tutorialstandup", "today", "09:30", 30, "Stand-up with Jonas", "The week's tenders."),
    ("tutorialbidnobid", "today", "11:00", 60, "Fleet study: bid or no bid",
     "Region Midtjylland fleet study. Deadline 4 December."),
    ("tutoriallindqvist", "today", "15:00", 60, "Lindqvist warehouse review: kick-off",
     "With Jonas. Day rates are in the shared folder."),
    ("tutorialannaholm", "thursday", "10:00", 30, "Call with Anna Holm (Aarhus Kommune)",
     "Route planning tender."),
]
# Google's own account emails, which a new account gets on its first day.
GOOGLE_SENDERS = ("no-reply@accounts.google.com",)


def _call(method: str, url: str, token: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urlopen(req, timeout=30) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def access_token(db_path: str, client_path: str, email: str) -> str:
    db = sqlite3.connect(db_path)
    row = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if not row:
        sys.exit(f"no user {email} on this deck")
    tok = db.execute("SELECT value FROM user_settings WHERE user_id = ? AND key = 'google_oauth:tokens'",
                     (row[0],)).fetchone()
    if not tok:
        sys.exit("Google isn't connected for this user yet (Connections → Google → Connect Google)")
    refresh = json.loads(tok[0]).get("refresh_token")
    c = json.load(open(client_path))
    c = c.get("web") or c.get("installed") or c
    form = urlencode({"client_id": c["client_id"], "client_secret": c["client_secret"],
                      "refresh_token": refresh, "grant_type": "refresh_token"}).encode()
    with urlopen(Request("https://oauth2.googleapis.com/token", data=form, method="POST"), timeout=30) as r:
        return json.loads(r.read())["access_token"]


def seed_mail(token: str) -> None:
    gm = "https://gmail.googleapis.com/gmail/v1/users/me/messages"
    me = _call("GET", "https://gmail.googleapis.com/gmail/v1/users/me/profile", token)["emailAddress"]
    now = datetime.now(ZoneInfo(TZ))
    threads = "https://gmail.googleapis.com/gmail/v1/users/me/threads"
    for e in EMAILS:
        if e.get("fresh"):
            q = quote(f'subject:"{e["subject"]}"')
            for t in _call("GET", f"{threads}?q={q}", token).get("threads", []):
                _call("POST", f"{threads}/{t['id']}/trash", token)
                print("earlier copy to Trash:", e["subject"])
            mid = f"<{e['id']}-{int(time.time())}@tutorial.northwind.example>"
        else:
            mid = f"<{e['id']}@tutorial.northwind.example>"
            found = _call("GET", f"{gm}?q={quote('rfc822msgid:' + mid)}", token)
            if found.get("messages"):
                print("email already there:", e["subject"])
                continue
        m = EmailMessage()
        m["From"] = e["from"]
        m["To"] = f"Maya Novak <{me}>"
        m["Subject"] = e["subject"]
        m["Date"] = format_datetime(now - timedelta(hours=e["hours_ago"]))
        m["Message-ID"] = mid
        m.set_content(e["body"])
        raw = base64.urlsafe_b64encode(m.as_bytes()).decode()
        _call("POST", f"{gm}?internalDateSource=dateHeader", token,
              {"raw": raw, "labelIds": ["INBOX", "UNREAD"]})
        print("email added:", e["subject"])


def seed_calendar(token: str) -> None:
    cal = "https://www.googleapis.com/calendar/v3/calendars/primary"
    tz = _call("GET", cal, token).get("timeZone") or "UTC"
    today = datetime.now(ZoneInfo(tz)).date()
    thursday = today + timedelta(days=(3 - today.weekday()) % 7 or 7)
    wanted: set[str] = set()
    for base_id, day, hhmm, minutes, title, desc in EVENTS:
        date = today if day == "today" else thursday
        event_id = base_id + date.strftime("%Y%m%d")
        wanted.add(event_id)
        h, m = map(int, hhmm.split(":"))
        start = datetime(date.year, date.month, date.day, h, m, tzinfo=ZoneInfo(tz))
        body = {
            "id": event_id, "summary": title, "description": desc, "status": "confirmed",
            "start": {"dateTime": start.isoformat(), "timeZone": tz},
            "end": {"dateTime": (start + timedelta(minutes=minutes)).isoformat(), "timeZone": tz},
        }
        try:
            _call("POST", f"{cal}/events", token, body)
            print("event added:", date, hhmm, title)
        except HTTPError as exc:
            if exc.code != 409:
                raise
            # There already, or removed by an earlier run (an id is never free again).
            _call("PUT", f"{cal}/events/{event_id}", token, body)
            print("event set:", date, hhmm, title)
    # A take before may have left events this list no longer has.
    lo = datetime(today.year, today.month, today.day, tzinfo=ZoneInfo(tz))
    q = urlencode({"timeMin": lo.isoformat(), "timeMax": (lo + timedelta(days=9)).isoformat(),
                   "singleEvents": "true", "maxResults": 100})
    for ev in _call("GET", f"{cal}/events?{q}", token).get("items", []):
        if ev["id"].startswith("tutorial") and ev["id"] not in wanted:
            _call("DELETE", f"{cal}/events/{ev['id']}", token)
            print("stale event removed:", ev.get("summary"))


def tidy_mail(token: str) -> None:
    gm = "https://gmail.googleapis.com/gmail/v1/users/me"
    replies = {"re: " + e["subject"].lower() for e in EMAILS}
    for d in _call("GET", f"{gm}/drafts", token).get("drafts", []):
        msg = _call("GET", f"{gm}/messages/{d['message']['id']}?format=metadata&metadataHeaders=Subject", token)
        subject = next((h["value"] for h in msg["payload"]["headers"] if h["name"] == "Subject"), "")
        if subject.lower() in replies:
            _call("POST", f"{gm}/messages/{d['message']['id']}/trash", token)
            print("draft from an earlier take to Trash:", subject)
    for sender in GOOGLE_SENDERS:
        q = quote(f"in:inbox from:{sender}")
        for x in _call("GET", f"{gm}/messages?q={q}", token).get("messages", []):
            _call("POST", f"{gm}/messages/{x['id']}/modify", token, {"removeLabelIds": ["INBOX"]})
            print("Google's own email archived")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    email = sys.argv[3] if len(sys.argv) > 3 else "maya@northwind.example.com"
    token = access_token(sys.argv[1], sys.argv[2], email)
    seed_mail(token)
    tidy_mail(token)
    seed_calendar(token)


if __name__ == "__main__":
    main()
