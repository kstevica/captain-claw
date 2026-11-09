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

For the admin video's Chapter 10, the same account is Lena's mailbox (A7):

    uv run python google_demo.py <fd-data/flight-deck.db> <client.json> lena@northwind.example.com --activity

puts in two emails she "sent" to members and one reply (Gmail's import again:
nothing is sent), so Activity's Gmail bar has something to count, and archives
the bounce notices the deck's own emails to made-up addresses left.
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
# Bounce notices: the deck's update emails go to the admins' made-up addresses.
BOUNCE_SENDERS = ("mailer-daemon@googlemail.com",)

# Chapter 10 (--activity): Lena's mail with the members. "sent" ones go in with
# the SENT label, from the account; the others into the inbox, from the member.
ACTIVITY_EMAILS = [
    {
        "id": "templates-for-maya", "sent": True, "to": "Maya Novak <maya@northwind.example.com>",
        "subject": "Proposal templates for the team", "hours_ago": 74,
        "body": "Hi Maya,\n\nCould you share the proposal templates your Proposal Writer uses? "
                "I'd like the rest of the team to start from them.\n\nThanks,\nLena",
    },
    {
        "id": "bid-checker-elif", "sent": True, "to": "Elif Demir <elif@northwind.example.com>",
        "subject": "Trying the Bid Checker", "hours_ago": 150,
        "body": "Hi Elif,\n\nJonas's Bid Checker saved him a day on the Aarhus tender. Want me to "
                "set one up for you too?\n\nLena",
    },
    {
        "id": "bid-checker-elif-reply", "from": "Elif Demir <elif@northwind.example.com>",
        "subject": "Re: Trying the Bid Checker", "hours_ago": 128,
        "body": "Yes please! I have two tenders due in December.\n\nElif",
    },
]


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


def tidy_mail(token: str, *, drafts: bool = True) -> None:
    gm = "https://gmail.googleapis.com/gmail/v1/users/me"
    replies = {"re: " + e["subject"].lower() for e in EMAILS}
    # Chapter 17's drafts belong to its takes: --activity leaves them alone.
    for d in _call("GET", f"{gm}/drafts", token).get("drafts", []) if drafts else []:
        msg = _call("GET", f"{gm}/messages/{d['message']['id']}?format=metadata&metadataHeaders=Subject", token)
        subject = next((h["value"] for h in msg["payload"]["headers"] if h["name"] == "Subject"), "")
        if subject.lower() in replies:
            _call("POST", f"{gm}/messages/{d['message']['id']}/trash", token)
            print("draft from an earlier take to Trash:", subject)
    for sender in GOOGLE_SENDERS + BOUNCE_SENDERS:
        q = quote(f"in:inbox from:{sender}")
        for x in _call("GET", f"{gm}/messages?q={q}", token).get("messages", []):
            _call("POST", f"{gm}/messages/{x['id']}/modify", token, {"removeLabelIds": ["INBOX"]})
            print("bounce notice archived" if sender in BOUNCE_SENDERS else "Google's own email archived")


def seed_activity(token: str, db_path: str) -> None:
    """Chapter 10: Lena's mail with the members, by Gmail's import (nothing is sent)."""
    gm = "https://gmail.googleapis.com/gmail/v1/users/me/messages"
    me = _call("GET", "https://gmail.googleapis.com/gmail/v1/users/me/profile", token)["emailAddress"]
    now = datetime.now(ZoneInfo(TZ))
    emails = list(ACTIVITY_EMAILS)
    # The feedback request seed_admin.py recorded went out by Gmail, so it's in Sent too,
    # at the same moment: Activity then shows one email, the deck's.
    row = sqlite3.connect(db_path).execute(
        "SELECT c.created_at, c.subject, u.display_name, u.email FROM user_contacts c JOIN users u ON u.id = c.user_id"
        " WHERE c.id = 'seed-jonas-feedback'").fetchone()
    if row:
        at = datetime.fromisoformat(row[0].replace("Z", "+00:00"))
        emails.append({
            "id": "feedback-jonas", "sent": True, "to": f"{row[2]} <{row[3]}>", "subject": row[1],
            "hours_ago": (now - at).total_seconds() / 3600,
            "body": f"Hi {row[2].split()[0]},\n\nHow is Captain working for you? What helps, what gets in "
                    "the way, and what would you like it to do next? A line or two is plenty.\n\nLena",
        })
    for e in emails:
        mid = f"<{e['id']}@tutorial.northwind.example>"
        if _call("GET", f"{gm}?q={quote('rfc822msgid:' + mid)}", token).get("messages"):
            print("email already there:", e["subject"])
            continue
        m = EmailMessage()
        m["From"] = f"Lena Park <{me}>" if e.get("sent") else e["from"]
        m["To"] = e["to"] if e.get("sent") else f"Lena Park <{me}>"
        m["Subject"] = e["subject"]
        m["Date"] = format_datetime(now - timedelta(hours=e["hours_ago"]))
        m["Message-ID"] = mid
        m.set_content(e["body"])
        raw = base64.urlsafe_b64encode(m.as_bytes()).decode()
        _call("POST", f"{gm}?internalDateSource=dateHeader", token,
              {"raw": raw, "labelIds": ["SENT"] if e.get("sent") else ["INBOX"]})
        print("email added:", e["subject"])


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    email = args[2] if len(args) > 2 else "maya@northwind.example.com"
    token = access_token(args[0], args[1], email)
    if "--activity" in sys.argv:
        seed_activity(token, args[0])
        tidy_mail(token, drafts=False)
        return
    seed_mail(token)
    tidy_mail(token)
    seed_calendar(token)


if __name__ == "__main__":
    main()
