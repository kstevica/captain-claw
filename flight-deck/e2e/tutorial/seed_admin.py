"""The admin video's deck: Northwind's other members and a month of their history.

    uv run python seed_admin.py <deck url> <fd-data/flight-deck.db>

Run by run.sh with ADMIN_SEED=1, after the admin (Lena Park) and Maya exist.
What the deck's API can make goes through it:
- the members, with their plans, kiosk and Crew;
- the invitations;
- the waitlist applications;
- a Telegram request.

A new deck can't have a past, so the rest is written straight into this
throwaway deck's database:
- 30 days of messages and tokens per member (daily_usage, usage_spend);
- the cost ledger behind Model spend;
- last sign-ins;
- the admin's contact notes;
- one invitation's expiry.

Every name and address is fictional, and the passwords are this deck's fixtures.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta

PASSWORD = "northwind-demo-2026"  # the deck's fixture (run.sh)
ADMIN = "lena@northwind.example.com"

# name, email, plan, kiosk, profile, temporary password, Crew
# profiles: daily (types most days), steady (a few days a week), quiet (stopped
# 12 days ago), new (never typed), limit (at today's limit), near (close to it)
MEMBERS = [
    ("Jonas Berg", "jonas@northwind.example.com", "premium", True, "daily", False, True),
    ("Sofie Lund", "sofie@northwind.example.com", "free", True, "near", False, False),
    ("Ahmed Karimi", "ahmed@northwind.example.com", "premium", True, "quiet", False, False),
    ("Ingrid Holm", "ingrid@northwind.example.com", "free", True, "new", True, False),
    ("Tomás Ruiz", "tomas@northwind.example.com", "free", True, "limit", False, False),
    ("Elif Demir", "elif@northwind.example.com", "premium", False, "steady", False, False),
    ("Noor Haddad", "noor@northwind.example.com", "free", True, "new", False, False),
]
INVITES = [  # name, email, expired
    ("Mikkel Sørensen", "mikkel@northwind.example.com", False),
    ("Hanna Vik", "hanna@northwind.example.com", True),
]
WAITLIST = [  # name, email, referrer
    ("Freja Nielsen", "freja@lindqvist-logistics.example", ("Maya Novak", "maya@northwind.example.com")),
    ("Lars Petersen", "lars.petersen@example.org", ("Jonas Berg", "jonas@northwind.example.com")),
]
MODEL = "claude-sonnet-5-5"


def call(base: str, method: str, path: str, body: dict | None = None, token: str = "") -> dict:
    req = urllib.request.Request(base + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{method} {path}: {exc.code} {exc.read()[:200].decode(errors='replace')}") from None
    return json.loads(raw) if raw else {}


def login(base: str, email: str) -> str:
    return call(base, "POST", "/fd/auth/login", {"email": email, "password": PASSWORD})["access_token"]


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def messages_on(profile: str, days_ago: int, rnd: random.Random) -> int:
    """How many messages a member of this profile typed that day (0 = none)."""
    weekend = (datetime.now(UTC) - timedelta(days=days_ago)).weekday() >= 5
    if profile == "new":
        return 0
    if profile == "quiet":
        return 0 if days_ago < 12 or weekend else rnd.randint(2, 9)
    if profile == "steady":
        return 0 if weekend or rnd.random() < 0.45 else rnd.randint(2, 8)
    if profile == "limit" and days_ago == 0:
        return 30
    if profile == "near" and days_ago == 0:
        return 27
    if weekend:
        return 0 if rnd.random() < 0.7 else rnd.randint(1, 4)
    return rnd.randint(4, 18) if profile == "daily" else rnd.randint(3, 14)


def main() -> None:
    base, db_path = sys.argv[1].rstrip("/"), sys.argv[2]
    rnd = random.Random(2026)
    admin = login(base, ADMIN)
    users = {u["email"]: u for u in call(base, "GET", "/fd/admin/users?limit=1000", token=admin)["users"]}

    # ── Members (API) ──
    for name, email, plan, kiosk, _profile, temporary, crew in MEMBERS:
        if email not in users:
            made = call(base, "POST", "/fd/admin/users", {
                "email": email, "password": PASSWORD, "display_name": name, "role": "user",
                "kiosk": kiosk, "must_change_password": temporary}, token=admin)
            users[email] = made.get("user", made)
        uid = users[email]["id"]
        patch: dict = {"plan": plan, "kiosk": kiosk}
        if crew:
            patch["crew"] = {"approved": True, "harnesses": ["claude"], "max_parallel": 2, "terminal": False}
        call(base, "PUT", f"/fd/admin/users/{uid}", patch, token=admin)
    print(f"members: {len(MEMBERS)} (+ Maya)")

    # ── Invitations (API; one expires below) ──
    have = {i["email"] for i in call(base, "GET", "/fd/admin/invites?status=all", token=admin).get("invites", [])}
    for name, email, _expired in INVITES:
        if email not in have:
            call(base, "POST", "/fd/admin/invites", {
                "email": email, "display_name": name, "role": "user", "kiosk": True,
                "note": "", "send_via": "link"}, token=admin)
    print(f"invitations: {len(INVITES)}")

    # ── Waitlist applications (the public sign-up page's API) ──
    for name, email, (ref_name, ref_email) in WAITLIST:
        try:
            call(base, "POST", "/fd/auth/waitlist", {
                "email": email, "password": PASSWORD, "display_name": name,
                "referrer_name": ref_name, "referrer_email": ref_email})
        except RuntimeError as exc:
            if "409" not in str(exc):
                raise
    print(f"waitlist: {len(WAITLIST)}")

    db = sqlite3.connect(db_path)
    now = datetime.now(UTC)

    # ── A month of history (this throwaway deck's database) ──
    everyone = [("Maya Novak", "maya@northwind.example.com", "premium", True, "daily", False, False), *MEMBERS]
    for _name, email, _plan, _kiosk, profile, _temp, _crew in everyone:
        uid = users[email]["id"]
        typed_days = 0
        for days_ago in range(30, -1, -1):
            day = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d")
            msgs = messages_on(profile, days_ago, rnd)
            if not msgs:
                continue
            typed_days += 1
            tokens = msgs * rnd.randint(9000, 16000)
            db.execute(
                "INSERT INTO daily_usage (user_id, day, messages, tokens, updated_at) VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(user_id, day) DO UPDATE SET messages = excluded.messages, tokens = excluded.tokens",
                (uid, day, msgs, tokens, iso(now)))
            fresh = int(tokens * 0.35)
            db.execute(
                "INSERT INTO usage_spend (user_id, day, model, byok, input_tokens, output_tokens,"
                " cache_write_tokens, cache_read_tokens, calls, updated_at) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(user_id, day, model, byok) DO UPDATE SET input_tokens = excluded.input_tokens,"
                " output_tokens = excluded.output_tokens, cache_read_tokens = excluded.cache_read_tokens",
                (uid, day, MODEL, fresh, int(tokens * 0.08), int(tokens * 0.05), int(tokens * 0.52),
                 msgs * 3, iso(now)))
        if typed_days:
            last = now - timedelta(days=12 if profile == "quiet" else 0, hours=rnd.randint(1, 6))
            db.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (iso(last), uid))
        # Joined before their month of history (Activity's Details shows both).
        joined = now - timedelta(days=9 if profile == "new" else rnd.randint(40, 50), hours=rnd.randint(0, 8))
        db.execute("UPDATE users SET created_at = ? WHERE id = ?", (iso(joined), uid))
        # Model spend: the kinds of run the deck prices (Bat, Crew, Basna).
        for _ in range(rnd.randint(2, 6) if typed_days else 0):
            kind = rnd.choice(["bat", "code", "basna"])
            at = now - timedelta(days=rnd.randint(0, 28), hours=rnd.randint(0, 20))
            db.execute(
                "INSERT INTO cost_ledger (id, owner_user_id, owner_type, owner_ref, run_kind, run_id, usage, usd,"
                " elapsed_seconds, at) VALUES (?, ?, 'user', '', ?, ?, '{}', ?, ?, ?)",
                (uuid.uuid4().hex, uid, kind, uuid.uuid4().hex[:12], round(rnd.uniform(0.08, 2.4), 4),
                 rnd.randint(40, 900), iso(at)))
    db.execute("UPDATE users SET created_at = ? WHERE id = ?", (iso(now - timedelta(days=60)), users[ADMIN]["id"]))
    print("history: 30 days")

    # ── The admin's contact notes ──
    lena = users[ADMIN]["id"]
    for email, kind, channel, subject, note, days_ago in [
        ("ahmed@northwind.example.com", "noted", "Phone call", "", "Asked how the proposal work is going", 9),
        ("jonas@northwind.example.com", "feedback", "google", "How is Captain working for you?", "", 5),
    ]:
        db.execute(
            "INSERT OR IGNORE INTO user_contacts (id, user_id, admin_id, kind, channel, subject, note, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (f"seed-{email.split('@')[0]}-{kind}", users[email]["id"], lena, kind, channel, subject, note,
             iso(now - timedelta(days=days_ago))))

    # ── One invitation has run out ──
    for _name, email, expired in INVITES:
        if expired:
            db.execute("UPDATE invites SET expires_at = ?, created_at = ? WHERE email = ? AND status = 'pending'",
                       (iso(now - timedelta(days=2)), iso(now - timedelta(days=9)), email))
    db.commit()

    # ── A Telegram request waiting for the admin (auto-approve off first) ──
    row = db.execute("SELECT value FROM system_settings WHERE key = 'fd:telegram-shared'").fetchone()
    if row:
        cfg = json.loads(row[0])
        cfg["auto_approve"] = False
        db.execute("UPDATE system_settings SET value = ? WHERE key = 'fd:telegram-shared'", (json.dumps(cfg),))
        db.commit()
        try:
            maya = login(base, "maya@northwind.example.com")
            call(base, "POST", "/fd/telegram-shared/request", {"agent_slug": "inbox-assistant"}, token=maya)
            print("telegram: Maya asked for the team bot")
        except RuntimeError as exc:
            print("telegram: no request:", exc)
    db.close()


if __name__ == "__main__":
    main()
