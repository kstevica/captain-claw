"""Move the admin deck's seeded month forward, so its last day is today.

    python3 shift_history.py <fd-data/flight-deck.db>

seed_admin.py writes 30 days of history ending on the day it runs. Filmed on a
later day, Usage & limits says nobody used the deck today, and Activity's
"this week" slips. This moves every seeded date forward by the days since then
(the newest day in daily_usage): usage, spend, the cost ledger, sign-ins, the
admin's contact notes and the invitations. Nothing is moved past now.
Safe to run while the deck is up; run it again on any later day.
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import date, datetime, timezone


def main() -> None:
    db = sqlite3.connect(sys.argv[1])
    newest = db.execute("SELECT max(day) FROM daily_usage").fetchone()[0]
    if not newest:
        sys.exit("no seeded usage")
    days = (datetime.now(timezone.utc).date() - date.fromisoformat(newest)).days
    if days <= 0:
        print("history already ends today")
        return
    shift = f"+{days} days"
    # Days are part of the key: park them under a prefix first, so no row lands on another's day.
    for table in ("daily_usage", "usage_spend"):
        db.execute(f"UPDATE {table} SET day = 'x' || day")
        db.execute(f"UPDATE {table} SET day = date(substr(day, 2), ?)", (shift,))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    moved = "strftime('%Y-%m-%dT%H:%M:%fZ', {col}, ?)"
    db.execute(f"UPDATE cost_ledger SET at = min({moved.format(col='at')}, ?)", (shift, now))
    # A sign-in that would land in the future stays where it was: yesterday evening reads true.
    db.execute(f"UPDATE users SET last_login_at = {moved.format(col='last_login_at')}"
               f" WHERE last_login_at != '' AND last_login_at < date('now') AND {moved.format(col='last_login_at')} <= ?",
               (shift, shift, now))
    db.execute(f"UPDATE user_contacts SET created_at = {moved.format(col='created_at')} WHERE created_at != ''", (shift,))
    db.execute(f"UPDATE invites SET created_at = {moved.format(col='created_at')},"
               f" expires_at = {moved.format(col='expires_at')} WHERE status = 'pending' AND expires_at != ''", (shift, shift))
    db.commit()
    print(f"history moved forward {days} day{'' if days == 1 else 's'}: it ends today")


if __name__ == "__main__":
    main()
