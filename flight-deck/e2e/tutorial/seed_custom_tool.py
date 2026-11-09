"""Jonas's custom tool, offered to everybody and waiting for the admin (Chapter 15).

    uv run python seed_custom_tool.py <deck url> <fd-data folder>

A custom tool is code Crew's coding agents write. A take can't wait for a
build, so this does off camera what Crew would: Jonas makes the tool (the
deck's starter), its code is put in the tool's repository as a commit, the
deck publishes it (installs, tests, runs the example, makes it live), and Jonas
offers it to everybody. With "Approve tools shared with everybody" on, it then
waits on Custom tools → Approvals, and the admin's bell says so.

Custom tools are switched on for this and back off after, so the chapter can
turn them on on camera; the offer keeps waiting. Run again, it offers the tool
again (a take approves it). The passwords are this deck's fixtures.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PASSWORD = "northwind-demo-2026"
SLUG = "working-days-left"
TITLE = "Working days left"
DESCRIPTION = "How many working days (Monday to Friday) are left until a tender deadline."

MANIFEST = {
    "name": SLUG, "title": TITLE, "description": DESCRIPTION, "runtime": "python", "entry": "main.py",
    "test": ["-m", "unittest", "discover", "-s", "tests"],
    "input": {"type": "object", "properties": {
        "deadline": {"type": "string", "description": "The deadline, YYYY-MM-DD"},
        "from": {"type": "string", "description": "Count from this day (YYYY-MM-DD); today if left out"}},
        "required": ["deadline"]},
    "output": {"type": "object", "properties": {"working_days": {"type": "integer"}}, "required": ["working_days"]},
    "examples": [{"input": {"deadline": "2026-12-04", "from": "2026-11-09"}, "expect": {"working_days": 19}}],
    "secrets": [], "network": False, "timeout_s": 30, "memory_mb": 256,
}
MAIN = '''"""Working days left: how many weekdays are left until a tender deadline.

Reads one JSON object on stdin ({"deadline": "YYYY-MM-DD", "from": "YYYY-MM-DD"})
and prints {"working_days": n}: the weekdays after "from" up to and including
the deadline. Public holidays aren't counted out.
"""

import json
import sys
from datetime import date, timedelta


def run(data: dict) -> dict:
    deadline = date.fromisoformat(data["deadline"])
    day = date.fromisoformat(data["from"]) if data.get("from") else date.today()
    count = 0
    while day < deadline:
        day += timedelta(days=1)
        if day.weekday() < 5:
            count += 1
    return {"working_days": count}


def main() -> None:
    json.dump(run(json.load(sys.stdin)), sys.stdout)


if __name__ == "__main__":
    main()
'''
TEST = '''import unittest

from main import run


class WorkingDaysTest(unittest.TestCase):
    def test_a_month_of_weekdays(self):
        self.assertEqual(run({"deadline": "2026-12-04", "from": "2026-11-09"}), {"working_days": 19})

    def test_a_weekend_counts_nothing(self):
        self.assertEqual(run({"deadline": "2026-11-15", "from": "2026-11-13"}), {"working_days": 0})

    def test_a_deadline_already_gone(self):
        self.assertEqual(run({"deadline": "2026-11-01", "from": "2026-11-09"}), {"working_days": 0})


if __name__ == "__main__":
    unittest.main()
'''


def call(base: str, method: str, path: str, body: dict | None = None, token: str = "") -> dict:
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{method} {path}: HTTP {exc.code} {exc.read()[:300]!r}") from None
    return json.loads(raw) if raw else {}


def login(base: str, email: str) -> str:
    return call(base, "POST", "/fd/auth/login", {"email": email, "password": PASSWORD})["access_token"]


def main() -> None:
    base, data_dir = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    admin = login(base, "lena@northwind.example.com")
    jonas = login(base, "jonas@northwind.example.com")
    jonas_id = call(base, "GET", "/fd/auth/me", token=jonas).get("id") or call(base, "GET", "/fd/auth/me", token=jonas)["user"]["id"]
    call(base, "PUT", "/fd/admin/config", {"external_tools_enabled": True, "external_tools_everybody_approval": True}, admin)
    try:
        have = {t["slug"] for t in call(base, "GET", "/fd/external-tools", token=jonas)["tools"]}
        if SLUG not in have:
            call(base, "POST", "/fd/external-tools", {"slug": SLUG, "title": TITLE, "description": DESCRIPTION}, jonas)
            repo = data_dir / "external_tools" / jonas_id / SLUG / "repo"
            (repo / "tool.json").write_text(json.dumps(MANIFEST, indent=2) + "\n")
            (repo / "main.py").write_text(MAIN)
            (repo / "tests").mkdir(exist_ok=True)
            for old in (repo / "tests").glob("test_*.py"):
                old.unlink()
            (repo / "tests" / "test_main.py").write_text(TEST)
            git = ["git", "-C", str(repo), "-c", "user.name=Crew", "-c", "user.email=crew@northwind.example.com"]
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "--quiet", "-m", "Count working days to a deadline"], check=True)
            call(base, "POST", f"/fd/external-tools/{SLUG}/publish", {}, jonas)
            for _ in range(300):
                state = call(base, "GET", f"/fd/external-tools/{SLUG}/publish", token=jonas)["publish"] or {}
                if state.get("state") != "running":
                    break
                time.sleep(1)
            if state.get("state") != "passed":
                sys.exit(f"publish didn't pass: {state.get('error')} {state.get('steps')}")
            print("tool published:", SLUG)
        call(base, "PUT", f"/fd/external-tools/{SLUG}/everybody", {"on": True}, jonas)
        print("offered to everybody, waiting for the admin")
    finally:
        call(base, "PUT", "/fd/admin/config", {"external_tools_enabled": False}, admin)


if __name__ == "__main__":
    main()
