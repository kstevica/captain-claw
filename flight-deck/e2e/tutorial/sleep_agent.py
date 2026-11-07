"""Put one demo agent to sleep, the way the deck's idle controller does
(agent_idle._sleep_process): mark it asleep in the registry first, then stop
its process, then clear its pid. For a scene that opens on an asleep agent
without making every agent on the deck sleep after a short idle time.

    python sleep_agent.py RUN_DIR SLUG
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

run, slug = sys.argv[1], sys.argv[2]
path = os.path.join(run, "fd-data", ".processes.json")


def load() -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(reg: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)
    os.replace(tmp, path)


def agent_pid() -> int | None:
    """The agent's process, found by its working folder (its command line doesn't say)."""
    folder = os.path.join(run, "fd-data", slug)
    out = subprocess.run(["pgrep", "-f", "captain-claw-web"], capture_output=True, text=True).stdout.split()
    for pid in out:
        cwd = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
        if any(line[1:] == folder for line in cwd.splitlines() if line.startswith("n")):
            return int(pid)
    return None


reg = load()
entry = reg.get(slug)
if not entry:
    sys.exit(f"no agent {slug}")
entry["asleep"] = True
entry["asleep_at"] = time.time()
save(reg)
pid = entry.get("pid") or agent_pid()
if pid:
    try:
        os.kill(int(pid), signal.SIGTERM)
        for _ in range(50):
            os.kill(int(pid), 0)
            time.sleep(0.1)
    except ProcessLookupError:
        pass
reg = load()
if reg.get(slug, {}).get("asleep"):
    reg[slug]["pid"] = None
    save(reg)
print(f"{slug} asleep")
