"""One Flight Deck per shared folder.

Without ``FD_DATA_DIR`` a deck keeps its scheduled tasks, Course, events,
reflection and First Mate stores in ``~/.captain-claw`` and its keys in
``~/.captain-claw-fd``: folders every deck run by the same account shares.
Two decks there run each other's scheduled tasks (and fail them: the other
deck's agents aren't theirs to start) and ask each other's users about their
goals. So the first deck to start claims the folder, and a second one refuses
to start until it has an ``FD_DATA_DIR`` of its own (:func:`claim`).

Decks with their own ``FD_DATA_DIR`` never touch the claim. Behind it, the
loops that act for a user check that the user is on this deck
(:func:`user_on_this_deck`), for decks that still share a folder anyway.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

CLAIM_NAME = "flight-deck.claim"


class DeckClash(RuntimeError):
    """Another live deck already keeps its stores in this account's shared folder."""


def shared_home() -> Path | None:
    """``~/.captain-claw`` when this deck's stores land there (no ``FD_DATA_DIR``); else None."""
    if os.environ.get("FD_DATA_DIR", "").strip():
        return None
    return Path("~/.captain-claw").expanduser()


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _alive(pid: Any) -> bool:
    from captain_claw.flight_deck.proc_compat import pid_alive

    try:
        return pid_alive(int(pid))
    except (TypeError, ValueError):
        return False


def clash_message(holder: dict[str, Any], data_dir: Path) -> str:
    return (
        f"Another Flight Deck (process {holder.get('pid')}, port {holder.get('port') or '?'}, "
        f"data in {holder.get('data_dir') or '?'}) already keeps its scheduled tasks, Course "
        "and keys in ~/.captain-claw on this account. Two decks there run each other's "
        "scheduled tasks. Give this deck a folder of its own: add "
        f"FD_DATA_DIR={data_dir} to its .env. If this deck has access codes or other "
        f"sealed data already, copy ~/.captain-claw-fd/data_key into {data_dir} first. "
        "Then start it again.")


def claim(data_dir: Path, port: str | int = "") -> Path | None:
    """Claim the shared folder for this deck, or raise :class:`DeckClash` when
    another live deck with other data holds it. None when this deck has its
    own ``FD_DATA_DIR`` (nothing shared to claim). A claim by this process (an
    update restarts in place, same pid) or by a deck in this same data folder
    (a restart) is taken over."""
    home = shared_home()
    if home is None:
        return None
    data_dir = Path(data_dir).resolve()
    path = home / CLAIM_NAME
    holder = _read(path)
    if (holder and str(holder.get("data_dir") or "") != str(data_dir)
            and holder.get("pid") != os.getpid() and _alive(holder.get("pid"))):
        raise DeckClash(clash_message(holder, data_dir))
    home.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{CLAIM_NAME}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"pid": os.getpid(), "data_dir": str(data_dir),
                               "port": str(port or ""), "since": int(time.time())}),
                   encoding="utf-8")
    os.replace(tmp, path)
    return path


def release(path: Path | None) -> None:
    """Drop this process's claim (at shutdown). Never raises."""
    if path is None:
        return
    try:
        if _read(path).get("pid") == os.getpid():
            path.unlink(missing_ok=True)
    except OSError:
        pass


# ── Behind the claim: act only for users on this deck ─────────────────────

_noted: set[str] = set()


async def user_on_this_deck(user_id: str, *, what: str = "", db: Any = None) -> bool:
    """Whether ``user_id`` is an account on this deck. True on a deck without
    sign-in, for the deck's own work (no user, or its local user) and when it
    can't be checked.
    ``what`` names the work for a single log line about a stranger."""
    from captain_claw.flight_deck.auth import _LOCAL_USER, _fd_auth_enabled

    uid = str(user_id or "").strip()
    if not uid or not _fd_auth_enabled() or uid == str(_LOCAL_USER["id"]):
        return True
    try:
        if db is None:
            from captain_claw.flight_deck.auth import get_db

            db = get_db()
        if await db.get_user_by_id(uid) is not None:
            return True
    except Exception:  # noqa: BLE001 — unsure: act as before
        return True
    if what and what not in _noted:
        _noted.add(what)
        log.warning("Skipped work for a user who isn't on this deck: another deck shares "
                    "its stores (set FD_DATA_DIR on each deck)", work=what)
    return False
