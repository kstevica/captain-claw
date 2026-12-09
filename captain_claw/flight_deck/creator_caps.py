"""Deck-wide caps for creators who aren't admins: what all of them together
may spend or hold on the deck, on top of each one's plan.

* ``creators_own_tokens_per_day`` — the AI tokens creators spend on their own
  agents a UTC day, all together, on the deck's keys (``daily_usage``). Once
  reached, creators' own messages and scheduled runs wait for midnight UTC
  (usage_quota ``blocked = "deck"``). Their public pages keep answering
  visitors: those spend from the visitor pots and the deck breaker.
* ``creators_training_tokens_per_day`` — what teaching creators' agents spends
  a day, all together (``training_usage``). Once reached, training waits.
* ``creators_max_agents`` — the agents creators may have on the deck, all
  together. A creator can't start a new one while the deck holds that many.

Set by an admin under Console → Settings → Creators; 0 means no cap. Admins
are never held to them and their use doesn't count; neither does what runs on
a creator's own keys (it costs the deck nothing). Under creators mode
"selected" only the people an admin marked are creators; under "off" nobody
is, and the caps don't apply.
"""

from __future__ import annotations

from collections.abc import Iterable

from fastapi import HTTPException, status

from captain_claw.logging import get_logger

log = get_logger(__name__)

OWN_TOKENS = "creators_own_tokens_per_day"
TRAINING_TOKENS = "creators_training_tokens_per_day"
MAX_AGENTS = "creators_max_agents"
KEYS = (OWN_TOKENS, TRAINING_TOKENS, MAX_AGENTS)


def limit(cfg: dict, key: str) -> int:
    try:
        return max(0, int(cfg.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def _everyone(cfg: dict) -> bool:
    return cfg.get("creators_mode") == "all"


def _on(cfg: dict) -> bool:
    return cfg.get("creators_mode") in ("all", "selected")


def covers(user: dict | None, cfg: dict) -> bool:
    """Whether the deck-wide caps hold ``user``: a creator who isn't an admin."""
    from captain_claw.flight_deck import creators

    return _on(cfg) and not creators.is_admin(user) and creators.is_creator(user, cfg)


async def _state(db, cfg: dict, key: str) -> dict:
    from captain_claw.flight_deck.usage_quota import resets_at, today

    cap = limit(cfg, key)
    used = 0
    if _on(cfg):
        if key == OWN_TOKENS:
            used = await db.creators_own_tokens(today(), everyone=_everyone(cfg))
        else:
            used = await db.creators_training_tokens(today(), everyone=_everyone(cfg))
    return {"limit": cap, "used": used, "tripped": bool(cap and used >= cap),
            "resets_at": resets_at().isoformat()}


async def own_tokens(db, cfg: dict | None = None) -> dict:
    """Creators' own tokens today against the deck's cap."""
    from captain_claw.flight_deck import creators

    return await _state(db, cfg if cfg is not None else await creators.deck_config(db), OWN_TOKENS)


async def training_tokens(db, cfg: dict | None = None) -> dict:
    """Creators' training tokens today against the deck's cap."""
    from captain_claw.flight_deck import creators

    return await _state(db, cfg if cfg is not None else await creators.deck_config(db), TRAINING_TOKENS)


async def _blocked(db, user: dict | None, key: str) -> dict | None:
    from captain_claw.flight_deck import creators

    cfg = await creators.deck_config(db)
    if not limit(cfg, key) or not covers(user, cfg):
        return None
    st = await _state(db, cfg, key)
    if not st["tripped"]:
        return None
    await _tell_admins_once(db, key, st)
    return st


async def own_block(db, user: dict | None) -> dict | None:
    """The deck cap's state when it stops ``user``'s own turns today, else None."""
    return await _blocked(db, user, OWN_TOKENS)


async def training_block(db, user: dict | None) -> dict | None:
    """The deck cap's state when it stops ``user``'s training today, else None."""
    return await _blocked(db, user, TRAINING_TOKENS)


# ── What creators are told ───────────────────────────────────────────────

OWN_TEXT = ("Creators on this deck have used all the AI the deck gives them for today, all of "
            "you together. Your agents pick up again at midnight UTC{when}. Your public pages "
            "keep answering their visitors.")
SHORT_OWN_TEXT = "The deck's daily AI for creators is used up. Back at midnight UTC{when}."
TRAINING_TEXT = ("Teaching agents has used what the deck gives all its creators for today, so "
                 "training waits until midnight UTC{when}. Chat and your public pages keep going.")
AGENTS_TEXT = ("This deck holds as many creators' agents as it takes right now ({cap}). Remove "
               "one of yours to make a new one, or ask an admin to make room.")


def _when(st: dict) -> str:
    from captain_claw.flight_deck.usage_quota import _until

    until = _until(str(st.get("resets_at") or ""))
    return f" (in {until})" if until else ""


def own_text(st: dict) -> str:
    return OWN_TEXT.format(when=_when(st))


def short_own_text(st: dict) -> str:
    return SHORT_OWN_TEXT.format(when=_when(st))


def training_text(st: dict) -> str:
    return TRAINING_TEXT.format(when=_when(st))


# ── Agents ───────────────────────────────────────────────────────────────


async def check_new_agent(user: dict | None) -> None:
    """Before an agent starts for ``user``: :func:`check_agents` against the
    deck's agents. Counts them (the registry, Docker) only while there's a
    cap; nothing on a deck without accounts."""
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck import creators

    db = fd_auth._db
    if db is None or not user or not fd_auth._fd_auth_enabled():
        return
    if not limit(await creators.deck_config(db), MAX_AGENTS):
        return
    await check_agents(db, user, deck_agent_owners())


async def check_agents(db, user: dict | None, owners: Iterable[str]) -> None:
    """403 (the creator's text) when ``user`` is a creator and the deck
    already holds ``creators_max_agents`` creators' agents; ``owners``: the
    owner of every agent on the deck, one per agent."""
    from captain_claw.flight_deck import creators

    cfg = await creators.deck_config(db)
    cap = limit(cfg, MAX_AGENTS)
    if not cap:
        return
    fresh = await creators._fresh(db, user) if user else user
    if not covers(fresh, cfg):
        return
    ids = await db.creator_ids(everyone=_everyone(cfg))
    count = sum(1 for owner in owners if owner and str(owner) in ids)
    if count >= cap:
        log.info("New agent refused: the deck holds its creators' agents", cap=cap)
        await _tell_admins_once(db, MAX_AGENTS, {"limit": cap, "used": count})
        raise HTTPException(status.HTTP_403_FORBIDDEN, AGENTS_TEXT.format(cap=cap))


async def agents_now(db, cfg: dict, owners: Iterable[str]) -> int:
    """How many of the deck's agents are creators' (for the Settings page)."""
    if not _on(cfg):
        return 0
    ids = await db.creator_ids(everyone=_everyone(cfg))
    return sum(1 for owner in owners if owner and str(owner) in ids)


def deck_agent_owners() -> list[str]:
    """The owner of every agent on the deck: process agents from the
    registry, containers from their label. Never raises."""
    owners: list[str] = []
    try:
        from captain_claw.flight_deck.server import _load_process_registry

        owners += [str(e.get("owner") or "") for e in _load_process_registry().values()
                   if isinstance(e, dict)]
    except Exception as exc:  # noqa: BLE001
        log.debug("Process agents not counted", error=type(exc).__name__)
    try:
        from captain_claw.flight_deck.server import OWNER_LABEL, _deck_containers, get_docker

        owners += [str((c.labels or {}).get(OWNER_LABEL, "") or "")
                   for c in _deck_containers(all=True, client=get_docker())]
    except Exception:  # noqa: BLE001 — no Docker on this host: no containers
        pass
    return owners


async def today_view(db, cfg: dict) -> dict:
    """What the Settings page shows beside the caps."""
    own = await _state(db, cfg, OWN_TOKENS)
    training = await _state(db, cfg, TRAINING_TOKENS)
    # Counting agents reads the registry and Docker: only while there's a cap.
    agents = await agents_now(db, cfg, deck_agent_owners()) if limit(cfg, MAX_AGENTS) else 0
    return {"creators_own_tokens_today": own["used"],
            "creators_training_tokens_today": training["used"],
            "creators_agents_now": agents}


# ── Admins hear about it ─────────────────────────────────────────────────

_TOLD: dict[str, str] = {}   # cap → the day admins were told

_ADMIN_TEXT = {
    OWN_TOKENS: ("Creators reached the deck's daily AI for their own agents",
                 "Creators who aren't admins used the {limit} AI tokens a day you gave them all "
                 "together (Settings → Creators). Their own chats and scheduled tasks wait until "
                 "midnight UTC; their public pages keep answering visitors. Raise the cap to let "
                 "them go on today."),
    TRAINING_TOKENS: ("Creators reached the deck's daily training",
                      "Teaching creators' agents used the {limit} AI tokens a day you gave it "
                      "(Settings → Creators). Training waits until midnight UTC. Raise the cap to "
                      "let it go on today."),
    MAX_AGENTS: ("Creators' agents reached the deck's cap",
                 "The deck holds {limit} creators' agents, the most you set (Settings → "
                 "Creators). Creators can't start new ones until some are removed or you raise "
                 "the cap."),
}


async def _tell_admins_once(db, key: str, st: dict) -> None:
    """A Needs-you item for every admin, once a day per cap. Never raises."""
    from captain_claw.flight_deck.usage_quota import _fmt_tokens, today

    day = today()
    if _TOLD.get(key) == day:
        return
    _TOLD[key] = day
    try:
        from captain_claw.flight_deck import line

        title, body = _ADMIN_TEXT[key]
        n = int(st.get("limit") or 0)
        body = body.format(limit=_fmt_tokens(n) if key != MAX_AGENTS else n)
        for admin_id in await db.list_admin_ids():
            await line.post_once(admin_id, "deck", title, body, ref_type=f"cap_{key}", ref_id=day,
                                 bell_type="warning", needs_you=True)
    except Exception as exc:  # noqa: BLE001
        log.debug("Creator cap notice not put on the Line", error=type(exc).__name__)
