"""Connecting a served user's accounts (P5 of docs/serving-closed-agents-plan.md, §6.4).

A served user never signs in to the deck, so its Connections page and connect
tickets aren't theirs. Their external system asks for a connect link instead,
and the user opens it in their own browser:

  POST /link/users/<id>/connect {"account": "google|microsoft|imap|disconnect"}
        the system, with its link key → {"user", "account", "url", "expires_at"}
  GET  /link/connect/<token>     a Captain page: what is being connected, for
                                 whom, and one button. Opening it spends nothing,
                                 so a chat app's link preview can't use it up.
  POST /link/connect/<token>     the button. It spends the link (single use) and
                                 ties the rest to this browser: Google and
                                 Microsoft go straight on to their consent screen
                                 (the state cookie there); an inbox form or the
                                 list of connected accounts gets a cookie of its own.
  GET  /link/connect             that form or list, in the browser holding the cookie
  POST /link/connect             what it sends: the inbox form (the password goes
                                 from the user's browser to the deck, sealed there,
                                 never through the external system), or one
                                 account off

A link lives 10 minutes unopened, and asking again for the same user and
account replaces it; the page it opens lives 15 minutes. Links are kept in
memory: a deck restart forgets them, and the system asks for a new one.

Two events go to the system, as its other link events do (agent_link_http.py:
on its socket, else its webhook, else /link/events):

  {"type": "connect_needed", "user", "account", "url", "expires_at", "text"}
        the user's agent tried a tool whose account isn't connected (its
        process asks: POST /fd/serving/connect-needed); at most one per user
        and account every 10 minutes, each with a fresh link
  {"type": "account", "user", "account", "connected": true|false, "text"}
        the user connected or disconnected an account

What is asked: the scopes the template's tools need (serving_deck.py,
``google_scopes`` / ``microsoft_scopes``), never beyond what the deck's app
allows — its scopes in the admin console's Connections. A link for an account
the template doesn't use, or beyond what the app allows, is refused (409).
"""

from __future__ import annotations

import hashlib
import html
import secrets
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel

from captain_claw.flight_deck import serving_deck
from captain_claw.logging import get_logger

log = get_logger(__name__)
router = APIRouter()

LINK_TTL_S = 600          # a connect link, unopened
PAGE_TTL_S = 900          # the form or list it opened, in that browser
NEEDED_EVERY_S = 600      # connect_needed: one per user and account this often
LINK_ACCOUNTS = (*serving_deck.ACCOUNTS, "disconnect")

_COOKIE = "fd_connect"
_COOKIE_PATH = "/link/connect"

_links: dict[str, dict[str, Any]] = {}   # sha256(token) → {user_id, account, link_id, ts}
_pages: dict[str, dict[str, Any]] = {}   # sha256(cookie) → {user_id, account, link_id, ts, form}
_needed: dict[tuple[str, str], float] = {}  # (user_id, account) → when the last connect_needed went


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _purge() -> None:
    now = time.time()
    for store, ttl in ((_links, LINK_TTL_S), (_pages, PAGE_TTL_S)):
        for k in [k for k, v in store.items() if now - float(v.get("ts") or 0) > ttl]:
            store.pop(k, None)
    for k in [k for k, at in _needed.items() if now - at > NEEDED_EVERY_S]:
        _needed.pop(k, None)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _db():
    from captain_claw.flight_deck.auth import get_db

    return get_db()


def _srv():
    from captain_claw.flight_deck import server

    return server


# ── Where links point ────────────────────────────────────────────────


def url_problem(base: str) -> str:
    """"" when connect links may point at *base*, else why not: https, or
    plain http only to this machine (a deck in development)."""
    try:
        parts = urlsplit(base)
    except ValueError:
        return "The deck's address isn't a web address."
    host = (parts.hostname or "").lower()
    if parts.scheme == "https" and host:
        return ""
    if parts.scheme == "http" and (host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")):
        return ""
    return ("Connect links need the deck's https address: set FD_PUBLIC_URL "
            "(the address Google and Microsoft send people back to).")


def _base_url(request: Request | None) -> str:
    """FD_PUBLIC_URL, else (for a request from the system) the address it used."""
    from captain_claw.flight_deck import google_oauth_routes as g

    public = g._public_url()
    if public or request is None:
        return public
    host = request.headers.get("host") or request.url.netloc
    return f"{g._browser_scheme(request)}://{host}"


# ── The user, their template, their link ─────────────────────────────


def _user_key(row: dict) -> str:
    return serving_deck.user_key(str(row["manager_id"]), str(row["agent"]), str(row["external_id"]))


def user_serving(row: dict) -> dict[str, Any]:
    """The ``serving`` section of the template the user's process runs (the
    agent's current one before it was ever started)."""
    srv = _srv()
    entry = srv._load_process_registry().get(serving_deck.slug_for(_user_key(row))) or {}
    folder = serving_deck.template_folder(srv.DATA_DIR, str(entry.get("template") or ""))
    if folder is None:
        found = serving_deck.current_template(srv.DATA_DIR, str(row["agent"]))
        folder = found[1] if found else None
    return serving_deck.template_serving(folder)


async def _user_link(row: dict, prefer: str = "") -> dict | None:
    """The link the user's system speaks on: *prefer* when it still serves
    them, else one their messages are on now, else the latest used."""
    from captain_claw.flight_deck import agent_link as al

    links = [ln for ln in await _db().list_agent_links(str(row["manager_id"]))
             if str(ln.get("agent_slug") or "") == str(row["agent"])]
    if not links:
        return None
    by_id = {str(ln["id"]): ln for ln in links}
    if prefer in by_id:
        return by_id[prefer]
    uid = str(row["user_id"])
    for ln in links:
        cid = al._channel_id(uid, str(ln["id"]))
        if cid in al._live or cid in al._headless or cid in al._turns or cid in al._queues:
            return ln
    return max(links, key=lambda ln: str(ln.get("last_used_at") or ""))


async def _scopes(account: str, serving: dict[str, Any]) -> list[str]:
    if account == "google":
        return serving_deck.google_scopes(serving)
    if account == "microsoft":
        return serving_deck.microsoft_scopes(serving)
    return []


async def unavailable(account: str, serving: dict[str, Any]) -> str:
    """"" when the user can connect *account* here, else why not."""
    from captain_claw.flight_deck import fd_crypto
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import microsoft_oauth_routes as ms

    if account == "disconnect":
        return ""
    label = serving_deck.ACCOUNT_LABELS[account]
    tools = serving_deck.template_tools(serving)
    if not serving_deck.account_tools(account, tools):
        return f"This agent doesn't use {label}: its template has no {label} tools."
    db = _db()
    if account == "imap":
        return "" if fd_crypto.available() else "This deck can't store passwords encrypted."
    if account == "google":
        app = await g._effective_oauth(db)
        identity: tuple[str, ...] | list[str] = serving_deck.GOOGLE_IDENTITY
    else:
        from captain_claw.microsoft_oauth import REQUIRED_SCOPES

        app = await ms._token_client(db)
        identity = REQUIRED_SCOPES
    if not app:
        return f"{label} isn't set up on this deck: an admin enters its app in the console's Connections."
    beyond = serving_deck.scopes_beyond(await _scopes(account, serving), app["scopes"], identity)
    if beyond:
        return (f"This deck's {label} app doesn't allow {', '.join(beyond)}, which the agent's template "
                f"asks for: an admin adds them in the console's Connections → {label}.")
    return ""


def mint(row: dict, account: str, link_id: str) -> tuple[str, float]:
    """A connect link's token for the user and *account* (one live link
    each: an earlier one dies), and when it expires."""
    _purge()
    uid = str(row["user_id"])
    for k in [k for k, v in _links.items() if v["user_id"] == uid and v["account"] == account]:
        _links.pop(k, None)
    token = secrets.token_urlsafe(32)
    now = time.time()
    _links[_hash(token)] = {"user_id": uid, "account": account, "link_id": link_id, "ts": now}
    return token, now + LINK_TTL_S


# ── Events to the system ─────────────────────────────────────────────


async def _event(link: dict, kind: str, body: dict) -> None:
    from captain_claw.flight_deck import agent_link_http

    event = await _db().add_link_event(str(link["id"]), kind, "", body)
    how = await agent_link_http.deliver(link, event)
    log.info("serving link event", link=link["id"], kind=kind, seq=event["seq"], delivered=how or "kept")


async def account_changed(user_id: str, account: str, *, connected: bool, link_id: str = "") -> bool:
    """When *user_id* is a served user, tell their system they connected (or
    disconnected) *account* — and True; False for anyone else."""
    if not serving_deck.active() or not user_id:
        return False
    row = await _db().get_serving_user_by_id(user_id)
    if row is None:
        return False
    link = await _user_link(row, link_id)
    if link is not None:
        label = serving_deck.ACCOUNT_LABELS.get(account, account)
        await _event(link, "account", {
            "text": f"{label} {'connected' if connected else 'disconnected'}.",
            "user": str(row["external_id"]), "account": account, "connected": connected,
        })
    return True


async def _connected(user_id: str, account: str) -> bool:
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import imap_routes
    from captain_claw.flight_deck import microsoft_oauth_routes as ms

    if account == "google":
        return await g.is_google_connected(user_id)
    if account == "microsoft":
        return await ms.is_microsoft_connected(user_id)
    return bool(await imap_routes._load(_db(), user_id))


# ── The system asks for a link ───────────────────────────────────────


class ConnectBody(BaseModel):
    account: Any = ""


@router.post("/link/users/{user}/connect")
async def connect_link(user: str, request: Request, body: ConnectBody = Body(default=ConnectBody())):
    from captain_claw.flight_deck import serving_routes

    link, manager, agent = await serving_routes._serving_link(request)
    row = await serving_routes._row(manager, agent, serving_routes._external(user))
    account = str(body.account or "").strip().lower()
    if account not in LINK_ACCOUNTS:
        raise HTTPException(400, f"account: one of {', '.join(LINK_ACCOUNTS)}")
    why = await unavailable(account, user_serving(row))
    base = _base_url(request)
    why = why or url_problem(base)
    if why:
        raise HTTPException(409, why)
    token, expires = mint(row, account, str(link["id"]))
    return {"user": str(row["external_id"]), "account": account,
            "url": f"{base}/link/connect/{token}", "expires_at": _iso(expires)}


# ── The user's process asks: connect_needed ──────────────────────────


class NeededBody(BaseModel):
    account: Any = ""


def _needed_text(label: str, where: str, sent: bool) -> str:
    if sent:
        return (f"The user hasn't connected their {label} account yet. A link to connect it has just been "
                f"sent to them in {where}. Tell them to open it there and connect, then ask again; don't "
                "retry before they say it's done, and don't reach the account any other way.")
    return (f"The user hasn't connected their {label} account yet, and a link was sent to them in {where} "
            "a few minutes ago. Tell them to open it there and connect, then ask again; don't retry "
            "before they say it's done.")


@router.post("/fd/serving/connect-needed")
async def connect_needed(request: Request, body: NeededBody = Body(default=NeededBody())):
    """A served user's process tried a tool whose account they haven't
    connected: their system gets a connect_needed event with a fresh link
    (at most one per account every 10 minutes), and the agent gets words to
    pass on (``text``)."""
    from captain_claw.flight_deck.agent_identity import require_agent_caller

    if not serving_deck.active():
        raise HTTPException(404, serving_deck.NOT_SERVING)
    caller = require_agent_caller(request, what="connecting accounts")
    row = await _db().get_serving_user_by_id(str(caller.owner or ""))
    if row is None or caller.slug != serving_deck.slug_for(_user_key(row)):
        raise HTTPException(403, "Only a served user's own process asks for their accounts")
    account = str(body.account or "").strip().lower()
    if account not in serving_deck.ACCOUNTS:
        raise HTTPException(400, f"account: one of {', '.join(serving_deck.ACCOUNTS)}")
    uid = str(row["user_id"])
    label = serving_deck.ACCOUNT_LABELS[account]
    if await _connected(uid, account):
        return {"sent": False, "text": f"The user's {label} account is connected now: try again."}
    link = await _user_link(row)
    why = await unavailable(account, user_serving(row))
    base = _base_url(None)
    why = why or ("" if link is not None else "No link serves this user.") or url_problem(base)
    if why:
        log.warning("A connect link couldn't be sent", account=account, why=why)
        return {"sent": False, "text": (
            f"The user hasn't connected their {label} account, and it can't be connected from here "
            "right now. Tell them so; don't retry, and don't reach the account any other way.")}
    where = str(link.get("name") or "").strip() or "the app they use"
    _purge()
    if (uid, account) in _needed:
        return {"sent": False, "text": _needed_text(label, where, sent=False)}
    _needed[(uid, account)] = time.time()
    token, expires = mint(row, account, str(link["id"]))
    name = await _display_name(uid)
    await _event(link, "connect_needed", {
        "text": f"{name or 'The user'} needs to connect their {label} account: show them the link.",
        "user": str(row["external_id"]), "account": account,
        "url": f"{base}/link/connect/{token}", "expires_at": _iso(expires),
    })
    return {"sent": True, "text": _needed_text(label, where, sent=True)}


async def _display_name(user_id: str) -> str:
    user = await _db().get_user_by_id(user_id)
    return str((user or {}).get("display_name") or "").strip()


# ── The pages ────────────────────────────────────────────────────────

_STYLE = """
body{background:#0d1117;color:#e6edf3;font-family:-apple-system,system-ui,sans-serif;margin:0;
display:flex;align-items:center;justify-content:center;min-height:100vh}
main{max-width:30rem;padding:2rem}
h1{font-size:1.4rem;font-weight:600;margin:0 0 1rem}
p,li{color:#c9d1d9;line-height:1.5}
.muted{color:#8b949e;font-size:.85rem}
.err{color:#f85149}.ok{color:#3fb950}
label{display:block;margin:.8rem 0 .2rem;font-size:.9rem}
input,select{width:100%;box-sizing:border-box;padding:.5rem;border-radius:6px;border:1px solid #30363d;
background:#161b22;color:#e6edf3;font-size:1rem}
button{margin-top:1.2rem;padding:.6rem 1.2rem;border:0;border-radius:6px;background:#238636;color:#fff;
font-size:1rem;cursor:pointer}
button.quiet{background:#30363d;margin-top:.4rem}
details{margin-top:1rem}summary{cursor:pointer;color:#8b949e}
ul.accounts{padding:0;list-style:none}ul.accounts li{display:flex;justify-content:space-between;
align-items:center;border-bottom:1px solid #30363d;padding:.5rem 0}
"""


def _page(title: str, body: str, *, status: int = 200) -> HTMLResponse:
    """A page with no scripts, never framed, cached or sent as a referrer."""
    doc = (f"<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
           f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
           f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head>"
           f"<body><main><h1>{html.escape(title)}</h1>{body}</main></body></html>")
    return HTMLResponse(doc, status_code=status, headers={
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; "
                                   "base-uri 'none'",
    })


def _gone() -> HTMLResponse:
    return _page("This link has expired", "<p>It was already used, or it is more than a few minutes old. "
                 "Go back to the app and ask for a new one.</p>", status=410)


def _scope_labels(account: str, scopes: list[str]) -> list[str]:
    if account == "google":
        from captain_claw.google_oauth import SCOPE_CATALOG
    else:
        from captain_claw.microsoft_oauth import SCOPE_CATALOG
    labels = {s["scope"]: s["label"] for s in SCOPE_CATALOG}
    skip = set(serving_deck.GOOGLE_IDENTITY) | {"offline_access", "User.Read"}
    return [labels.get(s, s) for s in scopes if s not in skip]


async def _whose(entry: dict) -> tuple[str, str]:
    """(the system's name, the user's name) a page names."""
    link = await _db().get_agent_link(str(entry.get("link_id") or ""))
    where = str((link or {}).get("name") or "").strip() or "your app"
    return where, await _display_name(str(entry["user_id"]))


@router.get("/link/connect/{token}")
async def landing(token: str, request: Request):
    """What the link connects, for whom, and one button (nothing spent yet)."""
    _purge()
    entry = _links.get(_hash(token))
    if entry is None:
        return _gone()
    where, name = await _whose(entry)
    account = entry["account"]
    h_where = html.escape(where)
    h_for = f" for <b>{html.escape(name)}</b>" if name else ""
    action = html.escape(f"/link/connect/{token}")
    if account == "disconnect":
        title, lead, button = ("Your connected accounts",
                               f"<p>See the accounts your assistant in <b>{h_where}</b>{h_for} uses, and "
                               "disconnect any of them.</p>", "Continue")
    else:
        label = serving_deck.ACCOUNT_LABELS[account]
        row = await _db().get_serving_user_by_id(entry["user_id"])
        scopes = await _scopes(account, user_serving(row)) if row else []
        what = "".join(f"<li>{html.escape(s)}</li>" for s in _scope_labels(account, scopes))
        lead = (f"<p>Your assistant in <b>{h_where}</b>{h_for} asks to use your {html.escape(label)} "
                "account" + (f":</p><ul>{what}</ul>" if what else ".</p>"))
        title = f"Connect your {label} account"
        button = {"google": "Continue to Google", "microsoft": "Continue to Microsoft"}.get(account, "Continue")
    body = (f"{lead}<p class=\"muted\">Only continue if you asked for this in {h_where} just now.</p>"
            f"<form method=\"post\" action=\"{action}\"><button type=\"submit\">{html.escape(button)}</button>"
            "</form>")
    return _page(title, body)


@router.post("/link/connect/{token}")
async def spend(token: str, request: Request) -> Response:
    """The button: the link is spent, and the rest is tied to this browser."""
    from captain_claw.flight_deck import google_oauth_routes as g

    _purge()
    entry = _links.pop(_hash(token), None)
    if entry is None:
        return _gone()
    row = await _db().get_serving_user_by_id(entry["user_id"])
    if row is None:
        return _gone()
    account = entry["account"]
    if account in ("google", "microsoft"):
        return await _to_provider(request, row, account)
    why = await unavailable(account, user_serving(row))
    if why:
        return _page("This account can't be connected here", f"<p>{html.escape(why)}</p>", status=409)
    sid = secrets.token_urlsafe(32)
    _pages[_hash(sid)] = {**entry, "ts": time.time(), "form": secrets.token_urlsafe(16)}
    resp = RedirectResponse("/link/connect", status_code=303)
    resp.set_cookie(_COOKIE, sid, max_age=PAGE_TTL_S, httponly=True, samesite="lax",
                    path=_COOKIE_PATH, secure=g._state_cookie_secure(request))
    return resp


async def _to_provider(request: Request, row: dict, account: str) -> Response:
    """On to Google's or Microsoft's consent screen, asking the template's scopes."""
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import microsoft_oauth_routes as ms

    serving = user_serving(row)
    why = await unavailable(account, serving)
    if why:
        return _page("This account can't be connected here", f"<p>{html.escape(why)}</p>", status=409)
    scopes = await _scopes(account, serving)
    uid = str(row["user_id"])
    label = await _display_name(uid) or "you"
    db = _db()
    if account == "google":
        app = await g._effective_oauth(db)
        return g.begin_login(request, owner=uid, client_id=app["client_id"], scopes=scopes, label=label)
    client = await ms._token_client(db)
    return ms.begin_login(request, owner=uid, client=client, scopes=scopes, label=label)


def _session(request: Request) -> dict | None:
    _purge()
    sid = request.cookies.get(_COOKIE, "")
    return _pages.get(_hash(sid)) if sid else None


@router.get("/link/connect")
async def session_page(request: Request):
    entry = _session(request)
    if entry is None:
        return _gone()
    if entry["account"] == "imap":
        return await _imap_page(entry)
    return await _accounts_page(entry)


# ── The inbox form ───────────────────────────────────────────────────

_IMAP_FIELDS = ("email", "imap_host", "imap_port", "imap_security", "smtp_host", "smtp_port",
                "smtp_security", "smtp_username")


def _field(name: str, label: str, values: dict, *, kind: str = "text") -> str:
    value = "" if kind == "password" else html.escape(str(values.get(name) or ""))
    return (f"<label for=\"{name}\">{html.escape(label)}</label>"
            f"<input id=\"{name}\" name=\"{name}\" type=\"{kind}\" value=\"{value}\" autocomplete=\"off\">")


def _security(name: str, label: str, values: dict) -> str:
    current = str(values.get(name) or "ssl")
    opts = "".join(f"<option value=\"{v}\"{' selected' if v == current else ''}>{t}</option>"
                   for v, t in (("ssl", "SSL/TLS"), ("starttls", "STARTTLS")))
    return f"<label for=\"{name}\">{html.escape(label)}</label><select id=\"{name}\" name=\"{name}\">{opts}</select>"


async def _imap_page(entry: dict, *, values: dict | None = None, error: str = "") -> HTMLResponse:
    values = values or {}
    where, name = await _whose(entry)
    h_for = f" for <b>{html.escape(name)}</b>" if name else ""
    note = f"<p class=\"err\">{html.escape(error)}</p>" if error else ""
    advanced = bool(error and values.get("imap_host"))
    body = (
        f"<p>Your assistant in <b>{html.escape(where)}</b>{h_for} will read and draft email in this inbox. "
        "Your password goes to Captain only, encrypted where it is kept.</p>"
        "<p class=\"muted\">Many providers want an app password here, made in your account's security "
        "settings.</p>"
        f"{note}<form method=\"post\" action=\"/link/connect\">"
        f"<input type=\"hidden\" name=\"form\" value=\"{html.escape(entry['form'])}\">"
        + _field("email", "Email address", values, kind="email")
        + _field("password", "Password", values, kind="password")
        + f"<details{' open' if advanced else ''}><summary>Server settings</summary>"
        "<p class=\"muted\">Leave them empty and Captain looks them up.</p>"
        + _field("imap_host", "IMAP server", values) + _field("imap_port", "IMAP port", values)
        + _security("imap_security", "IMAP security", values)
        + _field("smtp_host", "SMTP server (empty: no sending)", values) + _field("smtp_port", "SMTP port", values)
        + _security("smtp_security", "SMTP security", values)
        + _field("smtp_username", "SMTP user name (if not the email address)", values)
        + _field("smtp_password", "SMTP password (if different)", values, kind="password")
        + "</details><button type=\"submit\">Connect</button></form>"
    )
    return _page("Connect your inbox", body, status=400 if error else 200)


_FORM_MAX = 20_000  # bytes: far more than these pages ever send


async def _form(request: Request) -> dict[str, str] | None:
    """The posted form, or None when it is larger than any of these pages sends."""
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > _FORM_MAX:
            return None
    return {k: v[0] for k, v in parse_qs(raw.decode("utf-8", "replace"), keep_blank_values=True).items() if v}


def _form_ok(entry: dict | None, form: dict[str, str]) -> bool:
    return entry is not None and secrets.compare_digest(
        entry["form"].encode(), str(form.get("form") or "").encode())


@router.post("/link/connect")
async def session_submit(request: Request):
    """The inbox form, or a Disconnect button — whichever the page in this
    browser (its cookie) is for."""
    entry = _session(request)
    if entry is None:  # no page in this browser: the body isn't even read
        return _gone()
    form = await _form(request)
    if form is None:
        return _page("That was too much", "<p>Go back to the form and send it again.</p>", status=413)
    if not _form_ok(entry, form):
        return _gone()
    if entry["account"] == "imap":
        return await _imap_submit(request, entry, form)
    return await _disconnect_submit(entry, form)


async def public_host_problem(host: str, port: int) -> str:
    """"" when *host* is a public address, else why not: a served user's
    mail server is never the deck's own network. The early, friendly answer:
    every connection the deck makes checks again (imap_mail._connect)."""
    import asyncio

    from captain_claw import imap_mail

    try:
        await asyncio.to_thread(imap_mail.check_host, host, port, public=True)
    except imap_mail.HostNotFoundError:
        return f"{host} can't be found."
    except imap_mail.MailError:
        return f"{host} isn't a public address."
    return ""


async def _imap_submit(request: Request, entry: dict, form: dict[str, str]) -> HTMLResponse:
    from captain_claw.flight_deck import imap_routes

    values = {k: form.get(k, "").strip() for k in _IMAP_FIELDS}
    uid = str(entry["user_id"])
    user = {"id": uid}
    if not values["imap_host"]:
        found = await imap_routes.imap_suggest(email=values["email"], _user=user)
        for k in ("imap_host", "imap_port", "imap_security", "smtp_host", "smtp_port", "smtp_security"):
            values[k] = str(found.get(k) or "")
    for host_key, port_key, default in (("imap_host", "imap_port", 993), ("smtp_host", "smtp_port", 465)):
        if values[host_key]:
            try:
                port = int(values[port_key] or default)
            except ValueError:
                port = default
            why = await public_host_problem(values[host_key], port)
            if why:
                return await _imap_page(entry, values=values, error=why)
    body = imap_routes.AccountBody(
        **{k: v for k, v in values.items() if v}, password=form.get("password", ""),
        smtp_password=form.get("smtp_password", "") or None, agents=[],
    )
    try:
        await imap_routes.imap_account_add(body, _user=user)
    except HTTPException as exc:
        return await _imap_page(entry, values=values, error=str(exc.detail))
    _pages.pop(_hash(request.cookies.get(_COOKIE, "")), None)
    await account_changed(uid, "imap", connected=True, link_id=str(entry.get("link_id") or ""))
    resp = _page("Connected", f"<p class=\"ok\">Your assistant can now use {html.escape(values['email'])}.</p>"
                 "<p class=\"muted\">Close this tab and go back to the app.</p>")
    resp.delete_cookie(_COOKIE, path=_COOKIE_PATH)
    return resp


# ── Connected accounts, and disconnecting them ───────────────────────


async def _accounts(uid: str) -> list[tuple[str, str, str]]:
    """(account, inbox id or "", what the page shows) of each connected account."""
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import imap_routes
    from captain_claw.flight_deck import microsoft_oauth_routes as ms

    db = _db()
    out: list[tuple[str, str, str]] = []
    if await g.is_google_connected(uid):
        out.append(("google", "", f"Google · {(await g._load_user(db, uid) or {}).get('email') or 'connected'}"))
    if await ms.is_microsoft_connected(uid):
        out.append(("microsoft", "",
                    f"Microsoft · {(await ms._load_user(db, uid) or {}).get('email') or 'connected'}"))
    for rec in await imap_routes._load(db, uid):
        out.append(("imap", str(rec["id"]), f"Email · {rec.get('email') or rec['id']}"))
    return out


async def _accounts_page(entry: dict, *, notice: str = "") -> HTMLResponse:
    where, _name = await _whose(entry)
    items = await _accounts(str(entry["user_id"]))
    form = html.escape(entry["form"])
    rows = "".join(
        f"<li><span>{html.escape(text)}</span><form method=\"post\" action=\"/link/connect\">"
        f"<input type=\"hidden\" name=\"form\" value=\"{form}\">"
        f"<input type=\"hidden\" name=\"account\" value=\"{account}\">"
        f"<input type=\"hidden\" name=\"id\" value=\"{html.escape(ident)}\">"
        "<button class=\"quiet\" type=\"submit\">Disconnect</button></form></li>"
        for account, ident, text in items)
    note = f"<p class=\"ok\">{html.escape(notice)}</p>" if notice else ""
    body = (f"{note}<p>The accounts your assistant in <b>{html.escape(where)}</b> uses:</p>"
            + (f"<ul class=\"accounts\">{rows}</ul>" if rows else "<p class=\"muted\">None.</p>"))
    return _page("Your connected accounts", body)


async def _disconnect_submit(entry: dict, form: dict[str, str]) -> HTMLResponse:
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import imap_routes
    from captain_claw.flight_deck import microsoft_oauth_routes as ms

    uid = str(entry["user_id"])
    account = form.get("account", "")
    user = {"id": uid}
    if account == "google":
        await g.google_logout(_user=user)
    elif account == "microsoft":
        await ms.microsoft_logout(_user=user)
    elif account == "imap":
        try:
            await imap_routes.imap_account_delete(form.get("id", ""), _user=user)
        except HTTPException:
            return await _accounts_page(entry)
    else:
        return await _accounts_page(entry)
    still = await _connected(uid, account)
    if not still:
        await account_changed(uid, account, connected=False, link_id=str(entry.get("link_id") or ""))
    return await _accounts_page(entry, notice="Disconnected.")
