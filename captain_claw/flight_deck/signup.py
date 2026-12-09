"""Opening sign-up to everyone: what ``POST /fd/auth/register`` checks once
the first (admin) account exists.

**Open or closed.** ``FD_REGISTRATION_OPEN=1`` is the deck's default; an admin
opens or closes sign-up under Console → Settings → Sign-up (system config
``registration_open``) without a restart, and that wins once set.
``FD_REGISTRATION_DISABLED=1`` keeps it closed whatever the setting says.

**How many.** Each client (an IPv4 address, an IPv6 /64) and each network
around it (an IPv4 /24, an IPv6 /48) may start only so many sign-ups an hour
and a day (:func:`rate_limit`), and the deck makes at most
``signup_daily_cap`` new accounts a UTC day (0 = no cap): emails still
waiting to be confirmed count too, so the cap also bounds the mail the deck
sends.

**Which emails.** A plain address (:func:`email_problem`), and none at a
throwaway-mail service: a built-in list while ``signup_block_disposable`` is
on, plus the domains an admin adds (``signup_blocked_domains``), each with its
subdomains.

**Confirming the email** (``signup_verify_email``, off by default). The deck
sends a one-time link from the account of the admin who turned it on (their
connected Google or Microsoft, as for invitations — ``signup_verify_via``);
the account is made when the link is opened (``POST
/fd/auth/register/verify``). Until then nothing is made: a sign-up waits in
``signup_verifications`` for a day, and a newer one for the same email
replaces it, so whoever reads that inbox decides. Only the link's sha256 is
kept, and the token rides in the URL's fragment (``/verify#<token>``), never
in a server log or a Referer.
"""

from __future__ import annotations

import ipaddress
import os
import re
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import HTTPException, Request, status

from captain_claw.logging import get_logger

log = get_logger(__name__)

# ── Settings (system config, admin_routes) ───────────────────────────────

DEFAULTS: dict[str, Any] = {
    # The most accounts people may make themselves in a UTC day; 0 = no cap.
    "signup_daily_cap": 100,
    "signup_block_disposable": True,
    "signup_blocked_domains": "",
    "signup_verify_email": False,
    # Who sends the confirmation email, and how: the admin who turned it on.
    "signup_verify_via": "",
    "signup_verify_sender": "",
}
DAILY_CAP_MAX = 1_000_000
VERIFY_VIA = ("google", "microsoft")
BLOCKED_DOMAINS_MAX = 500
DOMAIN_MAX = 253

# ── Limits: (count, window seconds) ──────────────────────────────────────

# Per client: an IPv4 address, an IPv6 /64 (auth_routes._client_network).
CLIENT_HOURLY = (5, 3600.0)
CLIENT_DAILY = (20, 86400.0)
# Per network around it: an IPv4 /24, an IPv6 /48.
NETWORK_HOURLY = (20, 3600.0)
NETWORK_DAILY = (60, 86400.0)
# Opening a confirmation link, per client.
VERIFY_LIMIT = (20, 600.0)
# A new link for the same email no sooner than this.
RESEND_AFTER = timedelta(seconds=60)
VERIFY_TTL = timedelta(hours=24)
VERIFY_PATH = "/verify"
TOKEN_MAX = 200

TOO_MANY = "Too many sign-ups from your network. Try again later."
CAP_REACHED = ("This deck isn't taking new accounts for the rest of today. "
               "Try again tomorrow (after midnight UTC).")
BAD_EMAIL = "Enter a valid email address"
THROWAWAY = "Sign up with an email address you keep: this deck doesn't take throwaway addresses."
RESENT_TOO_SOON = ("We just sent a link to that address. Check your inbox (and spam), "
                   "or try again in a minute.")
NOT_SENT = "We couldn't send the confirmation email right now. Try again later."
LINK_GONE = "This link is no longer valid. Sign up again to get a new one."


def _limiters():
    from captain_claw.flight_deck import auth_routes as ar

    return ar


_client_hourly = None
_client_daily = None
_net_hourly = None
_net_daily = None
_verify = None


def _all_limiters():
    global _client_hourly, _client_daily, _net_hourly, _net_daily, _verify
    if _client_hourly is None:
        ar = _limiters()
        _client_hourly, _client_daily, _net_hourly, _net_daily, _verify = (
            ar._PairLimiter(), ar._PairLimiter(), ar._PairLimiter(), ar._PairLimiter(),
            ar._PairLimiter())
    return _client_hourly, _client_daily, _net_hourly, _net_daily, _verify


def reset_limits() -> None:
    """Forget every count (tests)."""
    global _client_hourly
    _client_hourly = None


def wide_network(ip: str) -> str:
    """The network around a client address: an IPv4 /24, an IPv6 /48 (also
    for an IPv4-mapped address, its /24)."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    prefix = 24 if isinstance(addr, ipaddress.IPv4Address) else 48
    return str(ipaddress.ip_network((int(addr), prefix), strict=False))


def rate_limit(request: Request) -> None:
    """429 when this client or its network started too many sign-ups."""
    ar = _limiters()
    client_hourly, client_daily, net_hourly, net_daily, _ = _all_limiters()
    ip = ar._client_ip(request)
    client = f"c:{ar._client_network(ip)}"
    net = f"n:{wide_network(ip)}"
    try:
        ar._rate_limit(client_hourly, client, CLIENT_HOURLY)
        ar._rate_limit(client_daily, client, CLIENT_DAILY)
        ar._rate_limit(net_hourly, net, NETWORK_HOURLY)
        ar._rate_limit(net_daily, net, NETWORK_DAILY)
    except HTTPException:
        log.info("Sign-up refused: too many from one network", network=net)
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, TOO_MANY) from None


def rate_limit_verify(request: Request) -> None:
    ar = _limiters()
    *_, verify = _all_limiters()
    ar._rate_limit(verify, f"v:{ar._client_network(ar._client_ip(request))}", VERIFY_LIMIT)


# ── Open or closed ───────────────────────────────────────────────────────


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("true", "1", "yes")


def forced_closed() -> bool:
    """``FD_REGISTRATION_DISABLED=1``: closed whatever an admin set."""
    return _env_on("FD_REGISTRATION_DISABLED")


def env_default() -> bool:
    """``FD_REGISTRATION_OPEN=1``: open until an admin chooses."""
    return _env_on("FD_REGISTRATION_OPEN")


def is_open(cfg: dict) -> bool:
    """Whether people may make their own accounts under the deck config
    ``cfg`` (once the first account exists)."""
    if forced_closed():
        return False
    value = cfg.get("registration_open")
    return value if isinstance(value, bool) else env_default()


# ── Which emails ─────────────────────────────────────────────────────────

# Well-known throwaway-mail services; an admin adds more (signup_blocked_domains).
DISPOSABLE_DOMAINS = frozenset({
    "10minutemail.com", "10minutemail.net", "20minutemail.com", "33mail.com",
    "anonaddy.me", "burnermail.io", "byom.de", "discard.email", "discardmail.com",
    "dispostable.com", "dropmail.me", "emailondeck.com", "emailfake.com", "fakeinbox.com",
    "fakemail.net", "getairmail.com", "getnada.com", "guerrillamail.biz", "guerrillamail.com",
    "guerrillamail.de", "guerrillamail.info", "guerrillamail.net", "guerrillamail.org",
    "guerrillamailblock.com", "harakirimail.com", "inboxbear.com", "incognitomail.org",
    "jetable.org", "mail-temp.com", "mail.tm", "mailcatch.com", "maildrop.cc",
    "mailinator.com", "mailinator.net", "mailinator2.com", "mailnesia.com", "mailpoof.com",
    "mailsac.com", "mailtemp.info", "mintemail.com", "moakt.com", "mohmal.com",
    "mytemp.email", "mytrashmail.com", "nada.email", "nowmymail.com", "sharklasers.com",
    "spam4.me", "spambox.us", "spamgourmet.com", "spamex.com", "tempail.com",
    "tempinbox.com", "tempm.com", "tempmail.com", "tempmail.dev", "tempmail.net",
    "tempmail.plus", "tempmailo.com", "tempr.email", "temp-mail.io", "temp-mail.org",
    "throwawaymail.com", "trash-mail.com", "trashmail.com", "trashmail.de", "trashmail.io",
    "trashmail.net", "yopmail.com", "yopmail.fr", "yopmail.net", "wegwerfmail.de",
    "1secmail.com", "1secmail.net", "1secmail.org", "emailtemporanea.net", "fexpost.com",
    "fextemp.com", "grr.la", "pokemail.net", "spamdecoy.net", "tmpmail.net", "tmpmail.org",
    "tmail.ws", "linshiyouxiang.net", "minuteinbox.com", "inboxkitten.com", "emailnax.com",
})

_LOCAL_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+/=?^_`{|}~.-]{1,64}$")
_LABEL_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
_TLD_RE = re.compile(r"^(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})$")
EMAIL_MAX = 254


def _ascii_domain(domain: str) -> str:
    """*domain* lowercased in its ASCII (IDNA) form, "" when it can't be."""
    domain = domain.strip().rstrip(".").lower()
    try:
        return domain.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return ""


def split_email(email: str) -> tuple[str, str] | None:
    """(local part, ASCII domain) of a plain address, else None."""
    email = str(email or "").strip()
    if not email or len(email) > EMAIL_MAX or email.count("@") != 1:
        return None
    local, domain = email.split("@")
    if not _LOCAL_RE.match(local) or local.startswith(".") or local.endswith(".") or ".." in local:
        return None
    domain = _ascii_domain(domain)
    if not domain or len(domain) > DOMAIN_MAX:
        return None
    labels = domain.split(".")
    if len(labels) < 2 or not all(_LABEL_RE.match(label) for label in labels):
        return None
    if not _TLD_RE.match(labels[-1]):
        return None
    return local, domain


def clean_domains(value: object) -> str:
    """An admin's extra blocked domains: comma, space or line separated, each
    in ASCII form without a leading "@" or "*."; at most BLOCKED_DOMAINS_MAX.
    ValueError on something that isn't a domain."""
    if not isinstance(value, str):
        raise ValueError("signup_blocked_domains must be text")
    seen: list[str] = []
    for part in re.split(r"[,\s;]+", value):
        word = part.strip().lstrip("@")
        if word.startswith("*."):
            word = word[2:]
        if not word:
            continue
        domain = _ascii_domain(word)
        if not domain or split_email(f"x@{domain}") is None:
            raise ValueError(f"“{part.strip()[:60]}” isn't a domain")
        if domain not in seen:
            seen.append(domain)
    if len(seen) > BLOCKED_DOMAINS_MAX:
        raise ValueError(f"At most {BLOCKED_DOMAINS_MAX} blocked domains")
    return ", ".join(seen)


def _blocked(domain: str, cfg: dict) -> bool:
    extra = {d.strip() for d in str(cfg.get("signup_blocked_domains") or "").split(",") if d.strip()}
    use_builtin = cfg.get("signup_block_disposable") is not False
    labels = domain.split(".")
    for i in range(len(labels) - 1):  # the domain and every parent with a dot in it
        candidate = ".".join(labels[i:])
        if candidate in extra or (use_builtin and candidate in DISPOSABLE_DOMAINS):
            return True
    return False


def email_problem(email: str, cfg: dict) -> str | None:
    """Why the sign-up page refuses *email* under ``cfg``, else None."""
    parts = split_email(email)
    if parts is None:
        return BAD_EMAIL
    if _blocked(parts[1], cfg):
        return THROWAWAY
    return None


# ── How many a day ───────────────────────────────────────────────────────


def _day_start(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return datetime(now.year, now.month, now.day, tzinfo=UTC).isoformat()


def daily_cap(cfg: dict) -> int:
    try:
        return max(0, int(cfg.get("signup_daily_cap") or 0))
    except (TypeError, ValueError):
        return 0


async def made_today(db) -> int:
    """Accounts people made themselves today, and sign-ups still waiting for
    their email that started today."""
    since = _day_start()
    return await db.count_self_signups_since(since) + await db.count_signup_verifications_since(since)


async def check_cap(db, cfg: dict) -> None:
    """503 when the deck made its day's accounts."""
    cap = daily_cap(cfg)
    if cap and await made_today(db) >= cap:
        log.warning("Sign-up refused: the deck's daily cap is reached", cap=cap)
        await _tell_admins_once(
            db, "signup_cap", "Sign-up reached today's cap",
            f"People made {cap} accounts on this deck today, the most it takes a day (Settings → "
            "Sign-up). New sign-ups are refused until midnight UTC; raise the cap to take more today.")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, CAP_REACHED)


_TOLD: dict[str, str] = {}   # notice → the day admins were told


async def _tell_admins_once(db, kind: str, title: str, body: str) -> None:
    """A notice on every admin's Line, once a day per kind. Never raises."""
    day = _day_start()[:10]
    if _TOLD.get(kind) == day:
        return
    _TOLD[kind] = day
    try:
        from captain_claw.flight_deck import line

        for admin_id in await db.list_admin_ids():
            await line.post_once(admin_id, "deck", title, body, ref_type=kind, ref_id=day,
                                 bell_type="warning", needs_you=True)
    except Exception as exc:  # noqa: BLE001 — a notice never fails a sign-up
        log.debug("Sign-up notice not put on the Line", error=type(exc).__name__)


# ── Confirming the email ─────────────────────────────────────────────────


def verify_on(cfg: dict) -> bool:
    return bool(cfg.get("signup_verify_email")) and cfg.get("signup_verify_via") in VERIFY_VIA \
        and bool(cfg.get("signup_verify_sender"))


def _now() -> datetime:
    """Wall clock for link expiry (monkeypatched by tests)."""
    return datetime.now(UTC)


def _expired(row: dict) -> bool:
    try:
        return datetime.fromisoformat(row["expires_at"]) <= _now()
    except (KeyError, TypeError, ValueError):
        return True


def compose(*, instance_name: str, display_name: str, email: str, url: str) -> tuple[str, str, str]:
    """(subject, plain text, HTML) of the confirmation email."""
    import html

    e = html.escape
    hello = f"Hi {display_name}," if display_name else "Hi,"
    subject = f"Confirm your email for {instance_name}"
    text = "\n".join([
        hello, "",
        f"Someone — we hope you — signed up for {instance_name} with {email}.",
        "Open this link to confirm it's yours and make your account:", "",
        url, "",
        "The link works once and for 24 hours.",
        "If you didn't sign up, ignore this email: no account is made without it.",
    ])
    html_body = (
        '<div style="font-family:system-ui,-apple-system,Segoe UI,sans-serif;font-size:15px;'
        'line-height:1.5;color:#18181b;max-width:520px">'
        f'<p style="margin:0 0 12px">{e(hello)}</p>'
        f'<p style="margin:0 0 12px">Someone — we hope you — signed up for <b>{e(instance_name)}</b> '
        f'with {e(email)}. Confirm it\'s yours to make your account.</p>'
        f'<p style="margin:20px 0"><a href="{e(url)}" style="background:#18181b;color:#fff;'
        'padding:10px 18px;border-radius:8px;text-decoration:none;display:inline-block">'
        'Confirm my email</a></p>'
        '<p style="margin:0 0 8px;color:#555;font-size:13px">The link works once and for 24 hours. '
        "If you didn't sign up, ignore this email: no account is made without it.</p>"
        "</div>"
    )
    return subject, text, html_body


async def sender(db, cfg: dict) -> dict | None:
    """The admin whose account sends the confirmation email, while they are
    still an admin."""
    uid = str(cfg.get("signup_verify_sender") or "")
    if not uid:
        return None
    try:
        user = await db.get_user_by_id(uid)
    except Exception:  # noqa: BLE001
        return None
    return user if user and user.get("role") == "admin" else None


async def start_verification(db, cfg: dict, request: Request, *, email: str, display_name: str,
                             password_hash: str) -> dict:
    """Keep the sign-up and email its link. Returns what the page shows.
    429 when this email got a link a moment ago, 503 when the email can't go."""
    from captain_claw.flight_deck import invite_routes

    waiting = await db.get_signup_verification(email)
    if waiting:
        try:
            sent_at = datetime.fromisoformat(waiting["created_at"])
        except (KeyError, TypeError, ValueError):
            sent_at = None
        if sent_at is not None and _now() - sent_at < RESEND_AFTER:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, RESENT_TOO_SOON)
    admin = await sender(db, cfg)
    via = str(cfg.get("signup_verify_via") or "")
    if admin is None:
        log.warning("Sign-up email not sent: no admin to send it from")
        await _tell_admins_once(
            db, "signup_verify_sender", "Sign-up can't send its confirmation emails",
            "The admin whose account sent them isn't an admin any more. Turn email confirmation "
            "off and on again under Settings → Sign-up to send from your account.")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, NOT_SENT)

    token = secrets.token_urlsafe(32)
    from captain_claw.flight_deck.auth import hash_token

    await db.put_signup_verification(
        email=email, display_name=display_name, password_hash=password_hash,
        token_hash=hash_token(token), expires_at=(_now() + VERIFY_TTL).isoformat())
    name, _desc = await invite_routes._branding(db)
    url = f"{invite_routes._link_base(request)}{VERIFY_PATH}#{token}"
    subject, text, html_body = compose(instance_name=name, display_name=display_name,
                                       email=email, url=url)
    out = await invite_routes.send_from_admin(db, admin, via, email, subject, text, html_body)
    if not out["sent"]:
        await db.delete_signup_verification(email)
        log.warning("Sign-up email failed", via=via, error=str(out.get("error") or "")[:200])
        await _tell_admins_once(
            db, "signup_verify_failed", "Sign-up confirmation emails aren't going out",
            "The deck couldn't send a sign-up's confirmation email from "
            f"{out.get('from') or 'the admin account set for it'}: {str(out.get('error') or '')[:300]} "
            "New sign-ups are refused until it can (Settings → Sign-up).")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, NOT_SENT)
    log.info("Sign-up waiting for its email", via=via)
    return {"verify": True, "email": email, "expires_in": int(VERIFY_TTL.total_seconds())}


async def take_verification(db, token: str) -> dict:
    """The sign-up behind a link, removed so it works once. 410 when it's
    gone or expired."""
    from captain_claw.flight_deck.auth import hash_token

    token = str(token or "")[:TOKEN_MAX]
    if not token:
        raise HTTPException(status.HTTP_410_GONE, LINK_GONE)
    await db.purge_signup_verifications(_now().isoformat())
    token_hash = hash_token(token)
    row = await db.get_signup_verification_by_token(token_hash)
    if row is None or _expired(row) or not await db.claim_signup_verification(token_hash):
        raise HTTPException(status.HTTP_410_GONE, LINK_GONE)
    return row


async def check_sender(db, admin: dict, via: str) -> None:
    """ValueError (the admin's text) when *admin* can't send confirmation
    emails *via* their account."""
    from captain_claw.flight_deck import invite_routes

    if via not in VERIFY_VIA:
        raise ValueError("Choose how the confirmation emails go: google or microsoft")
    options = (await invite_routes.mail_options(db, str(admin.get("id") or "")))[via]
    if not options["available"]:
        raise ValueError(options["reason"] or "Your account can't send email that way.")
