"""Opening sign-up to everyone (signup.py): ``POST /fd/auth/register`` once
the first (admin) account exists.

* the admin's switch opens and closes sign-up without a restart; the env var
  is the default until they choose, and FD_REGISTRATION_DISABLED wins;
* each client and each network around it may start only so many sign-ups;
* the deck makes at most its day's cap of accounts (emails waiting count);
* plain email addresses only, none at a throwaway-mail service (built-in
  list, the admin's own domains, their subdomains);
* email confirmation (off by default): nothing is made until the link is
  opened, the link works once and expires, a newer sign-up replaces an older
  one, the email goes from the admin's own account and a failed send makes
  nothing.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from captain_claw.flight_deck import admin_routes, auth_routes, invite_routes, signup
from captain_claw.flight_deck.auth import get_current_user, hash_password, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB

LOOPBACK = ("127.0.0.1", 40001)
ADMIN = {"id": "admin-1", "role": "admin"}


def _client(app, client=LOOPBACK) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=client),
                             base_url="http://fd.test")


@pytest.fixture
async def fd_db(tmp_path: Path, monkeypatch):
    from captain_claw.flight_deck import auth as fd_auth

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    for var in ("FD_REGISTRATION_OPEN", "FD_REGISTRATION_DISABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    signup.reset_limits()
    signup._TOLD.clear()
    admin = await db.create_user("boss@example.com", hash_password("boss-pass"), "Boss", "admin")
    ADMIN["id"] = admin["id"]
    try:
        yield db
    finally:
        await db.close()
        fd_auth._db = prev


def _app(user: dict | None = None) -> FastAPI:
    app = FastAPI()
    app.include_router(admin_routes.router)
    app.include_router(auth_routes.router)
    if user is not None:
        app.dependency_overrides[get_current_user] = lambda: user
    return app


async def _config(db, **values) -> None:
    raw = await db.get_system_setting("fd:system-config")
    stored = json.loads(raw) if raw else {}
    stored.update(values)
    await db.set_system_setting("fd:system-config", json.dumps(stored))


def _signup(n: int | str = 1, **extra) -> dict:
    return {"email": f"person{n}@example.org", "password": "secret-pass", "display_name": f"P {n}", **extra}


# ── Open or closed ──


async def test_closed_by_default(fd_db):
    async with _client(_app()) as c:
        r = await c.post("/fd/auth/register", json=_signup())
    assert r.status_code == 403
    assert "closed" in r.json()["detail"]


async def test_env_opens_until_an_admin_closes_it(fd_db, monkeypatch):
    monkeypatch.setenv("FD_REGISTRATION_OPEN", "1")
    async with _client(_app(ADMIN)) as c:
        r = await c.get("/fd/admin/config")
        assert r.json()["registration_open"] is True
        assert r.json()["registration_open_from_env"] is True
        r = await c.post("/fd/auth/register", json=_signup(1))
        assert r.status_code == 200, r.text
        assert r.json()["user"]["role"] == "user"

        r = await c.put("/fd/admin/config", json={"registration_open": False})
        assert r.status_code == 200
        assert r.json()["registration_open"] is False
        assert r.json()["registration_open_from_env"] is False
        r = await c.post("/fd/auth/register", json=_signup(2))
        assert r.status_code == 403
    assert await auth_routes.registration_open(fd_db) is False


async def test_admin_opens_without_env(fd_db):
    async with _client(_app(ADMIN)) as c:
        r = await c.put("/fd/admin/config", json={"registration_open": True})
        assert r.json()["registration_open"] is True
        r = await c.post("/fd/auth/register", json=_signup())
    assert r.status_code == 200, r.text
    row = await fd_db.get_user_by_email("person1@example.org")
    assert json.loads(row["metadata"])["self_signup"] is True
    # The waitlist steps aside while sign-up is open.
    async with _client(_app()) as c:
        r = await c.post("/fd/auth/waitlist", json={
            "email": "w@example.org", "password": "secret-pass", "display_name": "W",
            "referrer_name": "R", "referrer_email": "r@example.org"})
    assert r.status_code == 409


async def test_disabled_env_wins_over_the_admin(fd_db, monkeypatch):
    await _config(fd_db, registration_open=True)
    monkeypatch.setenv("FD_REGISTRATION_DISABLED", "1")
    async with _client(_app(ADMIN)) as c:
        assert (await c.get("/fd/admin/config")).json()["registration_forced_closed"] is True
        r = await c.post("/fd/auth/register", json=_signup())
    assert r.status_code == 403


async def test_switch_is_audited(fd_db):
    async with _client(_app(ADMIN)) as c:
        await c.put("/fd/admin/config", json={"registration_open": True, "signup_daily_cap": 5})
    [entry] = await fd_db.list_public_audit(actions=["deck_settings"])
    changes = json.loads(entry["changes"]) if isinstance(entry["changes"], str) else entry["changes"]
    assert changes["registration_open"] == [False, True]
    assert changes["signup_daily_cap"] == [100, 5]


# ── How many ──


async def test_per_client_limit(fd_db):
    await _config(fd_db, registration_open=True)
    async with _client(_app()) as c:
        for i in range(signup.CLIENT_HOURLY[0]):
            r = await c.post("/fd/auth/register", json=_signup(i))
            assert r.status_code == 200, r.text
        r = await c.post("/fd/auth/register", json=_signup("over"))
    assert r.status_code == 429
    assert r.json()["detail"] == signup.TOO_MANY
    assert await fd_db.get_user_by_email("personover@example.org") is None


async def test_per_network_limit_across_addresses(fd_db, monkeypatch):
    """Neighbouring addresses in one /24 share the network's budget."""
    monkeypatch.setattr(signup, "NETWORK_HOURLY", (3, 3600.0))
    await _config(fd_db, registration_open=True)
    app = _app()
    for i in range(3):
        async with _client(app, client=(f"198.51.100.{10 + i}", 5000)) as c:
            assert (await c.post("/fd/auth/register", json=_signup(i))).status_code == 200
    async with _client(app, client=("198.51.100.99", 5000)) as c:
        assert (await c.post("/fd/auth/register", json=_signup(9))).status_code == 429
    async with _client(app, client=("203.0.113.5", 5000)) as c:  # another network
        assert (await c.post("/fd/auth/register", json=_signup(10))).status_code == 200


def test_networks():
    assert signup.wide_network("198.51.100.77") == "198.51.100.0/24"
    assert signup.wide_network("::ffff:198.51.100.77") == "198.51.100.0/24"
    assert signup.wide_network("2001:db8:1:2:3::4") == "2001:db8:1::/48"


async def test_a_typo_doesnt_spend_the_budget(fd_db):
    await _config(fd_db, registration_open=True)
    async with _client(_app()) as c:
        for _ in range(signup.CLIENT_HOURLY[0] + 2):
            r = await c.post("/fd/auth/register", json=_signup(email="not-an-email"))
            assert r.status_code == 400
        assert (await c.post("/fd/auth/register", json=_signup())).status_code == 200


async def test_daily_cap(fd_db):
    await _config(fd_db, registration_open=True, signup_daily_cap=2)
    app = _app()
    for i in range(2):
        async with _client(app, client=(f"203.0.{i}.1", 5000)) as c:
            assert (await c.post("/fd/auth/register", json=_signup(i))).status_code == 200
    async with _client(app, client=("192.0.2.1", 5000)) as c:
        r = await c.post("/fd/auth/register", json=_signup(5))
    assert r.status_code == 503
    assert r.json()["detail"] == signup.CAP_REACHED
    # Accounts an admin makes don't count against it, and 0 means no cap.
    await _config(fd_db, signup_daily_cap=0)
    async with _client(app, client=("192.0.2.1", 5000)) as c:
        assert (await c.post("/fd/auth/register", json=_signup(5))).status_code == 200


async def test_existing_email_after_the_limits(fd_db):
    await _config(fd_db, registration_open=True)
    async with _client(_app()) as c:
        r = await c.post("/fd/auth/register", json=_signup(email="Boss@Example.com"))
    assert r.status_code == 409


# ── Which emails ──


@pytest.mark.parametrize("email", [
    "plain", "a@b", "a@@b.com", "a b@c.com", ".a@b.com", "a.@b.com", "a..b@c.com",
    "a@-b.com", "a@b..com", "a@b.c", "a@b.123", "x" * 65 + "@b.com", "a@" + "b" * 64 + ".com",
])
def test_refused_formats(email):
    assert signup.email_problem(email, {}) == signup.BAD_EMAIL


@pytest.mark.parametrize("email", [
    "a@example.org", "first.last+tag@sub.example.co", "a@xn--bcher-kva.example", "a@bücher.example",
])
def test_accepted_formats(email):
    assert signup.email_problem(email, {}) is None


def test_throwaway_domains():
    cfg = {"signup_block_disposable": True}
    assert signup.email_problem("a@mailinator.com", cfg) == signup.THROWAWAY
    assert signup.email_problem("a@inbox.mailinator.com", cfg) == signup.THROWAWAY
    assert signup.email_problem("a@MAILINATOR.com", cfg) == signup.THROWAWAY
    assert signup.email_problem("a@mailinator.com", {"signup_block_disposable": False}) is None
    extra = {"signup_block_disposable": False, "signup_blocked_domains": "spam.example, junk.test"}
    assert signup.email_problem("a@spam.example", extra) == signup.THROWAWAY
    assert signup.email_problem("a@x.junk.test", extra) == signup.THROWAWAY
    assert signup.email_problem("a@notspam.example", extra) is None


def test_clean_domains():
    assert signup.clean_domains(" @Spam.Example\n*.junk.test, spam.example ") == "spam.example, junk.test"
    with pytest.raises(ValueError):
        signup.clean_domains("not a domain!")


async def test_register_refuses_throwaway(fd_db):
    await _config(fd_db, registration_open=True)
    async with _client(_app(ADMIN)) as c:
        r = await c.post("/fd/auth/register", json=_signup(email="a@yopmail.com"))
        assert r.status_code == 400
        assert r.json()["detail"] == signup.THROWAWAY
        r = await c.put("/fd/admin/config", json={"signup_blocked_domains": "Example.ORG"})
        assert r.json()["signup_blocked_domains"] == "example.org"
        r = await c.post("/fd/auth/register", json=_signup())
        assert r.status_code == 400
        r = await c.put("/fd/admin/config", json={"signup_blocked_domains": "nope nope!"})
        assert r.status_code == 400


async def test_first_account_is_still_the_admin(tmp_path, monkeypatch):
    """No account yet: the first sign-up makes the admin, whatever the switch."""
    from captain_claw.flight_deck import auth as fd_auth

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fresh.db")
    await db.init()
    set_auth_db(db)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.delenv("FD_REGISTRATION_OPEN", raising=False)
    signup.reset_limits()
    try:
        async with _client(_app()) as c:
            r = await c.post("/fd/auth/register", json={"email": "owner@example.org", "password": "secret-pass"})
        assert r.status_code == 200, r.text
        assert r.json()["user"]["role"] == "admin"
        row = await db.get_user_by_email("owner@example.org")
        assert "self_signup" not in json.loads(row["metadata"])
    finally:
        await db.close()
        fd_auth._db = prev


# ── Confirming the email ──


@pytest.fixture
def mail(monkeypatch):
    """The admin can send from Google; the sends are recorded, not made."""
    sent: list[dict] = []
    state = {"ok": True}

    async def options(db, user_id):
        return {"google": {"available": True, "from": "admin@example.com", "reason": ""},
                "microsoft": {"available": False, "from": "", "reason": "Connect Microsoft first."}}

    async def send(db, admin, via, to, subject, text, html_body):
        sent.append({"admin": admin["id"], "via": via, "to": to, "subject": subject, "text": text})
        return {"sent": state["ok"], "via": via, "from": "admin@example.com",
                "error": "" if state["ok"] else "Gmail refused the email"}

    monkeypatch.setattr(invite_routes, "mail_options", options)
    monkeypatch.setattr(invite_routes, "send_from_admin", send)
    return sent, state


def _token(sent: list[dict]) -> str:
    text = sent[-1]["text"]
    url = next(line for line in text.splitlines() if "/verify#" in line)
    return url.split("#", 1)[1].strip()


async def test_turning_confirmation_on_checks_the_admins_mail(fd_db, mail):
    async with _client(_app(ADMIN)) as c:
        r = await c.put("/fd/admin/config", json={"signup_verify_email": True, "signup_verify_via": "microsoft"})
        assert r.status_code == 400
        assert "Microsoft" in r.json()["detail"]
        r = await c.put("/fd/admin/config", json={"signup_verify_email": True, "signup_verify_via": "google"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["signup_verify_email"] is True and body["signup_verify_via"] == "google"
        assert body["signup_verify_sender"] == ADMIN["id"]
        assert body["signup_verify_sender_name"] == "Boss"


async def test_confirmation_flow(fd_db, mail):
    sent, _state = mail
    await _config(fd_db, registration_open=True, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    async with _client(_app()) as c:
        r = await c.post("/fd/auth/register", json=_signup())
        assert r.status_code == 202, r.text
        assert r.json() == {"verify": True, "email": "person1@example.org",
                            "expires_in": int(signup.VERIFY_TTL.total_seconds())}
        assert await fd_db.get_user_by_email("person1@example.org") is None
        assert sent[-1]["to"] == "person1@example.org" and sent[-1]["admin"] == ADMIN["id"]
        token = _token(sent)
        row = await fd_db.get_signup_verification("person1@example.org")
        assert token not in json.dumps(row)  # only its hash is kept

        r = await c.post("/fd/auth/register/verify", json={"token": token})
        assert r.status_code == 200, r.text
        assert r.json()["user"]["email"] == "person1@example.org"
        assert r.json()["user"]["display_name"] == "P 1"
        assert "fd_refresh" in r.headers.get("set-cookie", "")
        # It worked once.
        r = await c.post("/fd/auth/register/verify", json={"token": token})
        assert r.status_code == 410
        r = await c.post("/fd/auth/login", json={"email": "person1@example.org", "password": "secret-pass"})
        assert r.status_code == 200


async def test_a_newer_signup_replaces_the_older_one(fd_db, mail, monkeypatch):
    sent, _state = mail
    await _config(fd_db, registration_open=True, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    async with _client(_app()) as c:
        assert (await c.post("/fd/auth/register", json=_signup())).status_code == 202
        first = _token(sent)
        # Right away: wait a minute.
        r = await c.post("/fd/auth/register", json=_signup())
        assert r.status_code == 429 and r.json()["detail"] == signup.RESENT_TOO_SOON
        later = datetime.now(UTC) + timedelta(minutes=2)
        monkeypatch.setattr(signup, "_now", lambda: later)
        assert (await c.post("/fd/auth/register", json=_signup(password="other-pass"))).status_code == 202
        second = _token(sent)
        assert (await c.post("/fd/auth/register/verify", json={"token": first})).status_code == 410
        r = await c.post("/fd/auth/register/verify", json={"token": second})
        assert r.status_code == 200
        r = await c.post("/fd/auth/login", json={"email": "person1@example.org", "password": "other-pass"})
        assert r.status_code == 200


async def test_link_expires(fd_db, mail, monkeypatch):
    sent, _state = mail
    await _config(fd_db, registration_open=True, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    async with _client(_app()) as c:
        assert (await c.post("/fd/auth/register", json=_signup())).status_code == 202
        token = _token(sent)
        later = datetime.now(UTC) + signup.VERIFY_TTL + timedelta(minutes=1)
        monkeypatch.setattr(signup, "_now", lambda: later)
        r = await c.post("/fd/auth/register/verify", json={"token": token})
    assert r.status_code == 410
    assert await fd_db.get_user_by_email("person1@example.org") is None


async def test_failed_send_makes_nothing(fd_db, mail):
    sent, state = mail
    state["ok"] = False
    await _config(fd_db, registration_open=True, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    async with _client(_app()) as c:
        r = await c.post("/fd/auth/register", json=_signup())
    assert r.status_code == 503 and r.json()["detail"] == signup.NOT_SENT
    assert await fd_db.get_signup_verification("person1@example.org") is None


async def test_waiting_emails_count_against_the_cap(fd_db, mail):
    await _config(fd_db, registration_open=True, signup_daily_cap=1, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    async with _client(_app()) as c:
        assert (await c.post("/fd/auth/register", json=_signup(1))).status_code == 202
        assert (await c.post("/fd/auth/register", json=_signup(2))).status_code == 503


async def test_closing_signup_stops_open_links(fd_db, mail):
    sent, _state = mail
    await _config(fd_db, registration_open=True, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    async with _client(_app()) as c:
        assert (await c.post("/fd/auth/register", json=_signup())).status_code == 202
        await _config(fd_db, registration_open=False)
        r = await c.post("/fd/auth/register/verify", json={"token": _token(sent)})
    assert r.status_code == 403


async def test_sender_no_longer_admin(fd_db, mail):
    await _config(fd_db, registration_open=True, signup_verify_email=True,
                  signup_verify_via="google", signup_verify_sender=ADMIN["id"])
    await fd_db.update_user(ADMIN["id"], role="user")
    async with _client(_app()) as c:
        r = await c.post("/fd/auth/register", json=_signup())
    assert r.status_code == 503
