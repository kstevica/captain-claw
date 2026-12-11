"""Notifications on a public agent's visitor's devices (Web Push).

The visitor turns them on from the page's menu, on each page (agent) they
want them for. Their browser gives a subscription: a push service's address
for this device and the keys to encrypt to it. Flight Deck keeps it with the
guest's own settings (:data:`DEVICES_SETTING`), :data:`MAX_DEVICES` at most,
so no one else's list ever holds it, and it goes when the guest does.

A notification goes when a reply lands in one of the visitor's chats and no
page of theirs shows that chat:

* the reply to their own message (``turn_end`` of a turn they started on that
  socket, :func:`note`), or a run of one of their scheduled tasks
  (public_schedules, the same relay);
* "shows" is the page's own word: it says whether it's in front and focused
  (``fd_presence``, :func:`set_seen`); a page that's open but hidden or behind
  another window doesn't;
* a page closed while the agent was still answering leaves its agent socket
  open until that reply ends (agent_sharing_routes, :func:`may_watch`), to
  hear it end: nothing more is sent to the agent on it. Only for a page with
  notifications on a device (``conn.push_on``, read as it opens), a few per
  visitor and on the deck.

What's sent: the page's title (or the task's name), the first words of the
reply, and the address to open. It is encrypted for the device (RFC 8291,
aes128gcm): the push service (Google's, Apple's, Mozilla's, Microsoft's)
learns when and how much, not what. Each request is signed with the deck's
own key (VAPID, RFC 8292), made once and kept in Flight Deck's data folder.

A subscription's address must be https on a known push service
(:data:`PUSH_HOSTS`): Flight Deck sends nothing anywhere else.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from captain_claw.logging import get_logger

log = get_logger(__name__)

DEVICES_SETTING = "fd:visitor-push"
MAX_DEVICES = 5
# The push services browsers use; a subscription elsewhere is refused.
PUSH_HOSTS = (
    "fcm.googleapis.com",          # Chrome, Edge on Android, Samsung Internet, Opera, Brave
    "android.googleapis.com",      # older Chrome subscriptions
    "push.apple.com",              # Safari: web.push.apple.com
    "push.services.mozilla.com",   # Firefox: updates.push.services.mozilla.com
    "notify.windows.com",          # Edge on Windows: wns2-*.notify.windows.com
)
ENDPOINT_MAX = 1024
BODY_MAX = 180
TITLE_MAX = 80
TTL_S = 24 * 3600
SEND_TIMEOUT_S = 10.0
# A page closed mid-reply: its agent socket waits for the reply this long at
# most, a few per visitor and on the deck at once.
WATCH_MAX_S = 15 * 60
WATCH_PER_VISITOR = 2
WATCH_ON_DECK = 100
KEY_FILE = "web-push-key.pem"

NOT_A_PUSH_SERVICE = "That isn't a browser's push service."


class DeviceRefused(ValueError):  # noqa: N818 — reads as the condition
    """A subscription Flight Deck won't keep, with the reason in plain words."""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    text = str(text or "").strip()
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


# ── The deck's key (VAPID) ────────────────────────────────────────────────

_key: ec.EllipticCurvePrivateKey | None = None
_key_dir: Path | None = None  # tests point it elsewhere


def _key_path() -> Path:
    if _key_dir is not None:
        return _key_dir / KEY_FILE
    from captain_claw.flight_deck.server import DATA_DIR

    return Path(DATA_DIR) / KEY_FILE


def deck_key() -> ec.EllipticCurvePrivateKey:
    """The deck's signing key: read once, made the first time (owner-only file)."""
    global _key
    if _key is not None:
        return _key
    path = _key_path()
    try:
        loaded = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if isinstance(loaded, ec.EllipticCurvePrivateKey) and isinstance(loaded.curve, ec.SECP256R1):
            _key = loaded
            return _key
        log.warning("The deck's push key isn't a P-256 key: a new one replaces it")
    except FileNotFoundError:
        pass
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(pem)
    os.replace(tmp, path)
    _key = key
    return key


def _point(key: ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)


def public_key() -> str:
    """The deck's public key as the page's ``applicationServerKey``."""
    return _b64(_point(deck_key().public_key()))


def vapid_header(endpoint: str, contact: str, *, now: float | None = None) -> str:
    """``Authorization`` for one request to *endpoint*'s push service (RFC 8292)."""
    parts = urlsplit(endpoint)
    claims = {"aud": f"{parts.scheme}://{parts.netloc}",
              "exp": int((now if now is not None else time.time()) + 12 * 3600),
              "sub": contact}
    head = _b64(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    body = _b64(json.dumps(claims, separators=(",", ":")).encode())
    signing = f"{head}.{body}".encode("ascii")
    r, s = decode_dss_signature(deck_key().sign(signing, ec.ECDSA(hashes.SHA256())))
    sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"vapid t={head}.{body}.{_b64(sig)}, k={public_key()}"


# ── Encryption for one device (RFC 8291) ──────────────────────────────────


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def encrypt(payload: bytes, p256dh: str, auth: str, *, salt: bytes | None = None,
            sender: ec.EllipticCurvePrivateKey | None = None, record_size: int = 4096) -> bytes:
    """*payload* as an ``aes128gcm`` body only the device holding *p256dh* and
    *auth* can read. A fresh key and salt each time (given only in tests)."""
    ua_public = _unb64(p256dh)
    auth_secret = _unb64(auth)
    sender = sender or ec.generate_private_key(ec.SECP256R1())
    salt = salt or os.urandom(16)
    as_public = _point(sender.public_key())
    peer = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_public)
    ecdh_secret = sender.exchange(ec.ECDH(), peer)
    prk_key = _hmac(auth_secret, ecdh_secret)
    ikm = _hmac(prk_key, b"WebPush: info\x00" + ua_public + as_public + b"\x01")
    prk = _hmac(salt, ikm)
    cek = _hmac(prk, b"Content-Encoding: aes128gcm\x00\x01")[:16]
    nonce = _hmac(prk, b"Content-Encoding: nonce\x00\x01")[:12]
    if len(payload) + 17 > record_size:
        raise ValueError("payload too large for one record")
    sealed = AESGCM(cek).encrypt(nonce, payload + b"\x02", None)
    header = salt + record_size.to_bytes(4, "big") + bytes([len(as_public)]) + as_public
    return header + sealed


# ── The visitor's devices ─────────────────────────────────────────────────


def check_endpoint(url: object) -> str:
    """The subscription's address, when it's https on a known push service."""
    text = str(url or "").strip()
    if not text or len(text) > ENDPOINT_MAX:
        raise DeviceRefused(NOT_A_PUSH_SERVICE)
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise DeviceRefused(NOT_A_PUSH_SERVICE) from None
    host = (parts.hostname or "").lower().rstrip(".")
    if (parts.scheme != "https" or parts.username or parts.password or port not in (None, 443)
            or not any(host == h or host.endswith("." + h) for h in PUSH_HOSTS)):
        raise DeviceRefused(NOT_A_PUSH_SERVICE)
    return text


def _check_keys(p256dh: object, auth: object) -> tuple[str, str]:
    try:
        point, secret = _unb64(str(p256dh or "")), _unb64(str(auth or ""))
        ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), point)
    except (ValueError, TypeError):
        raise DeviceRefused("The subscription's keys aren't right.") from None
    if len(point) != 65 or len(secret) != 16:
        raise DeviceRefused("The subscription's keys aren't right.")
    return _b64(point), _b64(secret)


def _contact(origin: object) -> str:
    """The page's own address, for the push service's ``sub`` claim."""
    text = str(origin or "").strip().rstrip("/")
    parts = urlsplit(text) if len(text) <= 200 else None
    if parts is not None and parts.scheme == "https" and parts.hostname and not parts.path:
        return f"https://{parts.netloc}"
    return ""


async def devices(db, guest_id: str) -> list[dict]:
    if not guest_id:
        return []
    try:
        raw = await db.get_setting(guest_id, DEVICES_SETTING)
        items = json.loads(raw) if raw else []
    except (ValueError, TypeError):
        items = []
    return [d for d in items if isinstance(d, dict) and d.get("endpoint") and d.get("ref")] \
        if isinstance(items, list) else []


async def _keep(db, guest_id: str, items: list[dict]) -> None:
    await db.set_settings(guest_id, {DEVICES_SETTING: json.dumps(items[-MAX_DEVICES:])})


async def add(db, guest_id: str, ref: str, subscription: dict, origin: object = "") -> None:
    """This device, for replies on *ref*'s page (again: kept once, newest last)."""
    if not isinstance(subscription, dict):
        raise DeviceRefused("No subscription.")
    endpoint = check_endpoint(subscription.get("endpoint"))
    keys = subscription.get("keys") if isinstance(subscription.get("keys"), dict) else {}
    p256dh, auth = _check_keys(keys.get("p256dh"), keys.get("auth"))
    items = [d for d in await devices(db, guest_id)
             if not (d["endpoint"] == endpoint and d["ref"] == ref)]
    items.append({"endpoint": endpoint, "p256dh": p256dh, "auth": auth, "ref": ref,
                  "contact": _contact(origin), "at": int(time.time())})
    await _keep(db, guest_id, items)
    await refresh(db, guest_id, ref)


async def remove(db, guest_id: str, ref: str, endpoint: object) -> bool:
    """This device stops getting *ref*'s replies (the visitor's own list only)."""
    items = await devices(db, guest_id)
    left = [d for d in items if not (d["endpoint"] == str(endpoint or "") and d["ref"] == ref)]
    if len(left) != len(items):
        await _keep(db, guest_id, left)
        await refresh(db, guest_id, ref)
    return len(left) != len(items)


async def has_devices(db, guest_id: str, ref: str) -> bool:
    return any(d["ref"] == ref for d in await devices(db, guest_id))


# ── Sending ───────────────────────────────────────────────────────────────

_FENCE = re.compile(r"```.*?(```|$)", re.S)
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MARKS = re.compile(r"(^|\s)[#>]+\s|[*_`~|]+")
_SPACE = re.compile(r"\s+")


def excerpt(text: str, limit: int = BODY_MAX) -> str:
    """The reply's first words, without its markdown."""
    s = _FENCE.sub(" ", str(text or ""))
    s = _LINK.sub(r"\1", s)
    s = _MARKS.sub(" ", s)
    s = _SPACE.sub(" ", s).strip()
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


async def _post(endpoint: str, body: bytes, auth_header: str) -> int:
    import httpx

    headers = {"TTL": str(TTL_S), "Urgency": "high", "Content-Encoding": "aes128gcm",
               "Content-Type": "application/octet-stream", "Authorization": auth_header}
    async with httpx.AsyncClient(timeout=SEND_TIMEOUT_S, follow_redirects=False) as client:
        r = await client.post(endpoint, content=body, headers=headers)
        return r.status_code


async def _agent_name(ref: str) -> str:
    """The name a page without a title of its own shows (public_agents.page_view)."""
    from captain_claw.flight_deck import agent_sharing as sharing

    try:
        rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    except Exception:  # noqa: BLE001
        rec = None
    return (rec.name if rec is not None else "") or "Agent"


async def notify(db, guest_id: str, ref: str, lane: str, *, body: str, title: str = "") -> int:
    """Tell the visitor's devices on *ref*'s page that a reply is in (lane
    *lane*). Returns how many took it; a device its push service says is gone
    is forgotten."""
    from captain_claw.flight_deck import public_agents as pa

    mine = [d for d in await devices(db, guest_id) if d["ref"] == ref]
    if not mine:
        return 0
    row = await db.get_public_agent(ref)
    if row is None or not row.get("enabled"):
        return 0
    slug = str(row.get("slug") or "")
    page_title = str(pa.load_settings(row.get("settings")).get("title") or "") or await _agent_name(ref)
    lane = lane if lane in ("A", "B", "C") else "A"
    message = {
        "title": (title or page_title)[:TITLE_MAX],
        "body": excerpt(body) or "Your reply is ready.",
        "url": f"/a/{slug}" + (f"#lane={lane}" if lane != "A" else ""),
        "lane": lane,
        "tag": f"{slug}:{lane}",
        "icon": f"/fd/public/a/{slug}/icon-192.png",
    }
    payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
    sent, gone = 0, []
    for d in mine:
        host = urlsplit(d["endpoint"]).hostname or ""
        try:
            check_endpoint(d["endpoint"])  # a list from before a rule changed
            data = encrypt(payload, d["p256dh"], d["auth"])
            status = await _post(d["endpoint"], data, vapid_header(d["endpoint"], d.get("contact")
                                                                   or "mailto:push@localhost"))
        except Exception as exc:  # noqa: BLE001 — one device never stops the others
            log.info("A visitor notification didn't go", host=host, error=type(exc).__name__)
            continue
        if status in (200, 201, 202):
            sent += 1
        elif status in (404, 410):
            gone.append(d["endpoint"])
        else:
            log.info("A push service refused a visitor notification", host=host, status=status)
    for endpoint in gone:
        await remove(db, guest_id, ref, endpoint)
    return sent


# ── The page's service worker ─────────────────────────────────────────────

# Served at /a/<slug>/sw.js with that page as its scope. It caches nothing and
# handles no requests: it shows what the deck sends, and a tap opens (or brings
# forward) the page, in the chat the reply is in.
WORKER_JS = r"""// A public agent page's notifications (Flight Deck, visitor_push).
'use strict'
const SCOPE = new URL(self.registration.scope).pathname.replace(/\/$/, '')
const LANES = ['A', 'B', 'C']

self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()))

self.addEventListener('push', (e) => {
  let d = {}
  try { d = e.data ? e.data.json() : {} } catch (_) { d = {} }
  const lane = LANES.includes(d.lane) ? d.lane : 'A'
  const opts = { body: String(d.body || ''), data: { lane } }
  if (typeof d.icon === 'string' && d.icon.startsWith('/')) opts.icon = d.icon
  if (typeof d.tag === 'string' && d.tag) { opts.tag = d.tag; opts.renotify = true }
  e.waitUntil(self.registration.showNotification(String(d.title || 'New reply'), opts))
})

self.addEventListener('notificationclick', (e) => {
  e.notification.close()
  const lane = (e.notification.data || {}).lane || 'A'
  const target = new URL(SCOPE + (lane === 'A' ? '' : '#lane=' + lane), self.location.origin).href
  e.waitUntil((async () => {
    const wins = await self.clients.matchAll({ type: 'window', includeUncontrolled: true })
    for (const w of wins) {
      if (new URL(w.url).pathname.replace(/\/$/, '') !== SCOPE) continue
      w.postMessage({ type: 'fd-open-lane', lane })
      return w.focus()
    }
    return self.clients.openWindow(target)
  })())
})
"""


# ── Which pages show which chat ───────────────────────────────────────────

# Every visitor page connected now, by guest (public_agent_routes.guest_ws).
_PAGES: dict[str, set[Any]] = {}
# Turns already decided (a reply reaches each of the visitor's pages).
_DECIDED: OrderedDict[str, None] = OrderedDict()
_DECIDED_MAX = 2000
_TASKS: set[asyncio.Task] = set()
_WATCHING: dict[str, int] = {}


def attach(sub: str, conn: Any) -> None:
    _PAGES.setdefault(sub, set()).add(conn)


def detach(sub: str, conn: Any) -> None:
    pages = _PAGES.get(sub)
    if pages is not None:
        pages.discard(conn)
        if not pages:
            _PAGES.pop(sub, None)


def set_seen(conn: Any, seen: object) -> None:
    """The page says whether it's in front and focused (``fd_presence``)."""
    conn.seen = seen is not False


def someone_sees(sub: str, ref: str, lane: str) -> bool:
    """A page of this visitor's shows this chat now."""
    return any(not c.closed and c.seen and c.ref == ref and c.lane == lane
               for c in _PAGES.get(sub, ()))


def pages_of(sub: str, ref: str, lane: str) -> list[Any]:
    """This visitor's pages connected to this chat now."""
    return [c for c in list(_PAGES.get(sub, ())) if not c.closed and c.ref == ref and c.lane == lane]


def _first(tid: str) -> bool:
    if tid in _DECIDED:
        return False
    _DECIDED[tid] = None
    while len(_DECIDED) > _DECIDED_MAX:
        _DECIDED.popitem(last=False)
    return True


def _spawn(coro) -> None:
    task = asyncio.create_task(coro)
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


def _frame(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def note(conn: Any, text: str) -> None:
    """A frame from the agent on a visitor's socket: keeps the reply it
    carries; at the end of one of their own turns, decides on a notification.
    Before the relay forgets the turn (it's still in ``conn.outstanding``).
    Never for a turn their AI agent asked over MCP (``conn.via_agent``): the
    agent waits for that reply itself; nor for a check-in (``conn.checkin``)."""
    if not getattr(conn, "public", False) or getattr(conn, "via_agent", "") or getattr(conn, "checkin", False):
        return  # a check-in's own answer is Flight Deck's to read (public_checkins)
    if '"chat_message"' in text and '"assistant"' in text:
        data = _frame(text)
        if (data and data.get("type") == "chat_message" and data.get("role") == "assistant"
                and not data.get("replay") and not data.get("automation_lane")
                and not data.get("checkin")):  # a check-in is told on its own (public_checkins)
            content = str(data.get("content") or "").strip()
            if content:
                conn.push_reply = content
    tid = turn_end_of(text)
    if tid and tid in conn.outstanding:
        reply, conn.push_reply = conn.push_reply, ""
        if reply and _first(tid):
            _spawn(_turn_over(conn, reply))


def turn_end_of(text: str) -> str:
    """The turn a frame ends, or ""."""
    if '"turn_end"' not in text:
        return ""
    data = _frame(text)
    tid = data.get("turn_end") if data else None
    return tid if isinstance(tid, str) else ""


async def _turn_over(conn: Any, reply: str) -> None:
    from captain_claw.flight_deck.auth import get_db

    try:
        if someone_sees(conn.sub, conn.ref, conn.lane):
            return
        if conn.recheck is not None and await conn.recheck() is not None:
            return  # the visit ended meanwhile (revoked, paused, expired)
        n = await notify(get_db(), conn.sub, conn.ref, conn.lane, body=reply,
                         title=getattr(conn, "push_title", ""))
        if n:
            log.info("A visitor was told a reply is in", agent=conn.slug, devices=n)
    except Exception as exc:  # noqa: BLE001 — a notification never breaks a chat
        log.info("Visitor notification failed", error=type(exc).__name__)


def may_watch(conn: Any) -> bool:
    """A visitor's page went while the agent was still answering them (not
    closed by Flight Deck), and the page has notifications on this device:
    its agent socket may stay to hear the reply end. No await: decided where
    the browser's leaving is noticed, and again at the socket's end."""
    if (not getattr(conn, "public", False) or not getattr(conn, "push_on", False)
            or conn.close_code is not None or conn.upstream is None
            or not (conn.sent & conn.outstanding)):
        return False
    return _WATCHING.get(conn.sub, 0) < WATCH_PER_VISITOR and sum(_WATCHING.values()) < WATCH_ON_DECK


def mark(sub: str, ref: str, on: bool) -> None:
    """The visitor's pages on *ref* learn whether a device of theirs has its
    notifications (read once as each opens: guest_ws)."""
    for c in _PAGES.get(sub, ()):
        if c.ref == ref:
            c.push_on = on


async def refresh(db, sub: str, ref: str) -> None:
    mark(sub, ref, await has_devices(db, sub, ref))


@contextlib.contextmanager
def watching(sub: str):
    _WATCHING[sub] = _WATCHING.get(sub, 0) + 1
    try:
        yield
    finally:
        left = _WATCHING.get(sub, 1) - 1
        if left > 0:
            _WATCHING[sub] = left
        else:
            _WATCHING.pop(sub, None)
