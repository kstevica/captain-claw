"""One default TLS context per thread for every httpx client in this process.

httpx builds a fresh ``ssl.SSLContext`` for every ``Client``/``AsyncClient``
and loads the whole CA bundle into it: about 700 KB of OpenSSL memory that
Python's garbage collector does not see. Each ``Response`` sits in a reference
cycle (``Response`` <-> ``BoundAsyncStream``) that reaches back to its client's
connection pool and so to that context, so a closed client's context stays
alive until the cycle collector gets round to it. On a long-running process
with a big heap (Python 3.14's incremental collector) that can take hours.
Code here makes a client per request in hundreds of places; at ~40 requests a
minute the Flight Deck piled up contexts until the kernel's OOM killer stopped
it every two days or so.

``install()`` makes httpx reuse one default context per thread. Only the plain
default (``verify=True``, no ``cert``) is shared; a custom context,
``verify=False`` or a client certificate are built exactly as before.
Per thread, because httpcore sets the ALPN protocols on the context right
before each TLS handshake: within one thread that never interleaves with
another handshake, across threads it could.
"""

from __future__ import annotations

import os
import threading
from typing import Any

_local = threading.local()
_installed = False


def _cache_key(trust_env: bool) -> tuple[str, ...]:
    # Same inputs httpx reads: SSL_CERT_FILE / SSL_CERT_DIR only when trust_env.
    if not trust_env:
        return ("certifi",)
    return ("env", os.environ.get("SSL_CERT_FILE") or "", os.environ.get("SSL_CERT_DIR") or "")


def install() -> bool:
    """Patch httpx once; True when the shared contexts are in place."""
    global _installed
    if _installed:
        return True
    try:
        from httpx._transports import default as transports
    except Exception:  # noqa: BLE001 - no httpx, or a layout this code doesn't know
        return False
    original = getattr(transports, "create_ssl_context", None)
    if not callable(original):
        return False

    def shared_create_ssl_context(verify: Any = True, cert: Any = None, trust_env: bool = True) -> Any:
        if verify is not True or cert:
            return original(verify=verify, cert=cert, trust_env=trust_env)
        contexts = getattr(_local, "contexts", None)
        if contexts is None:
            contexts = _local.contexts = {}
        key = _cache_key(trust_env)
        ctx = contexts.get(key)
        if ctx is None:
            ctx = contexts[key] = original(verify=True, cert=None, trust_env=trust_env)
        return ctx

    shared_create_ssl_context.__wrapped__ = original  # type: ignore[attr-defined]
    transports.create_ssl_context = shared_create_ssl_context
    _installed = True
    return True
