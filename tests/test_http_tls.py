"""http_tls: httpx clients share one default TLS context per thread.

A context per client (~700 KB of OpenSSL memory each, freed only when the
cycle collector reaches the Response <-> stream cycle) ran the Flight Deck out
of memory every ~2 days.
"""

import gc
import http.server
import ssl
import threading

import httpx
import pytest

from captain_claw import http_tls


@pytest.fixture(autouse=True)
def _installed():
    assert http_tls.install(), "httpx layout changed: http_tls can no longer share TLS contexts"


@pytest.fixture
def local_url():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    srv.server_close()


def _ctx(client) -> ssl.SSLContext:
    return client._transport._pool._ssl_context


def test_install_is_idempotent():
    assert http_tls.install() is True
    assert http_tls.install() is True


def test_default_clients_share_one_context_in_a_thread():
    a, b = httpx.AsyncClient(), httpx.AsyncClient()
    c = httpx.Client()
    try:
        assert _ctx(a) is _ctx(b) is _ctx(c)
    finally:
        c.close()


def test_other_threads_get_their_own_context():
    here = _ctx(httpx.Client())
    there = []
    t = threading.Thread(target=lambda: there.append(_ctx(httpx.Client())))
    t.start()
    t.join()
    assert there and there[0] is not here


def test_non_default_tls_settings_are_not_shared():
    shared = _ctx(httpx.Client())
    own = ssl.create_default_context()
    assert _ctx(httpx.Client(verify=own)) is own
    insecure = _ctx(httpx.Client(verify=False))
    assert insecure is not shared
    assert insecure.verify_mode == ssl.CERT_NONE


def test_cert_env_change_builds_a_new_context(monkeypatch):
    import certifi

    before = _ctx(httpx.Client())
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    after = _ctx(httpx.Client())
    assert after is not before
    assert _ctx(httpx.Client()) is after
    # trust_env=False ignores SSL_CERT_FILE, like httpx does.
    assert _ctx(httpx.Client(trust_env=False)) is not after


async def test_client_per_request_keeps_one_live_context(local_url):
    """The leak itself: closed per-call clients must not leave a context each."""
    gc.collect()
    # Contexts other tests left alive are not this loop's: count only new ones.
    before = {id(o) for o in gc.get_objects() if isinstance(o, ssl.SSLContext)}
    gc.disable()
    try:
        for _ in range(30):
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(local_url)
                assert r.status_code == 200
        live = [o for o in gc.get_objects()
                if isinstance(o, ssl.SSLContext) and id(o) not in before]
        # Without sharing this was 30+ (one per closed client, kept by the
        # Response <-> stream cycle until the collector runs).
        assert len(live) <= 3
    finally:
        gc.enable()
