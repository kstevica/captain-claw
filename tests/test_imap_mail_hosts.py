"""Where the deck connects for mail: only to the addresses it checked, and on
a serving deck only to public ones (imap_mail._vetted / _connect)."""

from __future__ import annotations

import ipaddress
import socket

import pytest

from captain_claw import imap_mail as m

PUBLIC = "8.8.8.8"


def _acct(**over):
    data = {"email": "pat@example.com", "imap_host": "mail.example.com", "smtp_host": "mail.example.com"}
    data.update(over)
    return m.account_from_settings(data, account_id="work", password="pw")


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.0.0.5", "172.16.0.1", "192.168.1.1", "100.64.0.1", "169.254.169.254", "0.0.0.0",
    "224.0.0.1", "239.1.2.3", "240.0.0.1", "255.255.255.255", "198.18.0.1",
    "::", "::1", "fe80::1", "fd00::1", "ff02::1",
    "::ffff:10.0.0.1", "::ffff:169.254.169.254", "::127.0.0.1",
    "64:ff9b::a00:1", "64:ff9b:1::a00:1", "2002:a00:1::1", "2001:0:4136:e378:8000:63bf:f5ff:fffe",
])
def test_a_serving_deck_connects_to_public_addresses_only(address):
    assert m.address_problem(ipaddress.ip_address(address), public=True)


@pytest.mark.parametrize("address", [PUBLIC, "2001:4860:4860::8888", "::ffff:8.8.8.8", "64:ff9b::808:808"])
def test_public_addresses_pass(address):
    assert m.address_problem(ipaddress.ip_address(address), public=True) == ""


@pytest.mark.parametrize("address,refused", [
    ("127.0.0.1", False), ("10.0.0.5", False), ("::1", False),      # a local bridge, the person's network
    ("169.254.169.254", True), ("::ffff:169.254.169.254", True), ("64:ff9b::a9fe:a9fe", True),
    ("2002:a9fe:a9fe::1", True),                     # 6to4
    ("2001:0:4136:e378:8000:63bf:5601:5601", True),  # Teredo (its client address is inverted)
    ("fe80::1", True), ("0.0.0.0", True),
])
def test_elsewhere_metadata_space_is_refused_in_any_form(address, refused):
    assert bool(m.address_problem(ipaddress.ip_address(address), public=False)) is refused


@pytest.fixture
def net(monkeypatch):
    """A name whose answers change between lookups; every connection made."""
    state = {"answers": [], "names": [], "connected": []}

    def getaddrinfo(host, port, *a, **k):
        state["names"].append(host)
        ip = state["answers"].pop(0) if len(state["answers"]) > 1 else state["answers"][0]
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port))]

    def create_connection(address, timeout=None, *a, **k):
        state["connected"].append(address)
        raise ConnectionRefusedError("no")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    return state


@pytest.mark.parametrize("security,port", [("ssl", 993), ("starttls", 143)])
def test_imap_connects_to_the_address_it_checked(net, monkeypatch, security, port):
    monkeypatch.setenv("FD_SERVING", "1")
    net["answers"] = [PUBLIC, "127.0.0.1"]
    with pytest.raises(m.MailError), m.Session(_acct(imap_security=security, imap_port=port)):
        pass
    assert net["names"] == ["mail.example.com"] and net["connected"] == [(PUBLIC, port)]
    # Asked again, the name now answers a private address: refused, nothing connected.
    with pytest.raises(m.MailError) as exc, m.Session(_acct(imap_security=security, imap_port=port)):
        pass
    assert exc.value.status == 400 and "isn't a public address" in exc.value.message
    assert net["connected"] == [(PUBLIC, port)]


@pytest.mark.parametrize("security,port", [("ssl", 465), ("starttls", 587)])
def test_smtp_connects_to_the_address_it_checked(net, monkeypatch, security, port):
    monkeypatch.setenv("FD_SERVING", "1")
    net["answers"] = [PUBLIC, "10.0.0.5"]
    with pytest.raises(m.MailError):
        m._smtp_connect(_acct(smtp_security=security, smtp_port=port))
    assert net["names"] == ["mail.example.com"] and net["connected"] == [(PUBLIC, port)]
    with pytest.raises(m.MailError) as exc:
        m._smtp_connect(_acct(smtp_security=security, smtp_port=port))
    assert exc.value.status == 400 and net["connected"] == [(PUBLIC, port)]


def test_tls_is_checked_against_the_servers_name(monkeypatch):
    sock = object()
    monkeypatch.setattr(m, "_connect", lambda host, port, timeout: sock)
    seen = []

    class Context:
        def wrap_socket(self, s, server_hostname=None):
            seen.append((s, server_hostname))
            return "wrapped"

    imap = object.__new__(m._IMAP4TLS)
    imap.host, imap.port, imap.ssl_context = "mail.example.com", 993, Context()
    assert imap._create_socket(5) == "wrapped"
    smtp = m._SMTPTLS(context=Context())
    smtp._host = "mail.example.com"
    assert smtp._get_socket("mail.example.com", 465, 5) == "wrapped"
    assert seen == [(sock, "mail.example.com"), (sock, "mail.example.com")]


def test_a_setup_test_never_probes_a_private_address(net, monkeypatch):
    monkeypatch.setenv("FD_SERVING", "1")
    net["answers"] = ["10.0.0.5"]
    opened = []
    monkeypatch.setattr(socket, "socket", lambda *a, **k: opened.append(a) or pytest.fail("a socket"))
    assert not m.reachable("mail.example.com", 993, timeout=0.1)
    out = m.test_account(_acct())
    assert not out["imap"]["ok"] and "isn't a public address" in out["imap"]["error"]
    assert not out["smtp"]["ok"] and net["connected"] == [] and opened == []


def test_a_name_that_cant_be_resolved(monkeypatch):
    def bad(*a, **k):
        raise UnicodeError("label too long")

    monkeypatch.setattr(socket, "getaddrinfo", bad)
    with pytest.raises(m.HostNotFoundError):
        m.check_host("a" * 64 + ".example.com", 993, public=True)


async def test_the_connect_form_uses_the_same_rule(net, monkeypatch):
    from captain_claw.flight_deck import serving_connect as sc

    for address in ("::ffff:10.0.0.1", "64:ff9b::a00:1", "224.0.0.1", "::127.0.0.1"):
        net["answers"] = [address]
        assert await sc.public_host_problem("mail.example.com", 993) == "mail.example.com isn't a public address."
    net["answers"] = [PUBLIC]
    assert await sc.public_host_problem("mail.example.com", 993) == ""

    def bad(*a, **k):
        raise UnicodeError("label too long")

    monkeypatch.setattr(socket, "getaddrinfo", bad)
    assert await sc.public_host_problem("x.example.com", 993) == "x.example.com can't be found."


def test_a_persons_own_deck_still_reaches_a_local_bridge(net, monkeypatch):
    monkeypatch.delenv("FD_SERVING", raising=False)
    net["answers"] = ["127.0.0.1"]
    with pytest.raises(m.MailError) as exc, m.Session(_acct(imap_host="127.0.0.1", imap_port=1143,
                                                            imap_security="starttls")):
        pass
    assert exc.value.status != 400 and net["connected"] == [("127.0.0.1", 1143)]
    net["answers"] = ["::ffff:169.254.169.254"]
    with pytest.raises(m.MailError) as exc, m.Session(_acct()):
        pass
    assert exc.value.status == 400 and net["connected"] == [("127.0.0.1", 1143)]
