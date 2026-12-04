"""A served user's agent and its tools (serving.py + deck_confine).

A served agent is a stranger's: its web fetches take the member path (plain
HTTP, public addresses checked at connect time on every hop, never a headless
browser or the owner's Chrome), its file tools stay in the user's home, and
only the template's tools are even built.
"""

from __future__ import annotations

import functools
import types

import httpcore
import pytest

import captain_claw.agent_context_mixin as acm
from captain_claw import deck_confine, serving, speaker
from captain_claw.config import Config


@pytest.fixture
def serve(tmp_path, monkeypatch):
    template = tmp_path / "template"
    (template / ".captain-claw").mkdir(parents=True)
    (template / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
    (template / "workspace").mkdir()
    (template / "workspace" / "guide.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    home = tmp_path / "home"
    (home / "workspace").mkdir(parents=True)
    (home / ".env").write_text("SECRET=1\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "theirs.txt").write_text("not yours\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(template))
    monkeypatch.setenv(serving.AUTH_TOKEN_ENV, "process-token")
    for var in ("CLAW_CONFINE", "CLAW_CONFINE_HOME", "CLAW_CONFINE_WORKSPACE"):
        monkeypatch.delenv(var, raising=False)
    return types.SimpleNamespace(template=template.resolve(), home=home.resolve(),
                                 ws=(home / "workspace").resolve(), outside=outside.resolve())


# ── web fetches: the member path ─────────────────────────────────────


class _Stream(httpcore.AsyncNetworkStream):
    def __init__(self, chunks: list[bytes], log: list):
        self._chunks = list(chunks)
        self._log = log

    async def read(self, max_bytes, timeout=None):
        return self._chunks.pop(0) if self._chunks else b""

    async def write(self, buffer, timeout=None):
        return None

    async def aclose(self):
        return None

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self._log.append(("tls", server_hostname))
        return self

    def get_extra_info(self, info):
        return None


class _FakeNet(httpcore.AsyncNetworkBackend):
    def __init__(self):
        self.responses: list[list[bytes]] = []
        self.log: list = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.log.append(("tcp", host, port))
        return _Stream(self.responses.pop(0) if self.responses else [], self.log)

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise AssertionError("unix socket")

    async def sleep(self, seconds):
        return None


def _http(status: str, headers: dict[str, str], body: bytes = b"") -> list[bytes]:
    head = f"HTTP/1.1 {status}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    head += f"Content-Length: {len(body)}\r\n\r\n"
    return [head.encode() + body]


_PAGE = (b"<html><body><p>" + b"Public text for a served user. " * 40 + b"</p></body></html>")


@pytest.fixture
def net(monkeypatch):
    """Fetches go through a recording backend; only public.example resolves
    (to a public address), rebind.example resolves to loopback."""
    fake = _FakeNet()
    real = speaker.make_public_http_client
    monkeypatch.setattr(speaker, "make_public_http_client",
                        functools.partial(real, network_backend=fake))

    async def _dns(host, port):
        table = {"public.example": ["8.8.8.8"], "rebind.example": ["127.0.0.1"]}
        if host not in table:
            raise OSError("no such host")
        return table[host]

    monkeypatch.setattr(speaker, "_getaddrinfo", _dns)

    async def _no_browser(*a, **k):
        raise AssertionError("a served agent's fetch must never launch a browser")

    async def _no_chrome(*a, **k):
        raise AssertionError("a served agent's fetch must never use the owner's Chrome")

    monkeypatch.setattr("captain_claw.tools.web_fetch._deep_fetch", _no_browser)
    monkeypatch.setattr("captain_claw.tools.web_chrome.page_from_chrome", _no_chrome)
    return fake


class _NoSharedClient:
    """The tools' own (unrestricted) client: never for a served agent."""

    async def get(self, url, *a, **k):
        raise AssertionError("a served agent's fetch went through the shared client")


def _tool(cls):
    tool = cls()
    tool.client = _NoSharedClient()
    return tool


async def test_web_fetch_reads_a_public_page_the_member_way(serve, net):
    from captain_claw.tools.web_fetch import WebFetchTool

    net.responses = [_http("200 OK", {"Content-Type": "text/html"}, _PAGE)]
    result = await _tool(WebFetchTool).execute(url="https://public.example/", deep_fetch=True)
    assert result.success, result.error
    assert "Public text" in result.content and "[Mode: text]" in result.content
    assert net.log[0] == ("tcp", "8.8.8.8", 443)
    assert ("tls", "public.example") in net.log


@pytest.mark.parametrize("url", ["http://127.0.0.1:25080/fd/agents", "http://rebind.example/",
                                 "http://169.254.169.254/latest/meta-data/", "file:///etc/hosts"])
async def test_web_fetch_never_reaches_a_private_address(serve, net, url):
    from captain_claw.tools.web_fetch import WebFetchTool

    result = await _tool(WebFetchTool).execute(url=url)
    assert result.success is False
    assert [e for e in net.log if e[0] == "tcp"] == []


async def test_web_fetch_refuses_a_redirect_to_the_deck(serve, net):
    from captain_claw.tools.web_fetch import WebFetchTool

    net.responses = [_http("302 Found", {"Location": "http://127.0.0.1:25080/fd/agents"})]
    result = await _tool(WebFetchTool).execute(url="http://public.example/start")
    assert result.success is False
    assert [e for e in net.log if e[0] == "tcp"] == [("tcp", "8.8.8.8", 80)]


async def test_web_get_takes_the_member_path(serve, net):
    from captain_claw.tools.web_fetch import WebGetTool

    net.responses = [_http("302 Found", {"Location": "http://127.0.0.1:25080/fd/agents"})]
    result = await _tool(WebGetTool).execute(url="http://public.example/start")
    assert result.success is False
    assert [e for e in net.log if e[0] == "tcp"] == [("tcp", "8.8.8.8", 80)]

    net.log.clear()
    net.responses = [_http("200 OK", {"Content-Type": "text/html"}, _PAGE)]
    result = await _tool(WebGetTool).execute(url="http://public.example/")
    assert result.success, result.error
    assert "Public text" in result.content
    assert net.log == [("tcp", "8.8.8.8", 80)]

    refused = await _tool(WebGetTool).execute(url="file:///etc/hosts")
    assert refused.success is False


async def test_web_fetch_batch_takes_the_member_path(serve, net, monkeypatch):
    from captain_claw.tools.web_fetch import WebFetchBatchTool

    async def _no_deep_phase(*a, **k):
        raise AssertionError("a served agent's batch must never launch a browser")

    monkeypatch.setattr(WebFetchBatchTool, "_deep_phase", _no_deep_phase)
    net.responses = [_http("200 OK", {"Content-Type": "text/html"}, _PAGE)]
    result = await _tool(WebFetchBatchTool).execute(
        urls=["http://public.example/", "http://rebind.example/", "ftp://public.example/x"],
        deep_fetch=True)
    text = (result.content or "") + (result.error or "")
    assert "Public text" in text
    assert "Only http(s) URLs" in text                # refused before any fetch, and said so
    tcp = [e for e in net.log if e[0] == "tcp"]
    assert tcp == [("tcp", "8.8.8.8", 80)]          # the loopback name never connected


async def test_off_a_serving_deck_web_get_is_unchanged(net, monkeypatch):
    from captain_claw.tools.web_fetch import WebGetTool

    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    seen = []

    class _Owner:
        async def get(self, url, *a, **k):
            seen.append(url)
            return types.SimpleNamespace(text="<p>owner page</p>", status_code=200,
                                         raise_for_status=lambda: None)

    tool = WebGetTool()
    tool.client = _Owner()
    result = await tool.execute(url="http://public.example/")
    assert result.success and seen == ["http://public.example/"]
    assert net.log == []


# ── files: held to the user's home ───────────────────────────────────


def _refused(name: str, args: dict, serve) -> str | None:
    return deck_confine.check_tool_paths(name, args, serve.ws)


@pytest.mark.parametrize("field", ["file_path", "path", "file", "filename"])
def test_a_datastore_export_writes_only_home(serve, field):
    assert _refused("datastore", {"action": "export", field: str(serve.outside / "x.csv")}, serve)
    # The template's workspace is the user's to read, never to write.
    assert _refused("datastore", {"action": "export_table",
                                  field: str(serve.template / "workspace" / "x.csv")}, serve)
    assert _refused("datastore", {"action": "made_up", field: str(serve.template / "workspace" / "x.csv")},
                    serve)
    assert _refused("datastore", {"action": "export", field: "out/x.csv"}, serve) is None


@pytest.mark.parametrize("action", ["import_file", "import", "import_csv", "import_xlsx"])
def test_a_datastore_import_reads_home_or_the_template_workspace(serve, action):
    assert _refused("datastore", {"action": action, "file": str(serve.template / "workspace" / "guide.csv")},
                    serve) is None
    assert _refused("datastore", {"action": action, "path": str(serve.outside / "theirs.txt")}, serve)
    assert _refused("datastore", {"action": action, "path": str(serve.template / "config.yaml")}, serve)


def test_a_file_link_is_the_path_it_names(serve):
    for link in ("file:///etc/hosts", f"file://{serve.outside}/theirs.txt",
                 f"file://localhost{serve.outside}/theirs.txt",
                 "file://" + str(serve.outside).replace("/", "%2F") + "%2Ftheirs.txt"):
        assert _refused("image_manipulation", {"path": link}, serve), link
    (serve.ws / "pic.png").write_bytes(b"\x89PNG")
    assert _refused("image_manipulation", {"path": f"file://{serve.ws}/pic.png"}, serve) is None
    assert _refused("image_manipulation", {"output_path": f"file://{serve.outside}/out.png"}, serve)


def test_a_word_file_carries_only_pictures_the_user_may_read(serve):
    from captain_claw.tools.docx_tool import DocxTool

    (serve.ws / "logo.png").write_bytes(b"\x89PNG")
    (serve.outside / "theirs.png").write_bytes(b"\x89PNG")
    find = DocxTool()._image_root({"_runtime_base_path": str(serve.ws)})
    assert find(str(serve.ws / "logo.png")) == serve.ws / "logo.png"
    assert find(str(serve.outside / "theirs.png")) is None
    assert find(str(serve.home / ".env")) is None
    assert find(str(serve.template / "config.yaml")) is None


def test_a_summary_reads_only_what_the_user_may(serve):
    from captain_claw.tools.summarize_files import SummarizeFilesTool

    (serve.ws / "mine.txt").write_text("my notes\n", encoding="utf-8")
    (serve.ws / "link.txt").symlink_to(serve.outside / "theirs.txt")
    found = SummarizeFilesTool._discover_files(serve.ws, "*")
    assert [p.name for p in found] == ["mine.txt"]


def test_off_a_serving_deck_a_summary_reads_the_folder(tmp_path, monkeypatch):
    from captain_claw.tools.summarize_files import SummarizeFilesTool

    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    for var in ("CLAW_CONFINE", "CLAW_CONFINE_HOME", "CLAW_CONFINE_WORKSPACE"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "out.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "link.txt").symlink_to(tmp_path / "out.txt")
    assert [p.name for p in SummarizeFilesTool._discover_files(tmp_path / "in", "*")] == ["link.txt"]


# ── only the template's tools are built ──────────────────────────────


class _Recorder:
    def __init__(self):
        from captain_claw.tools.registry import ToolRegistry

        self.tools = ToolRegistry()

    def _register_plugin_tools(self):
        pass


def _registered(monkeypatch, enabled: list[str], serving_tools: list[str]) -> set[str]:
    cfg = Config()
    cfg.tools.enabled = enabled
    cfg.serving.tools = serving_tools
    monkeypatch.setattr(acm, "get_config", lambda: cfg)
    monkeypatch.setattr("captain_claw.config.get_config", lambda: cfg)
    agent = _Recorder()
    acm.AgentContextMixin._register_default_tools(agent)
    return {name for name in ("shell", "read", "glob", "write", "datastore")
            if agent.tools.has_tool(name)}


def test_a_served_agent_builds_only_the_templates_tools(serve, monkeypatch):
    got = _registered(monkeypatch, ["shell", "read", "glob", "write", "datastore"], ["read", "glob", "shell"])
    assert got == {"read", "glob"}     # shell is past the cap; write and datastore aren't named


def test_off_a_serving_deck_every_enabled_tool_is_built(monkeypatch):
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    got = _registered(monkeypatch, ["shell", "read", "glob"], ["read"])
    assert got == {"shell", "read", "glob"}


async def test_a_served_agent_takes_no_mcp_tools(serve, monkeypatch):
    import captain_claw.fd_client as fd_client
    import captain_claw.tools.mcp_connector as mcp

    calls = []

    async def _register(registry):
        calls.append(registry)
        return 1

    monkeypatch.setattr(fd_client, "is_under_flight_deck", lambda: True)
    monkeypatch.setattr(mcp, "register_mcp_tools", _register)
    await acm.AgentContextMixin._register_mcp_tools_async_init(types.SimpleNamespace(tools=None))
    assert calls == []


def test_a_served_agents_web_server_is_the_decks_alone(serve):
    cfg = Config()
    cfg.web.host = "0.0.0.0"
    cfg.web.api_enabled = True
    serving.apply_config(cfg)
    assert cfg.web.host == "127.0.0.1"
    assert cfg.web.api_enabled is False
