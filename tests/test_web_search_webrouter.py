"""Tests for the WebRouter provider of the web_search tool."""

from __future__ import annotations

import asyncio
import sys
import types
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from captain_claw.tools import web_search
from captain_claw.tools.web_search import WebSearchTool


def _config(**fields):
    search = SimpleNamespace(provider="webrouter", max_results=5, timeout=20, via_chrome=False)
    for key, value in fields.items():
        setattr(search, key, value)
    return SimpleNamespace(tools=SimpleNamespace(web_search=search))


def _on(loop, tool, cfg, **kwargs):
    with patch("captain_claw.tools.web_search.get_config", return_value=cfg):
        return loop.run_until_complete(tool.execute(**kwargs))


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def fake_router(monkeypatch):
    created = []

    class FakeAsyncWebRouter:
        """Fails when used from a second event loop, like the real router."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.loop = None
            created.append(self)
            self.search = AsyncMock(side_effect=self._bound_to_first_loop)
            self.result = AsyncMock(
                return_value=SimpleNamespace(
                    results=[
                        SimpleNamespace(title="K", url="https://k.example", description="desc"),
                        SimpleNamespace(title="No URL", url="", description="dropped"),
                        SimpleNamespace(title="Rel", url="/go/v1/x", description="relative"),
                        SimpleNamespace(title="L", url="https://l.example", description="page text"),
                    ]
                )
            )

        async def _bound_to_first_loop(self, *args, **kwargs):
            running = asyncio.get_running_loop()
            self.loop = self.loop or running
            if self.loop is not running:
                raise RuntimeError("async clients belong to the event loop that first used them")
            return await self.result(*args, **kwargs)

    module = types.ModuleType("web_router")
    module.AsyncWebRouter = FakeAsyncWebRouter
    monkeypatch.setitem(sys.modules, "web_router", module)
    monkeypatch.setattr(web_search, "_WEBROUTERS", weakref.WeakKeyDictionary())
    return created


def test_keyless_router_shared_on_a_loop_and_results_rendered(fake_router, loop):
    tool = WebSearchTool()

    first = _on(loop, tool, _config(), query="captain claw", count=3)
    second = _on(loop, tool, _config(), query="again", count=3)

    assert first.success and second.success
    assert [router.kwargs for router in fake_router] == [{"use_environment": False}]
    calls = fake_router[0].result.await_args_list
    assert calls[0].args == ("captain claw",)
    assert calls[0].kwargs == {"max_results": 3, "timeout": 20.0, "data_apis": False}
    assert "[SEARCH ENGINE: WebRouter]" in first.content
    assert "[RESULTS: 2]" in first.content
    assert "Snippet: desc" in first.content
    assert "No URL" not in first.content
    assert "/go/v1/x" not in first.content


def test_each_event_loop_gets_its_own_router(fake_router):
    tool = WebSearchTool()
    loops = [asyncio.new_event_loop() for _ in range(2)]
    try:
        for each in loops + loops:
            assert _on(each, tool, _config(), query="loop").success
    finally:
        for each in loops:
            each.close()
    assert len(fake_router) == 2


def test_router_errors_become_a_failed_result(fake_router, loop):
    tool = WebSearchTool()
    _on(loop, tool, _config(), query="warm up")
    fake_router[0].result.side_effect = RuntimeError("all providers down")

    result = _on(loop, tool, _config(), query="q")

    assert not result.success
    assert "all providers down" in result.error


def test_missing_package_gives_install_hint(monkeypatch, loop):
    monkeypatch.setitem(sys.modules, "web_router", None)

    result = _on(loop, WebSearchTool(), _config(), query="q")

    assert not result.success
    assert "pip install 'captain-claw[webrouter]'" in result.error
