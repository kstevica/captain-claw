"""Tests for the Tapline provider of the web_search tool."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from captain_claw.tools.web_search import WebSearchTool


def _response(payload):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def _page(start, n, next_cursor=None):
    return {
        "results": [
            {
                "title": f"T{i}",
                "url": f"https://t{i}.example",
                "description": f"desc {i}",
                "source": {"name": f"Site {i}"},
                "age_label": "2 days ago",
            }
            for i in range(start, start + n)
        ],
        "pagination": {"next_cursor": next_cursor},
    }


def _config(**fields):
    search = SimpleNamespace(
        provider="tapline", tapline_api_key="tk", max_results=10, timeout=20, via_chrome=False
    )
    for key, value in fields.items():
        setattr(search, key, value)
    return SimpleNamespace(tools=SimpleNamespace(web_search=search))


def _run(tool, cfg, **kwargs):
    with patch("captain_claw.tools.web_search.get_config", return_value=cfg):
        return asyncio.run(tool.execute(**kwargs))


def test_sends_key_and_maps_results(monkeypatch):
    monkeypatch.delenv("TAPLINE_API_KEY", raising=False)
    tool = WebSearchTool()
    tool.client = MagicMock()
    page = _page(1, 2)
    page["results"].append({"title": "No URL", "description": "dropped"})
    tool.client.get = AsyncMock(return_value=_response(page))

    result = _run(tool, _config(), query="captain claw", country="DE", search_lang="de",
                  freshness="pw", safesearch="strict")

    assert result.success
    args, kwargs = tool.client.get.call_args
    assert args[0] == "https://api.tapline.sh/v1/brave-search/search"
    assert kwargs["headers"]["X-API-Key"] == "tk"
    assert kwargs["params"] == {
        "query": "captain claw", "safe_search": "strict", "country": "de",
        "search_language": "de", "freshness": "past_week",
    }
    assert "[SEARCH ENGINE: Tapline]" in result.content
    assert "[RESULTS: 2]" in result.content
    assert "Source: Site 1 · 2 days ago" in result.content
    assert "Snippet: desc 2" in result.content
    assert "No URL" not in result.content


def test_unsupported_country_and_language_are_dropped(monkeypatch):
    monkeypatch.delenv("TAPLINE_API_KEY", raising=False)
    tool = WebSearchTool()
    tool.client = MagicMock()
    tool.client.get = AsyncMock(return_value=_response(_page(1, 1)))

    _run(tool, _config(), query="q", country="HR", search_lang="hr")

    params = tool.client.get.call_args.kwargs["params"]
    assert "country" not in params
    assert "search_language" not in params


def test_count_past_20_follows_the_cursor(monkeypatch):
    monkeypatch.delenv("TAPLINE_API_KEY", raising=False)
    tool = WebSearchTool()
    tool.client = MagicMock()
    tool.client.get = AsyncMock(
        side_effect=[_response(_page(1, 20, "c2")), _response(_page(21, 20, "c3"))]
    )

    result = _run(tool, _config(), query="q", count=30)

    assert tool.client.get.call_count == 2
    assert tool.client.get.call_args.kwargs["params"]["cursor"] == "c2"
    assert "[RESULTS: 30]" in result.content
    assert "30. T30" in result.content


def test_env_key_is_used(monkeypatch):
    monkeypatch.setenv("TAPLINE_API_KEY", "from-env")
    tool = WebSearchTool()
    tool.client = MagicMock()
    tool.client.get = AsyncMock(return_value=_response(_page(1, 1)))

    _run(tool, _config(tapline_api_key=""), query="q")

    assert tool.client.get.call_args.kwargs["headers"]["X-API-Key"] == "from-env"


def test_missing_key_fails_without_a_request(monkeypatch):
    monkeypatch.delenv("TAPLINE_API_KEY", raising=False)
    tool = WebSearchTool()
    tool.client = MagicMock()
    tool.client.get = AsyncMock()

    result = _run(tool, _config(tapline_api_key=""), query="q")

    assert not result.success
    assert "TAPLINE_API_KEY" in result.error
    tool.client.get.assert_not_called()
