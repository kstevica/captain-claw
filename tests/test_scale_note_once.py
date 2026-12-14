"""The scale loop's hand-back note is read once, and reference links are not a list.

A research task named three places to look (a search page, a search pattern
with ``?q=...``, a browse page). The list extractor said "no list work", yet
the link fallback made the three links a worklist: the scale loop fetched them,
got the site's rate-limit notice three times, summarised each notice as a
"FAILED" section and counted 3 of 3 processed. Then "[Scale loop completed] …
provide a concise final summary" was appended as the last word of every later
call of the turn, and the model answered it on every step.

Now: the note is one message in the turn's history; links that are patterns to
fill in are not items; an extractor's explicit "no" takes a long paste of links
to overrule; a bot check or rate-limit page is a failed read.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from captain_claw import agent_orchestration_mixin as aom
from captain_claw import context_spill
from captain_claw.agent import Agent
from captain_claw.agent_completion_mixin import AgentCompletionMixin
from captain_claw.agent_scale_detection_mixin import AgentScaleDetectionMixin
from captain_claw.agent_scale_loop_mixin import AgentScaleLoopMixin
from captain_claw.config import get_config, set_config
from captain_claw.llm import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from captain_claw.session import Session
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

NOTE = "[Scale loop completed]"
RATE_LIMIT_PAGE = (
    "[URL: https://data.example.org/search/]\n[Status: 200]\n\n"
    "Request Rate Threshold Exceeded\n\nYour request rate has exceeded the "
    "limit for automated access. Please declare your traffic."
)


@pytest.fixture(autouse=True)
def _workspace_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = get_config()
    cfg = original.model_copy(deep=True)
    cfg.workspace.path = str(tmp_path)
    # A model that takes tool results back, whatever this machine's config says.
    cfg.model.provider = "ollama"
    cfg.model.model = "llama3.2"
    set_config(cfg)
    yield
    set_config(original)


# ── links that are a list, and links that are not ────────────────────


def test_a_pattern_link_and_sentence_punctuation_are_not_items():
    urls = [
        "https://data.example.org/search/",
        "https://api.example.org/search-index?q=...",
        "https://data.example.org/browse?action=getcompany&SIC=2851.",
    ]
    assert aom._worklist_urls(urls) == [
        "https://data.example.org/search/",
        "https://data.example.org/browse?action=getcompany&SIC=2851",
    ]
    # Two real links: where to look, below the list threshold.
    assert len(aom._worklist_urls(urls)) < aom._MIN_INPUT_URLS_FOR_LIST


@pytest.mark.parametrize("url", [
    "https://api.example.org/users/{id}",
    "https://api.example.org/items/<item>",
    "https://api.example.org/search?q=…",
])
def test_links_to_fill_in_are_dropped(url):
    assert aom._worklist_urls([url]) == []


def test_the_same_link_with_and_without_a_full_stop_is_one_link():
    assert aom._worklist_urls(
        ["https://example.org/a", "https://example.org/a.", "https://example.org/b,"]
    ) == ["https://example.org/a", "https://example.org/b"]


def test_an_explicit_no_from_the_extractor_takes_many_links_to_overrule():
    assert aom._min_input_urls_for_list({"enabled": False}) == aom._MIN_INPUT_URLS_FOR_LIST
    assert aom._min_input_urls_for_list(None) == aom._MIN_INPUT_URLS_FOR_LIST
    said_no = {"enabled": False, "no_list_work": True}
    assert aom._min_input_urls_for_list(said_no) == aom._MIN_INPUT_URLS_AFTER_NO_LIST
    assert aom._MIN_INPUT_URLS_AFTER_NO_LIST > 5


class _ExtractorProvider(LLMProvider):
    def __init__(self, reply: str):
        self.reply = reply

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        return LLMResponse(content=self.reply)

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text)


@pytest.mark.parametrize(("reply", "said_no"), [
    (json.dumps({"has_list_work": False, "members": [], "confidence": "low"}), True),
    ('{"has_list_work": true, "members": ["https://example.org/a", "https://exa', False),
    ("I could not tell.", False),
])
@pytest.mark.asyncio
async def test_the_plan_says_when_the_extractor_answered_no(reply, said_no):
    agent = Agent(provider=_ExtractorProvider(reply))
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    plan = await agent._generate_list_task_plan(
        user_input="research royalty rates and build a table of the agreements you find",
        context_excerpt="",
        turn_usage=agent._empty_usage(),
    )
    assert plan["enabled"] is False
    assert bool(plan.get("no_list_work")) is said_no


# ── the hand-back note ───────────────────────────────────────────────


def test_note_wording():
    done = aom._scale_done_note({"processed": 2, "total": 3}, "out.md")
    assert done.startswith(f"{NOTE} 2 of 3 items processed. Output file: out.md.")
    assert "ORIGINAL user request" in done

    nothing = aom._scale_done_note({"processed": 0, "total": 3, "failed": 3})
    assert "None of the 3 items could be read" in nothing
    assert "final summary" not in nothing

    skipped = aom._scale_done_note({"processed": 0, "total": 4, "skipped_unresolvable": True})
    assert skipped.startswith("[Scale loop skipped]")
    assert "things to create" in skipped


class _PageTool(Tool):
    name = "web_fetch"
    description = "Fetch a page"
    parameters = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}

    async def execute(self, **kwargs) -> ToolResult:
        url = str(kwargs.get("url", ""))
        return ToolResult(success=True, content=f"[URL: {url}]\n[Status: 200]\n\nA long article about {url}.")


class _WriteTool(Tool):
    name = "write"
    description = "Write a file"
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"},
                       "append": {"type": "boolean"}},
        "required": ["path", "content"],
    }

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, content=f"Wrote {kwargs.get('path')}")


class _NoteTool(Tool):
    name = "lookup"
    description = "Look something up"
    parameters = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, content=f"found {kwargs.get('q')}")


class _ScaleThenStepsProvider(LLMProvider):
    """Extractor → three link members; main loop → two tool steps, then a reply."""

    LINKS = ["https://example.org/alpha", "https://example.org/beta", "https://example.org/gamma"]

    def __init__(self):
        self.main_calls: list[list[Message]] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        system_text = (messages[0].content if messages else "").lower()
        if "list-task extractor" in system_text:
            return LLMResponse(content=json.dumps({
                "has_list_work": True, "members": self.LINKS,
                "per_member_action": "summarize each page",
                "recommended_strategy": "direct", "confidence": "high",
                "output_strategy": "single_file", "final_action": "reply",
            }))
        if not tools:
            return LLMResponse(content="Summary of the page: alpha, beta and gamma are covered.")
        self.main_calls.append(list(messages))
        step = len(self.main_calls)
        if step <= 2:
            return LLMResponse(content="", tool_calls=[
                ToolCall(id=f"c{step}", name="lookup", arguments={"q": f"detail {step}"})])
        return LLMResponse(content=(
            "Done. https://example.org/alpha, https://example.org/beta and "
            "https://example.org/gamma are summarised: alpha, beta, gamma."))

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text)


def _text(msg: Message) -> str:
    return msg.content if isinstance(msg.content, str) else json.dumps(msg.content, default=str)


@pytest.mark.asyncio
async def test_the_note_is_in_the_history_once_and_never_the_last_word_again():
    provider = _ScaleThenStepsProvider()
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = SimpleNamespace(save_session=_save)
    registry = ToolRegistry()
    for tool in (_PageTool(), _WriteTool(), _NoteTool()):
        registry.register(tool)
    agent.tools = registry

    await agent.complete(
        "Summarize each of these pages into one file, then look up two details: "
        + " ".join(provider.LINKS)
    )

    assert len(provider.main_calls) >= 3, "the scale loop should hand back to the main loop"
    for call in provider.main_calls:
        carrying = [m for m in call if NOTE in _text(m)]
        assert len(carrying) == 1, "the note is one message of the turn's history"
    # Call 1 reads it as the latest word; after that the model's own steps follow it.
    assert NOTE in _text(provider.main_calls[0][-1])
    for call in provider.main_calls[1:]:
        assert NOTE not in _text(call[-1])
    stored = [m for m in agent.session.messages
              if m.get("role") == "user" and NOTE in str(m.get("content", ""))]
    assert len(stored) == 1


async def _save(session):
    return None


# ── a blocked page is a failed read ──────────────────────────────────


def test_rate_limit_and_bot_check_pages_are_challenge_pages():
    assert context_spill.challenge_page(RATE_LIMIT_PAGE)
    assert context_spill.challenge_page(
        "Your Request Originates from an Undeclared Automated Tool\n\nPlease declare your traffic.")
    assert context_spill.challenge_page("Just a moment...\nChecking your browser")
    assert not context_spill.challenge_page("A report on paint makers and their licence terms. " * 20)
    # A long page that merely mentions the words is a page.
    assert not context_spill.challenge_page("captcha " + "text " * 4000)
    assert not context_spill.shareable_page(RATE_LIMIT_PAGE + " filler" * 400)


class _Result:
    def __init__(self, success=True, content="", error=""):
        self.success, self.content, self.error = success, content, error


class _Loop(AgentScaleLoopMixin, AgentScaleDetectionMixin, AgentCompletionMixin):
    """Duck-typed agent: the real loop, stubbed tools and model."""

    def __init__(self, base, blocked=()):
        self.tools = SimpleNamespace(
            runtime_base_path=base, has_tool=lambda name: True, register=lambda *a, **k: None)
        self.workspace_base_path = base
        self.session = SimpleNamespace(messages=[], id="s1")
        self.blocked = set(blocked)
        self.model_calls = 0

    def _emit_tool_output(self, *a, **k):
        pass

    def _emit_thinking(self, *a, **k):
        pass

    def _count_tokens(self, text):
        return len(text or "") // 4

    def _chunked_processing_needed(self, *a, **k):
        return False

    async def _persist_scale_item_for_team(self, *a, **k):
        return None

    async def _complete_with_guards(self, *a, **k):
        self.model_calls += 1
        return SimpleNamespace(content="a digest of the page", usage={})

    async def _execute_tool_with_guard(self, *, name, arguments, **kw):
        if name == "write":
            return _Result(True, "written")
        url = str(arguments.get("url", ""))
        if url in self.blocked:
            return _Result(True, RATE_LIMIT_PAGE)
        return _Result(True, f"[URL: {url}]\n[Status: 200]\n\n" + "Real page text. " * 40)


def _arm(loop, items):
    loop._scale_progress = {
        "items": list(items), "done_items": set(), "_output_strategy": "single_file",
        "_output_file": "out.md", "_final_action": "write_file",
    }


@pytest.mark.asyncio
async def test_a_blocked_page_is_a_failed_item_and_is_never_summarised(tmp_path):
    good = ["https://example.org/report", "https://example.org/terms"]
    blocked = "https://data.example.org/search/"
    loop = _Loop(tmp_path, blocked={blocked})
    _arm(loop, [good[0], blocked, good[1]])
    res = await loop._run_scale_micro_loop(
        task_description="summarize each page", output_file="out.md", turn_usage={})
    assert res["processed"] == 2 and res["failed"] == 1
    assert loop.model_calls == 2                       # the notice never reached the model
    failed = loop._scale_progress["failed_items"]
    assert list(failed) == [blocked]
    assert "rate-limit" in failed[blocked]


@pytest.mark.asyncio
async def test_when_every_page_is_blocked_nothing_counts_as_processed(tmp_path):
    items = ["https://data.example.org/search/", "https://data.example.org/browse",
             "https://api.example.org/index"]
    loop = _Loop(tmp_path, blocked=set(items))
    _arm(loop, items)
    res = await loop._run_scale_micro_loop(
        task_description="summarize each page", output_file="out.md", turn_usage={})
    assert res["processed"] == 0 and res["failed"] == 3
    assert loop.model_calls == 0
    assert "None of the 3 items could be read" in aom._scale_done_note(res)
