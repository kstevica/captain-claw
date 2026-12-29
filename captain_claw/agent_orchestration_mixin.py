"""Main request orchestration (complete/stream) for Agent.

This mixin contains the core ``complete()`` and ``stream()`` methods that
drive the agent's turn-level loop.  Scale detection, advisory injection,
deferred init, and micro-loop summary building have been moved to
``AgentScaleDetectionMixin``.  Completion gate, finalization, and coverage
validation have been moved to ``AgentCompletionMixin``.
"""

import asyncio
import itertools
import json
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, AsyncIterator, Callable

from captain_claw.agent_scale_detection_mixin import _build_scale_advisory
from captain_claw.agent_stuck import (
    MSG_BUDGET_EXHAUSTED,
    MSG_RETRIES_EXHAUSTED,
    MSG_STUCK,
    budget_partial,
)
from captain_claw import (
    drive, fabrication_guard, jev_course, jev_narration, jev_progress, loop_guards, mac_ledger,
    mail_authority, msg_origin,
    task_course,
    turn_deliverables,
    turn_register,
)
from captain_claw.config import get_config
from captain_claw.exceptions import GuardBlockedError, LLMAPIError, LLMError
from captain_claw.llm import Message, is_reasoning_backfill_placeholder
from captain_claw.logging import get_logger


log = get_logger(__name__)
# Background saves of a turn's course record (kept referenced until done).
_COURSE_SAVES: set[asyncio.Task] = set()

MAX_FABRICATION_RETRIES = fabrication_guard.MAX_FABRICATION_RETRIES

# The stuck detector's warm-up (no stuck verdict before iteration N/2) is sized on
# the agent's default budget, not a raised one: a worker given 300 iterations for
# real progress must still be stopped ~iteration 26 when it is going nowhere.
_STUCK_WARMUP_SCALE = 40

# The links in a message that make it a list to work through (each link one
# item), when the list extractor found fewer: below this they are references.
_MIN_INPUT_URLS_FOR_LIST = 3
# The list extractor read the message and answered "no list work": a handful
# of links are then where to look ("search here", "the form is at …"), and
# only a long paste of links still reads as a list it may have missed.
_MIN_INPUT_URLS_AFTER_NO_LIST = 8
# A link with one of these is a pattern to fill in ("…/search?q=...",
# "…/users/{id}"), not a page to fetch.
_URL_PLACEHOLDER_MARKS = ("...", "…", "{", "<")


def _worklist_urls(urls: list[str]) -> list[str]:
    """The links of a message that can be fetched as they stand.

    Drops patterns to fill in and the sentence punctuation a link picked up
    ("…&SIC=2851."), so three "where to look" links — one of them a search
    pattern — no longer count as a three-item list.
    """
    seen: set[str] = set()
    out: list[str] = []
    for raw in urls or []:
        url = str(raw or "").strip()
        if not url or any(mark in url for mark in _URL_PLACEHOLDER_MARKS):
            continue
        url = url.rstrip(".,;:!?")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(url)
    return out


def _min_input_urls_for_list(list_task_plan: dict[str, Any] | None) -> int:
    """How many links make a message a list, given what the extractor said."""
    if isinstance(list_task_plan, dict) and list_task_plan.get("no_list_work"):
        return _MIN_INPUT_URLS_AFTER_NO_LIST
    return _MIN_INPUT_URLS_FOR_LIST


def _scale_done_note(micro_result: dict[str, Any] | None, output_file: str = "") -> str:
    """What the model is told, once, when the scale loop hands the turn back."""
    result = micro_result or {}
    processed = int(result.get("processed", 0) or 0)
    total = int(result.get("total", 0) or 0)
    if result.get("skipped_unresolvable"):
        return (
            f"[Scale loop skipped] The {total} listed items are things to "
            "create, not sources to read, so nothing was processed.\n\n"
            "Carry on with the ORIGINAL user request yourself."
        )
    if processed <= 0:
        return (
            f"[Scale loop completed] None of the {total} items could be read, "
            "so nothing was processed for them.\n\nCarry on with the ORIGINAL "
            "user request yourself: those items may only be places to look, "
            "not the work itself."
        )
    return (
        f"[Scale loop completed] {processed} of {total} items processed."
        + (f" Output file: {output_file}." if output_file else "")
        + "\n\nNow review the ORIGINAL user request and continue "
        "with any remaining steps not handled by the scale "
        "processing (e.g. summarising the output, emailing, "
        "analysing, charting). If all steps are already "
        "complete, provide a concise final summary."
    )


# Context-overflow wordings that carry no parseable numbers (Anthropic, Gemini,
# llama.cpp, Moonshot, newer OpenAI) — the governor still re-cuts and tightens.
_CONTEXT_OVERFLOW_HINTS = (
    "context_length_exceeded", "context length", "context window", "maximum context",
    "prompt is too long", "input is too long", "too many tokens", "exceeds the context",
    "exceed context", "exceeds context", "input token count", "n_ctx",
    "exceeds the available context", "exceed_context_size", "context size",
)


def _looks_like_context_overflow(message: str) -> bool:
    """Whether a lowercased provider error reads like a context overflow."""
    return any(hint in message for hint in _CONTEXT_OVERFLOW_HINTS)


def _budget_extends(
    recent_progress: bool, remaining_work: bool, soft_limit: int, free_limit: int,
    *, judge_available: bool,
) -> bool:
    """Whether a turn at its step limit gets more steps without asking a judge.

    Progress earns them: freely below *free_limit* (twice the planned budget),
    and beyond it while work is still open. Past that a judge (Jev) decides
    when one is available; with none, progress alone is enough up to the hard
    ceiling — most decks have no Jev, and a working turn was cut off with "I
    wasn't able to fully complete this request" in the middle of the job.
    No progress → no free steps (the stuck detector handles the spinning).
    """
    if not recent_progress:
        return False
    return remaining_work or soft_limit < free_limit or not judge_available


def _floating_ceiling() -> int:
    """A spawner's floating step budget (``CLAW_FLOATING_BUDGET``, Bat's workers):
    a turn that keeps making progress keeps going, up to this far ceiling. 0 when
    not set."""
    import os
    try:
        value = int(str(os.environ.get("CLAW_FLOATING_BUDGET", "")).strip() or 0)
    except ValueError:
        return 0
    return max(0, min(value, 100_000))


def _turn_limits(planned: int, level: drive.DriveLevel | None = None) -> tuple[int, int]:
    """A turn's hard ceiling and the point up to which progress alone extends it
    (past it, Jev decides where set up). Set by the turn's Drive level
    (drive.py); at Diligent, generous by design: 4x planned, at most 300. With
    a floating budget, progress alone extends it all the way to that budget's
    ceiling: cutting a working turn off is the worse failure, and the stuck
    detector, not this budget, stops one going nowhere."""
    level = level or drive.current()
    hard = max(planned, min(level.step_ceiling_cap, planned * level.step_ceiling_multiplier))
    free = planned * level.free_extension_multiplier
    floating = _floating_ceiling()
    if floating:
        hard = max(hard, floating)
        free = hard
    return hard, free


def _stuck_warmup(base_iterations: int, soft_iterations: int) -> int:
    """First iteration at which a run of stagnant iterations counts as stuck."""
    return max(2, min(base_iterations, soft_iterations, _STUCK_WARMUP_SCALE) // 2)


# Phrases signalling the model emitted its REASONING / decision *about*
# answering instead of the answer itself — a "preamble" it should continue
# past. Real answers rarely open by narrating "the user is asking…" or stack
# multiple of these decision statements, so detection stays high-precision.
_PREAMBLE_META_STARTS = (
    "the user is asking", "the user wants", "the user is requesting",
    "the user asked", "the user's question", "the user would like",
    "the user is looking", "the user needs",
)
_PREAMBLE_DECISION_MARKERS = (
    "i can answer this", "i can answer that", "i'll answer", "i will answer",
    "let me answer", "i can provide this from", "from my existing knowledge",
    "without needing to do additional", "without additional research",
    "no need to search", "don't need to search", "do not need to search",
    "this is a straightforward knowledge question", "this is a simple question",
    "i can help with this directly", "i can answer from my", "answer this directly",
)


def _looks_like_planning_preamble(text: str) -> bool:
    """True if a short text-only response is the model's reasoning/decision
    *about* answering rather than the answer itself (e.g. "The user is asking…
    I can answer this from my knowledge without searching."). Conservative:
    only a meta opener, or ≥2 decision markers in a short message."""
    t = (text or "").strip()
    if not t or len(t) > 700:
        return False
    low = t.lower()
    if low.startswith(_PREAMBLE_META_STARTS):
        return True
    n = sum(1 for m in _PREAMBLE_DECISION_MARKERS if m in low)
    return n >= 2 and len(t) < 400


def _strip_planning_preamble(text: str) -> str:
    """Drop a leading reasoning/meta preamble, returning the substantive
    remainder (or '' if the whole message was preamble). Lets us ship the
    real answer hiding behind a "The user is asking… I can answer this…"
    opener instead of nudging the model and burning an iteration."""
    t = (text or "").strip()
    if not t:
        return ""
    parts = _re.split(r"(?<=[.!?])\s+", t)
    kept: list[str] = []
    dropping = True
    for p in parts:
        low = p.strip().lower()
        if dropping and (
            low.startswith(_PREAMBLE_META_STARTS)
            or any(m in low for m in _PREAMBLE_DECISION_MARKERS)
        ):
            continue
        dropping = False
        kept.append(p)
    return " ".join(kept).strip()


def _looks_like_leaked_plan_json(text: str) -> bool:
    """True if the final response is raw internal planning/contract JSON that
    leaked as the user-facing answer. Weak models sometimes echo the task
    contract ({"summary":…, "tasks":[…], "requirements":[…]}) instead of
    actually answering. We catch it and nudge for a real reply."""
    t = (text or "").strip()
    if not t:
        return False
    # Tolerate a ```json fence.
    if t.startswith("```"):
        t = t.strip("`").lstrip()
        if t[:4].lower() == "json":
            t = t[4:].lstrip()
    if not t.startswith("{"):
        return False
    try:
        obj = json.loads(t)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    keys = {str(k).lower() for k in obj.keys()}
    # Contract/plan shape: a task list plus requirements/summary/etc.
    return "tasks" in keys and bool(
        keys & {"requirements", "summary", "prefetch_urls", "checks"}
    )

# Tools that bring in new external / document content and may warrant
# deferred scale re-extraction.  Lightweight tools like datastore, glob,
# shell, todo do NOT qualify — they return structured local data that
# should never trigger the research micro-loop.
_CONTENT_FETCH_TOOLS: frozenset[str] = frozenset({
    "web_fetch", "web_get", "read",
    "pdf_extract", "docx_extract", "pptx_extract",
    "xlsx_extract", "pocket_tts",
})

# ── Eco-mode: core tools always sent with full definitions ──
# Google tools are listed here so they're always offered to the LLM when
# present, but they only reach ``tool_defs`` after passing the
# ``requires_google`` gate in the registry — so when Google OAuth is
# disconnected they're filtered out upstream and never kept regardless.
# Session metadata key of eco mode's kept set (see _eco_kept_tools).
_ECO_STATE_KEY = "eco_tools"
_ECO_CORE_TOOLS: frozenset[str] = frozenset({
    "shell", "read", "write", "edit", "glob", "grep",
    "web_fetch", "web_search",
    "google_mail", "google_drive", "google_calendar",
    "microsoft_mail", "microsoft_onedrive", "microsoft_calendar",
    "imap_mail",
    "whatsapp_send_file", "intentions",
    # Memory: "remember that…" comes in any language ("zapamti to"). Without
    # the schema the agent told the user it had no memory tool, or claimed
    # it had saved a fact it never stored.
    "insights",
    # The owner's documents: "what does the policy say…" comes in any
    # language too, and the tool only shows when there are documents.
    "knowledge",
    # Scheduling: cron self-describes as a frozen/always-available tool, and
    # scheduling requests arrive in any language ("za 5 minuta", "in 5 min").
    # The English-only intent patterns can't catch those, so keep cron in core
    # — otherwise eco strips its schema and the agent can't defer, it just acts
    # immediately. (See cron_tool.py "Frozen tool (always available)".)
    "cron",
    # Vision: always offer image_vision/video_vision so attached media can be
    # analysed regardless of the caption's language (eco patterns are English).
    "image_vision", "video_vision",
    # Fleet awareness: always let an agent see/consult/delegate to peers.
    # ``flight_deck`` self-discovers peers via /fd/fleet, so it works
    # whenever FD_URL is set and a peer is running. Without this, eco mode
    # hides it and the agent wrongly reports it "can't reach other agents".
    "flight_deck",
    # Jev-first: judgments come up in any task and any language, so the schema
    # is always sent; the registry still hides jev until the owner has a key.
    "jev",
    # "Remember that" / "what do you know about…" come in any language, and the
    # memory is shared by all of the owner's agents; hidden until one is connected.
    "external_memory",
    # The owner's Telegram: "what's new?" comes in any language. Hidden by the
    # registry unless the owner keeps a Telegram inbox.
    "telegram_inbox",
    # The owner's own WhatsApp, the same way; hidden unless they linked it.
    "whatsapp_web",
    # "What happened while I was away?" comes in any language; hidden without
    # a deck and on a member's turn.
    "line",
    # "Is this on track?" / "what are we working toward?" — the goals are in the
    # prompt; the tool records work against them. Hidden without a deck.
    "course",
    # "Think harder" comes in any language, and the agent raises its own
    # effort mid-task: the schema has to be there to do either.
    "reasoning_effort",
    # "Be more thorough" / "go ambitious on this" too: the Drive level.
    "drive_level",
    # "Use Opus for this" / "switch to something cheaper" too, and the agent
    # may pick a smarter or cheaper model of its provider on its own.
    "model_switch",
    # "Have Codex fix the login test" comes in any language too. Hidden by the
    # registry unless an admin approved the owner for Crew.
    "crew",
    # "Run my invoice reader on this" comes in any language: the person's own
    # tools. Hidden by the registry unless the deck has custom tools on.
    "custom_tools",
    # A decision only the person can make comes up in any task: asking them is
    # one call. Hidden by the registry without a deck.
    "ask_user",
    # "Ask the researcher to dig into this" comes in any language: the team
    # has to be reachable. Hidden without a deck and on a member's turn.
    "colleagues",
    # A public page's visitor: "remind me every day at 10" and "remember I
    # prefer short answers" come in any language, and the agent saves what's
    # worth keeping without being asked. Without the schema the agent told a
    # visitor it had no scheduling tool. Hidden on every turn but a visitor's.
    "visitor_schedule", "visitor_memory",
    # "I ran 5 km today" comes in any language: an app the owner made keeps it.
    # Hidden on every turn but a visitor's or member's with a live app.
    "apps",
})

# ── Nano-mode: barebone tool allowlist for tiny local models. ──
# The agent should solve complex tasks by writing scripts and running
# them via shell rather than driving an LLM-side reasoning chain over
# many specialized tools.  Anything outside this set is hidden from
# the LLM (definitions stripped) when nano mode is active.
_NANO_TOOLS: frozenset[str] = frozenset({
    "shell", "read", "write", "edit", "glob", "grep",
    "web_fetch", "web_search",
    "pdf_extract", "docx_extract", "xlsx_extract", "pptx_extract",
    "datastore", "insights", "personality", "clipboard",
})

# ── Eco-mode: intent-based keyword → tool mapping ──
# When eco mode is active, only core tools get full definitions by default.
# These patterns add extra tools based on keywords detected in the user message.
import os
import re as _re

_ECO_INTENT_PATTERNS: list[tuple[_re.Pattern[str], frozenset[str]]] = [
    # Web & URLs
    (_re.compile(r"https?://|fetch\b|scrape|crawl|web_get", _re.I),
     frozenset({"web_get", "web_fetch", "web_search", "browser"})),
    # Search
    (_re.compile(r"\bsearch\b|\blook\s?up\b|\bfind\s+(?:info|out|about)\b|\bgoogle\b", _re.I),
     frozenset({"web_search", "web_fetch"})),
    # Documents
    (_re.compile(r"\.pdf\b|pdf\b", _re.I),
     frozenset({"pdf_extract", "ocr_pdf", "summarize_files"})),
    # Scans and OCR (EN / HR): read by the local OCR engine, never a script.
    (_re.compile(r"\bscan\w*|\bocr\b|\breceipt|\binvoice|\bskenira\w*|\bsken\w*|\bra[čc]un\w*", _re.I),
     frozenset({"ocr_pdf", "ocr_image", "pdf_extract"})),
    (_re.compile(r"\.docx?\b|word\s+doc", _re.I),
     frozenset({"docx_extract", "docx", "summarize_files"})),
    # Word documents to make or change (EN / HR): redlines, tracked changes,
    # contracts, "a Word file".
    # "Word" as Croatian says it too: u Wordu, Worda, Wordom, wordov dokument.
    (_re.compile(r"\bword(?:u|a|om|ov\w*)?\b|redline|track\w*\s+change|\bcontract|\bugovor\w*|\bdokument\w*"
                 r"|pra[ćc]enj\w*\s+promjen\w*|\brevizij\w*", _re.I),
     frozenset({"docx", "docx_extract"})),
    # Self-assessment / status (EN / HR): what's connected, is it working.
    (_re.compile(r"\bstatus\b|\bhealth\b|self[\s-]?check|diagnos\w*|\bconnect\w*|\bserver\b"
                 r"|\bstanj\w*|\bspoj\w*|\bveze?\b|\bpovezan\w*|\bdijagnost\w*|radi\s+li", _re.I),
     frozenset({"self_check"})),
    # Its own tool calls (EN / HR): what it did, did it really happen.
    (_re.compile(r"\bwhat\s+(?:did|have)\s+you\s+(?:do|done)\b|\bdid\s+(?:it|you)\s+(?:really|actually)\b"
                 r"|\bactivity\b|\btool\s+calls?\b|\bovernight\b|\bkeeps?\s+failing\b"
                 r"|\b[šs]t[ao]\s+si\s+(?:radi|naprav|posla)\w*|\bjesi\s+li\s+(?:stvarno|zaista|posla)\w*", _re.I),
     frozenset({"activity"})),
    # Workbooks to read, make or change (EN / HR).
    (_re.compile(r"\.xls[xmb]?\b|spreadsheet|excel|workbook|financial\s+model"
                 r"|\btablic\w*|\bprora[čc]un\w*", _re.I),
     frozenset({"xlsx", "xlsx_extract", "summarize_files"})),
    # Decks to read, make or change (EN / HR).
    (_re.compile(r"\.p[po]t[xm]?\b|presentation|powerpoint|slides?\b|\bdeck\b|pitch"
                 r"|\bprezentacij\w*|\bslajd\w*", _re.I),
     frozenset({"pptx", "pptx_extract", "summarize_files"})),
    (_re.compile(r"summar\w+\s+files|review\s+(?:all|the|these)\s+(?:files|documents|docs|folder)", _re.I),
     frozenset({"summarize_files", "pdf_extract", "docx_extract", "xlsx_extract", "pptx_extract"})),
    # Images
    (_re.compile(r"\bimage\b|\bphoto\b|\bpicture\b|\bscreenshot\b|\bdraw\b|\bgenerate\s+(?:an?\s+)?image", _re.I),
     frozenset({"image_gen", "image_ocr", "ocr_image", "image_vision", "screen_capture", "image_manipulation"})),
    # Pictures to change (EN / HR): resize, crop, join, stamp, convert — the
    # image_manipulation tool, never a Pillow or ImageMagick script.
    (_re.compile(r"\b(?:images|photos|pictures|pics?|screenshots|logos?|thumbnails?|stickers?|memes?|banners?)\b"
                 r"|\.(?:png|jpe?g|webp|gif|bmp|tiff?|ico|avif)\b|\bresiz\w*|\bcrop\w*|\brotat\w*|\bcollage"
                 r"|\bwatermark\w*|\bside[\s-]by[\s-]side\b|\banimated\s+gif|\bgrayscale|\bgreyscale"
                 r"|\bslik\w*|\bfotografij\w*|\bfotk\w*|\bkola[žz]\w*|\bvodeni\w*\s+[žz]ig\w*|\bizre[žz]\w*"
                 r"|\bobreži\w*|\brotiraj\w*|\bzarotiraj\w*", _re.I),
     frozenset({"image_manipulation", "image_vision"})),
    # Charts and other visuals (EN / HR): HTML rendered to a page + PNG.
    (_re.compile(r"\bchart|\bgraph|\bplot\b|\bdiagram|\bvisuali[sz]|\bdashboard|\binfographic"
                 r"|\bhistogram|\bheatmap|\bgantt|\bflowchart|\bmind\s?map"
                 r"|\bgraf\w*|\bdijagram\w*|\bvizualiz\w*|\bkart[aeiu]\b", _re.I),
     frozenset({"visualize"})),
    # Email
    (_re.compile(r"\bemail\b|\bmail\b|\bgmail\b|\boutlook\b|\bdraft\b|\bsend\s+(?:a\s+)?message\b", _re.I),
     frozenset({"send_mail", "google_mail", "microsoft_mail", "imap_mail"})),
    # Attachments (EN / HR): google_mail / google_drive name the reader for a
    # saved file — the extract tools and image_vision must be in the schema.
    (_re.compile(r"\battach\w*|\bprilo[gzž]\w*|\bprivi[tc]\w*", _re.I),
     frozenset({"google_mail", "microsoft_mail", "imap_mail", "pdf_extract", "docx_extract",
                "xlsx_extract", "xlsx", "pptx_extract", "pptx", "image_vision"})),
    # Calendar
    (_re.compile(r"\bcalendar\b|\bschedule\b|\bmeeting\b|\bagenda\b|\bevent\b", _re.I),
     frozenset({"google_calendar", "microsoft_calendar"})),
    # Memory (EN / HR / SR): remember, recall, what do you know about me.
    # `insights` is core; these are the rest of the memory layers.
    (_re.compile(r"\bremember\w*|\bmemor\w*|\brecall\b|\bforget\b|\bzapamti\w*|\bupamti\w*"
                 r"|\bpam[tć]\w*|\bpamc\w*|\bsje[ćc]a\w*|\bse[ćc]a\w*", _re.I),
     frozenset({"personality", "typesense", "topics"})),
    # NOTE: cron is intentionally NOT matched here — it lives in _ECO_CORE_TOOLS
    # so scheduling works in any language, not just the English cues above.
    # Google Drive
    (_re.compile(r"\bdrive\b|\bgoogle\s+d(oc|rive)\b|\bshared\s+folder\b", _re.I),
     frozenset({"google_drive"})),
    # OneDrive / SharePoint
    (_re.compile(r"\bone\s?drive\b|\bsharepoint\b", _re.I),
     frozenset({"microsoft_onedrive"})),
    # Jev (TypeSafe) — calibrated judgments about text
    (_re.compile(r"\bjev\b|typesafe", _re.I),
     frozenset({"jev"})),
    # Data & database
    (_re.compile(r"\bdatastore\b|\bdatabase\b|\btable\b|\bsql\b|\binsert\b|\bquery\b", _re.I),
     frozenset({"datastore", "direct_api"})),
    # Browser automation
    (_re.compile(r"\bbrowser\b|\blogin\b|\bclick\b|\bnavigate\b|\bweb\s+app\b", _re.I),
     frozenset({"browser", "web_playbook"})),
    # Everyday asks a web playbook knows (tools/web_playbook.py): how long from
    # A to B, where's my parcel, flights, invoices, bookings, prices.
    (_re.compile(r"\bhow\s+(?:long|far)\b|\bwhere(?:'s|\s+is)\s+my\b|\btrack(?:ing)?\b|\bparcel\b|\bpackage\b|"
                 r"\bflights?\b|\btrains?\b|\bferr(?:y|ies)\b|\binvoices?\b|\breceipts?\b|\bstatements?\b|"
                 r"\bbook(?:ing)?\s+a\b|\breserv|\bsubscriptions?\b|\bcheapest\b|\bprice\s+of\b|"
                 r"\bopen\s+now\b|\bopening\s+hours\b|\bplaybook\b|\bvignettes?\b|\bvinjet\w*|\btolls?\b|"
                 r"\bcestarin\w*", _re.I),
     frozenset({"web_playbook", "browser"})),
    # Hosting / publishing a VFS folder to the web. Without this, eco mode
    # strips the `hosting` tool's schema and the agent — knowing only that a
    # hosting capability exists — hallucinates it as a shell command or reaches
    # for external hosts (surge/vercel/ngrok) outside our sandbox. Surface the
    # in-sandbox tools instead. /vfs/ and /vfs-apps/ are our own served paths.
    (_re.compile(
        r"\bhost(?:ing)?\b|\bpublish\b|\bdeploy\b|\bgo\s+live\b|\bput\s+(?:it\s+)?online\b"
        r"|\bpublic\s+url\b|\bserve\b|/vfs(?:-apps)?/", _re.I),
     frozenset({"hosting", "app_runner"})),
    # Public file links ("share that file", "give me a link to the report",
    # HR "podijeli", "javni link", "poveznica").
    (_re.compile(
        r"\bshar(?:e|ed|es|ing|eable)\b|\bpublic\b|\bpublish\w*|\blinks?\b|\bpodijel\w*|\bpoveznic\w*"
        r"|\bjavn\w*\s+link", _re.I),
     frozenset({"public_link"})),
    # Anonymization (EN / HR "anonimiz…", "osobni podaci", "zacrni").
    (_re.compile(
        r"\banonymi[sz]\w*|\bpseudonymi[sz]\w*|\bde-?identif\w*|\bredact\w*|\bpii\b|\bgdpr\b"
        r"|\bpersonal\s+(?:data|information|details)|\bprivate\s+data|\banonimiz\w*|\bpseudonimiz\w*"
        r"|\bosobn\w*\s+podat\w*|\bzacrn\w*|\bvault\b|⟦[A-Z_]+_\d+⟧", _re.I),
     frozenset({"anonymize"})),
    # Linked systems: a message to a system the owner linked to this agent
    # (EN / HR "sustav").
    (_re.compile(r"\blinked\s+system|\bsystems?\b|\bcrm\b|\bwebhook\b|\bsustav\w*", _re.I),
     frozenset({"linked_system"})),
    # Other people's agents over A2A (EN / HR "drugi agent", "vanjski agent").
    (_re.compile(r"\ba2a\b|\bagent\s*cards?\b|\b(?:other|their|remote|external|partner|outside)\s+(?:ai\s+)?agents?\b"
                 r"|\b(?:drug\w*|vanjsk\w*|partnersk\w*)\s+agent\w*", _re.I),
     frozenset({"a2a"})),
    # The watch's background picture (EN / HR "pozadina").
    (_re.compile(r"\bwallpaper\b|\bbackground\b|\bpozadin\w*|\bstopwatch\b", _re.I),
     frozenset({"watch_background"})),
    # Audio / TTS
    (_re.compile(r"\bspeak\b|\bsay\b|\baudio\b|\btts\b|\bvoice\b|\bread\s+aloud\b", _re.I),
     frozenset({"pocket_tts", "audio"})),
    # Speech-to-text (EN / HR) and audio files: the Soniox audio tool
    (_re.compile(r"transcri\w*|transkri\w*|\bspeech\b|\brecording\b|\bpodcast\b|\bdictat\w*"
                 r"|\bglasovn\w*|\bsnim\w*|\bgovor\w*|\bizgovor\w*|\bnaglas\b|\bzvu[čk]\w*"
                 r"|\bmp3\b|\.(?:ogg|oga|opus|m4a|wav|flac|aac|amr|webm)\b", _re.I),
     frozenset({"audio"})),
    # API
    (_re.compile(r"\bapi\b|\bendpoint\b|\brest\b|\bhttp\s+(?:get|post|put)\b", _re.I),
     frozenset({"direct_api"})),
    # Desktop
    (_re.compile(r"\bdesktop\b|\bscreen\b|\bclick\b.*\bbutton\b|\bopen\s+app\b", _re.I),
     frozenset({"desktop_action", "screen_capture", "mac"})),
    # The person's own Mac, through Captain for Mac (EN / HR "na mom Macu", "na mojem računalu"),
    # and work in an app's window said without the word Mac ("in the app X", "in the X app",
    # "u aplikaciji X"). Without these the tool stays out of view and the task goes to the shell.
    (_re.compile(r"\bmac(?:book|os)?\b|\bimac\b|\bfinder\b|\bmy\s+(?:computer|laptop)\b"
                 r"|\bmo(?:m|me|jem|jemu|j|je)\s+(?:mac\w*|računal\w*|laptop\w*)"
                 r"|\bcaptain\s*for\s*mac\b|\bmenu\s+bar\b|\bapp(?:lication)?\s+window\b"
                 r"|\b(?:in|into|from|with|open|use|using)\s+(?:the\s+|my\s+)?(?:[\w.-]+\s+){0,2}app\b"
                 r"|\bu\s+aplikacij\w+", _re.I),
     frozenset({"mac"})),
    # Twitter / social
    (_re.compile(r"\btweet\b|\btwitter\b|\bpost\b.*\bsocial\b", _re.I),
     frozenset({"twitter"})),
    # Clipboard
    (_re.compile(r"\bclipboard\b|\bcopy\b|\bpaste\b", _re.I),
     frozenset({"clipboard"})),
    # Termux / Android
    (_re.compile(r"\btermux\b|\bandroid\b|\bphone\b|\btorch\b|\bbattery\b|\bgps\b", _re.I),
     frozenset({"termux"})),
]


def _eco_trims_tools(agent: Any) -> bool:
    """Whether Eco mode cuts this turn's tool definitions to its core set and
    keyword matches. Not on a visitor's or member's turn: their tools are
    already cut to what they may use (a visitor's ~27), and they write in any
    language — "napravi mi plan u Wordu" matched nothing, the docx schema was
    left out, and a public agent told its visitor it had no Word tool."""
    return getattr(agent, "_speaker_scoped", False) is not True


def _eco_select_tools_by_intent(user_input: str) -> frozenset[str]:
    """Return tool names matched by intent patterns in the user message."""
    matched: set[str] = set()
    for pattern, tools in _ECO_INTENT_PATTERNS:
        if pattern.search(user_input):
            matched |= tools
    return frozenset(matched)


# ── Stall-detection heuristic ───────────────────────────────────────────
# Some smaller / weaker models reply with intent-only announcements
# ("Let me look that up…", "I'll fetch the file now.") and stop, instead
# of actually calling a tool or producing the deliverable. We detect that
# pattern on a no-tool-calls turn and silently retry with a corrective
# instruction (and force ``tool_choice="required"`` when tools are
# available so the retry cannot stall the same way).
_STALL_FIRST_LINE_RE = _re.compile(
    r"^\s*(?:"
    r"let me\b"
    r"|let's\b"
    r"|i'?ll\b"
    r"|i will\b"
    r"|i'?m going to\b"
    r"|i am going to\b"
    r"|i'?m about to\b"
    r"|proceeding\b"
    r"|starting\b"
    r"|working on\b"
    r"|one (?:moment|sec)\b"
    r"|(?:just )?a (?:moment|sec(?:ond)?)\b"
    r"|on it\b"
    r"|sure[,!.]?\s+(?:let me|i'?ll|i will|one|just)"
    r")",
    _re.IGNORECASE,
)
# Maximum number of silent stall retries per turn. Two is enough to
# convert most weak-model stalls into a useful turn without driving an
# infinite re-roll loop when the model genuinely has nothing to add.
# The least any turn gets; a Drive level may allow more (drive.py), never fewer.
MAX_STALL_RETRIES = 2

# A reply that held a tool call written as text which could not be run (see
# ``_unrun_call_markup``) goes back to the model this often in one turn.
MAX_CALL_AS_TEXT_RETRIES = 2
_CALL_AS_TEXT_RETRY = (
    "Your last reply held a tool call written out as text. Text runs nothing, so "
    "that call was NOT made. Make it now as a real tool call: the tool's exact "
    "name and its arguments, with nothing written around it."
)
_CALL_AS_TEXT_NO_TOOLS = (
    "Your last reply held a tool call written out as text. No tool can be called "
    "in this reply, and text runs nothing. Answer in plain words instead."
)


def _unrun_call_markup(content: Any) -> str | None:
    """The words left of a reply that holds call markup (``dsml.py``,
    ``call_markup.py``), for a reply none of whose markup could be run; None
    when the reply holds no such markup."""
    text = str(content or "")
    if not text:
        return None
    from captain_claw.call_markup import has_call_markup, strip_call_markup
    from captain_claw.dsml import has_dsml, strip_dsml

    if not (has_dsml(text) or has_call_markup(text)):
        return None
    return strip_call_markup(strip_dsml(text)).strip()

# Finish reasons that mean a text answer stopped before it was done: the
# output limit, or a stream that broke mid-generation (set by the LiteLLM
# stream collector). Such an answer is continued, up to this many times.
_CUT_OFF_FINISH_REASONS = frozenset({"length", "max_tokens", "interrupted"})
# A call that hit the output cap (not a broken stream): with no text and no
# tool call, its thinking used the whole budget.
_OUT_OF_ROOM_FINISH_REASONS = frozenset({"length", "max_tokens"})
MAX_ANSWER_CONTINUATIONS = 2
_CONTINUE_CUT_OFF_INSTRUCTION = (
    "Your previous reply was cut off before it was finished. Continue exactly where "
    "it stopped — do not repeat anything already written, and add no preamble."
)
# A thinking model that spent the whole output limit on reasoning: the
# provider hands back the reasoning's last paragraph as content, which is
# not an answer to continue.
_ANSWER_AFTER_THINKING_INSTRUCTION = (
    "Your last reply ran out of room while you were still thinking, before any answer. "
    "Write the answer now, and keep your thinking short."
)
# A continuation that opens a new markdown block starts on its own line.
_BLOCK_START_RE = _re.compile(r"^(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||```|>\s)")


def _join_cut_off(parts: list[str]) -> str:
    """Join the pieces of a continued answer. Providers strip a reply's
    leading whitespace, so the seam gets a space between words, a newline
    before a new markdown block, and loses any words the model repeated."""
    out = ""
    for part in parts:
        part = str(part or "")
        if not out or not part:
            out = out or part
            continue
        for k in range(min(len(out), len(part), 400), 11, -1):
            if out.endswith(part[:k]):
                part = part[k:]
                break
        if not part:
            continue
        if out[-1].isspace() or part[0].isspace():
            out += part
        elif _BLOCK_START_RE.match(part):
            out += "\n" + part
        elif (out[-1].isalnum() or out[-1] in ".,;:!?)]") and (part[0].isalnum() or part[0] in "(["):
            out += " " + part
        else:
            out += part
    return out


def _content_is_reasoning_tail(response: Any) -> bool:
    """The reply's text is the provider's recovery from reasoning_content (a
    model that never got to its answer), not an answer."""
    reasoning = str(getattr(response, "reasoning_content", "") or "")
    content = str(getattr(response, "content", "") or "").strip()
    return bool(reasoning and content) and content in reasoning
# Length budget for the stall check. Real stalls are terse single
# sentences ("Let me look that up.", ~25 chars). Anything longer is
# only treated as a stall if it has no substantive follow-through
# beyond the opening intent phrase (see ``_looks_like_stall``).
_STALL_MAX_LEN = 60
# Minimum substantive content (chars) AFTER the opening intent sentence
# required to disqualify a message from being a stall. Used for medium-
# length messages that open with a stall phrase but actually continue
# with a real answer (e.g. "Let me explain why X. First, …").
_STALL_FOLLOWTHROUGH_MIN_CHARS = 40
# Phrases that LOOK like a stall opener but hand control back to the user
# rather than promising more work ("Let me know if you'd like more detail.").
# These are the normal way a *completed* turn signs off — treating them as
# stalls would re-roll finished work, so they veto the stall verdict on
# both the opening and the closing sentence.
_STALL_HANDBACK_RE = _re.compile(
    r"^\s*(?:"
    r"let me know\b"
    r"|let'?s (?:discuss|talk|chat|connect)\b"
    r"|i'?ll be (?:here|around|happy|glad)\b"
    r"|i'?ll wait\b"
    r"|i'?ll stand by\b"
    r")",
    _re.IGNORECASE,
)
# A promise to report what happens later, once something the agent is waiting
# on happens — "I'll report as things land.", "I'll let you know when replies
# come in.", "I'll keep you posted." — signs off finished work; it skips none.
# "You're welcome — … reply-watch every 3h. I'll report as things land." was
# forced into a tool call, and the agent answered a thank-you with an inbox
# check nobody asked for. "I'll report back once I've checked the inbox" names
# work for now, so an event the agent brings about ("once I…", "when we…")
# doesn't count.
_STALL_REPORT_LATER_RE = _re.compile(
    r"^\s*(?:i'?ll|i\s+will)\s+(?:also\s+|just\s+|then\s+)?"
    r"(?:(?P<posted>keep\s+you\s+(?:posted|updated|informed|in\s+the\s+loop))"
    r"|report(?:\s+back)?|let\s+you\s+know|update\s+you|ping\s+you|tell\s+you"
    r"|flag\s+(?:it|them|anything)|circle\s+back|get\s+back\s+to\s+you)\b",
    _re.IGNORECASE,
)
_STALL_ON_EVENT_RE = _re.compile(
    r"\b(?:as|when|whenever|once|if|the\s+moment)\s+(?!(?:i|we|me)\b)"
    r"(?:[\w'-]+\s+){0,4}?"
    r"(?:lands?|landed|come\s+in|comes\s+in|arrives?|changes?|happens?|shows?\s+up"
    r"|turns?\s+up|moves?|repl(?:y|ies)|responds?|answers?|fires?|runs?|finish(?:es)?)\b",
    _re.IGNORECASE,
)
# A sentence that ends in a question mark: the reply is asking the user.
_STALL_QUESTION_RE = _re.compile(r"\?(?:\s|[*_)\"'»”]|$)")
# Upper length bound for the CLOSING-sentence stall check. Weak models
# often prefix a short observation before the stall ("Great data from
# GitHub. Let me grab a few more sources.") which anchoring on the first
# sentence misses entirely. Kept tight: a real answer that happens to end
# on "I'll …" is virtually always longer than this.
_STALL_TRAILING_MAX_LEN = 160


def _signs_off_until_later(sentence: str) -> bool:
    """The sentence promises to report later, when something happens or at
    a set time, and asks for no work now (see ``_STALL_REPORT_LATER_RE``)."""
    text = _stall_strip(sentence).replace("’", "'")
    match = _STALL_REPORT_LATER_RE.match(text)
    if not match:
        return False
    rest = text[match.end():]
    if match.group("posted") and len(rest.split()) <= 3:  # "I'll keep you posted on replies."
        return True
    return bool(_STALL_ON_EVENT_RE.search(rest) or _STALL_LATER_RE.search(rest))


def _without_closing_signoffs(stripped: str) -> str:
    """*stripped* without the report-later sign-offs it ends on."""
    text = stripped
    while text:
        parts = [p for p in _STALL_SENTENCE_SPLIT_RE.split(text) if p and p.strip()]
        if not parts or not _signs_off_until_later(parts[-1]):
            return text
        cut = text.rfind(parts[-1].strip())
        if cut < 0:
            return text
        text = text[:cut].rstrip()
    return text


# A user message that only thanks ("ok, thank you", "thanks a lot!", "hvala")
# asks for nothing: a short reply to it is the answer, never a stall to force
# into a tool call. Every word must be one of these, and one must be a thanks
# — "ok" or "great" alone can be a go-ahead.
_THANKS_WORDS = frozenset({
    "thanks", "thank", "thx", "ty", "cheers", "hvala", "fala", "zahvaljujem",
    "danke", "merci", "grazie", "gracias",
})
_THANKS_ONLY_WORDS = _THANKS_WORDS | frozenset({
    "ok", "okay", "k", "you", "so", "very", "much", "a", "lot", "lots", "many",
    "again", "great", "perfect", "cool", "nice", "good", "awesome", "super",
    "excellent", "brilliant", "got", "it", "noted", "alright", "all", "right",
    "fine", "that's", "thats", "that", "for", "the", "help", "now", "puno",
    "lijepa", "ti", "vam", "odlično", "odlicno", "dobro", "sjajno", "u", "redu",
})


def _only_thanks(user_input: str) -> bool:
    """The user's message does nothing but thank (see ``_THANKS_WORDS``)."""
    words = _re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", str(user_input or "").lower().replace("’", "'"))
    return 0 < len(words) <= 8 and set(words) <= _THANKS_ONLY_WORDS and bool(set(words) & _THANKS_WORDS)


def _closing_sentence_stalls(stripped: str) -> bool:
    """Return True for a short message whose FINAL sentence is a stall.

    Covers the shape that anchoring on the first sentence misses: a weak
    model reports on what it just saw, then announces the next step and
    stops — "Great data from GitHub. Let me grab a few more key sources
    for depth." Requires at least two sentences (a one-sentence stall is
    already handled by the anchored check) and a short overall message,
    so a real answer that merely closes on "I'll …" is not caught.
    """
    if len(stripped) > _STALL_TRAILING_MAX_LEN:
        return False
    sentences = [s.strip() for s in _re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    if len(sentences) < 2:
        return False
    last = sentences[-1]
    if _STALL_HANDBACK_RE.match(last):
        return False
    return bool(_STALL_FIRST_LINE_RE.match(last))


# ── Gerund-led announcements ────────────────────────────────────────────
# A weak model also announces work with no "let me / I'll" at all: it opens
# or closes on an action gerund and stops — "Running the reply-watch —
# checking the live inbox now.", "Sending the batch now — pulling the live
# queue first.", "New mail in the inbox — pulling the messages first." Run
# after run of a scheduled job ended that way, and every such reply left in
# the agent's long chat session taught it to answer the next run the same
# way. Only action verbs count, so "Nothing new", "Pricing is …" and
# "Meeting moved …" (nouns) never do, and "Looking at the numbers, …" (a
# lead-in to an answer) is not on the list.
_STALL_GERUND = (
    r"(?:re-?)?(?:running|sending|pulling|checking|fetching|searching|querying|scanning"
    r"|reading|reviewing|loading|opening|grabbing|gathering|collecting|compiling|preparing"
    r"|drafting|writing|composing|creating|generating|processing|updating|saving|syncing"
    r"|executing|launching|triggering|handling|verifying|retrieving|analy[sz]ing"
    r"|calculating|computing|researching|investigating|polling|refreshing|importing"
    r"|exporting|uploading|downloading|inserting|adding|removing|deleting|archiving"
    r"|forwarding|replying|responding|contacting|emailing|messaging|notifying|posting"
    r"|publishing|continuing|resuming|retrying|getting|finding|locating|pinging|testing"
    r"|comparing|matching|classifying|filtering|sorting|scoring|enriching|sourcing"
    r"|tallying|reconciling|merging|fixing|resolving|building|doing|scheduling|booking"
    r"|kicking\s+off|firing\s+off|setting\s+up|spinning\s+up|cleaning\s+up|following\s+up"
    r"|reaching\s+out|putting\s+together|looking\s+(?:up|into|for|through)"
    r"|digging\s+(?:into|through|up)|double-checking|cross-checking)"
)
# A clause led by one ("and now", "but first" may come before it).
_STALL_GERUND_CLAUSE_RE = _re.compile(
    r"^(?:(?:and|but|so|then|now|also|first|still|just|already|instead|meanwhile)[,\s]+)*"
    r"(?P<verb>" + _STALL_GERUND + r")\b(?P<rest>.*)$",
    _re.IGNORECASE | _re.DOTALL,
)
# Idioms that are no work at all ("Checking in", "Getting there", "Running late").
_STALL_GERUND_IDIOM_RE = _re.compile(
    r"(?:checking\s+(?:in|out)\b|pulling\s+(?:(?:it|this|that|everything|things|these)\s+)?"
    r"(?:all\s+)?together\b|pulling\s+back\b"
    r"|getting\s+(?:there|close|closer|better|worse|late)\b"
    r"|doing\s+(?:great|good|well|fine|ok|okay|alright|better|nothing)\b"
    r"|adding\s+to\s+(?:that|this)\b|building\s+on\b"
    r"|running\s+(?:late|behind|low|short|out\b|smoothly|fine|well)\b)",
    _re.IGNORECASE,
)
# What follows the gerund makes it a noun or a report: a label or table cell
# ("Finding (2)", "Checking | ok"), a number ("Building 4 …"), or a status
# ("Processing complete", "Booking confirmed", "Testing passed").
_STALL_GERUND_NOUN_RE = _re.compile(
    r"^(?:\s*[:(|]|\s*\d|\s+(?:complete|completed|done|finished|failed|succeeded|passed"
    r"|confirmed|ok|okay|over|stopped|paused|blocked|worked|broke)\b)",
    _re.IGNORECASE,
)
# Verbs that make the gerund the subject of a statement ("Updating the table
# was the slow part", "Searching the archive turned up nothing"). Participles
# that also read as adjectives ("the saved draft", "the returned rows") are
# left out.
_STALL_FINITE = (
    r"is|was|are|were|isn't|wasn't|aren't|weren't|has|had|have|will|would|can|could|should"
    r"|might|may|must|won't|wouldn't|can't|couldn't|shouldn't|takes|took|means|meant|seems"
    r"|seemed|tends|helps|matters|requires|needs|shows|showed|found|finds|returns|reveals"
    r"|revealed|turned\s+up|came\s+back|gives|gave|costs|saves|lets|makes|works|depends"
    r"|involves|beats"
)
_STALL_GERUND_SUBJECT_RE = _re.compile(
    r"^(?:\s+(?!(?:whether|if|that|what|who|which|when|where|how|to|so)\b)[^\s—–:;,.!?]+){0,6}?"
    r"\s+(?:" + _STALL_FINITE + r")\b",
    _re.IGNORECASE,
)
# A comma that leads into an answer ("Checking the logs, I see the job
# failed", "Reading the room, it's too early"); a list of objects ("the live
# queue, the inbox, and the Sent folder") is no lead-in.
_STALL_LEAD_IN_RE = _re.compile(
    r",\s*(?:(?:i|you|we|they|he|she|it|there|here)(?:'[a-z]+)?\b"
    r"|[^,.;!?]*?\b(?:" + _STALL_FINITE + r")\b)",
    _re.IGNORECASE,
)
# Work set for later or for a condition is not work announced for now: "No
# new mail — checking again in 3 hours.", "Sending it once you confirm."
_STALL_LATER_RE = _re.compile(
    r"\b(?:in\s+\d+\s*(?:min(?:ute)?s?|hours?|hrs?|h|days?|weeks?)\b|later\b|tomorrow\b"
    r"|tonight\b|next\s+(?:week|month|time|run|check|pass|cycle|round)\b"
    r"|(?:at|by|after|around|until)\s+\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|h|utc|cet)?\b"
    r"|every\b|daily\b|hourly\b|weekly\b|nightly\b"
    r"|each\s+(?:day|morning|evening|hour|week)\b|on\s+(?:mon|tues|wednes|thurs|fri|satur|sun)day\b"
    r"|(?:once|when|as\s+soon\s+as)\s+(?:you|they|she|he|we|it|the)\b"
    r"|after\s+(?:you|they|she|he|we)\b)",
    _re.IGNORECASE,
)
# A clause that closes on "now / first / right away": "— live table and
# mailbox first." after a gerund names what the work starts with.
_STALL_SOON_END_RE = _re.compile(
    r"\b(?:now|first|right\s+away|immediately|straight\s+away|at\s+once|next|shortly"
    r"|in\s+a\s+(?:moment|sec(?:ond)?|minute|bit))\W*$",
    _re.IGNORECASE,
)
_STALL_CLAUSE_SUBJECT_RE = _re.compile(
    r"\b(?:i|you|we|they|he|she|it)(?:'[a-z]+)?\b|\b(?:" + _STALL_FINITE + r")\b",
    _re.IGNORECASE,
)
# An acknowledgement before the announcement: "You're right.", "Authorized."
_STALL_ACK_RE = _re.compile(
    r"^(?:(?:you'?re|you\s+are)\s+(?:right|correct)|ok(?:ay)?|sure|got\s+it|understood|noted"
    r"|authori[sz]ed|approved|will\s+do|yes|yep|yeah|right|alright|all\s+right|absolutely"
    r"|of\s+course|good\s+(?:catch|call|point)|fair\s+(?:point|enough)|thanks|thank\s+you"
    r"|perfect|great|on\s+it)\b[^.!?]{0,60}[.!]?$",
    _re.IGNORECASE,
)
_STALL_SENTENCE_SPLIT_RE = _re.compile(r"(?<=[.!?…])\s+|\s*\n\s*")
_STALL_CLAUSE_SPLIT_RE = _re.compile(r"\s*[—–]\s*|\s+-{1,2}\s+|;\s+|:\s+")
# Whole replies up to this long are checked; a longer one is the call
# site's "substantial answer" anyway.
_STALL_ANNOUNCE_MAX_LEN = 200


def _stall_strip(part: str) -> str:
    """A sentence or clause without its bullet, emoji or markdown wrapping."""
    return _re.sub(r"^[^\w\"'(]+", "", part.strip()).rstrip("*_ \t").strip()


def _gerund_clause(clause: str) -> bool:
    """The clause announces work under way: an action gerund with its
    object, not a noun, a status, a statement about the work, a lead-in to an
    answer, or a step set for later."""
    match = _STALL_GERUND_CLAUSE_RE.match(clause)
    if not match:
        return False
    rest = match.group("rest").lstrip("*_")
    return not (
        _STALL_GERUND_IDIOM_RE.match(clause, match.start("verb"))
        or _STALL_GERUND_NOUN_RE.match(rest)
        or _STALL_GERUND_SUBJECT_RE.match(rest)
        or _STALL_LEAD_IN_RE.search(rest)
        or _STALL_LATER_RE.search(clause)
    )


def _sentence_announces_work(sentence: str) -> bool:
    """The sentence ends on work under way: its last clause is a gerund
    announcement ("Running the reply-watch — checking the live inbox now."),
    or a short "<what> first / now" after one ("Running the follow-up pass —
    live table and mailbox first.")."""
    clauses = [c for c in (_stall_strip(p) for p in _STALL_CLAUSE_SPLIT_RE.split(sentence)) if c]
    if not clauses:
        return False
    gerunds = [_gerund_clause(c) for c in clauses]
    if gerunds[-1]:
        return True
    last = clauses[-1]
    return bool(
        any(gerunds)
        and _STALL_SOON_END_RE.search(last)
        and len(last.split()) <= 10
        and not _STALL_LATER_RE.search(last)
        and not _STALL_CLAUSE_SUBJECT_RE.search(last)
    )


def _announces_work(stripped: str) -> bool:
    """A short reply that announces work with a gerund and delivers nothing.

    Stall when its closing sentence announces work (in a one-sentence reply,
    or a reply no longer than ``_STALL_TRAILING_MAX_LEN``), or when its
    opening sentence does — after an acknowledgement like "You're right." —
    and less than ``_STALL_FOLLOWTHROUGH_MIN_CHARS`` follows: the rules the
    "Let me / I'll" check uses. A closing hand-back ("Let me know …") vetoes.
    """
    if len(stripped) > _STALL_ANNOUNCE_MAX_LEN:
        return False
    text = stripped.replace("’", "'")
    sentences = [s for s in (_stall_strip(p) for p in _STALL_SENTENCE_SPLIT_RE.split(text)) if s]
    if not sentences or _STALL_HANDBACK_RE.match(sentences[-1]):
        return False
    if _sentence_announces_work(sentences[-1]):
        return len(sentences) == 1 or len(text) <= _STALL_TRAILING_MAX_LEN
    start = 0
    while start < len(sentences) - 1 and _STALL_ACK_RE.match(sentences[start]):
        start += 1
    if not _sentence_announces_work(sentences[start]):
        return False
    return len(" ".join(sentences[start + 1:])) < _STALL_FOLLOWTHROUGH_MIN_CHARS


def _looks_like_stall(text: str) -> bool:
    """Return True when the assistant text reads as an intent-only stall.

    Mirrors the FD-side ``isLikelyStall`` heuristic so the server can
    pre-empt stalls before they reach the chat UI:

    * Empty / whitespace-only output → stall.
    * Very short output (≤ ``_STALL_MAX_LEN`` chars) whose first
      non-empty line opens with an action-announcing phrase → stall.
    * A short reply that announces work with an action gerund instead
      ("Running the reply-watch — checking the live inbox now.") → stall
      (see ``_announces_work``).
    * Longer messages that *open* with an action-announcing phrase but
      go on to deliver substantive content (≥
      ``_STALL_FOLLOWTHROUGH_MIN_CHARS`` chars after the first
      sentence) are NOT stalls — that's a "Let me explain…" answer,
      not a "Let me look that up" non-answer.
    """
    if text is None:
        return True
    stripped = str(text).strip()
    if not stripped:
        return True
    # A closing "I'll report as things land." signs off: judge what's before it.
    stripped = _without_closing_signoffs(stripped)
    if not stripped:
        return False
    first_line = ""
    for line in stripped.splitlines():
        ln = line.strip()
        if ln:
            first_line = ln
            break
    if not first_line:
        return True
    if _STALL_HANDBACK_RE.match(first_line):
        # "Let me know if …" — a sign-off, not a stall.
        return False
    if _STALL_QUESTION_RE.search(stripped):
        # A question to the user hands control back too. "What time, and
        # should it be all day? I'll set the location to Lobby." was forced
        # into a tool call, and the event went in before the user answered.
        return False
    if not _STALL_FIRST_LINE_RE.match(first_line):
        return _closing_sentence_stalls(stripped) or _announces_work(stripped)
    if len(stripped) <= _STALL_MAX_LEN:
        return True
    # Medium-length message that opens with a stall phrase. Look past
    # the first sentence and see whether the rest of the message has
    # substantive content. If yes, it's a real answer.
    after_first_sentence = _re.split(r"(?<=[.!?])\s+", stripped, maxsplit=1)
    tail = after_first_sentence[1].strip() if len(after_first_sentence) > 1 else ""
    return len(tail) < _STALL_FOLLOWTHROUGH_MIN_CHARS


# Phrases that CLAIM a peer hand-off / send was performed. Used to catch the
# model lying ("Poslao sam MiniMax-u", "I delegated it", "čekam odgovor")
# without actually calling flight_deck/consult_peer this turn. EN + HR.
_DELEGATION_CLAIM_RE = _re.compile(
    r"(?i)("
    # \b on šaljem/saljem so "Pošaljem na WhatsApp?" (an offer to send the
    # report TO THE USER) isn't read as "I'm sending [to a peer]".
    r"poslao sam|poslala sam|\bšaljem|\bsaljem|proslije|delegira|predao sam|"
    r"\bi\s+(sent|delegated|forwarded|passed|asked)\b|sent it to|"
    r"asked\s+\w+\s+(to|for)|čekam\s+(odgovor|opis)|cekam\s+(odgovor|opis)|"
    r"waiting\s+for\s+(the\s+)?(peer|agent|minimax|response|reply)"
    r")"
)


# Cues that the reply is a RETRACTION / apology / correction ABOUT a false
# action claim — NOT a fresh claim. Without this, a weak model's own apology
# ("lažno sam tvrdio da sam delegirao, a nisam" — "I falsely claimed I delegated,
# but I didn't") re-matches the claim regex above (it contains the stem
# "delegira"), so the false-claim gate fires on the correction, injects another
# accusation, and the model apologizes again — an endless self-sustaining loop.
# A correction that DENIES the action must never count as the action being
# claimed. EN + HR. Verb-tied negation only ("nisam delegirao"), so a genuine
# partial claim ("Poslao sam, ali nisam dobio odgovor") is still caught.
_ACTION_RETRACTION_RE = _re.compile(
    r"(?i)("
    r"la[žz]no|ispri[čc]|isprav|gre[šs]k|"  # falsely / apologize / correct / mistake
    r"samo\s+sam\s+rekao|"                    # "I only said" (vs actually did)
    r"nisam\s+(stvarno\s+|zapravo\s+|nijedan\s+|nikakav\s+)?"
    r"(pozvao|pozvala|delegira\w*|poslao|poslala|kontaktirao|"
    r"proslijedio|predao|koristio|napravio\s+delegaciju)|"
    r"ne\s+(delegira\w*|[šs]aljem)|"
    r"\bfalse(ly)?\s+(claim|stat|said)|that\s+claim\s+is\s+false|"
    r"didn'?t\s+(actually\s+|really\s+)?(delegate|send|forward|hand|call|search|fetch)|"
    r"did\s+not\s+(actually\s+|really\s+)?(delegate|send|forward|hand|call|search|fetch)|"
    r"no\s+tool\s+(was\s+)?call|i\s+apolog|i\s+(was\s+)?(wrong|lied|lying)|"
    r"i\s+(only|just)\s+said"
    r")"
)


def _is_action_retraction(text: str) -> bool:
    """True if the reply is an apology/correction DENYING an action — so it must
    not be mistaken for a fresh claim of that action (prevents the apology loop)."""
    return bool(text and _ACTION_RETRACTION_RE.search(str(text)))


def _claims_delegation(text: str) -> bool:
    """True if the reply claims a peer hand-off/send was done.

    A retraction/apology that denies delegating ("nisam delegirao", "lažno sam
    tvrdio…", "that claim is false") is NOT a claim — see _ACTION_RETRACTION_RE.
    """
    if not text or _is_action_retraction(text):
        return False
    return bool(_DELEGATION_CLAIM_RE.search(str(text)))


# Reply claims it searched/fetched the web (used to catch a model that
# fabricates research instead of calling a web tool). EN + HR phrasing.
# Matches a claim of COMPLETED web research — the thing this detector exists to
# catch (a model that says "I searched the web and found…" without calling a web
# tool). It must NOT match a model that merely *describes* its web tools
# ("web_search to search the web", "web_fetch_batch fetches URLs"), *proposes* to
# search ("I'll search the web for…"), or *asks* what to search ("what would you
# like me to search the web for?"). Those are present/future/capability phrasings,
# not false completion claims, and matching them hijacks ordinary replies (e.g.
# answering "what tools do you have?") into a forced web_search loop. Hence:
# require past-tense / completion signals only.
_WEB_RESEARCH_CLAIM_RE = _re.compile(
    r"(?i)("
    r"(searched|fetched|pulled|scraped|gathered|retrieved|browsed|crawled|queried)\s+"
    r"(the\s+|a\s+|\d+\s+|through\s+)?(web|online|internet|sources?|links?|urls?|sites?)|"
    r"(from|across)\s+\d+\s+(sources?|sites?|links?|izvora)|"
    r"based\s+on\s+(my\s+)?(latest\s+|recent\s+)?(web\s+)?(search|research)|"
    r"according\s+to\s+(the\s+)?(sources?|search\s+results?)|"
    r"paralelno\s+(dohvat|dohvać|dohvac)\w*|dohvatio\s+\d+\s+izvora|pretražio\s+(sam\s+)?web"
    r")"
)

# User explicitly wants fresh/web data and NOT memory — disables the automatic
# memory-context injection for that turn. EN + HR phrasing.
_REFRESH_INTENT_RE = _re.compile(
    r"(?i)("
    r"don'?t\s+use\s+(your\s+|stuff\s+from\s+your\s+)?memory|without\s+(using\s+)?memory|"
    r"not\s+from\s+(your\s+)?memory|ignore\s+(your\s+)?memory|"
    r"ne\s+koristi\s+memoriju|bez\s+memorije|"
    r"refresh\s+(the\s+)?(data|info)|fresh\s+(search|data|results)|"
    r"search\s+the\s+web|from\s+the\s+web|svjež\w*\s+(pretrag|podatk)"
    r")"
)


# Explicit "run a Basna" command — when the user asks for a Basna ensemble run,
# we relay the task to the `basna` tool deterministically instead of leaving the
# choice to the model (weak models otherwise research it themselves). EN + HR.
_BASNA_RUN_RE = _re.compile(
    r"(?i)("
    r"\b(run|execute|start|launch|kick\s*off|spin\s*up|fire\s*up|begin|do|create)\b"
    r"[^.!?\n]{0,40}?\bbasn[aeu]\b"
    r"|\bbasn[aeu]\b[^.!?\n]{0,20}?\b(run|execute|start|launch)\b"
    # Croatian: match the verb *stem* so infinitive / 1pl forms count too
    # (pokreni / pokrenuti / pokrenimo, izvrši / izvršiti, …) — the bare imperative
    # was missing "pokrenuti", which is why "pokrenuti basnu" never relayed.
    r"|\b(pokren\w*|izvr[šs]\w*|kreni)\b[^.!?\n]{0,40}?\bbasn[aeu]\b"
    r")"
)


BASNA_COMMAND_HELP = (
    "📣 *Basna* — a parallel multi-agent research ensemble.\n\n"
    "It routes your task to the right specialist agents, runs them in parallel, "
    "merges their answers (weighted by learned reliability), and delivers one "
    "compiled result back here.\n\n"
    "Usage:\n"
    "  `/basna <task>` — start a run on <task>\n\n"
    "Example:\n"
    "  `/basna why are bears and rabbits the most common characters in jokes`\n\n"
    "It runs in the background; you'll get the answer when it's ready."
)

CODE_COMMAND_HELP = (
    "💻 *Code* — an autonomous coding session (plan → build → independent "
    "review → fix, every phase a git commit).\n\n"
    "Usage:\n"
    "  `/code <what to build or fix>` — start a coding session\n"
    "  `/code what we talked about` — I'll derive the task from this conversation\n\n"
    "Example:\n"
    "  `/code a CLI tool that renames photos by their EXIF date`\n\n"
    "It runs in the background; you'll get the result here when it finishes."
)

# Injected in place of a `/code <args>` message: the MODEL resolves the concrete
# task from the conversation (so "/code what we talked about" works) and calls
# the `code` tool — or asks the user to clarify when it's too vague to act on.
_CODE_COMMAND_DIRECTIVE = (
    "[/code command] The user wants to start an autonomous coding session. Their "
    "request: \"{args}\".\n\n"
    "Derive a CONCRETE, self-contained coding task from that request plus this "
    "conversation's context, then call the `code` tool with action='start': put "
    "the task in `task` and the relevant background (decisions, constraints, "
    "snippets, file names) in `context`. If this conversation already has a "
    "matching coding project or session, pass `project` (and `session_id` to "
    "continue it). If the request is too vague to state a concrete buildable "
    "task even with the conversation context, do NOT call the tool — ask the "
    "user to be more specific about what to build. Reply in the user's language."
)


PUBLISH_COMMAND_HELP = (
    "🌐 *Publish* — put a VFS folder on the web and get a public URL.\n\n"
    "Usage:\n"
    "  `/publish <folder> as \"<name>\"` — publish a site/app\n"
    "  `/publish that as \"weather\"` — I'll figure out which folder from our chat\n\n"
    "Static files serve at `/vfs/<name>/`; a runnable app (with a start command) "
    "runs and is proxied at `/vfs-apps/<name>/`.\n\n"
    "Example:\n"
    "  `/publish the weather app as \"weather\"`"
)

# Injected in place of a `/publish <args>` message: the MODEL resolves WHICH VFS
# folder to serve (usually one just built in a coding session) and whether it's
# static files or a runnable app, then calls the `hosting` tool — or asks the
# user to clarify when it can't tell what to publish.
_PUBLISH_COMMAND_DIRECTIVE = (
    "[/publish command] The user wants to publish something to the web. Their "
    "request: \"{args}\".\n\n"
    "From that plus this conversation, work out (a) the URL slug/name (lowercase "
    "letters, digits, dashes — derive it from the quoted name or the request), "
    "(b) which VFS project/folder holds the files (usually the one just built in "
    "a coding session here — reuse that project name), and (c) whether it is a "
    "STATIC site (plain files / a single index.html — the common case) or an APP "
    "that needs a server process (then you must supply a `start_cmd`). Then call "
    "the `hosting` tool with action='publish', passing `name`, `kind`, `project` "
    "(and `subdir`/`start_cmd` if needed). Relay the returned public URL to the "
    "user. If you cannot tell what to publish or which folder, do NOT call the "
    "tool — ask the user to name the folder/project. Reply in the user's language."
)


TEAM_COMMAND_HELP = (
    "👥 *Team up* — split a big task among helpers, copies of this agent that work on their parts "
    "at the same time while you keep chatting.\n\n"
    "Usage:\n"
    "  `/team <task>` — e.g. `/team compare these three suppliers on price, reviews and delivery`"
)

# Injected in place of a `/team <task>` message: the MODEL splits the task and
# calls `team propose`; the person asked for the team, so it starts at once
# (agent._team_forced, read by team_up.propose).
_TEAM_COMMAND_DIRECTIVE = (
    "[/team command] The user asked you to team up on this task: \"{task}\"\n\n"
    "Split it into 2–{most} independent parts and call the `team` tool with action='propose' "
    "(`title`, `parts`: [{{name, goal, produces}}], each part self-contained). It starts at once — "
    "the user asked for the team. Then end your turn with one short line. If the task truly has only "
    "one part, say so in one line and do it yourself. Reply in the user's language."
)


def _detect_basna_run(user_input: str) -> str | None:
    """If the message is a 'run a Basna' command, return the task to run, else None."""
    if not user_input:
        return None
    # A Bat worker's message is a prompt Bat built, not someone asking for a Basna.
    # Relaying it would start a run on the whole prompt instead of doing the step.
    if str(os.environ.get("CLAW_BAT_WORKER", "")).strip().lower() in ("1", "true", "yes"):
        return None
    # Never relay on injected system envelopes — the Basna/delegate COMPLETION
    # callbacks ("[Basna run '…' finished] … Relay it to the user …") mention
    # "Basna run" and would otherwise re-trigger an endless chain of new runs.
    # An automated turn's provenance line isn't such an envelope — judge the
    # job's own text under it.
    user_input = mail_authority.strip_automated_prefix(user_input)
    stripped_lead = user_input.lstrip()
    if stripped_lead.startswith("[") or "Basna run you started" in user_input:
        return None
    if not _BASNA_RUN_RE.search(user_input):
        return None
    msg = user_input.strip()
    # 1) Explicit "task is/task:" marker wins.
    m = _re.search(r"(?i)\btask\s*(?:is|:)\s*(.+)", msg, _re.S)
    if m and m.group(1).strip():
        return m.group(1).strip()
    # 2) Strip a leading "…run/execute a basna [on|about|:]" command prefix.
    stripped = _re.sub(
        r"(?i)^\s*(let'?s|please|can you|could you|go|hey|ok|okay)?\s*[,:]?\s*"
        r"(run|execute|start|launch|kick\s*off|spin\s*up|fire\s*up|do|begin|create)\s+"
        r"(a\s+|an\s+|new\s+|the\s+|another\s+)?basn[aeu]\b\s*(run\s+)?"
        r"(on|about|for|to|regarding|:|—|-)?\s*",
        "", msg, count=1)
    if stripped and stripped != msg and len(stripped.strip()) >= 8:
        return stripped.strip()
    # 3) Fall back to the whole message; the router/auto-title handles it.
    return msg


def _claims_web_research(text: str) -> bool:
    """True if the reply claims it searched/fetched the web.

    A retraction/apology denying it searched ("I didn't actually search", "that
    claim is false") is NOT a claim — same apology-loop guard as delegation.
    """
    if not text or _is_action_retraction(text):
        return False
    return bool(_WEB_RESEARCH_CLAIM_RE.search(str(text)))


def _wants_fresh_data(text: str) -> bool:
    """True if the user asked for fresh/web data and to skip memory."""
    return bool(text and _REFRESH_INTENT_RE.search(str(text)))


# Tool-avoidance nudge for email: a reply that writes emails out as text
# ("**To:** … / Subject: …" more than once) while google_mail is available.
_MAIL_AS_TEXT_RE = _re.compile(
    r"(?:\*\*(?:To|Subject):\*\*|\bSubject:\s).+\n.*(?:\*\*(?:To|Subject):\*\*|\bSubject:\s)"
)
# Never "create_draft for EACH recipient" unconditionally: a reply listing
# emails that already exist (the model ran its repeat check) has the same
# shape, and that order would push it into the duplicate the no-repeat rule
# forbids.
# It fires only when the user asked for an email in this conversation (one
# of their last messages, or a "yes" to the agent's offer —
# mail_authority.nudge_mail_ok) — never in an automated turn.
_MAIL_TOOL_AVOIDANCE_NUDGE = (
    "STOP. The user asked you for this email and you have the google_mail tool. Do NOT output it as "
    "text for the user to copy. For each recipient the user asked you to write to that doesn't already "
    "have this email in Drafts or Sent (check list_drafts query='to:<recipient>' and search "
    "query='in:sent to:<recipient> newer_than:14d' if you haven't yet), call google_mail with "
    "action=create_draft now, using the to, subject and body parameters. If one is already drafted or "
    "sent, don't create it again — tell the user its Draft ID or sent date. Never draft for anyone the "
    "user didn't ask you to write to. (Use action=send instead only if the user explicitly asked you to "
    "send and sending is enabled; otherwise always create drafts.)"
)
# A digest of RECEIVED mail lists "From:" lines and no "To:" line — that is a
# summary, not an email written out as text.
_MAIL_TO_LINE_RE = _re.compile(r"(?:\*\*To:\*\*|(?m:^\s*To:\s))")
_MAIL_FROM_LINE_RE = _re.compile(r"(?:\*\*From:\*\*|\bFrom:\s)")

# Stall nag: an intent-only reply about WRITING an email ("I'll draft the
# reply to Ana now", "Let me send the email") — whole words, so "responds
# with a 404", "draft chapter 3" or "check your email" are ordinary stalls.
# So is making a mail label or folder ("I'll create a label for those emails",
# "create the Gmail folder"): after create, a label / folder / category / tag
# before the mail word, or right after it in the same phrase, is the thing
# being made. Only after create — "write the label update email", "send the
# folder link by email" or "draft the email. Labels next." are still emails —
# and only on the same line: "create the email\nlabels: none" is an email.
_STALL_MAIL_PLACE = r"(?:labels?|folders?|categor(?:y|ies)|tags?)\b"
_STALL_MAIL_WORD = r"(?:e-?mails?|mails?|gmail|repl(?:y|ies))\b"
_STALL_MAIL_RE = _re.compile(
    r"\b(?:draft|drafting|compose|composing|write|writing|send|sending|prepare|preparing)\b"
    r"(?:\W+\w+){0,4}?\W+" + _STALL_MAIL_WORD
    + r"|\b(?:create|creating)\b(?:\W+(?!" + _STALL_MAIL_PLACE + r")\w+){0,4}?\W+"
    + _STALL_MAIL_WORD + r"(?![^\S\r\n]+" + _STALL_MAIL_PLACE + r")"
    r"|\b(?:create|creating|send|sending|save|saving)\b(?:\W+\w+){0,2}?\W+drafts?\b"
    r"|\b(?:reply|replying|respond|responding)\s+to\b(?:\W+\w+){0,4}?\W+(?:e-?mails?|mails?|thread)\b"
    r"|\be-?mail(?:ing)?\s+(?:him|her|them|back)\b"
    r"|\b(?:napis\w*|sastav\w*|posla\w*|salj\w*|odgovor\w*)\b(?:\W+\w+){0,4}?\W+"
    r"(?:mail\w*|mejl\w*|e-?mail\w*|nacrt\w*)\b",
    _re.I,
)
# Automated turn whose job didn't ask for email: no tool forced, plain answer.
_STALL_NO_MAIL_INSTRUCTION = (
    "You announced intent without acting. Do NOT narrate what you're about to do. Do NOT "
    "create, update or send any email or draft — nobody asked for one in this turn. Produce "
    "the final answer now as plain text; if you think an email is needed, say so and ask."
)
# Human turn (U3: no gate) where the detector didn't see a request: neutral —
# the model judges the conversation, and nothing tells it the user didn't ask.
_STALL_MAIL_NEUTRAL_INSTRUCTION = (
    "You announced intent without acting. Do NOT narrate what you're about to do. If the "
    "user asked for this email in this conversation, create the draft now with google_mail; "
    "if they did not ask for an email, do not draft one — answer in text."
)


class AgentOrchestrationMixin:
    """Core request orchestration: complete() and stream()."""

    # How often a long turn re-asks Flight Deck which of the owner's
    # connections are there (Google, Microsoft, IMAP, Jev, crew …).
    _CONNECTION_FLAGS_REFRESH_S = 30.0

    def _connection_flags_due(self, iteration: int) -> bool:
        """Whether this step refreshes the connection flags: a turn's first
        step always, later steps once the last refresh is old enough."""
        import time as _time

        now = _time.monotonic()
        last = float(getattr(self, "_connection_flags_at", 0.0) or 0.0)
        if iteration == 0 or now - last >= self._CONNECTION_FLAGS_REFRESH_S:
            self._connection_flags_at = now
            return True
        return False

    def _eco_kept_tools(self, wanted: set[str] | frozenset[str]) -> set[str]:
        """Eco mode's full-definition set for this call: the session's kept set
        plus *wanted*, kept in the session's metadata. It only grows, so the
        tool list changes once per new tool rather than on every call."""
        meta = getattr(getattr(self, "session", None), "metadata", None)
        if isinstance(meta, dict):
            stored = meta.get(_ECO_STATE_KEY)
        else:
            stored = getattr(self, "_eco_tools_kept", None)
        kept = {str(n) for n in stored} if isinstance(stored, (list, tuple, set, frozenset)) else set()
        grown = kept | set(wanted)
        if grown != kept or stored is None:
            if isinstance(meta, dict):
                meta[_ECO_STATE_KEY] = sorted(grown)
            else:
                self._eco_tools_kept = set(grown)
        return grown

    def _should_nudge_mail(
        self, resp_text: str, avail_tool_names: set[str], turn_start_idx: int,
    ) -> bool:
        """Tool-avoidance nudge for email: only for a human who asked for one."""
        return bool(
            "google_mail" in avail_tool_names
            and _MAIL_AS_TEXT_RE.search(resp_text)
            # A digest of received mail (From: lines, no To:) isn't an email
            # written out as text.
            and (_MAIL_TO_LINE_RE.search(resp_text) or not _MAIL_FROM_LINE_RE.search(resp_text))
            # A draft / send already went through this turn (or was refused
            # as a repeat): the text reports it, it isn't dodging the tool —
            # nudging would make a duplicate.
            and not self._turn_has_mail_write(turn_start_idx)
            # Never in an automated turn; in a human turn only when the
            # human's own message asked for an email.
            and mail_authority.nudge_mail_ok(self)
        )

    def _stall_retry_instruction(self, stall_text: str, has_tools: bool) -> tuple[str, bool]:
        """The "announced intent without acting" retry and whether to force a tool.

        When the stall is about writing an email nobody visibly asked for, no
        tool is forced: an automated turn is told to answer in plain text; a
        human turn gets neutral wording (the user may well have asked — the
        model reads the conversation).
        """
        if (_STALL_MAIL_RE.search(stall_text or "")
                and not mail_authority.stall_mail_ok(self)):
            if mail_authority.current().mode == "human":
                return _STALL_MAIL_NEUTRAL_INSTRUCTION, False
            return _STALL_NO_MAIL_INSTRUCTION, False
        return (
            "You announced intent without acting. Do NOT narrate "
            "what you're about to do. "
            + (
                "Call the appropriate tool now to produce the deliverable."
                if has_tools
                else "Produce the final answer now."
            )
        ), has_tools

    # ── Made-up tool work (decided in fabrication_guard) ─────────────

    def _outside_texts(self) -> list[str]:
        """Where an ID the model quotes may have come from besides its own
        words: every tool result, person's or automation's message, lane note
        and compaction summary in the session; the request this turn last
        sent (the system prompt, context notes, recalled memory ride in it);
        and the session's ID ledger (IDs from results compaction has dropped).
        Never the model's replies, reasoning or tool-call arguments (nor a
        tool's answer naming them back, nor a summary quoting a reply), a
        rejected reply, or a corrective — it quotes the made-up ID back."""
        texts: list[str] = []
        correctives: list[str] = []
        for msg in self.session.messages if self.session else []:
            if fabrication_guard.is_outside_message(msg):
                texts.append(fabrication_guard.outside_text(msg))
            elif msg_origin.origin_of(msg) == "corrective":
                correctives.append(str(msg.get("content") or ""))
        for request_msg in getattr(self, "_turn_request_messages", None) or ():
            # Tool results are read from the session above, echoes cut.
            if getattr(request_msg, "role", "") in ("assistant", "tool"):
                continue
            content = str(getattr(request_msg, "content", "") or "")
            for corrective in correctives:
                if corrective:
                    content = content.replace(corrective, " ")
            if fabrication_guard.SUMMARY_HEAD in content:
                content = fabrication_guard.without_digest_replies(content)
            texts.append(content)
        texts.append(fabrication_guard.ledger_text(self._id_ledger()))
        return texts

    def _id_ledger(self) -> Any:
        metadata = getattr(self.session, "metadata", None) if self.session else None
        return metadata.get(fabrication_guard.ID_LEDGER_KEY) if isinstance(metadata, dict) else None

    def _answers_a_check(self) -> bool:
        """The reply being judged answers a check's corrective (the last
        stored message), not a "continue" after a cut-off."""
        messages = self.session.messages if self.session else []
        last = messages[-1] if messages else None
        return (msg_origin.is_code_corrective(last)
                and str(last.get("origin_detail") or "") != "continue_cut_off")

    def _task_course_begin(self, user_input: str, *, automated: bool = False) -> None:
        """Update the session's task anchor for this turn's message
        (task_course). Runs right after the message joins the session; never
        fails the turn. With Jev on, Jev's answer on how the message relates
        to the open task replaces the rule-based guess (in the background)."""
        self._task_course_start = None
        self._task_course_live = None
        # A Basna/Vatra worker's frame: the run's goal, this worker's part,
        # and the run's switch and check budget.
        frame = task_course.current_frame()
        self._course_frame = frame
        self._course_watch = jev_course.TurnWatch(max_checks=self._course_max_checks())
        if not self.session or not isinstance(self.session.metadata, dict):
            return
        try:
            messages = self.session.messages
            prev = task_course.previous_turn(messages[:-1])
            start = task_course.begin_turn(
                self.session.metadata,
                user_input,
                prev=prev,
                topic_switch=self._looks_like_topic_switch,
                automated=automated or frame is not None,
                turn_msg=len(messages) - 1,
            )
            self._task_course_start = start
            if frame is not None:
                task_course.apply_frame(self.session.metadata, frame)
        except Exception:  # noqa: BLE001 — the anchor is a help, never a blocker
            log.debug("Task anchor update failed", exc_info=True)
            return
        if automated or frame is not None or not self._course_switch():
            return
        before = start.before.get(task_course.KEY)
        if not task_course.is_open(before) or task_course.is_continue(start.message):
            return
        last_reply = ""
        for msg in reversed(messages[:-1]):
            if isinstance(msg, dict) and msg.get("role") == "assistant" and str(msg.get("content") or "").strip():
                last_reply = str(msg.get("content"))
                break
        state = jev_course.relation_state(before, start.message, last_reply)
        metadata = self.session.metadata
        watch = self._course_watch

        async def _relation() -> None:
            choice, conf, probs = await jev_course.ask_relation(state)
            if choice is None:
                return
            applied = False
            if (conf or 0.0) >= jev_course.RELATION_CONFIDENCE:
                redone = task_course.redo_turn(metadata, start, choice)
                applied = redone is not start
                if applied and getattr(self, "_task_course_start", None) is start:
                    self._task_course_start = redone
            watch.relation_result = (choice, conf, start.relation, applied, probs)
            log.info("Jev course relation", relation=choice, confidence=conf,
                     guess=start.relation, applied=applied)

        try:
            watch.relation_task = asyncio.get_running_loop().create_task(_relation())
        except RuntimeError:
            pass

    def _course_switch(self) -> bool:
        """Whether this turn checks its course with Jev: a worker's frame
        decides for its run, else the agent's own switch."""
        frame = getattr(self, "_course_frame", None)
        if isinstance(frame, dict) and isinstance(frame.get("check"), bool):
            return frame["check"]
        return jev_course.enabled()

    def _course_max_checks(self) -> int:
        """Checks a turn may make: the default, or a worker's share of its
        run's cap (set from the dispatch frame's course)."""
        frame = getattr(self, "_course_frame", None)
        if isinstance(frame, dict) and isinstance(frame.get("max_checks"), int):
            return max(0, min(jev_course.MAX_CHECKS_PER_TURN, frame["max_checks"]))
        return jev_course.MAX_CHECKS_PER_TURN

    def _course_request(self, user_input: str) -> str:
        """The request a Jev judge should read: the task anchor (with what
        was added since and the latest message) when one is open — a
        "continue" turn's own message says nothing — else the turn's text."""
        text = str(user_input or "")
        try:
            course = task_course.current(getattr(self.session, "metadata", None))
            if course is None:
                return text
            plain = (not course.get("goal") and not course.get("amendments")
                     and not course.get("latest")
                     and course.get("anchor") == task_course.person_words(text))
            # A plain turn reads as it always did; the anchor only when it
            # says more than the turn's own message.
            return text if plain else (task_course.note(course) or text)
        except Exception:
            return text

    def _course_mark_folded(self) -> None:
        """A fold or compaction just shrank the turn's context: the next tick
        checks the course, and re-reads the session from its new end."""
        watch = getattr(self, "_course_watch", None)
        if watch is None:
            return
        watch.folded = True
        if self.session is not None:
            watch.scan_idx = len(self.session.messages)

    def _course_finish(
        self, text: Any = "", success: bool = True, turn_usage: dict[str, Any] | None = None,
    ) -> None:
        """End of turn: stop the check in flight, and keep the turn's record
        on the anchor (outcome, steps, tokens, checks, and whether each
        corrective line was followed) — docs/jev-course-plan.md §5."""
        watch = getattr(self, "_course_watch", None)
        if watch is not None:
            watch.cancel()
        self._task_course_live = None
        try:
            self._course_record_turn(watch, text, success, turn_usage)
        except Exception:  # noqa: BLE001 — tracking never fails a turn
            log.debug("Course turn record failed", exc_info=True)

    def _course_save_soon(self) -> None:
        """Save the session once more after the turn's record: the record is
        written in ``finish``, after the turn's own last save, and would
        otherwise wait in memory for the next save (lost if the agent
        restarts first)."""
        manager = getattr(self, "session_manager", None)
        session = self.session
        if manager is None or session is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _save() -> None:
            try:
                await manager.save_session(session)
            except Exception:  # noqa: BLE001 — the next save carries it anyway
                log.debug("Saving the course record failed", exc_info=True)

        task = loop.create_task(_save())
        _COURSE_SAVES.add(task)
        task.add_done_callback(_COURSE_SAVES.discard)

    def _course_record_turn(
        self, watch: Any, text: Any, success: bool, turn_usage: dict[str, Any] | None,
    ) -> None:
        start_idx = getattr(self, "last_turn_start_idx", None)
        if watch is None or not isinstance(start_idx, int) or not self.session:
            return
        metadata = self.session.metadata
        if not isinstance(metadata, dict) or task_course.current(metadata) is None:
            return
        targets = task_course.turn_targets(self.session.messages[start_idx:])
        if not targets:
            return  # a plain chat reply: nothing to track
        usage = turn_usage or {}
        tokens = int(usage.get("total_tokens") or 0) or (
            int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
        start = getattr(self, "_task_course_start", None)
        lines = [
            {"line": key, "at": at, "followed": task_course.followed(targets, at)}
            for key, at in watch.line_marks
        ]
        frame = getattr(self, "_course_frame", None)
        stats = {
            "at": datetime.now(UTC).isoformat(),
            "outcome": task_course.outcome(text, success),
            "relation": getattr(start, "relation", ""),
            "tool_steps": watch.tool_steps,
            "tool_calls": len(targets),
            "tokens": tokens,
            "checks": watch.checks_done,
            "jev": watch.checks_done > 0,
            "worker": isinstance(frame, dict),
            "lines": lines,
        }
        if watch.latest is not None and watch.latest.stage is not None:
            stats["final_stage"] = watch.latest.stage
        task_course.record_turn(metadata, stats)
        self._course_save_soon()
        log.info("Task course turn", **{k: v for k, v in stats.items() if k != "lines"},
                 lines=len(lines), followed=sum(1 for ln in lines if ln["followed"] is True))
        self._emit_tool_output(
            "completion_gate",
            {"step": "course_turn", **stats},
            (
                "step=course_turn\n"
                f"outcome={stats['outcome']}\ntool_steps={stats['tool_steps']}\n"
                f"tokens={tokens}\nchecks={stats['checks']}\n"
                f"lines={len(lines)}\nfollowed={sum(1 for ln in lines if ln['followed'] is True)}"
            ),
        )

    async def _course_tick(self, iteration: int, tools_executed: int, turn_start_idx: int) -> None:
        """Once per loop step, before the model call: count the step, apply a
        finished course check (stage line, at most one corrective line for
        one call), and start the next check when one is due. Never raises."""
        watch = getattr(self, "_course_watch", None)
        if watch is None or not self.session or not isinstance(self.session.metadata, dict):
            return
        try:
            if watch.relation_result is not None:
                choice, conf, guess, applied, probs = watch.relation_result
                watch.relation_result = None
                self._emit_jev_narration(jev_narration.relation(
                    choice, conf, probs, guess, applied, jev_course.RELATION_CONFIDENCE))
                self._emit_tool_output(
                    "completion_gate",
                    {"step": "jev_course_relation", "relation": choice,
                     "confidence": None if conf is None else round(conf, 3),
                     "guess": guess, "applied": applied},
                    (f"step=jev_course_relation\nrelation={choice}\nguess={guess}\n"
                     f"applied={applied}\njudge=jev"),
                )
            messages = self.session.messages
            if watch.scan_idx is None:
                watch.scan_idx = turn_start_idx
            if tools_executed != watch.tools_seen:
                watch.tools_seen = tools_executed
                failed, ok = jev_course.failures_in(messages[watch.scan_idx:])
                watch.note_tool_step(failed, ok)
            watch.scan_idx = len(messages)

            live = dict(getattr(self, "_task_course_live", None) or {})
            live.pop("line", None)
            check = watch.collect()
            if check is not None:
                line_key = jev_course.corrective(check, watch.lines_shown)
                if line_key:
                    watch.lines_shown.append(line_key)
                    live["line"] = jev_course.LINES[line_key]
                    watch.line_marks.append(
                        (line_key, len(task_course.turn_targets(messages[turn_start_idx:]))))
                record = check.record(line_key)
                task_course.record_check(self.session.metadata, record)
                self._emit_tool_output(
                    "completion_gate",
                    {"step": "jev_course", "at_step": check.step,
                     **{k: v for k, v in record.items() if k not in ("step", "at")}},
                    (
                        "step=jev_course\n"
                        f"at_step={check.step}\ntrigger={check.trigger}\n"
                        f"stage={check.stage}\np_on_track={check.on_track}\n"
                        f"next={check.next}\nline={line_key or '-'}\njudge=jev"
                    ),
                )
                self._emit_jev_narration(jev_narration.course_check(check, line_key))
                status = jev_course.status_text(check)
                if status:
                    self._emit_thinking(status, tool="course", phase="tool")
            if watch.latest is not None:
                stage = jev_course.stage_text(watch.latest, watch.tool_steps - watch.latest.step)
                if stage:
                    live["stage"] = stage
            self._task_course_live = live or None

            trigger = watch.due()
            course = task_course.current(self.session.metadata)
            switch = self._course_switch() if trigger else False
            if trigger and course is not None and switch:
                state = jev_course.check_state(
                    course, messages[turn_start_idx:], steps_used=iteration,
                )
                step = watch.tool_steps

                async def _check() -> jev_course.Check | None:
                    if not await jev_course.ready(switch):
                        watch.disabled = True
                        return None
                    return await jev_course.ask_check(state, step=step, trigger=trigger)

                watch.started(asyncio.get_running_loop().create_task(_check()))
        except Exception:  # noqa: BLE001 — a help, never a blocker
            log.debug("Course tick failed", exc_info=True)

    def _turn_made_no_tool_call(self, turn_start_idx: int) -> bool:
        """No tool ran or was attempted in this turn: no call stored (a
        refused or failed one included), no tool result (monitor rows
        aside), none cut off mid-arguments."""
        if getattr(self, "_malformed_retry_count", 0):
            return False
        for msg in (self.session.messages if self.session else [])[turn_start_idx:]:
            if msg.get("tool_calls") or (
                    msg.get("role") == "tool" and not msg_origin.is_monitor_only(msg)):
                return False
        return True

    @staticmethod
    def _claims_send(text: str, user_input: str, offered: frozenset[str]) -> bool:
        """Text written next to tool calls reads as a send claim or a calendar
        change: it is held until the calls answer and judged then
        (:meth:`_settle_held_claim`), when they are stored and count as this
        turn's mail and calendar work."""
        if not text:
            return False
        return bool(
            (offered & fabrication_guard.MAIL_TOOLS
             and fabrication_guard.claims_mail_sent(text, user_input, True))
            or (fabrication_guard.calendar_tools_in(offered)
                and fabrication_guard.claims_calendar_change(text, user_input, True))
        )

    def _recent_tool_use(self, used: Callable[[str], bool]) -> bool:
        """A tool *used* names ran in the last few turns."""
        return any(
            used(str(_tc.get("name") or (_tc.get("function") or {}).get("name", "")))
            for _m in (self.session.messages if self.session else [])[-40:]
            for _tc in (_m.get("tool_calls") or [])
        )

    def _offer_before(self, turn_start_idx: int) -> str | None:
        """The reply the turn's message answers ("Want me to cancel it?" before
        a "yes"); None when the session doesn't hold it (compacted away, a
        first message)."""
        for msg in reversed((self.session.messages if self.session else [])[:turn_start_idx]):
            role = str(msg.get("role", "")).strip().lower()
            if role == "user" and msg_origin.origin_of(msg) not in ("corrective", "fleet_notice"):
                return None
            if (role == "assistant" and msg_origin.origin_of(msg) == "model"
                    and not msg.get("tool_calls") and str(msg.get("content") or "").strip()):
                return str(msg["content"])
        return None

    def _requests_before(self, turn_start_idx: int) -> tuple[tuple[str, str | None], ...]:
        """The person's last messages before the turn's, the newest first, each
        with the reply it answered: what "finish the job" is about."""
        messages = self.session.messages if self.session else []
        asked = [idx for idx in range(min(turn_start_idx, len(messages)))
                 if msg_origin.is_human_input(messages[idx])]
        return tuple((msg_origin.model_view_text(messages[idx]), self._offer_before(idx))
                     for idx in reversed(asked[-8:]))

    def _judge_reply(
        self, raw: str, text: str, turn_start_idx: int, user_input: str,
        offered: frozenset[str], *, held: bool = False,
    ) -> fabrication_guard.Verdict:
        """Every check on a reply about to ship (see
        :func:`fabrication_guard.judge_reply`): *raw* as the model wrote it,
        *text* as it would ship, *offered* the tools this turn offers. *held*:
        text written next to tool calls — only its mail claim is judged."""
        if held and not self._claims_send(text, user_input, offered):
            return fabrication_guard.Verdict()   # nothing claimed: nothing to hold
        messages = self.session.messages if self.session else []
        turn = getattr(self, "_turn_origin", None)
        facts = fabrication_guard.TurnFacts(
            request=user_input,
            turn_steps=fabrication_guard.tool_steps(messages[turn_start_idx:]),
            session_steps=fabrication_guard.tool_steps(messages),
            sent_ids=fabrication_guard.ledger_sent_ids(self._id_ledger()),
            relayed=tuple(str(msg.get("content") or "") for msg in messages
                          if fabrication_guard.is_relay_message(msg)),
            recent_mail=self._recent_tool_use(fabrication_guard.MAIL_TOOLS.__contains__),
            mail_tools=offered & fabrication_guard.MAIL_TOOLS,
            event_ids=fabrication_guard.ledger_event_ids(self._id_ledger()),
            recent_calendar=self._recent_tool_use(fabrication_guard.is_calendar_tool),
            calendar_tools=fabrication_guard.calendar_tools_in(offered),
            # A turn offered no tool is not judged for IDs or lookups.
            known=tuple(self._outside_texts()) if offered and not held else None,
            # A delegated result carries another agent's lookups.
            no_tool_call=(
                bool(offered) and not held
                and not (isinstance(turn, tuple) and turn and turn[0] == "delegated_result")
                and self._turn_made_no_tool_call(turn_start_idx)
            ),
            tools=offered,
            offer=self._offer_before(turn_start_idx),
            earlier=(self._requests_before(turn_start_idx)
                     if fabrication_guard.carries_on(user_input) else ()),
            payment_tools=offered & fabrication_guard.PAYMENT_TOOLS,
            whatsapp_tools=offered & fabrication_guard.WHATSAPP_TOOLS,
            # Held text is judged for mail and calendar only (see above).
            delegation_tools=frozenset() if held else offered & fabrication_guard.DELEGATION_TOOLS,
            others_turn=isinstance(turn, tuple) and bool(turn) and turn[0] in ("peer", "delegated_result"),
            schedule_tools=frozenset() if held else offered & fabrication_guard.SCHEDULE_TOOLS,
            scheduled=isinstance(turn, tuple) and bool(turn) and turn[0] == "cron",
            # A file the reply hands over: does the agent have it?
            file_exists=(None if held or not offered
                         else lambda name: turn_deliverables.has_file_named(self, name)),
        )
        return fabrication_guard.judge_reply(raw, text, facts)

    def _mac_receipt(self) -> dict[str, Any] | None:
        """What this turn did on the person's Mac, for the line under its reply."""
        start = getattr(self, "last_turn_start_idx", None)
        others = isinstance(start, int) and not self._turn_made_no_tool_call(start)
        return mac_ledger.receipt(self, other_calls=others)

    async def _check_mac_claim(
        self, verdict: fabrication_guard.Verdict, text: str, turn_start_idx: int, user_input: str,
        offered: frozenset[str], turn_usage: dict[str, int] | None,
    ) -> fabrication_guard.Verdict:
        """A reply about the person's Mac, held against the turn's tally
        (:mod:`mac_ledger`): *verdict* as it was when the two agree.

        The tally says whether there is a doubt; only then the agent's own
        model is asked whether the reply tells of work the record doesn't
        show. No answer (an error, a timeout) leaves *verdict* alone."""
        turn = getattr(self, "_turn_origin", None)
        if isinstance(turn, tuple) and turn and turn[0] != "human":
            return verdict
        if not str(text or "").strip() or _only_thanks(user_input):
            return verdict
        tally = mac_ledger.of(self)
        no_calls = self._turn_made_no_tool_call(turn_start_idx)
        if verdict.false:          # turned down already: nothing to ask, only what ships in the end
            if (no_calls and mac_ledger.from_the_mac(self)
                    and fabrication_guard.ACTION_CLAIM in verdict.kinds):
                return replace(verdict, replacement=mac_ledger.NOTHING_REPLY)
            return verdict
        if not mac_ledger.concerns(self) and not (
                # Asked in another chat, with the Mac worked a moment ago: a
                # reply made of words alone may tell of more work there.
                no_calls and mac_ledger.MAC_TOOL in offered
                and self._recent_tool_use(mac_ledger.MAC_TOOL.__eq__)):
            return verdict
        if not mac_ledger.doubtful(tally, text):
            return verdict
        messages = self.session.messages if self.session else []
        record = mac_ledger.record_lines(
            tally, mac_ledger.other_lines(fabrication_guard.tool_steps(messages[turn_start_idx:])))
        earlier = [*mac_ledger.earlier_lines(fabrication_guard.tool_steps(messages[:turn_start_idx])),
                   *mac_ledger.quick_lines(user_input)]
        # The check's own answer must not replace what the reply left for its message.
        kept = getattr(self, "_pending_reasoning_content", "")
        try:
            response = await asyncio.wait_for(self._complete_with_guards(
                messages=[
                    Message(role="system", content=mac_ledger.CHECK_SYSTEM),
                    Message(role="user", content=mac_ledger.check_prompt(user_input, text, record, earlier)),
                ],
                tools=None,
                interaction_label="mac_claim_check",
                turn_usage=turn_usage,
                max_tokens=mac_ledger.CHECK_TOKENS,
            ), timeout=mac_ledger.CHECK_TIMEOUT_S)
            claims = mac_ledger.read_answer(str(getattr(response, "content", "") or ""))
        except Exception as exc:  # noqa: BLE001 — a check never stops a reply
            log.warning("The check of the Mac's record failed", error=str(exc) or type(exc).__name__)
            claims = None
        finally:
            self._pending_reasoning_content = kept
        log.info("Reply held against the Mac's record", acted=tally.acted, changed=tally.changed,
                 failed=tally.failed, looked=tally.looked, claims_more=claims)
        if not claims:
            return verdict
        has_tool = getattr(getattr(self, "tools", None), "has_tool", None)
        can_act = not tally.said_no and bool(offered) and (
            # Held back behind the tool search, it is still the agent's to call.
            mac_ledger.MAC_TOOL in offered or bool(callable(has_tool) and has_tool(mac_ledger.MAC_TOOL)))
        return replace(
            verdict,
            kinds=("mac_record",),
            corrective=mac_ledger.corrective(tally, record, can_act=can_act),
            backstop=mac_ledger.backstop(tally),
            force_tool=can_act and not tally.acted,
            # Not one call in the whole turn: there is nothing true to keep of it.
            replacement=mac_ledger.NOTHING_REPLY if no_calls else "",
        )

    def _reject_fabrication(self, text: str, verdict: fabrication_guard.Verdict) -> None:
        """Store a false reply as rejected (later turns never replay it as an
        example) and the corrective after it; uses one retry."""
        self._fabrication_retry_count += 1
        detail = verdict.origin_detail
        self._add_session_message(
            role="assistant", content=text, origin="rejected", origin_detail=detail,
        )
        self._add_session_message(
            role="user", content=verdict.corrective, origin="corrective", origin_detail=detail,
        )

    def _force_tool_on_next_call(self) -> None:
        """The very next provider call must call a tool (``tool_choice``
        "required"); the provider consumes the override once, then it is
        "auto" again."""
        try:
            setattr(self.provider, "_tool_choice_override", "required")
        except Exception:
            pass

    @staticmethod
    def _note_fabrication(verdict: fabrication_guard.Verdict, outcome: str) -> None:
        """The turn register's record of what the gate found (each kind) and what came of it."""
        for kind in verdict.kinds:
            turn_register.note_check("fabrication", outcome, kind)

    def _log_fabrication(self, verdict: fabrication_guard.Verdict, text: str, **extra: Any) -> None:
        log.warning(
            "fabricated_reply",
            attempt=min(self._fabrication_retry_count + 1, MAX_FABRICATION_RETRIES),
            max_retries=MAX_FABRICATION_RETRIES,
            kinds=",".join(verdict.kinds),
            backstop=self._fabrication_retry_count >= MAX_FABRICATION_RETRIES,
            refused=bool(verdict.refused),
            calendar_refused=bool(verdict.calendar_refused),
            narrated=list(verdict.narrated),
            actions=list(verdict.actions),
            made_up_ids=list(verdict.fabricated),
            preview=text[:160],
            **extra,
        )

    def _settle_held_claim(
        self, text: str, turn_start_idx: int, user_input: str, offered: frozenset[str],
    ) -> bool:
        """A send claim written next to tool calls, judged now that they have
        answered: True when it stands (a send among them went out); otherwise
        it is stored as rejected with the corrective (while retries last) and
        never shown."""
        verdict = self._judge_reply(text, text, turn_start_idx, user_input, offered, held=True)
        if not verdict.false:
            return True
        self._log_fabrication(verdict, text, with_tool_calls=True)
        retrying = self._fabrication_retry_count < MAX_FABRICATION_RETRIES
        self._note_fabrication(verdict, "sent_back" if retrying else "blocked")
        if retrying:
            self._reject_fabrication(text, verdict)
        return False

    def _with_fabrication_backstop(
        self, text: str, turn_start_idx: int, user_input: str, offered: frozenset[str],
    ) -> str:
        """*text* as shipped without a retry (a salvage, a fallback answer):
        what the gate would turn down gets the backstop lines it would add."""
        if fabrication_guard.has_backstop(text):
            return text
        verdict = self._judge_reply(text, text, turn_start_idx, user_input, offered)
        if not verdict.false or not verdict.backstop:
            return text
        self._log_fabrication(verdict, text, shipped_without_retry=True)
        self._note_fabrication(verdict, "flagged")
        return str(text).rstrip() + "\n\n" + verdict.backstop

    # ------------------------------------------------------------------
    # complete() — main entry point
    # ------------------------------------------------------------------

    async def run_basna_command(self, args: str) -> str:
        """Shared `/basna` command body. With no args, returns help; otherwise
        starts a Basna run via the tool (deterministic — no model in the loop).
        Called from complete() (WhatsApp/other), the web slash handler, and the
        Telegram dispatcher, so the command behaves identically on every channel."""
        task = (args or "").strip()
        if not task:
            return BASNA_COMMAND_HELP
        tools = getattr(self, "tools", None)
        if tools is None or not tools.has_tool("basna"):
            return "The Basna tool isn't available on this agent."
        try:
            res = await self._execute_tool_with_guard(
                "basna", {"action": "start", "task": task}, "basna-command",
            )
            return (getattr(res, "content", "") or "").strip() or "Basna run started."
        except Exception as exc:  # noqa: BLE001 — surface a clean message
            return f"I couldn't start the Basna run: {exc}"


    def _turn_wants_telegram_news(self) -> bool:
        """The owner's own live turn on an owner instance (see the Telegram
        news fetch in complete())."""
        if getattr(self, "_speaker_scoped", False) is True:
            return False
        turn = getattr(self, "_turn_origin", None)
        if not (isinstance(turn, tuple) and turn and turn[0] == "human"):
            return False
        try:
            from captain_claw.shared_usage import usage_allowed

            return usage_allowed(self)
        except Exception:
            return False
    async def complete(self, user_input: str) -> str:
        """Process user input and return response.

        Args:
            user_input: User's message

        Returns:
            Agent's response
        """
        if not self._initialized:
            await self.initialize()
        # Where this turn starts in session.messages once its user message is
        # in (and any auto-compaction has run); callers that slice the turn's
        # messages after complete() read it. Reset before the early returns
        # below, so a slash-command turn never leaves the previous turn's.
        self.last_turn_start_idx = None

        # `/basna` slash command. Channels that intercept slash commands (web,
        # Telegram) call run_basna_command directly; this branch covers the ones
        # that funnel raw text through complete() (WhatsApp, API).
        _st = user_input.strip()
        if _st.lower() == "/basna" or _st.lower().startswith("/basna "):
            _reply = await self.run_basna_command(_st[len("/basna"):])
            self._add_session_message(role="user", content=user_input)
            self._add_session_message(role="assistant", content=_reply, origin="command")
            return _reply

        # `/code` slash command — works on every channel that funnels through
        # complete() (web, WhatsApp, Telegram, API). Unlike /basna's verbatim
        # relay, the task often references the conversation ("/code what we
        # talked about"), so the MODEL resolves it: we rewrite the input into a
        # directive and run a normal turn — the model calls the `code` tool with
        # a concrete task+context, or asks the user to clarify.
        if _st.lower() == "/code" or _st.lower().startswith("/code "):
            _args = _st[len("/code"):].strip()
            _tools = getattr(self, "tools", None)
            if _tools is None or not _tools.has_tool("code"):
                _reply = "The code tool isn't available on this agent."
                self._add_session_message(role="user", content=user_input)
                self._add_session_message(role="assistant", content=_reply, origin="command")
                return _reply
            if not _args:
                self._add_session_message(role="user", content=user_input)
                self._add_session_message(role="assistant", content=CODE_COMMAND_HELP, origin="command")
                return CODE_COMMAND_HELP
            user_input = _CODE_COMMAND_DIRECTIVE.format(args=_args)
            # fall through to the normal model turn below

        # `/publish` slash command — same shape as `/code`: the request usually
        # references the conversation ("/publish that as 'weather'"), so the
        # MODEL resolves which VFS folder + kind and calls the `hosting` tool.
        if _st.lower() == "/publish" or _st.lower().startswith("/publish "):
            _args = _st[len("/publish"):].strip()
            _tools = getattr(self, "tools", None)
            if _tools is None or not _tools.has_tool("hosting"):
                _reply = "The hosting tool isn't available on this agent."
                self._add_session_message(role="user", content=user_input)
                self._add_session_message(role="assistant", content=_reply, origin="command")
                return _reply
            if not _args:
                self._add_session_message(role="user", content=user_input)
                self._add_session_message(role="assistant", content=PUBLISH_COMMAND_HELP, origin="command")
                return PUBLISH_COMMAND_HELP
            user_input = _PUBLISH_COMMAND_DIRECTIVE.format(args=_args)
            # fall through to the normal model turn below

        # `/team` slash command — same shape as `/code`: the model splits the
        # task and calls `team propose`, which starts at once (the person asked).
        self._team_forced = False
        if _st.lower() == "/team" or _st.lower().startswith("/team "):
            _args = _st[len("/team"):].strip()
            from captain_claw import team_up as _team_up

            _refused = _team_up.refusal_for_person(self)
            if not _args or _refused:
                self._add_session_message(role="user", content=user_input)
                _reply = _refused or TEAM_COMMAND_HELP
                self._add_session_message(role="assistant", content=_reply, origin="command")
                return _reply
            self._team_forced = True
            user_input = _TEAM_COMMAND_DIRECTIVE.format(
                task=_args[:4000], most=_team_up.read_settings()["max_helpers"])
            # fall through to the normal model turn below

        # Deterministic Basna relay: when the user explicitly asks to run/execute
        # a Basna, hand the task straight to the `basna` tool rather than relying
        # on the model to pick the tool — weak models otherwise do the research
        # themselves. Covers every channel (web/whatsapp/glasses/api) since they
        # all funnel through complete().
        _tools = getattr(self, "tools", None)
        if _tools is not None and _tools.has_tool("basna"):
            _basna_task = _detect_basna_run(user_input)
            if _basna_task:
                self._add_session_message(role="user", content=user_input)
                try:
                    _res = await self._execute_tool_with_guard(
                        "basna", {"action": "start", "task": _basna_task}, "basna-relay",
                    )
                    _reply = (getattr(_res, "content", "") or "").strip() or "Basna run started."
                except Exception as _e:  # noqa: BLE001 — surface a clean message
                    _reply = f"I couldn't start the Basna run: {_e}"
                self._add_session_message(role="assistant", content=_reply, origin="command")
                return _reply

        self._last_memory_debug_signature = None
        self._last_semantic_memory_debug_signature = None
        # When the user explicitly asks for fresh/web data (e.g. "refresh from
        # the web, don't use memory"), skip the automatic memory-context
        # injection for this whole turn so the agent can't lean on stale memory.
        self._skip_memory_injection = _wants_fresh_data(user_input)
        restore_skill_env = self._apply_skill_env_overrides_for_run()
        skill_env_restored = False

        turn_usage = self._empty_usage()
        self.last_usage = self._empty_usage()
        # Clear any stale cancel signal from a previous turn so it doesn't
        # immediately abort this new turn.
        cancel_ev = getattr(self, "cancel_event", None)
        if cancel_ev is not None:
            cancel_ev.clear()
        # Reset per-turn duplicate tool call tracker.  This dict maps
        # (tool_name, canonical_args_json) → execution count so that we can
        # detect the LLM re-requesting the exact same tool call and stop it
        # before wasting resources on an infinite re-fetch loop.
        self._turn_tool_call_counts: dict[str, int] = {}
        # ...and the state of the files each of those calls touched, after its
        # last run (loop_guards.fingerprint): a changed file makes a repeat new.
        self._turn_tool_call_fps: dict[str, tuple] = {}
        # ...and the last call with how often it came in a row (a tool that
        # reads a live screen is a loop only when repeated back to back).
        self._turn_live_row: tuple[str, int] = ("", 0)
        # Reset blind-rewrite tracker — a full write in a PREVIOUS turn must
        # not block a rewrite the user explicitly asked for in this turn.
        self._blind_write_paths: set[str] = set()
        # The "look at the page you wrote" note goes once per turn.
        self._visual_check_noted: bool = False
        # Reset the per-turn Jev block reviews (jev_block_review): how many
        # ran, and the calls Jev already let repeat once.
        self._jev_block_reviews: int = 0
        self._jev_released_sigs: set[str] = set()
        # Reset per-turn all-blocked streak counter.
        self._all_blocked_streak: int = 0
        # Reset tool-avoidance nudge flag (one nudge per turn max).
        self._tool_avoidance_nudged: bool = False
        # Reset per-turn stall retry counter. Bumped each time we silently
        # re-roll a no-tool-call response that reads as an intent-only
        # stall ("Let me…", "I'll fetch…").  Capped by MAX_STALL_RETRIES
        # so a genuinely-stuck turn still terminates.
        self._stall_retry_count: int = 0
        # The check before delivering (Drive, agent_completion_mixin) runs at
        # most once per turn; so do the caveat and snippet checks next to it.
        self._delivery_check_done: bool = False
        self._caveat_check_done: bool = False
        self._snippet_check_done: bool = False
        # The format check reads the files changed on disk since this moment.
        self._format_check_done: bool = False
        import time as _time

        self._turn_started_wall: float = _time.time()
        # Drive's extra-work step: None until the asked work is delivered at
        # Ambitious, then its state for the rest of the turn.
        self._extra_work: dict[str, Any] | None = None
        # Reset per-turn counter of replies turned down as made-up tool work
        # (a false send, a made-up ID, a narrated lookup): one budget for all,
        # MAX_FABRICATION_RETRIES, apart from the stall one — see the gate
        # below. The request last sent is what the ID check reads as given.
        self._fabrication_retry_count: int = 0
        self._turn_request_messages: list[Message] | None = None
        self._turn_request_tools: list[Any] | None = None
        # Reset per-turn malformed / cut-off tool-call retry counter. Bumped
        # each time a truncated-JSON, length-truncated, or guard-refused tool
        # call is turned into a forced corrective re-issue. Off (0) unless the
        # process sets tools.malformed_call_retries / CLAW_MALFORMED_CALL_RETRIES
        # (Vatra workers default to 2), so existing single-agent runs are
        # byte-identical.
        self._malformed_retry_count: int = 0
        # Reset per-turn empty-answer retry counter. Bumped each time the
        # completion gate refuses to finalize a zero-length reply. Capped by
        # MAX_EMPTY_ANSWER_RETRIES: without a cap, a model that returns empty
        # every time would re-roll all the way to the hard iteration ceiling
        # (80+ LLM calls) instead of failing in three.
        self._empty_answer_retries: int = 0
        # New turn → re-render the system prompt once (it embeds the clock;
        # _build_messages freezes it for the rest of the turn so the
        # provider's prompt-prefix cache hits on every tool-loop call).
        # The background context notes are frozen per turn the same way.
        self._turn_system_prompt = None
        self._turn_context_notes = None
        # The in-turn context governor's cut point belongs to one turn.
        self._reset_turn_window()
        # So is the step state (step_budget.py): none until the loop starts.
        self._turn_steps = None
        self._turn_steps_grant = None
        # Reset per-turn coverage-gate valve counters (no-net-progress
        # streak, best missing seen, total blocks, turn key).
        self._coverage_gate_streak: int = 0
        self._coverage_gate_best_missing: int | None = None
        self._coverage_gate_blocks: int = 0
        self._coverage_gate_turn_idx: int | None = None
        # Same for the scale-reply gate: its key is the turn start, which
        # repeats from turn to turn once auto-compaction resets the list.
        self._scale_reply_gate_turn_idx: int | None = None
        self._pw_enforcement_streak: int = 0
        # Reset per-turn success flag (updated by finish()), and whether the
        # user stopped the turn (the Taskboard tells a Stop from a failure).
        self._last_complete_success = True
        self._last_complete_cancelled = False
        # Scale-progress tracker: populated when the scale advisory fires.
        # The tool loop uses this to emit "3 of 27 (11%)" progress.
        self._scale_progress: dict[str, Any] | None = None
        self._deferred_scale_attempts: int = 0
        planning_pipeline: dict[str, Any] | None = None
        recent_source_urls: list[str] = []
        # What's new on the owner's Telegram since this agent's last look, for
        # the turn's context block (one line, counts only). Fetched once, here,
        # for the sync _build_messages path — and only on the owner's own live
        # turns on an owner instance: the look moves the agent's cursor, so a
        # cron / peer / worker turn would use up "new" before the user saw it,
        # and a member, public or BotPort turn must never see the owner's chats.
        self._turn_telegram_news = None
        self._turn_whatsapp_news = None
        self._turn_line_news = None
        if self._turn_wants_telegram_news():
            try:
                from captain_claw import telegram_inbox_client
                self._turn_telegram_news = await telegram_inbox_client.news()
            except Exception:
                self._turn_telegram_news = None
            # The owner's WhatsApp, under the same rule (the look moves a cursor).
            try:
                from captain_claw import whatsapp_web_client
                self._turn_whatsapp_news = await whatsapp_web_client.news()
            except Exception:
                self._turn_whatsapp_news = None
            # The owner's Line in Flight Deck, the same way (the count moves
            # this agent's "told" cursor there).
            try:
                from captain_claw import line_client
                self._turn_line_news = await line_client.news()
            except Exception:
                self._turn_line_news = None
        # Pre-populate playbook context cache for the sync _build_messages path.
        if hasattr(self, "_build_playbook_context_note"):
            try:
                _pb_note = await self._build_playbook_context_note(user_input)
                self._playbook_context_cache = {"query": user_input, "note": _pb_note}
            except Exception:
                self._playbook_context_cache = None

        # Refresh project context cache each turn so newly-linked sessions
        # pick up project context without requiring agent restart.
        if hasattr(self, "_refresh_project_context_cache"):
            try:
                await self._refresh_project_context_cache()
            except Exception:
                pass

        effective_user_input = user_input
        effective_user_input, clarification_context_applied = self._resolve_effective_user_input(user_input)

        _force_script = getattr(self, "_force_script_mode", False)

        # Pre-populate cross-session context cache for _build_messages.
        self._cross_session_context_cache = None
        if hasattr(self, "_resolve_cross_session_context"):
            try:
                _cs_note = await self._resolve_cross_session_context(effective_user_input)
                if _cs_note:
                    selectors = self._extract_session_references(effective_user_input)
                    self._cross_session_context_cache = {
                        "note": _cs_note,
                        "selectors": selectors,
                    }
                    log.info(
                        "Cross-session context cached for _build_messages",
                        selectors=selectors,
                        note_length=len(_cs_note),
                    )
            except Exception as exc:
                log.debug("Cross-session context resolution failed", error=str(exc))

        require_all_sources = self._request_references_all_sources(effective_user_input)
        is_worker = getattr(self, "_is_worker", False)
        use_contract_pipeline = self._should_use_contract_pipeline(
            effective_user_input,
            self.planning_enabled,
            pipeline_mode=self.pipeline_mode,
        )
        if clarification_context_applied and not self._is_simple_request(user_input):
            # Clarification follow-ups usually represent partially-specified
            # continuations of a larger request; keep strict completion gating.
            # But a SIMPLE follow-up (a short read-only ask or trivial edit)
            # doesn't justify the heavyweight pipeline — forcing it there is
            # what made trivial follow-ups loop until the stuck detector fired.
            # Check the raw user message, not the merged input (the merge always
            # looks "complex" because it splices in prior context).
            use_contract_pipeline = True
        # Workers should never use contract pipelines — they execute a
        # single focused task and should return as soon as it's done.
        if is_worker:
            use_contract_pipeline = False
        explicit_script_request = self._is_explicit_script_request(effective_user_input)
        enforce_python_worker_mode = explicit_script_request and not is_worker
        session_id = self._current_session_slug()
        session_tool_policy = self._session_tool_policy_payload()
        # Stop (the chat's button, /stop, a team's or a run's own stop) reaches
        # the tool that is running: it is ended, the rest of the reply's calls
        # don't start, and the loop below ends the turn. Cleared at the start
        # of this turn, so only a stop meant for it counts.
        turn_abort_event = getattr(self, "cancel_event", None) or asyncio.Event()
        available_tools = {
            name.strip().lower()
            for name in self.tools.list_tools(
                session_id=session_id,
                session_policy=session_tool_policy,
            )
        }
        python_worker_tools_available = {"write", "shell"}.issubset(available_tools)
        python_worker_attempted = False
        list_task_plan: dict[str, Any] = {
            "enabled": False,
            "members": [],
            "strategy": "none",
            "per_member_action": "",
            "confidence": "low",
        }
        task_contract: dict[str, Any] | None = None
        completion_requirements: list[dict[str, Any]] = []
        completion_feedback: str = ""
        # A text answer cut off by the output limit (or a broken stream) is
        # continued, and the parts joined, instead of shipped half-done. The
        # parts are joined only onto the reply that answers the continuation.
        _answer_parts: list[str] = []
        _answer_continuations = 0
        _continue_answer_next = False

        def _restore_skill_env_once() -> None:
            nonlocal skill_env_restored
            if skill_env_restored:
                return
            skill_env_restored = True
            try:
                restore_skill_env()
            except Exception:
                pass

        def finish(text: str, success: bool = True) -> str:
            # A turn that ends while its extra-work step is still open (out of
            # steps, stuck, cancelled, a guard) still owes the person the
            # answer that was finished before the step began.
            text, success = self._extra_work_rescue(text, success)
            self._course_finish(text, success, turn_usage)
            self._emit_thinking("", phase="done")
            self._turn_request_messages = None   # held for the made-up ID check and run_watch
            self._turn_request_tools = None
            self._turn_steps = None              # no step limit to raise once it ends
            self._turn_steps_grant = None
            if planning_pipeline is not None:
                self._finalize_pipeline(planning_pipeline, success=success)
            self._finalize_turn_usage(turn_usage)
            _restore_skill_env_once()
            self._last_complete_success = success
            if success:
                self._record_timing_event("last_assistant_at")
            if isinstance(text, str):
                from captain_claw.dsml import strip_dsml

                text = strip_dsml(text)  # DeepSeek's call markup is never an answer
                from captain_claw.call_markup import strip_call_markup

                text = strip_call_markup(text)  # nor is any other model's
            return text

        async def end_stopped_turn() -> str:
            """End the turn the person stopped."""
            self._set_runtime_status("waiting")
            self._emit_thinking("Cancelled", phase="done")
            turn_abort_event.clear()
            self._last_complete_cancelled = True
            # Keep what the turn did so far (its tool calls and results):
            # only a finished answer saves the session otherwise, so a
            # cancelled turn would vanish from the conversation.
            try:
                await self.session_manager.save_session(self.session)
            except Exception:  # noqa: BLE001 — cancelling must not fail on a save
                log.warning("Saving a cancelled turn failed", exc_info=True)
            return finish("Request cancelled by user.", success=False)

        def _backstopped(text: Any) -> Any:
            """A reply shipped without the gate's retry (a salvage, a fallback
            answer): what the gate would turn down in it (a false send, a
            made-up ID, a narrated lookup) gets the backstop lines."""
            if not isinstance(text, str) or not text.strip():
                return text
            return self._with_fabrication_backstop(text, turn_start_idx, user_input, _offered_tools)

        async def _salvage_partial_result(reason: str, fresh_summary: bool = False) -> str:
            """Try to produce a useful partial result when the agent gets
            stuck, exhausts its budget, or fails after retries.

            1. Checks for a substantial assistant text (>100 chars) — if
               found, returns it directly.
            2. Checks whether tool results contain meaningful content —
               if so, makes one final LLM call asking the model to
               summarise what it has gathered so far.
            3. Falls back to the last short assistant text (>20 chars).
            4. Returns empty string if nothing useful is available.

            A reply a gate turned down is never salvaged, and what is shipped
            still reporting tool work nobody did gets the gate's backstop lines.

            *fresh_summary* (the step limit): the model writes where the work
            stands from everything it gathered, before any older reply is
            reused — the last long reply is then usually a mid-run narration
            ("Now I'll render pages 3-9…"), not a result.
            """
            return _backstopped(await _salvage_raw(reason, fresh_summary))

        async def _salvage_summary(prompt: str) -> str:
            try:
                self._set_runtime_status("thinking")
                salvage_messages = self._build_messages(
                    tool_messages_from_index=turn_start_idx,
                    query=effective_user_input,
                )
                salvage_messages.append(Message(role="user", content=prompt))
                salvage_messages = await self._gate_outgoing(salvage_messages)
                salvage_resp = await self.provider.complete(
                    messages=salvage_messages,
                    tools=None,
                    max_tokens=2048,
                )
                salvage_text = str(getattr(salvage_resp, "content", "") or "").strip()
                if salvage_text and len(salvage_text) > 30:
                    return salvage_text
            except Exception as _salv_err:
                log.debug("Salvage LLM call failed", error=str(_salv_err))
            return ""

        async def _salvage_raw(reason: str, fresh_summary: bool = False) -> str:
            if not self.session:
                return ""
            # 0. An answer cut off mid-continuation: its joined parts.
            if _answer_parts:
                return _join_cut_off(_answer_parts)
            turn_msgs = self.session.messages[turn_start_idx:]
            has_tool_results = any(
                _msg.get("role") == "tool"
                and len(str(_msg.get("content", ""))) > 80
                for _msg in turn_msgs
            )
            # The step limit: any tool work is worth a landing, however short
            # its results were.
            if fresh_summary and any(_msg.get("role") == "tool" for _msg in turn_msgs):
                _landing = await _salvage_summary(
                    "[SYSTEM: This message's step limit is reached — no more tool calls. "
                    "Write the user the result so far from what you gathered and did: "
                    "what is done (with its results and the files you saved), what is "
                    "still left, and what you'd do next. Do NOT call any tools and do "
                    "not claim anything you didn't do.]"
                )
                if _landing:
                    return _landing

            # 1. Look for a substantial assistant response (likely a real answer).
            last_short_assistant = ""
            for _msg in reversed(turn_msgs):
                if _msg.get("role") == "assistant" and _msg.get("origin") != "rejected":
                    _c = str(_msg.get("content", "")).strip()
                    if _c and len(_c) > 100:
                        return _c
                    if _c and len(_c) > 20 and not last_short_assistant:
                        last_short_assistant = _c

            # 2. Check if tool results have meaningful content worth
            #    salvaging via a quick LLM summary call.
            if has_tool_results and not fresh_summary:
                salvage_text = await _salvage_summary(
                    f"[SYSTEM: {reason}. Based on the tools you used "
                    "and data you gathered, provide the best possible "
                    "response to the original request. Summarise what "
                    "you found. Do NOT call any tools.]"
                )
                if salvage_text:
                    return salvage_text

            # 3. Fall back to last short assistant text.
            return last_short_assistant

        async def attempt_finalize(
            output_text: str,
            iteration: int,
            finish_success: bool = True,
        ) -> tuple[bool, str, bool]:
            """Wrapper around _attempt_finalize_response that updates closure vars."""
            nonlocal completion_feedback, python_worker_attempted, list_task_plan
            (
                finalized,
                final_text,
                fin_success,
                completion_feedback,
                python_worker_attempted,
            ) = await self._attempt_finalize_response(
                output_text=output_text,
                iteration=iteration,
                hard_turn_iterations=hard_turn_iterations,
                finish_success=finish_success,
                effective_user_input=effective_user_input,
                user_input=user_input,
                turn_start_idx=turn_start_idx,
                turn_usage=turn_usage,
                session_tool_policy=session_tool_policy,
                planning_pipeline=planning_pipeline,
                list_task_plan=list_task_plan,
                task_contract=task_contract,
                completion_requirements=completion_requirements,
                completion_feedback=completion_feedback,
                enforce_python_worker_mode=enforce_python_worker_mode,
                python_worker_attempted=python_worker_attempted,
            )
            return finalized, final_text, fin_success

        # True once a scale loop handed the turn back: the steps after it
        # (summarise, email, chart) are still work the turn owes.
        scale_post_work = False

        def post_scale_note(micro_result: dict[str, Any]) -> None:
            """Tell the model, once, that the scale loop handed the turn back.

            The note goes into the turn's history, where it is read once. Held
            as gate feedback it was appended as the last word of every later
            call of the turn, and the model answered it on every step ("The
            scale loop only covered …") or took its "provide a final summary"
            as an order to stop.
            """
            nonlocal completion_feedback, scale_post_work
            _sp_note = getattr(self, "_scale_progress", None)
            _out = str(_sp_note.get("_output_file", "") or "") if _sp_note else ""
            self._add_session_message(
                role="user", content=_scale_done_note(micro_result, _out),
            )
            completion_feedback = ""
            scale_post_work = True

        turn_start_idx = len(self.session.messages) if self.session else 0

        # Compute a domain filter so that _collect_recent_source_urls only
        # returns URLs relevant to the current request.  We extract domains
        # from the effective user input *and* the last assistant response
        # (which contains the specific items the user is referring to in
        # follow-up / clarification scenarios).
        domain_filter = self._extract_mentioned_domains(effective_user_input)
        if self.session and self.session.messages:
            for msg in reversed(self.session.messages):
                if msg.get("role") == "assistant":
                    assistant_text = str(msg.get("content", ""))
                    domain_filter |= self._extract_mentioned_domains(assistant_text)
                    break
        recent_source_urls = self._collect_recent_source_urls(
            turn_start_idx, domain_filter=domain_filter or None,
        )
        allowed_user_input, input_guard_error = await self._enforce_guard(
            guard_type="input",
            interaction_label="user_turn",
            content=user_input,
            turn_usage=turn_usage,
        )
        if not allowed_user_input:
            return finish(input_guard_error, success=False)

        # Add user message to session
        self._add_session_message("user", user_input)
        turn_user_msg = (
            self.session.messages[-1] if self.session and self.session.messages else None
        )
        # Stamp the last REAL user-message time (skip cron/scheduler-driven
        # and other automated turns — those record their own timestamps).
        _turn = getattr(self, "_turn_origin", None)
        _human_turn = not (isinstance(_turn, tuple) and _turn and _turn[0] != "human")
        if not getattr(self, "_turn_is_automated", False) and _human_turn:
            self._record_timing_event("last_user_msg_at")
        # The task anchor (task_course): which request this turn works on,
        # kept in the session so "continue" and folds don't lose it.
        self._task_course_begin(
            user_input, automated=bool(getattr(self, "_turn_is_automated", False)) or not _human_turn,
        )
        await self._auto_compact_if_needed()
        # Compaction swaps session.messages for [summary, *recent tail], so
        # the index captured above can point past this turn: every tool
        # result of the turn would then read as historical and be filtered
        # out of the prompt, and the stuck/salvage/completion checks would
        # slice an empty list.
        turn_start_idx = self._turn_start_after_compaction(turn_user_msg, turn_start_idx)
        self.last_turn_start_idx = turn_start_idx
        # The person's privacy gate (Flight Deck; asked at most once a minute):
        # known before this turn's notes are built, so none carries what it covers.
        try:
            from captain_claw import anonymize_gate_client

            await anonymize_gate_client.decision(self)
        except Exception:
            pass
        # The owner's caches are never loaded for a shared-agent member.
        if getattr(self, "_speaker_scoped", False) is not True:
            await self._refresh_cron_context_cache()
            await self._refresh_todo_context_cache()
            await self._refresh_contacts_context_cache()
            await self._refresh_scripts_context_cache()
            await self._refresh_apis_context_cache()
            await self._refresh_datastore_context_cache()
        # Insights (the owner's, plus a member's own on their turn) follow what this turn is about; so do the owner's lessons.
        _turn_query = msg_origin.model_view_text({"content": user_input})
        # The owner's external memory (Flight Deck) is asked at the same time:
        # a network round trip, so it runs while the local lookups do.
        _external_recall = asyncio.create_task(
            self._refresh_external_memory_context_cache(query=_turn_query))
        await self._refresh_insights_context_cache(query=_turn_query)
        await self._refresh_lessons_context_cache(query=_turn_query)
        # The owner's documents: pointers into them on a member's or visitor's
        # turn too when they may read them (read-only, speaker.reads_knowledge).
        from captain_claw import speaker as _speaker

        if _speaker.reads_knowledge(self):
            await self._refresh_knowledge_context_cache(query=_turn_query)
        else:
            self._knowledge_context_cache = []
            self._knowledge_bases_cache = []
        await _external_recall
        if clarification_context_applied:
            self._emit_tool_output(
                "task_contract",
                {"step": "clarification_context_applied"},
                "step=clarification_context_applied\nstatus=merged_pending_anchor_into_current_turn",
            )
        # ── Automatic task rephrasing ──────────────────────────────
        task_was_rephrased = False
        if not is_worker and not clarification_context_applied:
            if _force_script:
                # Force-script mode: always rephrase into a script spec.
                effective_user_input, task_was_rephrased = await self._rephrase_for_script_mode(
                    user_input=effective_user_input,
                    turn_usage=turn_usage,
                )
            else:
                effective_user_input, task_was_rephrased = await self._rephrase_task(
                    user_input=effective_user_input,
                    turn_usage=turn_usage,
                )
            if task_was_rephrased:
                require_all_sources = self._request_references_all_sources(effective_user_input)

        # ── Force script mode instruction ─────────────────────────
        # Append AFTER rephrasing so the rephrase works on the clean
        # user prompt, and the mandatory instruction is always present.
        if _force_script:
            _credentials_block = await self._collect_script_credentials()
            _force_script_instruction = (
                "\n\n"
                "===== SYSTEM CONSTRAINT: SCRIPT-ONLY MODE =====\n"
                "Your ONLY allowed action sequence is:\n"
                "  Step 1: write(path='scripts/<name>.py', content=<script>)\n"
                "  Step 2: shell(command='python3 scripts/<name>.py')\n"
                "  Step 3: Report results from stdout.\n\n"
                "FORBIDDEN (will cause errors):\n"
                "- shell() for anything other than python3 <script>\n"
                "- Any interactive commands (mkdir, cat, curl, ls, "
                "grep, python3 -c)\n"
                "- Reading or downloading content into the conversation\n"
                "- Multiple shell calls before writing a script\n\n"
                "The script must contain ALL logic: data fetching, "
                "processing, file I/O, API calls. Nothing happens outside "
                "the script.\n\n"
                "GOOGLE DATA (Drive/Docs/Sheets/Slides, Gmail, Calendar):\n"
                "Scripts never call Google APIs or any gws CLI — they have "
                "no Google credentials. Fetch Google data BEFORE Step 1 "
                "with the native tools — google_drive (action='download' "
                "saves a local file and returns its path; action='list' "
                "gives a folder's file IDs), google_mail, google_calendar "
                "— and have the script read those local files. To put "
                "results on Drive, upload them AFTER Step 2 with "
                "google_drive (action='upload'). These are the only tool "
                "calls allowed outside the write → shell sequence.\n"
                "To change an EXISTING Google Sheet/Doc, edit it in place "
                "AFTER Step 2 with google_drive (sheet_update / sheet_append "
                "/ sheet_clear, doc_replace_text / doc_append_text / "
                "doc_insert_text) — never upload a modified copy of it.\n"
                "MICROSOFT DATA (OneDrive, Outlook mail, Calendar) works the "
                "same way: fetch first with microsoft_onedrive (download), "
                "microsoft_mail, microsoft_calendar; upload results after "
                "with microsoft_onedrive (upload / update).\n"
                "==============================================\n"
            )
            if _credentials_block:
                _force_script_instruction += _credentials_block
            effective_user_input = effective_user_input + _force_script_instruction
            log.info("Force script mode: instruction injected into user input")

        list_context_excerpt = self._collect_list_extraction_context()
        # A peer's relayed result is an answer to pass on, not work: its
        # cited sources once read as 19 list members, and the scale loop
        # fetched them all on a turn that said "do NOT call any tool".
        _relayed_turn = (
            isinstance(getattr(self, "_turn_origin", None), tuple)
            and self._turn_origin[0] in ("delegated_result", "fleet_notice")
        )
        # Workers execute a single focused task — skip the heavyweight list
        # task extraction / coverage pipeline which can cause endless loops
        # on simple fetch-and-summarize instructions.
        if getattr(self, "_is_worker", False) or _relayed_turn or self._scale_system_disabled():
            list_task_plan = list_task_plan  # keep default (disabled)
        elif _force_script:
            # Force-script mode: skip list extraction entirely.
            # The credential URLs injected into the prompt would get
            # picked up by the list extractor as "members", blocking
            # finalization.  Script mode doesn't need scale loop.
            list_task_plan = list_task_plan  # keep default (disabled)
        else:
            list_task_plan = await self._generate_list_task_plan(
                user_input=effective_user_input,
                context_excerpt=list_context_excerpt,
                turn_usage=turn_usage,
            )
        # Direct URL extraction fallback: when the user pastes many URLs
        # in their message, the LLM list extractor (1000 max_tokens) may
        # not be able to return all of them as JSON members.  Detect this
        # and augment the list_task_plan with directly-extracted URLs.
        # IMPORTANT: use the *original* user input when a clarification
        # context was merged, otherwise the assistant's previous response
        # (which may list many URLs) leaks into the member list and causes
        # unwanted scale-loop processing of all items.
        # Skip for workers — they execute a single focused task; URL
        # extraction from the worker prompt would re-enable the list task
        # plan that was intentionally disabled above, causing endless
        # coverage-check loops on simple fetch-and-summarize tasks.
        # Same for latched-off agents (code agents): URLs in a code prompt
        # (docs links, API endpoints) are references, not work items.
        if (
            not is_worker and not _force_script and not _relayed_turn
            and not self._scale_system_disabled()
        ):
            url_extraction_source = user_input if clarification_context_applied else effective_user_input
            input_urls = _worklist_urls(self._extract_urls(url_extraction_source))
            # A list is several links. One or two are where to look ("the
            # database is at <url>"), not a worklist; read as one, a single
            # link made a one-member list whose "process every member" note
            # rode on every later call of the turn. When the extractor read
            # the message and said "no list work", it takes a long paste of
            # links to overrule it.
            if (len(input_urls) >= _min_input_urls_for_list(list_task_plan)
                    and len(input_urls) > len(list_task_plan.get("members", []))):
                existing_members = set(
                    str(m).strip() for m in list_task_plan.get("members", [])
                )
                augmented = list(list_task_plan.get("members", []))
                for url in input_urls:
                    if url not in existing_members:
                        augmented.append(url)
                        existing_members.add(url)
                if len(augmented) > len(list_task_plan.get("members", [])):
                    list_task_plan["members"] = augmented[:150]
                    list_task_plan["enabled"] = True
                    if not list_task_plan.get("per_member_action"):
                        list_task_plan["per_member_action"] = "fetch and process"
                    self._emit_tool_output(
                        "task_contract",
                        {
                            "step": "list_members_augmented_from_input_urls",
                            "llm_extracted": len(existing_members),
                            "augmented_total": len(augmented),
                        },
                        (
                            "step=list_members_augmented_from_input_urls\n"
                            f"llm_extracted={len(existing_members)}\n"
                            f"augmented_total={len(augmented)}"
                        ),
                    )
        extracted_strategy = str(list_task_plan.get("strategy", "none")).strip().lower()
        if extracted_strategy == "script" and not explicit_script_request:
            self._emit_tool_output(
                "task_contract",
                {"step": "python_worker_mode_skipped", "reason": "prefer_internal_tools"},
                "step=python_worker_mode_skipped\nreason=prefer_internal_tools\nmode=direct",
            )
        if enforce_python_worker_mode and not python_worker_tools_available:
            enforce_python_worker_mode = False
            self._emit_tool_output(
                "task_contract",
                {"step": "python_worker_mode_skipped", "reason": "missing_tools"},
                "step=python_worker_mode_skipped\nreason=missing_tools\nrequired=write,shell",
            )
        if bool(list_task_plan.get("enabled", False)):
            self._emit_tool_output(
                "task_contract",
                {
                    "step": "list_task_memory_enabled",
                    "members": len(list_task_plan.get("members", [])),
                    "strategy": extracted_strategy,
                },
                (
                    "step=list_task_memory_enabled\n"
                    f"members={len(list_task_plan.get('members', []))}\n"
                    f"strategy={extracted_strategy}"
                ),
            )
        if enforce_python_worker_mode:
            self._emit_tool_output(
                "task_contract",
                {"step": "python_worker_mode_enabled", "strategy": extracted_strategy or "script"},
                "step=python_worker_mode_enabled\nmode=python_worker_tool_execution",
            )

        # ── Pre-flight scale check ────────────────────────────────
        # The scale micro-loop accelerates large list-processing tasks by
        # taking over the extract→write loop.  The preflight check uses
        # _SKIP_SCALE_DETECTION_RE to avoid firing for discovery-only tasks
        # (e.g. "find all files and return the list") so the scale loop
        # only activates for genuine per-item processing tasks.
        scale_advisory = self._preflight_scale_check(effective_user_input, list_task_plan)
        if scale_advisory:
            # Append playbook patterns for scale tasks (batch-processing).
            if hasattr(self, "_build_playbook_block"):
                try:
                    _pb = await self._build_playbook_block(
                        effective_user_input, task_type="batch-processing",
                    )
                    if _pb:
                        scale_advisory = scale_advisory + _pb
                except Exception:
                    pass  # best-effort
            effective_user_input = effective_user_input + scale_advisory
            self._scale_progress = {"total": 0, "completed": 0}
            _out_strategy = str(list_task_plan.get("output_strategy", "single_file")).strip().lower()
            self._scale_progress["_output_strategy"] = _out_strategy
            self._scale_progress["_output_filename_template"] = str(
                list_task_plan.get("output_filename_template", "")
            ).strip()
            self._scale_progress["_final_action"] = str(
                list_task_plan.get("final_action", "reply")
            ).strip()
            if _out_strategy == "no_file":
                self._scale_progress["_sink_collection"] = ""
                self._scale_progress["_sink_email_to"] = ""
            list_members = list_task_plan.get("members", [])
            if list_members:
                self._scale_progress["items"] = list(list_members)
                self._scale_progress["done_items"] = set()
                self._scale_progress["total"] = len(list_members)
                self._scale_progress["_extraction_mode"] = self._classify_item_extraction_mode(
                    list_members,
                    per_member_action=str(list_task_plan.get("per_member_action", "")),
                    user_input=effective_user_input,
                )
                self._scale_progress["_member_context"] = list_task_plan.get("member_context") or {}
                # For inline mode, store source page content for per-item LLM calls
                if self._scale_progress.get("_extraction_mode") == "inline" and list_context_excerpt:
                    self._scale_progress["_source_page_content"] = list_context_excerpt

        # ── Contract pipeline ─────────────────────────────────────
        if use_contract_pipeline:
            planner_source_urls = [] if clarification_context_applied else recent_source_urls
            task_contract = await self._generate_task_contract(
                user_input=effective_user_input,
                recent_source_urls=planner_source_urls,
                require_all_sources=require_all_sources,
                turn_usage=turn_usage,
                list_task_plan=list_task_plan,
            )
            completion_requirements = self._apply_list_requirements(
                base_requirements=list(task_contract.get("requirements", [])),
                list_task_plan=list_task_plan,
            )
            task_contract["requirements"] = completion_requirements
            if self.session is not None and isinstance(self.session.metadata, dict):
                task_course.set_requirements(self.session.metadata, completion_requirements)
            prefetch_urls = [
                url
                for url in list(task_contract.get("prefetch_urls", []))
                if isinstance(url, str) and url.startswith(("http://", "https://"))
            ]
            sp = getattr(self, "_scale_progress", None)
            _skip_prefetch = sp is not None and bool(sp.get("items"))
            if prefetch_urls and not _skip_prefetch:
                await self._run_source_report_prefetch(
                    source_urls=prefetch_urls,
                    turn_usage=turn_usage,
                    pipeline_label="task_contract",
                )
            elif prefetch_urls and _skip_prefetch:
                self._emit_tool_output(
                    "task_contract",
                    {
                        "step": "prefetch_skipped",
                        "reason": "scale_progress_has_items",
                        "prefetch_urls": len(prefetch_urls),
                        "scale_items": len(sp.get("items", [])),
                    },
                    (
                        "step=prefetch_skipped\n"
                        f"reason=scale_progress_has_items\n"
                        f"prefetch_urls={len(prefetch_urls)}\n"
                        f"scale_items={len(sp.get('items', []))}\n"
                        "note=micro loop will fetch each item individually"
                    ),
                )
            if sp is not None and not sp.get("items") and prefetch_urls:
                sp["items"] = list(prefetch_urls)
                sp["done_items"] = set()
                sp["total"] = len(prefetch_urls)
                sp["_extraction_mode"] = self._classify_item_extraction_mode(
                    prefetch_urls,
                    per_member_action=str(list_task_plan.get("per_member_action", "")),
                    user_input=effective_user_input,
                )

        # ── Planning pipeline setup ───────────────────────────────
        if self.planning_enabled or task_contract is not None:
            planning_pipeline = self._build_task_pipeline(
                effective_user_input,
                tasks_override=(task_contract or {}).get("tasks"),
                completion_checks=completion_requirements,
            )
            if self.planning_enabled and task_contract is not None:
                planning_pipeline["mode"] = "manual_with_contract"
            elif self.planning_enabled:
                planning_pipeline["mode"] = "manual"
            else:
                planning_pipeline["mode"] = "auto_contract"
            self._emit_pipeline_update("created", planning_pipeline)
            created_children = await self.ensure_pipeline_subagent_contexts(planning_pipeline)
            if created_children:
                self._emit_tool_output(
                    "planning",
                    {"event": "subagent_contexts_spawned", "count": len(created_children)},
                    (
                        "event=subagent_contexts_spawned\n"
                        f"count={len(created_children)}"
                    ),
                )

        # ── Lightweight scale-progress for moderate lists ─────────
        _lw_min = get_config().scale.lightweight_progress_min_members
        if (
            self._scale_progress is None
            and bool(list_task_plan.get("enabled", False))
            and len(list_task_plan.get("members", [])) >= _lw_min
        ):
            self._scale_progress = self._init_scale_progress_from_plan(
                list_task_plan, user_input=effective_user_input,
            )
            # For inline mode, store the full source page content so the
            # micro-loop can feed the entire page (not just tiny snippets)
            # to per-item LLM calls.
            if self._scale_progress.get("_extraction_mode") == "inline" and list_context_excerpt:
                self._scale_progress["_source_page_content"] = list_context_excerpt
            self._emit_tool_output(
                "task_contract",
                {
                    "step": "scale_progress_from_list_task",
                    "members": len(list_task_plan.get("members", [])),
                },
                (
                    "step=scale_progress_from_list_task\n"
                    f"members={len(list_task_plan.get('members', []))}\n"
                    "note=activated lightweight progress tracking for moderate list"
                ),
            )

        # ── Early micro-loop takeover ─────────────────────────────
        _sp_early = getattr(self, "_scale_progress", None)
        _early_items = _sp_early.get("items", []) if _sp_early else []
        # Skip micro-loop when extraction mode is "passthrough" — the user
        # wants to save/store items (e.g. create a datastore table) and the
        # main LLM should handle it directly with tool calls.
        _early_passthrough = (
            _sp_early is not None
            and str(_sp_early.get("_extraction_mode", "")).strip() == "passthrough"
        )
        _can_early_takeover = (
            _sp_early is not None
            and len(_early_items) >= 2
            and not self._items_are_source_urls_only(_early_items)
            and not _early_passthrough
        )
        if _can_early_takeover:
            log.info("Early scale micro-loop takeover", items=len(_early_items))
            micro_result = await self._run_micro_loop_and_summarize(
                effective_user_input=effective_user_input,
                list_task_plan=list_task_plan,
                turn_usage=turn_usage,
                session_tool_policy=session_tool_policy,
                planning_pipeline=planning_pipeline,
                step_label="early_scale_micro_loop_takeover",
            )
            if micro_result.get("cancelled"):
                # User cancelled — finalize immediately.
                micro_summary = micro_result["summary"]
                self._update_clarification_state(
                    user_input=user_input,
                    effective_user_input=effective_user_input,
                    assistant_response=micro_summary,
                )
                await self._persist_assistant_response(micro_summary)
                return finish(micro_summary, success=False)
            # Scale processing done — fall through to main loop so the
            # LLM can handle remaining steps (summarise, email, etc.).
            #
            # If the micro-loop processed NOTHING (all items failed),
            # the scale detection was wrong (e.g. items were glob
            # patterns, not actual files).  Clear _scale_progress so
            # subsequent globs don't get their results hijacked into
            # a zombie scale state.
            if micro_result.get("processed", 0) == 0:
                log.info(
                    "Early scale micro-loop processed nothing — clearing scale progress",
                    failed=micro_result.get("failed", 0),
                    total=micro_result.get("total", 0),
                )
                self._scale_progress = None
            post_scale_note(micro_result)
            log.info(
                "Scale early takeover done — continuing main loop for post-processing",
                processed=micro_result.get("processed", 0),
                total=micro_result.get("total", 0),
            )

        # ── Main agent loop ───────────────────────────────────────
        base_turn_iterations = self.max_iterations + (2 if completion_requirements else 0)
        planned_turn_iterations = self._compute_turn_iteration_budget(
            base_iterations=base_turn_iterations,
            planning_pipeline=planning_pipeline,
            completion_requirements=completion_requirements,
        )
        if scale_advisory:
            member_count = len(list_task_plan.get("members", []))
            estimated_items = member_count if member_count > 15 else 50
            # Tighter budget: cap at 120 iterations (was 400) and use 2x
            # per-item (was 3x).  Most list tasks complete well within this.
            scale_budget = min(120, 10 + estimated_items * 2)
            if scale_budget > planned_turn_iterations:
                planned_turn_iterations = scale_budget
        # Generous by design: a turn that keeps making progress keeps going.
        # The soft limit is where the checks start, not a stop; the hard
        # ceiling — 4x planned, capped at 300 (was 2x / 200) — is the backstop
        # for runaway loops. Spinning without progress is stopped sooner by
        # the stuck detector (max_stagnant_iterations), not by this budget.
        # Up to free_extension_limit a turn that is making progress is extended
        # with no judge; past it Jev (where set up) decides each extension. A
        # floating budget (CLAW_FLOATING_BUDGET) moves both out to its ceiling.
        drive_level = drive.current(self)
        hard_turn_iterations, free_extension_limit = _turn_limits(planned_turn_iterations, drive_level)
        soft_turn_iterations = planned_turn_iterations
        extension_step = max(6, min(30, max(1, planned_turn_iterations // 2)))
        max_stagnant_iterations = 6
        stagnant_iterations = 0
        progress_window: list[bool] = []
        # Steps under which a window on the person's Mac changed (mac_ledger): work seen done.
        mac_window: list[bool] = []
        previous_progress_snapshot: dict[str, Any] | None = None
        last_completion_feedback_signature = ""
        # Write-loop detection: track how many times each file path is written.
        _write_path_counts: dict[str, int] = {}
        _write_loop_nudged = False
        # A reply whose tool call was written as text and could not be run goes
        # back to the model this many times a turn.
        _call_as_text_sent_back = 0
        if planned_turn_iterations != base_turn_iterations:
            self._emit_tool_output(
                "completion_gate",
                {
                    "step": "iteration_budget",
                    "base_limit": base_turn_iterations,
                    "effective_limit": planned_turn_iterations,
                    "hard_limit": hard_turn_iterations,
                },
                (
                    "step=iteration_budget\n"
                    f"base_limit={base_turn_iterations}\n"
                    f"effective_limit={planned_turn_iterations}\n"
                    f"hard_limit={hard_turn_iterations}"
                ),
            )

        # Accumulate intermediate text the LLM produces alongside
        # tool calls so the final answer includes the full narrative.
        _intermediate_texts: list[str] = []
        # Whether intermediate narration was streamed live (web/whatsapp). When
        # it was, the final answer is just the last response — the blurbs were
        # already shown during the run, so we don't repeat them combined.
        _narration_streamed = False
        _tools_executed_count = 0
        # Nudge at most once per turn when a reasoning-preamble is about to be
        # shipped as the answer (see the no-tool finalize path below).
        _preamble_nudged = False
        # Nudge at most once per turn when raw planning/contract JSON leaks as
        # the final response (weak models echo the contract instead of answering).
        _plan_leak_nudged = False
        # The tools this iteration offers (the made-up tool work gate reads
        # them); kept for the salvage paths, which run before the next
        # iteration's tool list is built.
        _offered_tools: frozenset[str] = frozenset()

        # The step state the agent can see and ask to raise (step_budget.py).
        _step_state: dict[str, Any] = {"used": 0, "hard": hard_turn_iterations, "progress": False}
        self._turn_steps = _step_state
        self._turn_steps_grant = None
        # Not range(hard_turn_iterations): the ceiling moves during a turn (the
        # agent asked for more steps, a glob found a list to work through), and
        # a range fixed at the start never ran the steps those raises added.
        for iteration in itertools.count():
            _grant = getattr(self, "_turn_steps_grant", None)
            if isinstance(_grant, int) and _grant > hard_turn_iterations:
                hard_turn_iterations = _grant
                # Asked for with what is left: progress alone extends to it.
                free_extension_limit = max(free_extension_limit, _grant)
            self._turn_steps_grant = None
            if iteration >= hard_turn_iterations:
                break
            _step_state.update(used=iteration, hard=hard_turn_iterations,
                               progress=any(progress_window[-4:]))
            _continuing_answer, _continue_answer_next = _continue_answer_next, False
            # ── External cancellation check ───────────────────────
            if turn_abort_event.is_set():
                return await end_stopped_turn()

            # ── Course check (task anchor + Jev) ─────────────────
            await self._course_tick(iteration, _tools_executed_count, turn_start_idx)

            # ── Pipeline runtime tick ─────────────────────────────
            if planning_pipeline is not None:
                runtime_update = self._tick_pipeline_runtime(
                    planning_pipeline,
                    event=f"runtime_tick_{iteration + 1}",
                )
                if bool(runtime_update.get("changed", False)):
                    activated = runtime_update.get("activated", [])
                    if isinstance(activated, list) and activated:
                        await self.ensure_pipeline_subagent_contexts(
                            planning_pipeline,
                            task_ids=[str(item) for item in activated],
                        )
                    self._emit_pipeline_update("runtime_update", planning_pipeline)
                if str(planning_pipeline.get("state", "")).strip().lower() == "failed":
                    self._set_runtime_status("waiting")
                    _partial = await _salvage_partial_result("Retries exhausted")
                    if _partial:
                        return finish(
                            "⚠️ I wasn't able to fully complete this request "
                            "(retries exhausted), but here's what I have so "
                            f"far:\n\n{_partial}",
                            success=False,
                        )
                    return finish(MSG_RETRIES_EXHAUSTED, success=False)

            # ── Iteration budget management ───────────────────────
            if iteration >= soft_turn_iterations:
                recent_progress = any(progress_window[-4:])
                remaining_work = (
                    self._pipeline_has_remaining_work(planning_pipeline)
                    or bool(completion_feedback)
                    or scale_post_work
                    or bool(completion_requirements)
                )
                can_extend = soft_turn_iterations < hard_turn_iterations
                # Progress earns more steps (_budget_extends). Jev's readiness
                # is only looked up when that alone doesn't decide.
                extend = can_extend and _budget_extends(
                    recent_progress, remaining_work, soft_turn_iterations,
                    free_extension_limit, judge_available=True,
                )
                # Windows on the person's Mac changing under the last steps is work seen
                # done, not a guess at it: it earns the steps with no judge, as far as the
                # hard ceiling. (A judge reading "the same call again" scored a run that
                # was colouring a document word by word as going nowhere.)
                if can_extend and not extend and any(mac_window[-4:]):
                    extend = True
                jev_ready = False
                if not extend and can_extend and self.session:
                    jev_ready = await jev_progress.ready()
                    if not jev_ready:
                        extend = _budget_extends(
                            recent_progress, remaining_work, soft_turn_iterations,
                            free_extension_limit, judge_available=False,
                        )
                judged_by = "progress" if extend else ""
                jev_p: float | None = None
                _jev_judge = "jev"
                if not extend and jev_ready:
                    # A course check from the last few steps already answers
                    # "is it still moving toward the task?" — no second call.
                    _watch = getattr(self, "_course_watch", None)
                    _fresh = _watch.fresh() if _watch is not None else None
                    if _fresh is not None and _fresh.on_track is not None:
                        jev_p = _fresh.on_track
                        extend = jev_course.budget_verdict(_fresh)
                        _jev_judge = "jev_course"
                    else:
                        self._emit_thinking(
                            "Step budget used up — asking Jev whether the work is still moving",
                            tool="progress", phase="tool",
                        )
                        jev_p = await jev_progress.progress_probability(
                            self._course_request(user_input),
                            self.session.messages[turn_start_idx:],
                            steps_used=iteration,
                            step_budget=soft_turn_iterations,
                        )
                        extend = jev_p is not None and jev_p >= jev_progress.THRESHOLD
                if jev_p is not None:
                    self._emit_jev_narration(jev_narration.budget(
                        jev_p, extend,
                        min(hard_turn_iterations, soft_turn_iterations + extension_step) if extend else None,
                        reused=_jev_judge == "jev_course"))
                jev_lines = (
                    f"\njudge={_jev_judge}\np_progressing={jev_p:.2f}" if jev_p is not None else ""
                )
                jev_data = (
                    {"judge": _jev_judge, "p_progressing": round(jev_p, 3)}
                    if jev_p is not None else {}
                )
                if extend:
                    previous_limit = soft_turn_iterations
                    soft_turn_iterations = min(hard_turn_iterations, soft_turn_iterations + extension_step)
                    if judged_by and not jev_data:
                        jev_data = {"judge": judged_by}
                        jev_lines = f"\njudge={judged_by}"
                    self._emit_tool_output(
                        "completion_gate",
                        {
                            "step": "iteration_budget_extended",
                            "previous_limit": previous_limit,
                            "new_limit": soft_turn_iterations,
                            "hard_limit": hard_turn_iterations,
                            **jev_data,
                        },
                        (
                            "step=iteration_budget_extended\n"
                            f"previous_limit={previous_limit}\n"
                            f"new_limit={soft_turn_iterations}\n"
                            f"hard_limit={hard_turn_iterations}"
                            f"{jev_lines}"
                        ),
                    )
                else:
                    self._emit_tool_output(
                        "completion_gate",
                        {
                            "step": "iteration_budget_exhausted",
                            "soft_limit": soft_turn_iterations,
                            "hard_limit": hard_turn_iterations,
                            "recent_progress": recent_progress,
                            "remaining_work": remaining_work,
                            **jev_data,
                        },
                        (
                            "step=iteration_budget_exhausted\n"
                            f"soft_limit={soft_turn_iterations}\n"
                            f"hard_limit={hard_turn_iterations}\n"
                            f"recent_progress={recent_progress}\n"
                            f"remaining_work={remaining_work}"
                            f"{jev_lines}"
                        ),
                    )
                    self._set_runtime_status("waiting")
                    self._turn_steps = None      # the closing summary can't take more steps
                    _partial_budget = await _salvage_partial_result(
                        "Iteration budget exhausted", fresh_summary=True,
                    )
                    if _partial_budget:
                        return finish(budget_partial(_partial_budget, iteration), success=False)
                    return finish(MSG_BUDGET_EXHAUSTED, success=False)

            # ── Progress / stagnation tracking ────────────────────
            current_snapshot = self._capture_turn_progress_snapshot(turn_start_idx, planning_pipeline)
            if previous_progress_snapshot is not None:
                snapshot_progress = self._has_turn_progress(previous_progress_snapshot, current_snapshot)
                completion_feedback_signature = completion_feedback.strip()
                feedback_progress = bool(
                    completion_feedback_signature
                    and completion_feedback_signature != last_completion_feedback_signature
                )
                if feedback_progress:
                    last_completion_feedback_signature = completion_feedback_signature
                progressed = snapshot_progress or feedback_progress
                progress_window.append(progressed)
                mac_window.append(int(current_snapshot.get("mac_changed", 0))
                                  > int(previous_progress_snapshot.get("mac_changed", 0)))
                if progressed:
                    stagnant_iterations = 0
                else:
                    stagnant_iterations += 1
                    if (
                        stagnant_iterations >= max_stagnant_iterations
                        and iteration >= _stuck_warmup(base_turn_iterations, soft_turn_iterations)
                    ):
                        self._emit_tool_output(
                            "completion_gate",
                            {
                                "step": "stuck_detected",
                                "stagnant_iterations": stagnant_iterations,
                                "iteration": iteration + 1,
                            },
                            (
                                "step=stuck_detected\n"
                                f"iteration={iteration + 1}\n"
                                f"stagnant_iterations={stagnant_iterations}"
                            ),
                        )
                        self._set_runtime_status("waiting")
                        _partial_stuck = await _salvage_partial_result(
                            "Agent is stuck and not making progress"
                        )
                        # Conversational turn (no multi-step pipeline, no
                        # completion requirements): a salvaged substantive reply
                        # IS the answer. Return it cleanly instead of the
                        # alarming "I got stuck" framing — the progress detector
                        # simply doesn't count text answers as "progress".
                        _conversational = (
                            planning_pipeline is None and not completion_requirements
                        )
                        if _partial_stuck and _conversational:
                            return finish(_partial_stuck, success=True)
                        if _partial_stuck:
                            return finish(
                                "⚠️ I got stuck and couldn't make further "
                                "progress, but here's what I have so "
                                f"far:\n\n{_partial_stuck}",
                                success=False,
                            )
                        return finish(MSG_STUCK, success=False)
            else:
                progress_window.append(False)
                mac_window.append(False)
            previous_progress_snapshot = current_snapshot

            # ── LLM call ──────────────────────────────────────────
            self._set_runtime_status("thinking")
            # Connection flags before the messages: the turn's system prompt is
            # built (and frozen for the turn) in _build_messages and names the
            # connected tools. Refreshed after it, a freshly started agent's
            # first turn named none of them, the next turn's prompt differed,
            # and the provider's prompt cache missed everything behind it.
            # Refresh Google OAuth connection flag so Google-dependent
            # tools appear/disappear in the agent's tool list the moment
            # the user connects or disconnects via Flight Deck. Cheap:
            # flight-deck client mode re-uses the in-process access-token
            # cache; local mode hits SQLite app_state.
            # A shared-agent member: THEIR status for this agent (opt-in +
            # connected) from Flight Deck — never a token fetch, never the
            # owner's connection; refreshed at most every 30 s.
            if getattr(self, "_speaker_scoped", False) is True:
                try:
                    from captain_claw.google_oauth_manager import (
                        GoogleOAuthManager,
                        google_cache_fresh,
                    )
                    from captain_claw.speaker import SPEAKER_GOOGLE_STATUS_REFRESH_S

                    if not google_cache_fresh(SPEAKER_GOOGLE_STATUS_REFRESH_S):
                        await GoogleOAuthManager(self.session_manager).speaker_status()
                except Exception:
                    pass
            elif self._connection_flags_due(iteration):
                # The owner's connections: at a turn's start, then at most
                # every _CONNECTION_FLAGS_REFRESH_S. Asked on every step, they
                # were ~10 requests to Flight Deck per step — a not-connected
                # Microsoft answered 404 every two seconds of a browsing run.
                try:
                    from captain_claw.google_oauth_manager import GoogleOAuthManager
                    await GoogleOAuthManager(self.session_manager).is_connected()
                except Exception:
                    pass
                # Microsoft is owner-only: a member's turn never refreshes it
                # (the member allowlist has no microsoft_* tools anyway).
                try:
                    from captain_claw.microsoft_oauth_manager import MicrosoftOAuthManager
                    await MicrosoftOAuthManager().is_connected()
                except Exception:
                    pass
                # The IMAP/SMTP inboxes are owner-only too.
                try:
                    from captain_claw.imap_mail_manager import ImapMailClient
                    await ImapMailClient().is_connected()
                except Exception:
                    pass
                # Jev is owner-only too: does the owner have a key in Flight
                # Deck (rate-limited inside; standalone: a configured key)?
                try:
                    from captain_claw import jev_client
                    await jev_client.refresh_connected()
                except Exception:
                    pass
                # The external memory too (owner-only; rate-limited inside).
                try:
                    from captain_claw import external_memory_client
                    await external_memory_client.refresh()
                except Exception:
                    pass
                # Soniox: is there a key for the audio tool (the owner's in
                # Flight Deck — or the team's — or the agent's own)?
                try:
                    from captain_claw import soniox_client
                    await soniox_client.available()
                except Exception:
                    pass
                # Payments: is FD_PAYMENTS on for the owner's Flight Deck?
                try:
                    from captain_claw import payments_client
                    await payments_client.refresh()
                except Exception:
                    pass
                # Crew: is the owner approved for it on their Flight Deck?
                try:
                    from captain_claw import crew_client
                    await crew_client.refresh()
                except Exception:
                    pass
                # Custom tools: on for this deck, and which the owner has?
                try:
                    from captain_claw import custom_tools_client
                    await custom_tools_client.refresh()
                except Exception:
                    pass
                # Telegram inbox (owner-only): does the owner keep one?
                try:
                    from captain_claw import telegram_inbox_client
                    await telegram_inbox_client.refresh_connected()
                except Exception:
                    pass
                # WhatsApp Web (owner-only): has the owner linked WhatsApp?
                try:
                    from captain_claw import whatsapp_web_client
                    await whatsapp_web_client.refresh_connected()
                except Exception:
                    pass

            # Every agent: file pages read before the turn's latest write fold
            # to one line each (their text is on disk). No course check after:
            # nothing the agent decided went away.
            self._fold_spent_pages(turn_start_idx)
            # Governed: fold older results before the request outgrows ~80%
            # of the real window (one batch, then append-only again).
            if self._governor_on():
                if self._maybe_fold_turn_context(turn_start_idx):
                    self._course_mark_folded()
            # The gate feedback rides after the build: the governed budget
            # leaves room for it.
            self._pending_feedback_tokens = (
                self._count_tokens(completion_feedback)
                if completion_feedback and not _continuing_answer else 0
            )
            messages = self._build_messages(
                tool_messages_from_index=turn_start_idx,
                query=effective_user_input,
                planning_pipeline=planning_pipeline,
                list_task_plan=list_task_plan,
            )
            # Gate feedback waits while a cut-off answer is being continued:
            # as the last word it would turn "continue" into "rewrite".
            if completion_feedback and not _continuing_answer:
                messages.append(
                    Message(
                        role="user",
                        content=completion_feedback,
                    )
                )

            active_task_tool_policy = self._active_task_tool_policy_payload(planning_pipeline)
            tool_defs = self.tools.get_definitions(
                session_id=session_id,
                session_policy=session_tool_policy,
                task_policy=active_task_tool_policy,
            )
            # PR D (J18): the registry is process-global — owner-only tools
            # are never listed to a public, BotPort, Iskra or VFS-scoped agent.
            from captain_claw.shared_usage import drop_unusable
            tool_defs = drop_unusable(tool_defs, self)
            # A member's or visitor's turn: the definitions say the limits
            # their tool rules enforce (only allowed actions; where the file
            # tools' paths may point), so the model doesn't spend a call on
            # a refusal. Before eco / tool search, which pick from these.
            if getattr(self, "_speaker_scoped", False) is True:
                from captain_claw.speaker import offered_definitions, principal_for
                tool_defs = offered_definitions(tool_defs, principal_for(self))
            # ── Nano mode: hard-restrict to a barebone tool set ──
            # Small local models can't reliably pick from a long tool list;
            # cut to the script-writing essentials and let them shell out.
            _nano_active = bool(
                getattr(self, "instructions", None) and self.instructions.use_nano
            )
            if _nano_active and tool_defs:
                _before = len(tool_defs)
                tool_defs = [
                    td for td in tool_defs
                    if td.get("name", "").strip().lower() in _NANO_TOOLS
                ]
                log.info(
                    "Nano mode: restricted tool set",
                    kept=[td["name"] for td in tool_defs],
                    removed=_before - len(tool_defs),
                )

            # ── Force script mode: strip tools the LLM must NOT use ──
            # Instruction alone is insufficient (Haiku ignores it).
            # Keep only tools needed for writing & running a script.
            if _force_script and tool_defs:
                # The google_* tools fetch Google data before the script and
                # upload after it (scripts get no Google credentials); the
                # registry already hides them while Google isn't connected.
                _SCRIPT_MODE_TOOLS = {
                    "shell", "write", "read", "edit", "glob",
                    "google_drive", "google_calendar", "google_mail",
                    "microsoft_onedrive", "microsoft_calendar", "microsoft_mail",
                    "imap_mail",
                }
                _before = len(tool_defs)
                tool_defs = [
                    td for td in tool_defs
                    if td.get("name", "").strip().lower() in _SCRIPT_MODE_TOOLS
                ]
                log.info(
                    "Force script mode: restricted tool set",
                    kept=[td["name"] for td in tool_defs],
                    removed=_before - len(tool_defs),
                )

            # ── An onboarding exam's question: only what it may run ──
            # Everything else is refused when called (exam_turn.tool_block), so its
            # definition is tokens on every call of every question, and a tool a
            # small model reaches for in place of its documents.
            from captain_claw import exam_turn as _exam_turn
            if tool_defs and _exam_turn.active(self):
                tool_defs = _exam_turn.offered(tool_defs)

            # ── Eco mode: lazy tool definitions + intent preselection ──
            # When eco mode (micro instructions) is active, only send full
            # definitions for core tools + intent-matched tools.  The rest
            # are listed by name in the system prompt so the LLM knows they
            # exist but we save ~1K tokens per call on schema overhead.
            # The tools remain executable — the registry still has them.
            _eco_active = getattr(self, "instructions", None) and self.instructions.use_micro
            if (_eco_active and tool_defs and not _force_script and not _nano_active
                    and _eco_trims_tools(self)):
                _intent_tools = _eco_select_tools_by_intent(effective_user_input or "")
                # Also include tools already used in this turn or recent
                # session history (the LLM may want to call them again).
                # The duplicate guard's keys are "<tool>|<target>": the tool
                # name is the part before the bar (the whole key never
                # matched a name, so a tool called blind this turn — its
                # definition withheld — stayed without one on the retry).
                _turn_used: set[str] = set()
                if hasattr(self, "_turn_tool_call_counts"):
                    _turn_used = {str(_sig).split("|", 1)[0]
                                  for _sig in self._turn_tool_call_counts}
                # Include tools used in recent session messages so the LLM
                # retains access to tools it used in prior turns (e.g.
                # google_mail for drafting after datastore lookup).
                _session_used: set[str] = set()
                if self.session and self.session.messages:
                    for _msg in self.session.messages[-40:]:
                        for _tc in (_msg.get("tool_calls") or []):
                            _tn = _tc.get("name") or _tc.get("function", {}).get("name", "")
                            if _tn:
                                _session_used.add(_tn)
                # Kept per session and only grown: tool definitions sit at the
                # front of every request, so a set re-picked from each call's
                # wording and the last 40 messages changed call to call and
                # the provider's prompt cache missed everything behind it
                # (a run's first call found ~1k of ~100k tokens in the cache).
                _keep = self._eco_kept_tools(
                    _ECO_CORE_TOOLS | _intent_tools | _turn_used | _session_used,
                )
                # Always preserve MCP tools (registered by Flight Deck via the
                # MCPProxyConnector — names are prefixed ``mcp_<server>_<tool>``).
                # The user opted into them explicitly by configuring an MCP
                # server in Flight Deck, and the eco intent patterns can't know
                # about arbitrary upstream tool names.  Without this guard the
                # LLM sees the names in the system prompt but has no schema to
                # call them with, so it hallucinates "MCP execution is blocked"
                # and refuses to invoke them.
                _mcp_tools = {
                    td["name"] for td in tool_defs
                    if str(td.get("name", "")).startswith("mcp_")
                }
                _keep = _keep | _mcp_tools
                _full_count = len(tool_defs)
                _deferred = [td["name"] for td in tool_defs if td.get("name") not in _keep]
                tool_defs = [td for td in tool_defs if td.get("name") in _keep]
                if _deferred:
                    log.info(
                        "Eco mode: deferred tool definitions",
                        core=len(tool_defs),
                        deferred=len(_deferred),
                        intent_matched=list(_intent_tools & {td["name"] for td in tool_defs}),
                    )
            # ── Full mode: tool search past the definitions budget ──
            # The same idea for strong models: past tools.tool_search.budget_tokens
            # only some definitions go in full and `search_tools` loads the rest.
            # The set is kept per session so the prompt cache holds.
            if not _eco_active and not _force_script and not _nano_active and tool_defs:
                from captain_claw import tool_search
                tool_defs = tool_search.apply(self, tool_defs, effective_user_input or "")
            self._note_tool_schema_tokens(tool_defs)
            _offered_tools = frozenset(
                str(td.get("name", "")).strip().lower() for td in (tool_defs or [])
            ) - {""}
            # Governed: never send past the real window. The budget already
            # holds the calibrated ratio; this catches a first call before any
            # calibration, or a ratio that jumped — one forced re-cut.
            if self._governor_on():
                _win = getattr(self, "last_context_window", {}) or {}
                _real_budget = int(_win.get("context_budget_tokens", 0) or 0)
                _real_est = int(_win.get("estimated_input_tokens", 0) or 0) * self._ctx_ratio()
                if _real_budget and _real_est > self._PRESEND_LIMIT * _real_budget:
                    log.warning("Request over the real window; re-cutting before send",
                                estimated_real=int(_real_est), budget=_real_budget)
                    self._turn_force_recut = True
                    messages = self._build_messages(
                        tool_messages_from_index=turn_start_idx,
                        query=effective_user_input,
                        planning_pipeline=planning_pipeline,
                        list_task_plan=list_task_plan,
                    )
                    if completion_feedback and not _continuing_answer:
                        messages.append(Message(role="user", content=completion_feedback))
                    self._note_tool_schema_tokens(tool_defs)
            log.debug(
                "Tool definitions available",
                count=len(
                    self.tools.list_tools(
                        session_id=session_id,
                        session_policy=session_tool_policy,
                        task_policy=active_task_tool_policy,
                    )
                ),
                tools_sent=bool(tool_defs),
            )

            _ctx = getattr(self, "last_context_window", {})
            _ctx_tokens = int(_ctx.get("prompt_tokens", 0))
            _ctx_budget = int(_ctx.get("context_budget_tokens", 1))
            _ctx_pct = round(_ctx_tokens / _ctx_budget * 100, 1) if _ctx_budget else 0
            _ctx_kb = round(_ctx_tokens * 4 / 1024, 1)
            _session_msgs = len(self.session.messages) if self.session else 0
            log.info(
                "Calling LLM",
                iteration=iteration + 1,
                message_count=len(messages),
                session_messages=_session_msgs,
                context_tokens=_ctx_tokens,
                context_kb=_ctx_kb,
                context_budget=_ctx_budget,
                context_pct=f"{_ctx_pct}%",
                dropped=int(_ctx.get("dropped_messages", 0)),
                reasoning_effort=getattr(self, "_turn_reasoning_effort", lambda: None)() or "auto",
            )
            # Small writes stay whole in history while there is room; this
            # request shows whether there still is (for the next one).
            _shorten_kept = getattr(self, "_shorten_kept_writes_if_tight", None)
            if callable(_shorten_kept):
                _shorten_kept()
            # ── LLM call with retry for transient errors ───────────
            _max_llm_retries = 4
            _overflows_seen = 0
            response = None  # type: ignore[assignment]
            for _llm_attempt in range(_max_llm_retries + 1):
                # What the model is given in this call (the made-up ID check
                # reads it as known).
                self._turn_request_messages = messages
                # …and with which tools: a question asked while a tool runs
                # goes out on the same request (run_watch).
                self._turn_request_tools = tool_defs if tool_defs else None
                try:
                    response = await self._complete_with_guards(
                        messages=messages,
                        tools=tool_defs if tool_defs else None,
                        interaction_label=f"turn_{iteration + 1}",
                        turn_usage=turn_usage,
                    )
                    break  # success
                except GuardBlockedError as e:
                    final = str(e)
                    self._update_clarification_state(
                        user_input=user_input,
                        effective_user_input=effective_user_input,
                        assistant_response=final,
                    )
                    await self._persist_assistant_response(final)
                    return finish(final, success=False)
                except Exception as e:
                    error_str = str(e)

                    # The plan's usage limit (the person's ChatGPT subscription
                    # used up): waiting seconds won't cure it — often hours.
                    # End the turn plainly and carry on after the reset.
                    if isinstance(e, (LLMAPIError, LLMError)):
                        from captain_claw import limit_carry_on

                        _paused = await limit_carry_on.pause_turn(self, e)
                        if _paused is not None:
                            self._update_clarification_state(
                                user_input=user_input,
                                effective_user_input=effective_user_input,
                                assistant_response=_paused,
                            )
                            await self._persist_assistant_response(_paused)
                            return finish(_paused, success=False)

                    # Check if transient and retriable
                    _is_transient = False
                    if isinstance(e, LLMAPIError) and e.status_code in (408, 429, 502, 503, 529):
                        _is_transient = True
                    elif isinstance(e, (LLMAPIError, LLMError)):
                        _lower = error_str.lower()
                        if "timeout" in _lower or "timed out" in _lower or "overloaded" in _lower:
                            _is_transient = True

                    # Every agent: the request outgrew the server's window (the
                    # output-budget heal couldn't fix it) — learn the window,
                    # re-cut the turn's chain, and retry instead of ending it.
                    if _llm_attempt < _max_llm_retries:
                        from captain_claw.llm import _context_overflow

                        _lower_err = error_str.lower()
                        _overflow = _context_overflow(_lower_err)
                        if _overflow is not None or _looks_like_context_overflow(_lower_err):
                            _overflows_seen += 1
                            log.warning("Request over the model's context window; cutting and retrying",
                                        attempt=_llm_attempt + 1,
                                        capacity=_overflow.capacity if _overflow else None,
                                        server_prompt=_overflow.prompt_tokens if _overflow else None)
                            if _overflow is not None:
                                self._learn_ctx_window(
                                    _overflow.capacity, requested=_overflow.requested,
                                    prompt_tokens=_overflow.prompt_tokens,
                                    prompt_floor=_overflow.prompt_floor)
                                # The count fell short of the server's: hold the
                                # rest of the turn to what that implies.
                                self._overflow_turn_cap(
                                    _overflow.capacity,
                                    _overflow.prompt_tokens or _overflow.prompt_floor or None)
                            if _overflow is None or _overflows_seen > 1:
                                # No numbers, or the re-cut wasn't enough: the
                                # count runs low — tighten before retrying.
                                self._bump_ctx_calibration()
                            self._turn_force_recut = True
                            messages = self._build_messages(
                                tool_messages_from_index=turn_start_idx,
                                query=effective_user_input,
                                planning_pipeline=planning_pipeline,
                                list_task_plan=list_task_plan,
                            )
                            if completion_feedback and not _continuing_answer:
                                messages.append(Message(role="user", content=completion_feedback))
                            self._note_tool_schema_tokens(tool_defs)
                            continue

                    # Orphaned tool_result → rebuild messages and retry once.
                    if (
                        isinstance(e, LLMAPIError)
                        and e.status_code == 400
                        and "tool_use_id" in error_str
                        and "tool_result" in error_str
                        and _llm_attempt < _max_llm_retries
                    ):
                        log.warning(
                            "Orphaned tool_result detected, rebuilding messages",
                            error=error_str,
                            attempt=_llm_attempt + 1,
                        )
                        # Force compact to clean up the broken session state.
                        try:
                            await self.compact_session(force=True, trigger="orphan_fix")
                        except Exception:
                            pass
                        self._reset_turn_window()
                        turn_start_idx = self._turn_start_after_compaction(
                            turn_user_msg, turn_start_idx,
                        )
                        self.last_turn_start_idx = turn_start_idx
                        self._course_mark_folded()
                        messages = self._build_messages(
                            tool_messages_from_index=turn_start_idx,
                            query=effective_user_input,
                            planning_pipeline=planning_pipeline,
                            list_task_plan=list_task_plan,
                        )
                        if completion_feedback and not _continuing_answer:
                            messages.append(Message(role="user", content=completion_feedback))
                        self._note_tool_schema_tokens(tool_defs)
                        continue

                    if _is_transient and _llm_attempt < _max_llm_retries:
                        _delay = min(5 * (2 ** _llm_attempt), 60)  # 5, 10, 20, 40 (cap 60s)
                        log.warning(
                            "Transient LLM error, retrying",
                            error=error_str,
                            attempt=_llm_attempt + 1,
                            max_retries=_max_llm_retries,
                            delay=_delay,
                        )
                        await asyncio.sleep(_delay)
                        continue

                    # The call that would finish a cut-off answer failed — e.g.
                    # the continuation no longer fits the server's context
                    # window. Ship the answer so far rather than lose it.
                    if _continuing_answer and _answer_parts:
                        log.warning(
                            "LLM call failed while continuing a cut-off answer; returning it as is",
                            error=error_str,
                            parts=len(_answer_parts),
                        )
                        final = _backstopped(_join_cut_off(_answer_parts))
                        self._update_clarification_state(
                            user_input=user_input,
                            effective_user_input=effective_user_input,
                            assistant_response=final,
                        )
                        await self._persist_assistant_response(final)
                        return finish(final, success=False)

                    # Not transient or exhausted retries — handle as before
                    tool_output = self._collect_turn_tool_output(turn_start_idx)
                    if tool_output and "500" in error_str:
                        log.warning("Tool result call failed (500), returning tool output")
                        final = await self._friendly_tool_output_response(
                            user_input=effective_user_input,
                            tool_output=tool_output,
                            turn_usage=turn_usage,
                        )
                        finalized, final_text, finish_success = await attempt_finalize(
                            output_text=_backstopped(final),
                            iteration=iteration,
                            finish_success=False,
                        )
                        if finalized:
                            return finish(final_text, success=finish_success)
                        break  # exit retry loop, continue outer turn loop
                    log.error("LLM call failed", error=error_str, exc_info=True)
                    _restore_skill_env_once()
                    raise
            else:
                # for-loop exhausted without break — 500 fallback used `break`
                continue  # continue outer turn loop

            # Guard: if `break` exited the retry loop after a 500 fallback
            # without a successful LLM response, skip to the next iteration.
            if response is None:
                continue

            self._record_pipeline_task_usage(
                planning_pipeline,
                response.usage if isinstance(getattr(response, "usage", None), dict) else {},
            )

            # ── Explicit tool calls ───────────────────────────────
            if response.tool_calls:
                # ── Length-truncated write/edit (opt-in) ──────────
                # When the response hit the output cap mid-tool-call, the
                # write/edit arguments are cut off; executing the partial
                # persists a fragment (the chapter-sized write in the incident).
                # With malformed retries enabled, skip execution and steer the
                # model to write-then-append in bounded pieces. Not persisting
                # the truncated tool_calls avoids an orphaned-tool-call error.
                _lt_corrective = self._length_truncation_corrective(response)
                if _lt_corrective is not None:
                    _partial = str(response.content or "").strip()
                    if _partial:
                        self._add_session_message(role="assistant", content=_partial, origin="rejected")
                    self._add_session_message(role="user", content=_lt_corrective)
                    log.warning("Length-truncated tool call — split corrective",
                                attempt=self._malformed_retry_count)
                    continue
                log.info("Tool calls detected", count=len(response.tool_calls), calls=response.tool_calls)
                # Capture intermediate text emitted alongside tool calls.
                _tc_text = str(response.content or "").strip()
                # A send or a calendar change claimed next to other calls
                # ("**Sent** to Roger. Adding the blocker." + a calendar call,
                # "Created — Tue 17:20. Verifying it landed." + a lookup) is
                # judged once the calls have answered; until then it is not
                # narrated, folded into the answer or stored with the calls.
                _held_claim = (_tc_text if self._claims_send(_tc_text, user_input, _offered_tools)
                               else "")
                if _tc_text and not _held_claim:
                    _intermediate_texts.append(_tc_text)
                    if self._emit_narration(_tc_text, iteration):
                        _narration_streamed = True
                _tools_executed_count += len(response.tool_calls)
                self._add_session_message(
                    role="assistant",
                    content="" if _held_claim else str(response.content or ""),
                    tool_calls=self._serialize_tool_calls_for_session(response.tool_calls),
                )
                _tool_results = await self._handle_tool_calls(
                    response.tool_calls,
                    turn_usage=turn_usage,
                    session_policy=session_tool_policy,
                    task_policy=active_task_tool_policy,
                    abort_event=turn_abort_event,
                )
                if _held_claim and self._settle_held_claim(
                        _held_claim, turn_start_idx, user_input, _offered_tools):
                    _intermediate_texts.append(_held_claim)
                    if self._emit_narration(_held_claim, iteration):
                        _narration_streamed = True
                if turn_abort_event.is_set():
                    return await end_stopped_turn()

                # ── Write-loop detection ───────────────────────────
                # If the agent keeps rewriting the same whole file(s), it's
                # stuck in a loop.  Inject a nudge to finalize.  Only
                # whole-file writes count (loop_guards.full_rewrite_path):
                # an edit or an append is progress, and two targeted edits
                # to a script before running it is ordinary debugging — the
                # STOP firing there made agents claim results they never ran.
                if _tool_results and not _write_loop_nudged:
                    # A rewrite refused (by these guards or by the write tool
                    # itself: a CSV row check, a shrink) never touched the file,
                    # and its refusal already says what to do: an iteration of
                    # refused rewrites only stops the turn on the second try.
                    # Stopping on the first ended turns before the share/send
                    # steps the user asked for. One refused before the file was
                    # ever saved doesn't count at all (write_loop_paths).
                    _refused_ids = {
                        str(r.get("tool_call_id", ""))
                        for r in _tool_results
                        if r.get("success") is False
                        or str(r.get("content", "")).startswith(
                            ("BLIND REWRITE BLOCKED", "DUPLICATE CALL BLOCKED"))
                    }
                    _all_refused = bool(_refused_ids) and all(
                        str(_tc_orig.id) in _refused_ids for _tc_orig in response.tool_calls)
                    _loop_at = 3 if _all_refused else 2
                    # If ALL tool calls this iteration rewrite whole files
                    # already written (2+ times), break the loop.
                    _write_tools_this_iter = loop_guards.write_loop_paths(
                        response.tool_calls, _write_path_counts, _loop_at, _refused_ids)
                    if _write_tools_this_iter:
                        _write_loop_nudged = True
                        turn_register.note_check("write_loop", "sent_back")
                        log.info(
                            "Write-loop detected: agent rewrote same file(s)",
                            paths=list(set(_write_tools_this_iter)),
                            counts={p: _write_path_counts[p] for p in set(_write_tools_this_iter)},
                        )
                        self._add_session_message(
                            role="user",
                            # Rewrites only: "call no more tools" made the model
                            # drop the share/send steps still owed and tell the
                            # user it had no tools.
                            content=(
                                "[system] STOP — you have already written this file. "
                                "The file is saved and complete. "
                                "Do NOT rewrite it again. If the request still has "
                                "steps that don't rewrite it (share a link, send it, "
                                "…), do them now; to check what the file holds, read "
                                "it. Otherwise give your final text response, "
                                "summarizing what you did and referencing the file(s) "
                                "you created."
                            ),
                        )

                # ── Free iteration for successful glob ────────────
                # When glob finds files, the iteration was purely
                # informational — give the budget back so the agent
                # can spend it on real work.
                if _tool_results and any(
                    str(r.get("tool_name", "")).lower() == "glob"
                    and r.get("success")
                    and "No files found" not in str(r.get("content", ""))
                    for r in _tool_results
                ):
                    soft_turn_iterations += 1
                    hard_turn_iterations += 1
                if planning_pipeline is not None:
                    activated = self._advance_pipeline(planning_pipeline, event="tool_calls_completed")
                    if activated:
                        await self.ensure_pipeline_subagent_contexts(
                            planning_pipeline,
                            task_ids=[str(item) for item in activated],
                        )

                # ── Glob-based scale init ─────────────────────────
                # When glob discovers files and scale_progress has no
                # items, populate scale progress directly from the glob
                # results.  This is cheaper than LLM re-extraction and
                # fills the gap where glob is (correctly) not in
                # _CONTENT_FETCH_TOOLS.
                if _tool_results and not getattr(self, "_force_script_mode", False) and self._needs_deferred_scale_init():
                    _glob_items = self._try_scale_init_from_glob(
                        tool_results=_tool_results,
                        effective_user_input=effective_user_input,
                        list_task_plan=list_task_plan,
                    )
                    if _glob_items:
                        # Update list_task_plan with discovered members.
                        list_task_plan["members"] = _glob_items
                        list_task_plan["enabled"] = True
                        # Recalculate iteration budget to accommodate
                        # the newly discovered scale items.
                        _glob_scale_budget = min(400, 10 + len(_glob_items) * 3)
                        if _glob_scale_budget > soft_turn_iterations:
                            log.info(
                                "Glob scale init: expanding iteration budget",
                                old_soft=soft_turn_iterations,
                                new_soft=_glob_scale_budget,
                                old_hard=hard_turn_iterations,
                                new_hard=max(hard_turn_iterations, min(500, _glob_scale_budget * 3)),
                            )
                            soft_turn_iterations = _glob_scale_budget
                            hard_turn_iterations = max(
                                hard_turn_iterations,
                                min(500, _glob_scale_budget * 3),
                            )
                            extension_step = max(6, min(30, max(1, _glob_scale_budget // 2)))
                            free_extension_limit = max(free_extension_limit, _glob_scale_budget * 2)
                        # Inject the scale advisory into effective_user_input
                        # so the LLM adopts the incremental strategy.
                        _sp_glob = getattr(self, "_scale_progress", None)
                        _glob_advisory = _build_scale_advisory(
                            item_count=len(_glob_items),
                            output_strategy=str(
                                (_sp_glob or {}).get("_output_strategy", "single_file")
                            ),
                            filename_template=str(
                                (_sp_glob or {}).get("_output_filename_template", "")
                            ),
                            final_action=str(
                                (_sp_glob or {}).get("_final_action", "reply")
                            ),
                        )
                        if _glob_advisory:
                            # Only append if no scale advisory was already
                            # injected at preflight.
                            if "--- SCALE ADVISORY" not in effective_user_input:
                                effective_user_input = effective_user_input + _glob_advisory
                            # Inject a concise note into session context so
                            # subsequent LLM calls see the item list.
                            self._add_session_message(
                                role="user",
                                content=(
                                    f"[system] Scale advisory: {len(_glob_items)} "
                                    f"items discovered via glob. "
                                    f"Process them one at a time using the "
                                    f"incremental read→write strategy."
                                ),
                            )

                # ── Deferred scale init after fetch ───────────────
                # Only consider deferred scale init when a content-
                # fetching tool ran *successfully* (web_fetch, web_get,
                # read, pdf_extract, etc.).  Failed fetches, datastore,
                # glob, shell, and todo results don't bring in new
                # article content that warrants list re-extraction.
                # Also skip when a script was just executed — the read
                # is checking the script's output, not fetching new
                # external content for scale processing.
                _had_content_fetch = _tool_results and any(
                    str(r.get("tool_name", "")).lower() in _CONTENT_FETCH_TOOLS
                    and r.get("success", False)
                    for r in _tool_results
                )
                _needs_def = (
                    _had_content_fetch
                    and not getattr(self, "_force_script_mode", False)
                    and self._needs_deferred_scale_init()
                    and not self._turn_has_successful_script_execution(turn_start_idx)
                )
                log.info(
                    "Post-tool deferred check",
                    needs_deferred=_needs_def,
                    had_content_fetch=_had_content_fetch,
                    scale_items=len(
                        (getattr(self, "_scale_progress", None) or {}).get("items", [])
                    ),
                )
                if _needs_def:
                    list_task_plan = await self._deferred_scale_init(
                        effective_user_input=effective_user_input,
                        list_task_plan=list_task_plan,
                        turn_usage=turn_usage,
                    )
                    # If deferred init populated REAL items (not just source
                    # URLs), enter micro-loop.  The source-URL guard prevents
                    # entering the micro-loop with the article URL repeated.
                    # Skip when extraction mode is "passthrough" (save/store intent).
                    # Also skip when item count is very high (>100) — the task
                    # clearly needs a script-based approach, not per-item LLM calls.
                    _sp_deferred = getattr(self, "_scale_progress", None)
                    _deferred_items = _sp_deferred.get("items", []) if _sp_deferred else []
                    _deferred_passthrough = (
                        _sp_deferred is not None
                        and str(_sp_deferred.get("_extraction_mode", "")).strip() == "passthrough"
                    )
                    _deferred_too_many = len(_deferred_items) > 100
                    if _deferred_too_many:
                        log.info(
                            "Deferred scale init: too many items for micro-loop, skipping",
                            item_count=len(_deferred_items),
                        )
                    if (
                        _sp_deferred is not None
                        and len(_deferred_items) >= 2
                        and not self._items_are_source_urls_only(_deferred_items)
                        and not _deferred_passthrough
                        and not _deferred_too_many
                        and not self._in_extra_work()
                    ):
                        micro_result = await self._run_micro_loop_and_summarize(
                            effective_user_input=effective_user_input,
                            list_task_plan=list_task_plan,
                            turn_usage=turn_usage,
                            session_tool_policy=session_tool_policy,
                            planning_pipeline=planning_pipeline,
                            step_label="deferred_scale_micro_loop_takeover",
                        )
                        if micro_result.get("cancelled"):
                            finalized, final_text, finish_success = await attempt_finalize(
                                output_text=micro_result["summary"],
                                iteration=iteration,
                                finish_success=False,
                            )
                            if finalized:
                                return finish(final_text, success=finish_success)
                            continue
                        # Continue main loop for remaining steps.
                        post_scale_note(micro_result)
                        _post_budget = iteration + 10
                        if soft_turn_iterations < _post_budget:
                            soft_turn_iterations = _post_budget
                        if hard_turn_iterations < _post_budget:
                            hard_turn_iterations = _post_budget
                        stagnant_iterations = 0
                        log.info(
                            "Scale micro-loop done (deferred path) — continuing for post-processing",
                            processed=micro_result.get("processed", 0),
                        )
                        continue

                # ── Micro-loop takeover (tool call path) ──────────
                if self._scale_loop_ready():
                    log.info("Scale micro-loop takeover (tool call path)")
                    sp = getattr(self, "_scale_progress", None)
                    output_file = sp.get("_output_file", "") if sp else ""
                    micro_result = await self._run_micro_loop_and_summarize(
                        effective_user_input=effective_user_input,
                        list_task_plan=list_task_plan,
                        turn_usage=turn_usage,
                        session_tool_policy=session_tool_policy,
                        planning_pipeline=planning_pipeline,
                        step_label="scale_micro_loop_takeover",
                        output_file=output_file,
                    )
                    if micro_result.get("cancelled"):
                        finalized, final_text, finish_success = await attempt_finalize(
                            output_text=micro_result["summary"],
                            iteration=iteration,
                            finish_success=False,
                        )
                        if finalized:
                            return finish(final_text, success=finish_success)
                        continue
                    # Continue main loop for remaining steps.
                    post_scale_note(micro_result)
                    _post_budget = iteration + 10
                    if soft_turn_iterations < _post_budget:
                        soft_turn_iterations = _post_budget
                    if hard_turn_iterations < _post_budget:
                        hard_turn_iterations = _post_budget
                    stagnant_iterations = 0
                    log.info(
                        "Scale micro-loop done (tool path) — continuing for post-processing",
                        processed=micro_result.get("processed", 0),
                    )
                    continue

                # ── Post-write finalization hint ───────────────────
                # When a write_file task already has a successful write
                # in this turn, nudge the LLM to finalize instead of
                # making more tool calls.  Without this, the LLM may
                # loop on duplicate write attempts indefinitely.
                _fa = str(list_task_plan.get("final_action", "")).strip().lower()
                if (
                    _fa == "write_file"
                    and self._turn_has_successful_tool(turn_start_idx, "write")
                    and not completion_feedback
                    # The scale loop's own writes are not the turn's last word.
                    and not scale_post_work
                ):
                    completion_feedback = (
                        "The output file has been written successfully. "
                        "Do NOT write the file again. "
                        "Respond with a brief text summary of what you "
                        "created (file name, key contents). Do NOT call "
                        "any more tools."
                    )
                    log.info("Post-write finalization hint injected")

                if not self._supports_tool_result_followup():
                    output = self._collect_turn_tool_output(turn_start_idx)
                    final = await self._friendly_tool_output_response(
                        user_input=effective_user_input,
                        tool_output=output,
                        turn_usage=turn_usage,
                    )
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_backstopped(final),
                        iteration=iteration,
                        finish_success=True,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)
                    continue
                continue

            # ── Embedded tool calls (fallback) ────────────────────
            embedded_calls = self._extract_tool_calls_from_content(response.content)
            # A call written as text that could not be read (broken or cut off
            # markup, a tool there isn't) ran nothing, and what is left of the
            # reply is at best "making the call now". It ended the turn that
            # way: silently, mid-task. It goes back to the model instead.
            if not embedded_calls:
                _unrun = _unrun_call_markup(response.content)
                if _unrun is not None and _call_as_text_sent_back < MAX_CALL_AS_TEXT_RETRIES:
                    _call_as_text_sent_back += 1
                    turn_register.note_check("stall", "sent_back", "call_as_text")
                    _has_tools = bool(tool_defs)
                    log.warning(
                        "Tool call written as text could not be run; sent back",
                        attempt=_call_as_text_sent_back,
                        force_tool=_has_tools,
                        words_left=len(_unrun),
                    )
                    if _unrun:
                        self._add_session_message(role="assistant", content=_unrun, origin="rejected")
                    self._add_session_message(
                        role="user",
                        content=_CALL_AS_TEXT_RETRY if _has_tools else _CALL_AS_TEXT_NO_TOOLS,
                    )
                    if _has_tools:
                        self._force_tool_on_next_call()
                    continue
                if _unrun is not None:
                    # Sent back as often as it may be: what goes on is the words.
                    response.content = _unrun
            if embedded_calls:
                log.info(
                    "Tool calls found in response text",
                    count=len(embedded_calls),
                    calls=[(c.name, list(c.arguments.keys())) for c in embedded_calls],
                    content_preview=str(response.content or "")[:300],
                )
                # DeepSeek's tool-call markup is the call, never chat text.
                from captain_claw.dsml import strip_dsml

                from captain_claw.call_markup import strip_call_markup

                _emb_text = strip_call_markup(strip_dsml(str(response.content or "").strip()))
                # Judged after the calls, like explicit ones (see above).
                _held_claim = (_emb_text if self._claims_send(_emb_text, user_input, _offered_tools)
                               else "")
                if _emb_text and not _held_claim:
                    _intermediate_texts.append(_emb_text)
                    if self._emit_narration(_emb_text, iteration):
                        _narration_streamed = True
                _tools_executed_count += len(embedded_calls)
                self._add_session_message(
                    role="assistant",
                    content="" if _held_claim else _emb_text,
                    tool_calls=self._serialize_tool_calls_for_session(embedded_calls),
                )
                _emb_tool_results = await self._handle_tool_calls(
                    embedded_calls,
                    turn_usage=turn_usage,
                    session_policy=session_tool_policy,
                    task_policy=active_task_tool_policy,
                    abort_event=turn_abort_event,
                )
                if _held_claim and self._settle_held_claim(
                        _held_claim, turn_start_idx, user_input, _offered_tools):
                    _intermediate_texts.append(_held_claim)
                    if self._emit_narration(_held_claim, iteration):
                        _narration_streamed = True
                if turn_abort_event.is_set():
                    return await end_stopped_turn()

                # Free iteration for successful glob (embedded path).
                if _emb_tool_results and any(
                    str(r.get("tool_name", "")).lower() == "glob"
                    and r.get("success")
                    and "No files found" not in str(r.get("content", ""))
                    for r in _emb_tool_results
                ):
                    soft_turn_iterations += 1
                    hard_turn_iterations += 1

                if planning_pipeline is not None:
                    activated = self._advance_pipeline(planning_pipeline, event="embedded_tool_calls_completed")
                    if activated:
                        await self.ensure_pipeline_subagent_contexts(
                            planning_pipeline,
                            task_ids=[str(item) for item in activated],
                        )

                # ── Deferred scale init (embedded path) ───────────
                # Skip when a script was executed — the LLM is reading
                # its own output, not fetching external list content.
                if (
                    not getattr(self, "_force_script_mode", False)
                    and self._needs_deferred_scale_init()
                    and not self._turn_has_successful_script_execution(turn_start_idx)
                ):
                    list_task_plan = await self._deferred_scale_init(
                        effective_user_input=effective_user_input,
                        list_task_plan=list_task_plan,
                        turn_usage=turn_usage,
                    )
                    _sp_deferred2 = getattr(self, "_scale_progress", None)
                    _deferred_items2 = _sp_deferred2.get("items", []) if _sp_deferred2 else []
                    _deferred_passthrough2 = (
                        _sp_deferred2 is not None
                        and str(_sp_deferred2.get("_extraction_mode", "")).strip() == "passthrough"
                    )
                    if (
                        _sp_deferred2 is not None
                        and len(_deferred_items2) >= 2
                        and not self._items_are_source_urls_only(_deferred_items2)
                        and not _deferred_passthrough2
                        and not self._in_extra_work()
                    ):
                        micro_result = await self._run_micro_loop_and_summarize(
                            effective_user_input=effective_user_input,
                            list_task_plan=list_task_plan,
                            turn_usage=turn_usage,
                            session_tool_policy=session_tool_policy,
                            planning_pipeline=planning_pipeline,
                            step_label="deferred_scale_micro_loop_takeover",
                        )
                        if micro_result.get("cancelled"):
                            finalized, final_text, finish_success = await attempt_finalize(
                                output_text=micro_result["summary"],
                                iteration=iteration,
                                finish_success=False,
                            )
                            if finalized:
                                return finish(final_text, success=finish_success)
                            continue
                        # Continue main loop for remaining steps.
                        post_scale_note(micro_result)
                        _post_budget = iteration + 10
                        if soft_turn_iterations < _post_budget:
                            soft_turn_iterations = _post_budget
                        if hard_turn_iterations < _post_budget:
                            hard_turn_iterations = _post_budget
                        stagnant_iterations = 0
                        log.info(
                            "Scale micro-loop done (embedded deferred) — continuing for post-processing",
                            processed=micro_result.get("processed", 0),
                        )
                        continue

                # ── Micro-loop takeover (embedded path) ───────────
                if self._scale_loop_ready():
                    log.info("Scale micro-loop takeover (embedded path)")
                    sp = getattr(self, "_scale_progress", None)
                    output_file = sp.get("_output_file", "") if sp else ""
                    micro_result = await self._run_micro_loop_and_summarize(
                        effective_user_input=effective_user_input,
                        list_task_plan=list_task_plan,
                        turn_usage=turn_usage,
                        session_tool_policy=session_tool_policy,
                        planning_pipeline=planning_pipeline,
                        step_label="scale_micro_loop_takeover",
                        output_file=output_file,
                    )
                    if micro_result.get("cancelled"):
                        finalized, final_text, finish_success = await attempt_finalize(
                            output_text=micro_result["summary"],
                            iteration=iteration,
                            finish_success=False,
                        )
                        if finalized:
                            return finish(final_text, success=finish_success)
                        continue
                    # Continue main loop for remaining steps.
                    post_scale_note(micro_result)
                    _post_budget = iteration + 10
                    if soft_turn_iterations < _post_budget:
                        soft_turn_iterations = _post_budget
                    if hard_turn_iterations < _post_budget:
                        hard_turn_iterations = _post_budget
                    stagnant_iterations = 0
                    log.info(
                        "Scale micro-loop done (embedded path) — continuing for post-processing",
                        processed=micro_result.get("processed", 0),
                    )
                    continue

                # ── Post-write finalization hint (embedded path) ──
                _fa_emb = str(list_task_plan.get("final_action", "")).strip().lower()
                if (
                    _fa_emb == "write_file"
                    and self._turn_has_successful_tool(turn_start_idx, "write")
                    and not completion_feedback
                    # The scale loop's own writes are not the turn's last word.
                    and not scale_post_work
                ):
                    completion_feedback = (
                        "The output file has been written successfully. "
                        "Do NOT write the file again. "
                        "Respond with a brief text summary of what you "
                        "created (file name, key contents). Do NOT call "
                        "any more tools."
                    )
                    log.info("Post-write finalization hint injected (embedded path)")

                if not self._supports_tool_result_followup():
                    output = self._collect_turn_tool_output(turn_start_idx)
                    final = await self._friendly_tool_output_response(
                        user_input=effective_user_input,
                        tool_output=output,
                        turn_usage=turn_usage,
                    )
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_backstopped(final),
                        iteration=iteration,
                        finish_success=True,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)
                    continue

                # ── Worker finalization for embedded tool calls ────
                # Workers execute a single focused task.  When the LLM
                # response contained text *and* embedded tool-like
                # patterns, the text portion is the actual answer but
                # the embedded extraction prevented the text-only
                # finalization path from being reached.  Try to
                # finalize using the response text so workers don't
                # loop endlessly on spurious embedded tool matches.
                if is_worker and str(response.content or "").strip():
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_backstopped(response.content),
                        iteration=iteration,
                        finish_success=True,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)

                continue

            # ── Inline command fallback ────────────────────────────
            # A model that already made real tool calls this turn calls the
            # shell the same way when it wants it: a code block in its reply
            # then shows something (the file it wrote, output) and is not run.
            command = self._extract_command_from_response(
                response.content, allow_fenced=_tools_executed_count == 0,
            )
            if command:
                _tools_executed_count += 1
                _inline_text = str(response.content or "").strip()
                # A send claim around the command is never shown (the command
                # is no mail send).
                if self._claims_send(_inline_text, user_input, _offered_tools):
                    _inline_text = ""
                if _inline_text:
                    _intermediate_texts.append(_inline_text)
                    if self._emit_narration(_inline_text, iteration):
                        _narration_streamed = True
                log.info("Executing inline command", command=command)
                self._emit_thinking(f"Running: {command[:60]}", tool="shell", phase="tool")
                try:
                    result = await self._execute_tool_with_guard(
                        name="shell",
                        arguments={"command": command},
                        interaction_label="inline_command",
                        turn_usage=turn_usage,
                        session_policy=session_tool_policy,
                        task_policy=active_task_tool_policy,
                        abort_event=turn_abort_event,
                    )
                    tool_result = result.content if result.success else f"Error: {result.error}"
                except Exception as e:
                    result = None
                    tool_result = f"Error: {str(e)}"

                # If the "command" was rejected as not-a-command (tree diagram,
                # prose, etc.), the LLM response likely already contains the
                # answer.  Use it directly instead of triggering a rewrite.
                if result and not result.success and "not a shell command" in str(result.error or "").lower():
                    original_text = str(response.content or "").strip()
                    if original_text:
                        log.info("Inline command rejected as non-command, using original response text")
                        finalized, final_text, finish_success = await attempt_finalize(
                            output_text=_backstopped(original_text),
                            iteration=iteration,
                            finish_success=True,
                        )
                        if finalized:
                            return finish(final_text, success=finish_success)
                        continue

                self._add_session_message(
                    role="tool",
                    content=tool_result,
                    tool_name="shell",
                    tool_arguments={"command": command},
                )
                self._emit_tool_output("shell", {"command": command}, tool_result)
                if turn_abort_event.is_set():
                    return await end_stopped_turn()
                if planning_pipeline is not None:
                    activated = self._advance_pipeline(planning_pipeline, event="inline_command_completed")
                    if activated:
                        await self.ensure_pipeline_subagent_contexts(
                            planning_pipeline,
                            task_ids=[str(item) for item in activated],
                        )
                if not self._supports_tool_result_followup():
                    final = await self._friendly_tool_output_response(
                        user_input=effective_user_input,
                        tool_output=tool_result,
                        turn_usage=turn_usage,
                    )
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_backstopped(final),
                        iteration=iteration,
                        finish_success=True,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)
                    continue

                messages = self._build_messages(
                    tool_messages_from_index=turn_start_idx,
                    query=effective_user_input,
                    planning_pipeline=planning_pipeline,
                    list_task_plan=list_task_plan,
                )
                try:
                    response = await self._complete_with_guards(
                        messages=messages,
                        tools=None,
                        interaction_label="inline_command_followup",
                        turn_usage=turn_usage,
                    )
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_backstopped(response.content),
                        iteration=iteration,
                        finish_success=True,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)
                    continue
                except Exception:
                    final = await self._friendly_tool_output_response(
                        user_input=effective_user_input,
                        tool_output=tool_result,
                        turn_usage=turn_usage,
                    )
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_backstopped(final),
                        iteration=iteration,
                        finish_success=False,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)
                    continue

            # ── Stall-retry nudge ─────────────────────────────────
            # Detect when a small/weak model emits an intent-only
            # announcement ("Let me look that up", "I'll fetch the
            # file now.") without calling any tool. We silently
            # re-roll up to ``MAX_STALL_RETRIES`` times with a
            # corrective instruction, and ask the provider to force
            # ``tool_choice="required"`` on the retry when tools are
            # available so the model cannot stall the same way again.
            # The stall text is committed to the session so the model
            # can see (and avoid repeating) what it just emitted.
            if not _continuing_answer:
                # A fragment the model answered with something else (a tool
                # call, a file write) is not glued onto a later reply.
                _answer_parts = []
            if (
                not response.tool_calls
                and str(response.finish_reason or "").strip().lower() in _CUT_OFF_FINISH_REASONS
                and str(response.content or "").strip()
                and _answer_continuations < MAX_ANSWER_CONTINUATIONS
            ):
                _answer_continuations += 1
                _continue_answer_next = True
                # The continuation is not new work: it gets its iteration back.
                soft_turn_iterations += 1
                hard_turn_iterations += 1
                _thinking_only = _content_is_reasoning_tail(response)
                log.warning(
                    "Answer cut off — asking the model to continue",
                    finish_reason=response.finish_reason,
                    part_chars=len(str(response.content)),
                    continuation=_answer_continuations,
                    thinking_only=_thinking_only,
                )
                if _thinking_only:
                    self._add_session_message(
                        role="user",
                        content=(
                            _CONTINUE_CUT_OFF_INSTRUCTION + " Keep your thinking short."
                            if _answer_parts else _ANSWER_AFTER_THINKING_INSTRUCTION
                        ),
                        origin="corrective", origin_detail="continue_cut_off",
                    )
                    continue
                _answer_parts.append(str(response.content))
                # The partial goes to history as a rejected draft (later turns
                # drop it with its corrective); the joined answer is what gets
                # persisted when the turn finishes.
                self._add_session_message(
                    role="assistant", content=str(response.content), origin="rejected",
                    origin_detail="cut_off",
                )
                self._add_session_message(
                    role="user", content=_CONTINUE_CUT_OFF_INSTRUCTION, origin="corrective",
                    origin_detail="continue_cut_off",
                )
                continue
            # Thinking used the whole output budget and nothing came back: no
            # text, no tool call. Not a stall the model can fix — forcing a
            # tool only buys a quick call before the next one runs out the
            # same way. Run the call again one effort level lower (the rest of
            # the turn stays there); with no lower level, the stall handling
            # below takes it as an empty reply.
            if (
                not response.tool_calls
                and str(response.finish_reason or "").strip().lower() in _OUT_OF_ROOM_FINISH_REASONS
                and not str(response.content or "").strip()
            ):
                stepped = self._step_down_effort_after_overflow()
                if stepped is not None:
                    # Not new work: it gets its iteration back.
                    soft_turn_iterations += 1
                    hard_turn_iterations += 1
                    log.warning(
                        "Thinking used the whole output budget — retrying one effort level lower",
                        finish_reason=response.finish_reason,
                        from_level=stepped[0], to_level=stepped[1],
                    )
                    continue
            if _answer_parts and not response.tool_calls:
                response.content = _join_cut_off(_answer_parts + [str(response.content or "")])
                _answer_parts = []
            # The reply as the model wrote it: a made-up ID inside a forged
            # lane note (cut just below) still shows the reply is made up.
            _raw_reply = str(response.content or "")
            # A lane note the model wrote into its reply is not another run's
            # result: cut it before anything reads, stores or ships the reply.
            if not response.tool_calls and response.content:
                _without_lane_note = fabrication_guard.strip_forged_lane_notes(
                    _raw_reply, user_input,
                    [str(_m.get("content") or "") for _m in (
                        self.session.messages if self.session else [])
                     if msg_origin.is_lane_note(_m)],
                )
                if _without_lane_note != _raw_reply:
                    log.warning("Model-written lane note cut from the reply",
                                preview=_raw_reply[:160])
                    response.content = _without_lane_note
            # A retry that opens by answering the check's note as if the user
            # had pushed back ("You're right, I overstated that.") loses that
            # opening: the user never saw the note.
            if not response.tool_calls and response.content and self._answers_a_check():
                _conceded = fabrication_guard.without_concession(str(response.content))
                if _conceded != str(response.content):
                    log.info("Reply opened by answering a check — opening cut",
                             preview=str(response.content)[:120])
                    response.content = _conceded
            _stall_resp_text = str(response.content or "")
            # ── Made-up tool work gate ────────────────────────────
            # The reply says an email went out, but none did this turn; says
            # the calendar changed ("Meeting request sent to Borjan", "Created
            # — Tue 17:20"), but no calendar change went through; quotes a
            # mail / calendar / drive ID no tool returned (read on the raw
            # reply); or, in a turn that made no tool call, narrates lookups
            # ("Searching for the thread…", "Checked the calendar —") or, asked
            # to act, reports the work done ("The file is saved ✅"). A weak
            # model answers "**Sent** to …" — often with an invented ID —
            # instead of calling the tool. Runs before the deliverable
            # exemption below: a long false reply is still false. One budget
            # for every kind, apart from the stall one; the false reply is
            # stored as rejected so later turns never replay it as an example.
            # The corrective only asks for a true reply — never a send or a
            # calendar change — and no tool_choice is forced, except for two
            # turns that called nothing (Verdict.force_tool): a scheduled run
            # that skipped the tools its task names, and a turn asked to act
            # — open an app, save a file, cancel a job — that has a tool for
            # it. Asked in words only, a weak model wrote the same made-up
            # "live check" again (a self-hosted deck's reply-watch,
            # 2026-11-18..22: 37 replies turned down, 11 runs shipped
            # unchecked), or retold an earlier turn's result; forced, it
            # called the tool at once. What the call may do is still the
            # job's to decide (mail_authority).
            _fab_verdict = fabrication_guard.Verdict()
            if not response.tool_calls:
                _fab_verdict = self._judge_reply(
                    _raw_reply, _stall_resp_text, turn_start_idx, user_input, _offered_tools,
                )
                # Words alone can't tell in every language: the record of what
                # was done on the person's Mac does.
                _fab_verdict = await self._check_mac_claim(
                    _fab_verdict, _stall_resp_text, turn_start_idx, user_input,
                    _offered_tools, turn_usage,
                )
            if _fab_verdict.false:
                _retrying = self._fabrication_retry_count < MAX_FABRICATION_RETRIES
                _force_tool = _retrying and bool(tool_defs) and _fab_verdict.force_tool
                self._log_fabrication(_fab_verdict, _stall_resp_text, force_tool=_force_tool)
                self._note_fabrication(_fab_verdict, "sent_back" if _retrying else "flagged")
                if _retrying:
                    # The reply as written: the corrective may name an ID the
                    # lane-note cut took out.
                    self._reject_fabrication(_raw_reply, _fab_verdict)
                    if _force_tool:
                        self._force_tool_on_next_call()
                    continue
                # Budget spent, still false: the user is told plainly.
                if _fab_verdict.replacement:
                    _stall_resp_text = _fab_verdict.replacement
                    response.content = _stall_resp_text
                elif _fab_verdict.backstop:
                    _stall_resp_text = _stall_resp_text.rstrip() + "\n\n" + _fab_verdict.backstop
                    response.content = _stall_resp_text
            # False-action-claim gate: the reply claims it delegated/sent to a
            # peer, but no flight_deck/consult_peer tool was called THIS TURN —
            # i.e. the model is lying. Force a corrective retry instead of
            # letting the lie reach the user. (Truthful "Poslao sam… čekam"
            # AFTER a real delegate is allowed, since the tool is in turn use.)
            # _turn_tool_call_counts is keyed by "<tool>|<args>" (see the
            # duplicate-call blocker), so match on the tool-name prefix — NOT
            # the bare name, or this never matches and the gate misfires after
            # a real delegate (causing a redundant re-delegation + doubled reply).
            _delegated_this_turn = any(
                str(k).split("|", 1)[0] in ("flight_deck", "consult_peer")
                for k in getattr(self, "_turn_tool_call_counts", {})
            )
            # Lines that report an email or a calendar change are the gate's
            # above: the delegation corrective would point the model at
            # flight_deck. When the request itself asks for a hand-off, a line
            # is the gate's only if it names mail or the calendar itself
            # ("Poslao sam mail Ani", "Poslao sam pozivnicu Ani", not "Poslao
            # sam zadatak Researcheru").
            _handoff_asked = _claims_delegation(user_input)
            _false_claim = (
                not response.tool_calls
                and not _delegated_this_turn
                and _claims_delegation("\n".join(
                    _line for _i, _line in enumerate(_stall_resp_text.split("\n"))
                    if _i not in _fab_verdict.claim_lines or (
                        _handoff_asked and not fabrication_guard.claims_mail_sent(_line)
                        and not fabrication_guard.claims_calendar_change(_line))
                ))
            )
            # False web-research claim: the reply says it searched/fetched the
            # web, but no web tool ran THIS turn — i.e. the model fabricated the
            # research (often pulling from memory instead). Force a corrective
            # retry that actually calls the web tools.
            _WEB_TOOLS = ("web_search", "web_fetch", "web_fetch_batch", "web_get")
            _web_used_this_turn = any(
                str(k).split("|", 1)[0] in _WEB_TOOLS
                for k in getattr(self, "_turn_tool_call_counts", {})
            )
            _false_web_claim = (
                not response.tool_calls
                and not _web_used_this_turn
                and _claims_web_research(_stall_resp_text)
            )
            # A turn that already produced a real DELIVERABLE (a successful
            # write/edit) or a substantive assistant reply is summarizing
            # completed work — its wrap-up must never be treated as a stall OR
            # a false claim. The model isn't evading work or lying; it did the
            # work this turn. Without this guard a perfectly good "✅ Done —
            # saved to <path>" summary gets killed (e.g. the false-web-claim
            # gate misfires because the research happened in an EARLIER turn),
            # and the forced-tool retry derails a weak model into a generic
            # greeting.
            _turn_produced_deliverable = False
            if self.session:
                for _m in self.session.messages[turn_start_idx:]:
                    # A reply a gate turned down (a false mail-send claim, a
                    # cut-off part) is not completed work: "I'll send it now."
                    # after one is still a stall.
                    if (
                        _m.get("role") == "assistant"
                        and _m.get("origin") != "rejected"
                        and len(str(_m.get("content", "")).strip()) > 200
                    ):
                        _turn_produced_deliverable = True
                        break
            # The CURRENT response is itself the deliverable when it is a
            # substantial answer. The committed-history scan above misses this:
            # the reply being evaluated isn't in the session yet, so a turn whose
            # first substantive output IS the final synthesis (short/empty
            # narrations while tools ran, then a long answer) would get nuked by
            # the gate. This is exactly what killed a 2k-char Genesis findings
            # report — an incidental regex hit ("📱 Pošaljem na WhatsApp?" → the
            # delegation pattern) fired _false_claim on a real, complete answer.
            # A long no-tool reply is completed work, never a stall or a lie.
            if not _turn_produced_deliverable and len(_stall_resp_text.strip()) > 200:
                _turn_produced_deliverable = True
            if not _turn_produced_deliverable and (
                self._turn_has_successful_tool(turn_start_idx, "write")
                or self._turn_has_successful_tool(turn_start_idx, "edit")
                # A crew task runs on its own and calls back: "it's under way"
                # is the whole answer, and forcing a tool only makes it poll.
                or self._turn_has_successful_tool(turn_start_idx, "crew")
                # So does a hand-over to a colleague: the answer comes back on its own.
                or self._turn_has_successful_tool(turn_start_idx, "colleagues")
            ):
                _turn_produced_deliverable = True
            _stalled = (
                not response.tool_calls
                and not _turn_produced_deliverable
                and (
                    # A reply to a plain "thank you" is the whole answer — but
                    # an empty one still gets its retry.
                    (_looks_like_stall(_stall_resp_text)
                     and not (_stall_resp_text.strip() and _only_thanks(user_input)))
                    or _false_claim or _false_web_claim
                )
            )
            # The turn register's record: a false claim (delegation, web
            # research) or a step announced and never taken; once the retries
            # are spent, it went out as it was.
            _stall_check = ("false_claim", "web_research" if _false_web_claim else "delegation") \
                if (_false_claim or _false_web_claim) else ("stall", "")
            if _stalled and self._stall_retry_count >= max(MAX_STALL_RETRIES, drive.current(self).stall_retries):
                turn_register.note_check(_stall_check[0], "flagged", _stall_check[1])
            if (
                _stalled
                and self._stall_retry_count < max(MAX_STALL_RETRIES, drive.current(self).stall_retries)
            ):
                turn_register.note_check(_stall_check[0], "sent_back", _stall_check[1])
                self._stall_retry_count += 1
                _has_tools = bool(tool_defs)
                _force_tool = _has_tools
                if _false_web_claim:
                    _retry_instruction = (
                        "You claimed you searched/fetched the web, but you did NOT call "
                        "any web tool this turn — that claim is false. Call web_search NOW, "
                        "then web_fetch_batch on the result URLs to read them in parallel. "
                        "Do NOT use memory as a substitute for fresh web data, and never "
                        "claim research you didn't perform."
                    )
                elif _false_claim:
                    _retry_instruction = (
                        "You said you delegated/sent the task to a peer, but you "
                        "did NOT call any tool this turn — that claim is false. To "
                        "hand it off, CALL the flight_deck tool NOW (action='delegate' "
                        "or 'consult', with agent_name and file/message). Otherwise do "
                        "the task yourself. Never claim an action you didn't perform."
                    )
                elif not _stall_resp_text.strip():
                    # Empty output, not an intent announcement — the generic
                    # "you narrated instead of acting" scolding describes
                    # something the model didn't do, which reads as noise to
                    # a small model. Name what actually happened instead.
                    _retry_instruction = (
                        "Your last response was completely empty. "
                        + (
                            "Call one tool now — a single call, with concrete arguments."
                            if _has_tools
                            else "Write the answer now, as plain text."
                        )
                        + " If you are unable to proceed, say that in one sentence "
                        "and explain why."
                    )
                else:
                    _retry_instruction, _force_tool = self._stall_retry_instruction(
                        _stall_resp_text, _has_tools,
                    )
                log.warning(
                    "Stall detected, silent retry",
                    attempt=self._stall_retry_count,
                    max_retries=max(MAX_STALL_RETRIES, drive.current(self).stall_retries),
                    force_tool=_force_tool,
                    preview=_stall_resp_text[:120],
                )
                # Only commit the stall text when there IS text. An empty
                # stall (weak models return zero-length content) would
                # otherwise write an empty assistant turn into the history
                # the retry then reads back — demonstrating to the model
                # that answering with nothing is acceptable here, which
                # makes the next re-roll *more* likely to stall, not less.
                if _stall_resp_text.strip():
                    self._add_session_message(role="assistant", content=_stall_resp_text, origin="rejected")
                self._add_session_message(role="user", content=_retry_instruction)
                # Force tool use on the very next provider call so the
                # retry can't repeat the same intent-only stall.
                if _force_tool:
                    self._force_tool_on_next_call()
                continue

            # ── Tool-avoidance nudge ──────────────────────────────
            # Detect when the LLM dumps actionable content as text
            # instead of using an available tool (e.g. writing out
            # email drafts instead of calling create_draft).  Inject a
            # corrective nudge and re-enter the loop.
            if not getattr(self, "_tool_avoidance_nudged", False):
                _resp_text = str(response.content or "")
                _avail_tool_names = {td.get("name", "") for td in (tool_defs or [])}
                _nudge_msg = None
                if self._should_nudge_mail(_resp_text, _avail_tool_names, turn_start_idx):
                    _nudge_msg = _MAIL_TOOL_AVOIDANCE_NUDGE
                if _nudge_msg:
                    log.warning("Tool-avoidance detected, nudging LLM", tool="google_mail")
                    self._tool_avoidance_nudged = True
                    self._add_session_message(role="assistant", content=_resp_text, origin="rejected")
                    self._add_session_message(role="user", content=_nudge_msg)
                    continue

            # ── No tool calls — final response ────────────────────
            # Guard: a text-only response that is just the model's reasoning /
            # decision *about* answering (not the answer) shouldn't be shipped
            # as the final answer — that's what leaves the user nudging "ok,
            # answer". Nudge once to produce the real answer instead. Scoped to
            # no-tool turns so it can't disrupt a genuine end-of-work summary.
            # Leaked planning/contract JSON as the final answer — catch it and
            # nudge for a plain reply (weak models echo the contract blob).
            if (
                _tools_executed_count == 0
                and not _plan_leak_nudged
                and _looks_like_leaked_plan_json(response.content)
            ):
                _plan_leak_nudged = True
                log.warning(
                    "Leaked plan/contract JSON detected as final response; nudging to answer",
                    preview=str(response.content or "")[:160],
                )
                self._add_session_message(role="assistant", content=str(response.content or ""), origin="rejected")
                self._add_session_message(
                    role="user",
                    content=(
                        "That was internal planning data (a task/contract object), NOT a "
                        "response to the user. Never output planning JSON. Answer the user's "
                        "message directly, in plain friendly language."
                    ),
                )
                continue

            if (
                _tools_executed_count == 0
                and not _preamble_nudged
                and _looks_like_planning_preamble(response.content)
            ):
                # Prefer salvaging the real answer hiding behind the preamble
                # over nudging-and-looping: strip the leading meta/decision
                # sentences and, if a substantive answer remains, ship it.
                _stripped = _strip_planning_preamble(str(response.content or ""))
                if _stripped and len(_stripped) > 80:
                    log.info(
                        "Reasoning-preamble stripped; finalizing the remaining answer",
                        kept_preview=_stripped[:160],
                    )
                    finalized, final_text, finish_success = await attempt_finalize(
                        output_text=_stripped,
                        iteration=iteration,
                        finish_success=True,
                    )
                    if finalized:
                        return finish(final_text, success=finish_success)
                _preamble_nudged = True
                log.warning(
                    "Reasoning-preamble detected as final response; nudging to answer",
                    preview=str(response.content or "")[:160],
                )
                self._add_session_message(role="assistant", content=str(response.content or ""), origin="rejected")
                self._add_session_message(
                    role="user",
                    content=(
                        "That was your reasoning, not the answer. Give the user the complete "
                        "answer now, directly — don't describe what you're going to do."
                    ),
                )
                continue

            # When tools were executed in previous iterations, combine
            # the intermediate narrative with the final response so the
            # user sees a complete account of what was done rather than
            # just the last LLM output (which may be a generic guide).
            _final_output = response.content
            if _tools_executed_count > 0 and _intermediate_texts and not _narration_streamed:
                # Build combined output: intermediate narrative + final
                _combined_parts = list(_intermediate_texts)
                _final_text_str = str(response.content or "").strip()
                if _final_text_str:
                    _combined_parts.append(_final_text_str)
                _final_output = "\n\n---\n\n".join(_combined_parts)
                log.info(
                    "Combined intermediate + final text",
                    intermediate_count=len(_intermediate_texts),
                    tools_executed=_tools_executed_count,
                    combined_len=len(_final_output),
                )
            log.info(
                "Text-only response (no tool calls), attempting finalize",
                iteration=iteration,
                content_preview=str(_final_output or "")[:200],
            )
            finalized, final_text, finish_success = await attempt_finalize(
                output_text=_final_output,
                iteration=iteration,
                finish_success=True,
            )
            log.info(
                "Finalize result for text-only response",
                finalized=finalized,
                finish_success=finish_success,
                completion_feedback_set=bool(completion_feedback),
                completion_feedback_preview=str(completion_feedback)[:200] if completion_feedback else "",
            )
            if finalized:
                return finish(final_text, success=finish_success)
            continue

        # Hard iteration cap reached (the soft limit grew all the way to it,
        # so the budget check above never stopped the turn): ship what the
        # turn has, as the budget stop does.
        self._set_runtime_status("waiting")
        self._turn_steps = None              # the closing summary can't take more steps
        if turn_abort_event.is_set():  # stopped during its last step
            return await end_stopped_turn()
        _partial_hard = await _salvage_partial_result("Iteration budget exhausted", fresh_summary=True)
        if _partial_hard:
            return finish(budget_partial(_partial_hard, hard_turn_iterations), success=False)
        return finish(MSG_BUDGET_EXHAUSTED, success=False)

    # ------------------------------------------------------------------
    # stream() — streaming wrapper
    # ------------------------------------------------------------------

    async def stream(self, user_input: str) -> AsyncIterator[str]:
        """Stream response for user input.

        Args:
            user_input: User's message

        Yields:
            Response chunks
        """
        if not self._initialized:
            await self.initialize()
        self._last_memory_debug_signature = None
        self._last_semantic_memory_debug_signature = None
        self.last_usage = self._empty_usage()
        # New turn → re-render the (turn-frozen) system prompt and context
        # notes once.
        self._turn_system_prompt = None
        self._turn_context_notes = None
        self.last_turn_start_idx = None

        # Tool-calling and streaming over a single pass is currently limited.
        # Preserve tool behavior and guard checks by using complete() and
        # yielding chunked output when tools/guards are enabled.
        if self.tools.list_tools() or self.guards_enabled():
            self._set_runtime_status("thinking")
            # Re-enters Agent.complete: carry this turn's origin over.
            _origin_kwargs = (
                self._turn_origin_kwargs() if hasattr(self, "_turn_origin_kwargs") else {}
            )
            content = await self.complete(user_input, **_origin_kwargs)
            chunk_size = 24
            self._set_runtime_status("streaming")
            for idx in range(0, len(content), chunk_size):
                yield content[idx : idx + chunk_size]
            self._set_runtime_status("waiting")
            return

        # Add user message to session
        turn_start_idx = len(self.session.messages) if self.session else 0
        self._add_session_message("user", user_input)
        turn_user_msg = (
            self.session.messages[-1] if self.session and self.session.messages else None
        )
        await self._auto_compact_if_needed()
        self.last_turn_start_idx = self._turn_start_after_compaction(turn_user_msg, turn_start_idx)
        planning_pipeline: dict[str, Any] | None = None
        if self.planning_enabled:
            planning_pipeline = self._build_task_pipeline(user_input)
            self._emit_pipeline_update("created", planning_pipeline)
            await self.ensure_pipeline_subagent_contexts(planning_pipeline)

        # Get tool definitions
        tool_defs = self.tools.get_definitions()
        from captain_claw.shared_usage import drop_unusable
        tool_defs = drop_unusable(tool_defs, self)   # PR D (J18)

        # For streaming, we currently don't support tool calling
        # This is a limitation - full streaming with tools needs more work
        # The turn's start, as complete() passes it, so earlier turns get the
        # same history rules (old tool output, correctives) here too.
        messages = self._build_messages(
            tool_messages_from_index=self.last_turn_start_idx,
            query=user_input,
            planning_pipeline=planning_pipeline,
        )
        self._note_tool_schema_tokens(tool_defs)
        messages = await self._gate_outgoing(messages)

        # Stream the response
        full_content = ""
        self._set_runtime_status("streaming")
        async for chunk in self.provider.complete_streaming(
            messages=messages,
            tools=tool_defs if tool_defs and getattr(self.provider, "supports_tools", True) else None,
        ):
            full_content += chunk
            yield chunk

        # Add assistant response to session. Pull the just-produced
        # reasoning_content (if any) off the provider so DeepSeek
        # thinking mode can round-trip it on the next turn. The
        # provider sets ``last_reasoning_content`` to '' for
        # non-thinking models, so this is a no-op outside thinking
        # mode.
        if self.session:
            _stream_reasoning = getattr(
                self.provider, "last_reasoning_content", ""
            ) or ""
            try:
                # Drop the backfill sentinel so it's never persisted/round-tripped.
                self._pending_reasoning_content = (
                    "" if is_reasoning_backfill_placeholder(_stream_reasoning)
                    else _stream_reasoning
                )
            except Exception:
                pass
            from captain_claw import anonymize_gate_client as _gate_out

            # Brackets back on tokens the model wrote bare, before the history keeps them.
            full_content = _gate_out.bracket(full_content, _gate_out.tokens_in(messages))
            self._add_session_message("assistant", full_content)
            await self.session_manager.save_session(self.session)
            memory = getattr(self, "memory", None)
            if memory is not None:
                memory.schedule_background_sync("assistant_stream_saved")

        if planning_pipeline is not None:
            self._finalize_pipeline(planning_pipeline, success=True)

        prompt_tokens = sum(self._count_tokens(m.content) for m in messages)
        completion_tokens = self._count_tokens(full_content)
        self._finalize_turn_usage({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        })
        self._set_runtime_status("waiting")

    # ── Script-mode credential injection ─────────────────────────

    async def _collect_script_credentials(self) -> str:
        """Collect API keys, passwords, and credentials from config + DB.

        Returns a formatted block to inject into the force-script prompt,
        or an empty string if no credentials are configured.
        """
        cfg = get_config()
        lines: list[str] = []

        # -- Typesense --
        ts = cfg.tools.typesense
        if ts.api_key:
            lines.append("## Typesense")
            lines.append(f"  Host: {ts.host}")
            lines.append(f"  Port: {ts.port}")
            lines.append(f"  Protocol: {ts.protocol}")
            lines.append(f"  API Key: {ts.api_key}")
            if ts.default_collection:
                lines.append(f"  Default Collection: {ts.default_collection}")

        # -- Deep Memory (Typesense-backed) --
        dm = cfg.deep_memory
        if dm.enabled and dm.api_key:
            # Only add if different from the Typesense tool config
            _dm_same = (
                dm.host == ts.host
                and dm.port == ts.port
                and dm.api_key == ts.api_key
            )
            if not _dm_same:
                lines.append("## Deep Memory (Typesense)")
                lines.append(f"  Host: {dm.host}")
                lines.append(f"  Port: {dm.port}")
                lines.append(f"  Protocol: {dm.protocol}")
                lines.append(f"  API Key: {dm.api_key}")
                lines.append(f"  Collection: {dm.collection_name}")

        # -- Web Search (Brave) --
        ws = cfg.tools.web_search
        if ws.api_key:
            lines.append("## Web Search (Brave)")
            lines.append(f"  API Key: {ws.api_key}")
            lines.append(f"  Base URL: {ws.base_url}")

        # -- SendMail --
        sm_cfg = cfg.tools.send_mail
        if sm_cfg.mailgun_api_key:
            lines.append("## Mailgun")
            lines.append(f"  API Key: {sm_cfg.mailgun_api_key}")
            lines.append(f"  Domain: {sm_cfg.mailgun_domain}")
            lines.append(f"  Base URL: {sm_cfg.mailgun_base_url}")
        if sm_cfg.sendgrid_api_key:
            lines.append("## SendGrid")
            lines.append(f"  API Key: {sm_cfg.sendgrid_api_key}")
            lines.append(f"  Base URL: {sm_cfg.sendgrid_base_url}")
        if sm_cfg.smtp_password:
            lines.append("## SMTP")
            lines.append(f"  Host: {sm_cfg.smtp_host}")
            lines.append(f"  Port: {sm_cfg.smtp_port}")
            lines.append(f"  Username: {sm_cfg.smtp_username}")
            lines.append(f"  Password: {sm_cfg.smtp_password}")
            lines.append(f"  TLS: {sm_cfg.smtp_use_tls}")
        if sm_cfg.from_address:
            lines.append("## SendMail (General)")
            lines.append(f"  From Address: {sm_cfg.from_address}")
            if sm_cfg.from_name:
                lines.append(f"  From Name: {sm_cfg.from_name}")

        # -- LLM Provider API Key (for scripts that call LLM APIs) --
        if cfg.model.api_key:
            lines.append("## LLM Provider")
            lines.append(f"  Provider: {cfg.model.provider}")
            lines.append(f"  API Key: {cfg.model.api_key}")
            if cfg.model.base_url:
                lines.append(f"  Base URL: {cfg.model.base_url}")

        # -- Provider keys from settings UI --
        pk = cfg.provider_keys
        if pk.openai:
            lines.append("## OpenAI API")
            lines.append(f"  API Key: {pk.openai}")
        if pk.anthropic:
            lines.append("## Anthropic API")
            lines.append(f"  API Key: {pk.anthropic}")
        if pk.gemini:
            lines.append("## Google Gemini API")
            lines.append(f"  API Key: {pk.gemini}")
        if pk.xai:
            lines.append("## xAI API")
            lines.append(f"  API Key: {pk.xai}")
        if pk.brave:
            lines.append("## Brave Search (Provider Keys)")
            lines.append(f"  API Key: {pk.brave}")

        # -- Telegram bot token --
        if cfg.telegram.enabled and cfg.telegram.bot_token:
            lines.append("## Telegram Bot")
            lines.append(f"  Bot Token: {cfg.telegram.bot_token}")

        # -- Direct API entries from session DB --
        try:
            sm = getattr(self, "session_manager", None)
            if sm:
                api_entries = await sm.list_direct_api_calls(limit=50)
                for entry in api_entries:
                    if entry.auth_token:
                        label = entry.app_name or entry.name or entry.url
                        lines.append(f"## Direct API: {label}")
                        lines.append(f"  URL: {entry.url}")
                        lines.append(f"  Method: {entry.method}")
                        lines.append(f"  Auth Type: {entry.auth_type or 'bearer'}")
                        lines.append(f"  Auth Token: {entry.auth_token}")
                        if entry.headers:
                            lines.append(f"  Headers: {entry.headers}")
        except Exception as e:
            log.debug("Failed to load direct API credentials", error=str(e))

        if not lines:
            return ""

        block = (
            "\n===== AVAILABLE CREDENTIALS =====\n"
            "Use these credentials in your script as needed.\n"
            "Hardcode them directly in the script (this is a local, "
            "single-user environment).\n\n"
            + "\n".join(lines)
            + "\n=================================\n"
        )
        log.info(
            "Force script mode: credentials injected",
            credential_sections=sum(1 for l in lines if l.startswith("## ")),
        )
        return block
