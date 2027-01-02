"""Configuration management for Captain Claw."""

import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from captain_claw import serving as _serving

# Paths under HOME (/tmp when there is none), worked out when used: a served
# user's process forked from a parent that imported this under its own HOME
# must get its user's (serving.LazyPath).
_HOME_DIR = _serving.home_path()
DEFAULT_CONFIG_PATH = _HOME_DIR / "config.yaml"
DEFAULT_DB_PATH = _HOME_DIR / "sessions.db"
LOCAL_CONFIG_FILENAME = "config.yaml"


class ModelConfig(BaseModel):
    """Model configuration."""

    class AllowedModelConfig(BaseModel):
        """Allowed model entry for live per-session selection."""

        id: str
        provider: str
        model: str
        base_url: str = ""
        temperature: float | None = None
        max_tokens: int | None = None
        tokens_per_minute: int = 0  # 0 = use global default
        max_context: int = 0  # 0 = use global context.max_tokens
        max_output_tokens: int = 0  # 0 = use model.max_tokens
        reasoning_level: str = ""  # "", "low", "medium", "high"
        description: str = ""  # what tasks this model is best for
        model_type: str = "llm"  # llm, image, video, audio, multimodal
        # Whether this model sees images inline (see `vision` below); unset
        # = decided as for the main model with "auto".
        vision: bool | str | None = None

    provider: str = "ollama"
    model: str = "minimax-m2.5:cloud"
    temperature: float = 0.7
    max_tokens: int = 32000
    api_key: str = ""
    base_url: str = ""
    tokens_per_minute: int = 0  # 0 = unlimited (no rate limiting)
    # Does this model see images? "on": the turn's pictures go to it inline as
    # image parts; "off": they are described by a separate vision model (an
    # allowed model with model_type "vision") or a multimodal peer; "auto":
    # on for model families known to be multimodal (captain_claw/llm/vision.py)
    # and for Ollama. A model that refuses image input falls back by itself.
    vision: bool | str = "auto"
    allowed: list[AllowedModelConfig] = Field(default_factory=list)


class ChunkedProcessingConfig(BaseModel):
    """Chunked processing pipeline for small-context models.

    When enabled, content that exceeds the model's context window is
    automatically split into sequential chunks, each processed with
    the full instruction set, and the partial results are combined
    into a single output.  This allows models with 20k–32k context
    windows to handle documents that would otherwise be truncated.
    """

    enabled: bool = False  # master switch; "auto" behavior via auto_threshold
    auto_threshold: int = 0  # auto-enable when context.max_tokens <= this (0 = manual only)
    output_reserve_tokens: int = 4000  # tokens reserved for model output per chunk call
    chunk_overlap_tokens: int = 200  # continuity overlap between sequential chunks
    max_chunks: int = 12  # safety cap to prevent runaway splitting
    combine_strategy: str = "summarize"  # summarize | concatenate


class InlineImagesConfig(BaseModel):
    """Pictures sent inline to a model that sees images (``model.vision``).

    Only the current turn's images go: the user's attachments first, then the
    newest pictures tools returned. Earlier turns keep their path markers as
    text; ``image_vision`` on a path shows it again.
    """

    max_images_per_call: int = 4
    max_tool_images: int = 2  # a browser loop keeps only its newest screenshots
    max_pixels: int = 1280  # longest edge after downscaling
    jpeg_quality: int = 85
    # Images take at most this share of the context window; a turn whose
    # picture doesn't fit is described by the vision-model fallback instead.
    max_share: float = 0.3


class ContextConfig(BaseModel):
    """Context window configuration."""

    max_tokens: int = 160000
    compaction_threshold: float = 0.8
    compaction_ratio: float = 0.4
    micro_instructions: bool = False
    nano_instructions: bool = False
    # IANA timezone for the user's local "now" shown to the agent (e.g.
    # "Europe/Zagreb"). Empty falls back to the CLAW_TZ/TZ env, then UTC-only.
    # The injected date/time is always anchored on UTC and labelled.
    timezone: str = ""
    chunked_processing: ChunkedProcessingConfig = Field(
        default_factory=ChunkedProcessingConfig,
    )
    # Cap (chars) on a single tool result kept in the session and sent to the
    # model; 0 = no cap. Off by default: the tier's window decides.
    tool_result_max_chars: int = 0
    # In-turn context governor for long single-turn workers: real-token budget
    # (replayed reasoning counted, calibrated against provider-reported input),
    # reasoning echoed only on the last steps, cut-once-and-hold packing, big
    # tool results spilled to files, page de-duplication. Env CLAW_CTX_GOVERNOR
    # overrides; Vatra turns it on for its workers.
    turn_governor: bool = False
    # What replaces folded messages on compaction: "digest" — exchanges a
    # person started, grouped by conversation topic, with handles to the full
    # text (no LLM call) — or "model", the agent's model summarising them.
    compaction_summary: str = "digest"
    # How the per-turn context notes share their budget: "trim" drops whole
    # notes, lowest priority first, once they don't fit; "capped" first cuts
    # each note to its source's share, so one large note can't crowd out the
    # rest.
    notes_allocator: str = "trim"
    # Keep the person's request (the task anchor) in the live notes from a
    # turn's second model call on (captain_claw/task_course.py). Always on;
    # false only for a benchmark comparison arm.
    task_anchor: bool = True
    inline_images: InlineImagesConfig = Field(default_factory=InlineImagesConfig)


class MemoryEmbeddingsConfig(BaseModel):
    """Embedding provider settings for semantic memory."""

    # auto (default): fully local & semantic via in-process model2vec, no server
    # or API key. Other modes: model2vec/local | litellm | ollama | none.
    provider: str = "auto"
    model2vec_model: str = "minishlab/potion-base-8M"
    litellm_model: str = "text-embedding-3-small"
    litellm_api_key: str = ""
    litellm_base_url: str = ""
    ollama_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://127.0.0.1:11434"
    request_timeout_seconds: int = 4
    fallback_to_local_hash: bool = True


class MemorySearchConfig(BaseModel):
    """Hybrid retrieval scoring controls."""

    max_results: int = 6
    candidate_limit: int = 80
    min_score: float = 0.1
    # Stricter floor for verbatim transcript snapshots (session_history): they
    # keyword-match easily, so a low floor surfaces off-topic past sessions.
    history_min_score: float = 0.35
    vector_weight: float = 0.65
    text_weight: float = 0.35
    temporal_decay_enabled: bool = True
    temporal_half_life_days: float = 21.0


class MemoryConfig(BaseModel):
    """Layered memory settings."""

    enabled: bool = True
    path: str = "~/.captain-claw/memory.db"
    index_workspace: bool = True
    index_sessions: bool = True
    cross_session_retrieval: bool = False
    auto_sync_on_search: bool = True
    max_workspace_files: int = 400
    # The workspace's knowledge/ folder (the documents an owner's setup gives the
    # agent) is indexed first, under its own cap, so other files never crowd it out.
    max_knowledge_files: int = 3000
    max_file_bytes: int = 262144
    # A knowledge/ file (an owner's setup's rules, facts and glossary grow with all it learnt) up to this.
    max_knowledge_file_bytes: int = 10_000_000
    chunk_chars: int = 1400
    chunk_overlap_chars: int = 200
    cache_ttl_seconds: int = 45
    stale_after_seconds: int = 120
    include_extensions: list[str] = Field(
        default_factory=lambda: [
            ".txt",
            ".md",
            ".markdown",
            ".py",
            ".js",
            ".ts",
            ".tsx",
            ".jsx",
            ".json",
            ".yaml",
            ".yml",
            ".toml",
            ".sql",
            ".csv",
            ".sh",
        ]
    )
    exclude_dirs: list[str] = Field(
        default_factory=lambda: [
            ".git",
            ".hg",
            ".svn",
            "node_modules",
            "__pycache__",
            ".venv",
            "venv",
        ]
    )
    layered_summaries: bool = True
    summary_batch_size: int = 10
    embeddings: MemoryEmbeddingsConfig = Field(default_factory=MemoryEmbeddingsConfig)
    search: MemorySearchConfig = Field(default_factory=MemorySearchConfig)


class ShellToolConfig(BaseModel):
    """Shell tool configuration."""

    class ExecPolicy(StrEnum):
        """Default shell execution behavior when no pattern matches."""

        ASK = "ask"
        ALLOW = "allow"
        DENY = "deny"

    timeout: int = 120
    blocked: list[str] = [
        "rm -rf /",
        "mkfs",
        ":(){:|:&};:",
    ]
    allowed_commands: list[str] = []
    default_policy: ExecPolicy = ExecPolicy.ASK
    allow_patterns: list[str] = ["python *", "pip install *"]
    deny_patterns: list[str] = ["rm -rf *", "sudo *"]


class GDriveFolderEntry(BaseModel):
    """A Google Drive folder configured for context injection."""

    id: str  # Google Drive folder ID
    name: str  # Display name (for UI and prompt)


class ReadToolConfig(BaseModel):
    """Read tool configuration."""

    model_config = ConfigDict(populate_by_name=True)

    # Absolute refusal size — a memory/sanity guard, NOT the context guard.
    # Context is protected by max_full_read_chars below, which truncates
    # oversized output with a continuation hint instead of erroring.
    max_file_bytes: int = 10_000_000  # 10 MB
    # Max characters served by one read call (~4 chars/token → ~20k tokens,
    # matching Claude Code's practical split). Bigger output is cut at a line
    # boundary with an explicit "continue with offset=N" hint.
    max_full_read_chars: int = 80_000
    extra_dirs: list[str] = Field(default_factory=list, alias="extraDirs")
    gdrive_folders: list[GDriveFolderEntry] = Field(
        default_factory=list, alias="gdriveFolders"
    )
    file_tree_max_entries: int = Field(default=50, alias="fileTreeMaxEntries")
    file_tree_max_depth: int = Field(default=2, alias="fileTreeMaxDepth")
    file_tree_max_tokens: int = Field(default=2000, alias="fileTreeMaxTokens")
    file_tree_cache_ttl_seconds: int = Field(default=300, alias="fileTreeCacheTtlSeconds")


class WebFetchToolConfig(BaseModel):
    """Web fetch tool configuration."""

    max_chars: int = 200000  # a floor for model-passed max_chars, see tools/web_fetch.py
    # Under Flight Deck: read pages in the owner's own Chrome (Captain for
    # Chrome, signed in as them) when they turned that on in Flight Deck
    # (Profile → Web pages). False = never for this agent.
    via_chrome: bool = True

    # ── web_fetch_batch (parallel multi-URL fetch with fast→deep self-correction) ──
    batch_max_urls: int = 10          # URLs processed per call; extras returned to the agent
    batch_fast_concurrency: int = 8   # parallel plain-HTTP fetches
    batch_deep_concurrency: int = 3   # parallel headless-browser contexts (memory-bound)
    batch_per_url_max_chars: int = 100000  # per-URL cap in batch mode
    batch_total_max_chars: int = 400000    # aggregate output cap across all URLs
    batch_min_useful_chars: int = 500      # below this ⇒ retry the URL in deep mode
    batch_fast_timeout: float = 15.0       # seconds, plain-HTTP phase per URL

    # ── Pictures for reports (captain_claw/research_images.py) ──
    save_images: bool = True       # keep a page's relevant-looking pictures + list them
    images_per_page: int = 4       # most kept from one page
    images_per_batch: int = 16     # most kept across one web_fetch_batch call


class WebSearchToolConfig(BaseModel):
    """Web search tool configuration.

    Supported providers: 'brave' (default), 'tavily', 'youcom', 'keenable',
    'webrouter' (Keenable works without a key; keenable_api_key is optional;
    WebRouter needs no key and the 'webrouter' extra).
    """

    provider: str = "brave"
    api_key: str = ""
    tavily_api_key: str = ""
    youcom_api_key: str = ""
    keenable_api_key: str = ""
    base_url: str = "https://api.search.brave.com/res/v1/web/search"
    max_results: int = 10        # results when a call names no count (never below 10)
    max_results_cap: int = 50    # most one call may ask for (Brave pages past its 20; Tavily stops at 20)
    timeout: int = 20
    safesearch: str = "moderate"
    extra_snippets: bool = True  # Brave: up to 5 more excerpts per result, same request
    # Enriched search — passages from the pages that match the query. The agent
    # asks per call (enrich=true); `enrich: true` here makes it every search.
    enrich: bool = False
    enrich_pages: int = 5        # top results whose pages are read (Brave/Keenable)
    enrich_chars: int = 2000     # page text kept per enriched result
    enrich_timeout: int = 8      # seconds for one page read (when read here)
    # Brave enrich goes through its LLM Context endpoint (same key, same price
    # per request; many chunks per page, not just the 5 extra excerpts). Off,
    # or on failure, the pages are read here instead.
    brave_llm_context: bool = True
    # Under Flight Deck: search in the owner's own Chrome (Captain for Chrome)
    # when they turned that on in Flight Deck (Profile → Web searches) and it's
    # open — the engine above is the fallback. False = never for this agent.
    via_chrome: bool = True


class PocketTTSToolConfig(BaseModel):
    """Pocket TTS tool configuration."""

    max_chars: int = 4000
    default_voice: str = ""
    sample_rate: int = 24000
    mp3_bitrate_kbps: int = 128
    timeout_seconds: int = 600


class ImageGenToolConfig(BaseModel):
    """Image generation tool configuration."""

    timeout_seconds: int = 120
    default_size: str = "1024x1024"
    default_quality: str = ""  # empty = let provider choose


class ImageOcrToolConfig(BaseModel):
    """Image OCR tool configuration."""

    timeout_seconds: int = 120
    max_chars: int = 120000
    default_prompt: str = ""  # empty = use built-in default
    max_pixels: int = 1568  # longest edge cap before sending to LLM (0 = no resize)
    jpeg_quality: int = 85  # JPEG compression quality (1-100) for resized images
    preprocess: bool = False  # opt-in: deskew (via OpenCV) before OCR — helps rotated scans
    preprocess_enhance: bool = False  # also CLAHE-enhance (can hurt clean images; off by default)


class OcrToolConfig(BaseModel):
    """ocr_pdf / ocr_image: local OCR engines only, never a language model."""

    # Engine order for engine=auto (a `lang` Tesseract has goes to Tesseract
    # first). rapidocr comes with Captain (core dependency); tesseract is the
    # system binary.
    engines: list[str] = ["rapidocr", "tesseract"]
    lang: str = "eng"  # Tesseract's language when the call names none
    tesseract_path: str = ""  # empty = found on PATH (or Program Files on Windows)
    tessdata_dir: str = ""  # a folder of .traineddata models; empty = Tesseract's own
    tesseract_psm: int = 3  # page segmentation: 3 = automatic, 6 = one block, 4 = columns
    rapidocr_threads: int = 2
    dpi: int = 300  # PDF pages are rendered at this resolution for OCR
    max_pages: int = 100  # per call; later pages are named in the result
    min_text_chars: int = 25  # a PDF page with less text than this is OCR'd
    low_confidence: float = 70.0  # pages under this mean confidence are flagged
    workers: int = 0  # Tesseract pages at once; 0 = min(4, CPUs)
    pdf_timeout_seconds: int = 1200
    image_timeout_seconds: int = 300


class ImageVisionToolConfig(BaseModel):
    """Image vision tool configuration."""

    timeout_seconds: int = 120
    max_chars: int = 120000
    default_prompt: str = ""  # empty = use built-in default
    max_pixels: int = 1568  # longest edge cap before sending to LLM (0 = no resize)
    jpeg_quality: int = 85  # JPEG compression quality (1-100) for resized images


class SendMailToolConfig(BaseModel):
    """Send mail tool configuration."""

    provider: str = "smtp"  # mailgun | sendgrid | smtp
    from_address: str = ""
    from_name: str = ""
    # Mailgun
    mailgun_api_key: str = ""
    mailgun_domain: str = ""
    mailgun_base_url: str = "https://api.mailgun.net/v3"
    # SendGrid
    sendgrid_api_key: str = ""
    sendgrid_base_url: str = "https://api.sendgrid.com/v3/mail/send"
    # SMTP
    smtp_host: str = "localhost"
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = True
    # General
    timeout: int = 60
    max_attachment_bytes: int = 26214400  # 25 MB


class GoogleMailToolConfig(BaseModel):
    """Gmail (google_mail) tool — sending (standalone mode only) and the
    repeat check.

    Under Flight Deck the two send knobs are IGNORED: the tool never sends
    itself there, it asks Flight Deck (``POST /fd/google/gmail/send``), and the
    owner's per-user policy in Connections → Google → Email sending decides
    (on/off, recipient allowlist, daily limit). They apply only to an agent
    that holds its own Google connection. ``repeat_check_days`` applies to
    create_draft everywhere and to standalone sends (a Flight Deck send uses
    the deck's ``FD_GMAIL_REPEAT_CHECK_DAYS``).
    """

    # The send / send_draft actions refuse unless this is true. Env form:
    # CLAW_TOOLS__GOOGLE_MAIL__ALLOW_SEND=true.
    allow_send: bool = False
    # Empty = anyone. Entries: an exact address ("alice@example.com") or a
    # domain ("@example.com" / "example.com" — that domain only, not its
    # subdomains). See captain_claw.gmail_compose.
    allowed_recipients: list[str] = Field(default_factory=list)
    # create_draft / send refuse an email already drafted (any age) or sent in
    # the last N days to the same recipient with the same subject — unless the
    # call passes allow_repeat. 0 turns the check off. See
    # gmail_compose.find_repeats.
    repeat_check_days: int = Field(default=14, ge=0)


class MicrosoftMailToolConfig(BaseModel):
    """Outlook (microsoft_mail) tool. It drafts and organizes mail — no send settings."""

    # create_draft refuses an email already in Drafts, or in Sent Items in the
    # last N days, to the same recipient with the same subject — unless the
    # call passes allow_repeat. 0 turns the Sent Items check off.
    repeat_check_days: int = Field(default=14, ge=0)


class JevToolConfig(BaseModel):
    """Jev (TypeSafe AI) tool — calibrated judgments about text.

    ``api_key`` is for a STANDALONE agent only (env: ``JEV_API_KEY`` or
    ``TYPESAFE_API_KEY``). Under Flight Deck it is ignored: the owner's key
    stays in Flight Deck (Connections → Jev) and the tool asks Flight Deck.
    Defaults mirror ``jev_client.DEFAULT_BASE_URL`` / ``DEFAULT_MODEL``.
    """

    api_key: str = ""
    base_url: str = "https://api.typesafe.ai"
    model: str = "jev-latest"
    timeout: float = 30.0
    # After a person's chat turn, ask Jev whether the reply came out garbled
    # and, if so, recommend /new (captain_claw/garbled_reply.py).
    check_replies: bool = True
    # When a turn runs out of steps, ask Jev whether the agent is still making
    # progress and, if so, extend the step budget (captain_claw/jev_progress.py).
    check_progress: bool = True
    # When a guard refuses a repeated call, ask Jev what the agent should do
    # next (captain_claw/jev_block_review.py).
    review_blocks: bool = True
    # Keep long turns on course: every few steps Jev reads the task anchor
    # and the recent steps, and the agent gets the stage and, when Jev is
    # confident, one refocus/finish/ask line (captain_claw/jev_course.py).
    # The agent's Settings switch (course_check.txt) overrides it.
    course_check: bool = True
    # When a reply names no picture file but the turn saved pictures, ask Jev
    # whether the reply hands one over, and which (captain_claw/reply_images.py).
    find_images: bool = True


class TypesenseToolConfig(BaseModel):
    """Typesense tool configuration."""

    host: str = "localhost"
    port: int = 8108
    protocol: str = "http"
    api_key: str = ""
    default_collection: str = ""
    timeout: int = 30
    connection_timeout: int = 5


class EditToolConfig(BaseModel):
    """Edit tool configuration."""

    # An edit sends back a short summary, never the file, so a big file costs
    # the model nothing; up to read's limit (500 KB sent agents to scripts
    # for one changed row of a growing CSV).
    max_file_bytes: int = 10_000_000  # 10 MB
    backup_enabled: bool = True
    backup_dir: str = ".captain-claw/backups"  # relative to runtime_base_path
    max_backups: int = 5


class BrowserToolConfig(BaseModel):
    """Browser automation tool configuration."""

    timeout_seconds: int = 60
    headless: bool = True
    # Auto-install the Chromium browser binary on first launch if it is
    # missing (idempotent, once per process; the binary cache is shared
    # host-wide so one install serves all agents). Set false to require a
    # manual `playwright install chromium`.
    auto_install_browser: bool = True
    auto_install_timeout_seconds: int = 300
    viewport_width: int = 1280
    viewport_height: int = 720
    screenshot_max_pixels: int = 800  # longest edge cap before sending to vision LLM
    screenshot_jpeg_quality: int = 40
    user_agent: str = ""  # empty = Playwright default
    default_wait_seconds: float = 2.0
    max_session_duration_seconds: int = 1800  # 30 min auto-close safety
    network_capture_enabled: bool = True
    network_max_captures: int = 500
    network_max_body_bytes: int = 10000
    network_filter_static: bool = True
    network_auto_record: bool = True  # start recording automatically on navigate
    # Credential management
    credential_encryption_key: str = ""  # Fernet key — or CLAW_BROWSER_CREDENTIAL_KEY env var
    cookie_persistence: bool = True  # save/restore cookies across sessions
    login_timeout_seconds: int = 30  # max wait for login form fill + submit
    login_verify_wait_seconds: float = 3.0  # wait after submit before checking login success
    # Chrome extensions in the headless browser (tools/browser_extensions.py):
    # "ask" — each install asks the person in Flight Deck first; "allow" —
    # installs without asking; "off" — no extensions. Chrome Web Store ids
    # listed in extensions_allowed install without asking (under "ask").
    extension_policy: str = "ask"
    extensions_allowed: list[str] = Field(default_factory=list)
    extension_max_mb: int = 50


class PinchTabConfig(BaseModel):
    """PinchTab browser automation configuration.

    PinchTab is an HTTP-based browser automation server (standalone Go binary)
    that provides token-efficient browser control via accessibility tree
    snapshots rather than expensive screenshots.
    """

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 9867
    token: str = ""  # bearer token — or PINCHTAB_TOKEN env var
    auto_start: bool = True  # auto-start pinchtab server if not running
    binary_path: str = ""  # custom path to pinchtab binary; empty = find in PATH
    headless: bool = True
    stealth_level: str = "light"  # light | medium | full
    default_profile: str = ""  # persistent profile name; empty = no profile
    timeout_seconds: int = 60
    max_tabs: int = 10
    block_ads: bool = False
    block_images: bool = False
    allow_evaluate: bool = False  # JS eval disabled by default for security


class ScreenCaptureToolConfig(BaseModel):
    """Screen capture and voice command configuration."""

    # Hotkey settings
    hotkey_enabled: bool = True
    hotkey_trigger_key: str = "shift"  # key to double-tap (shift, ctrl, alt, caps_lock)
    hotkey_double_tap_ms: int = 400  # ms between taps to count as double
    hotkey_triple_tap_wait_ms: int = 300  # ms to wait after double-tap for a potential 3rd tap

    # Capture settings
    default_monitor: int = 0  # 0=all monitors, 1=primary, 2=secondary, ...
    timeout_seconds: int = 30

    # Audio settings
    max_recording_seconds: float = 30.0  # max voice recording duration
    audio_sample_rate: int = 16000  # Hz for mic recording
    save_audio: bool = False  # persist WAV files to workspace

    # STT settings
    stt_provider: str = ""  # "soniox", "openai", "gemini", or "" for auto-detect
    stt_model: str = ""  # explicit model ID; empty = auto-detect provider


class TwitterToolConfig(BaseModel):
    """Twitter tool configuration (credentials for tool-only usage)."""

    client_id: str = ""
    client_secret: str = ""
    access_token: str = ""
    refresh_token: str = ""


class ClipboardToolConfig(BaseModel):
    """Clipboard tool configuration."""

    timeout_seconds: int = 10


class MCPServerConfig(BaseModel):
    """**Deprecated.** Per-agent MCP server configuration.

    MCP servers are now managed centrally by Flight Deck — see
    ``captain_claw.flight_deck.mcp_storage`` and the Connections
    page in the Flight Deck UI. This model is kept only so existing
    YAML configs continue to parse without error; entries here are
    ignored at runtime (a one-time warning is logged via
    :meth:`captain_claw.config.warn_if_legacy_mcp_servers`).
    """

    name: str = ""
    url: str = ""
    client_id: str = ""
    client_secret: str = ""
    token_endpoint: str = ""
    headers: dict[str, str] = Field(default_factory=dict)


class WriteGuardConfig(BaseModel):
    """Deterministic guards at the `write` tool boundary.

    Master kill-switch is the CLAW_WRITE_GUARD env var (unset/1 = on); these
    fields tune individual guards when the env allows them.
    """

    reject_placeholder: bool = Field(
        default=True,
        description=(
            "Refuse a write whose content is empty or is a tool "
            "acknowledgement/compaction marker (e.g. '[written to disk: …]') "
            "rather than file text."
        ),
    )
    verify_readback: bool = Field(
        default=True,
        description="Re-read every write and confirm the on-disk bytes match what was sent.",
    )
    verify_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="How many times to re-write an overwrite whose readback failed.",
    )
    require_extension_vfs: bool = Field(
        default=True,
        description=(
            "Under a strict deliverable tier (CLAW_WRITE_STRICT), require a vfs "
            "deliverable path to carry a file extension (repairing a shortened "
            "name against the declared set when possible)."
        ),
    )


# Tool names that no longer exist. An agent config written before a tool was
# retired (``tools.enabled`` is copied verbatim into each agent's config.yaml at
# spawn, and archetypes store their own lists) keeps naming it, so the name is
# stripped wherever a tool list is loaded or written — never registered again.
#   gws — the Google Workspace CLI wrapper. Google goes through google_drive /
#         google_calendar / google_mail only (one identity path, one Gmail send
#         gate); nothing may shell out to the gws binary.
RETIRED_TOOLS: frozenset[str] = frozenset({"gws"})


def without_retired_tools(names: list[str]) -> list[str]:
    """``names`` minus :data:`RETIRED_TOOLS`, order kept."""
    return [n for n in names if n not in RETIRED_TOOLS]


class ToolSearchConfig(BaseModel):
    """Tool search for agents in full mode (eco and nano off).

    When the tool definitions an agent would send come to more than
    ``budget_tokens``, only the basics, the tools used in the session, the
    tools the first message points at and eco mode's core set go in full,
    while the budget lasts; the rest are named in the prompt and loaded on
    demand through ``search_tools``. See ``captain_claw/tool_search.py``.
    """

    enabled: bool = True
    budget_tokens: int = Field(
        default=16000,
        ge=0,
        description=(
            "Tokens of tool definitions sent in full per model call before tool "
            "search starts deferring tools. 0 turns tool search off."
        ),
    )
    native: bool = Field(
        default=True,
        description=(
            "On Claude models that have it (Anthropic API), use Anthropic's own "
            "tool search: deferred tools are marked defer_loading instead of left "
            "out, so loading one keeps the prompt cache."
        ),
    )


class ToolsConfig(BaseModel):
    """Tools configuration."""

    enabled: list[str] = [
        "shell",
        "read",
        "write",
        "glob",
        "grep",
        "web_fetch",
        "web_search",
        "pdf_extract",
        "ocr_pdf",
        "ocr_image",
        "docx_extract",
        "docx",
        "xlsx",
        "pptx",
        "xlsx_extract",
        "pptx_extract",
        "pocket_tts",
        "image_gen",
        "image_manipulation",
        "visualize",
        "image_ocr",
        "image_vision",
        "video_vision",
        "cv",
        "send_mail",
        "whatsapp_send_file",
        "intentions",
        "google_drive",
        "google_calendar",
        "google_mail",
        "microsoft_onedrive",
        "microsoft_calendar",
        "microsoft_mail",
        "imap_mail",
        "jev",
        "external_memory",
        "audio",
        "telegram_inbox",
        "whatsapp_web",
        "line",
        "todo",
        "contacts",
        "scripts",
        "apis",
        "playbooks",
        "typesense",
        "datastore",
        "insights",
        "personality",
        "termux",
        "edit",
        "browser",
        "screen_capture",
        "desktop_action",
        "twitter",
    ]
    shell: ShellToolConfig = Field(default_factory=ShellToolConfig)
    read: ReadToolConfig = Field(default_factory=ReadToolConfig)
    web_fetch: WebFetchToolConfig = Field(default_factory=WebFetchToolConfig)
    web_search: WebSearchToolConfig = Field(default_factory=WebSearchToolConfig)
    pocket_tts: PocketTTSToolConfig = Field(default_factory=PocketTTSToolConfig)
    image_gen: ImageGenToolConfig = Field(default_factory=ImageGenToolConfig)
    image_ocr: ImageOcrToolConfig = Field(default_factory=ImageOcrToolConfig)
    image_vision: ImageVisionToolConfig = Field(default_factory=ImageVisionToolConfig)
    ocr: OcrToolConfig = Field(default_factory=OcrToolConfig)
    send_mail: SendMailToolConfig = Field(default_factory=SendMailToolConfig)
    google_mail: GoogleMailToolConfig = Field(default_factory=GoogleMailToolConfig)
    microsoft_mail: MicrosoftMailToolConfig = Field(default_factory=MicrosoftMailToolConfig)
    jev: JevToolConfig = Field(default_factory=JevToolConfig)
    typesense: TypesenseToolConfig = Field(default_factory=TypesenseToolConfig)
    edit: EditToolConfig = Field(default_factory=EditToolConfig)
    write: WriteGuardConfig = Field(default_factory=WriteGuardConfig)
    browser: BrowserToolConfig = Field(default_factory=BrowserToolConfig)
    pinchtab: PinchTabConfig = Field(default_factory=PinchTabConfig)
    clipboard: ClipboardToolConfig = Field(default_factory=ClipboardToolConfig)
    screen_capture: ScreenCaptureToolConfig = Field(default_factory=ScreenCaptureToolConfig)
    twitter: TwitterToolConfig = Field(default_factory=TwitterToolConfig)
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)
    require_confirmation: list[str] = ["shell", "write", "edit"]
    plugin_dirs: list[str] = ["skills/tools"]
    tool_search: ToolSearchConfig = Field(default_factory=ToolSearchConfig)

    # These tools are always available — re-inject if removed by user.
    # Google and Microsoft tools are always registered but the tool registry
    # hides them from agents until that account is actually connected (in
    # Flight Deck), so there's no harm in having them permanently enabled.
    # Jev likewise: hidden until a key is usable (the owner's in Flight Deck,
    # or tools.jev.api_key / JEV_API_KEY standalone). audio the same: hidden
    # until a Soniox key is usable (the owner's or the team's in Flight Deck, or
    # SONIOX_API_KEY standalone). telegram_inbox: hidden until the owner keeps a
    # Telegram inbox in Flight Deck; whatsapp_web until they link their
    # WhatsApp there. image_vision is how an
    # agent looks at a picture (attached, downloaded, or one it saw earlier);
    # an archetype that left it out had no way to see an image at all.
    # A tuple, not a set: the tools missing from an agent's list are appended
    # in this order, and a set's order changes with every process (hash
    # seed) — each restart reordered the tool list and the prompt, and the
    # provider's prompt cache missed everything behind them.
    _ALWAYS_ENABLED: tuple[str, ...] = (
        "read", "write", "edit", "personality", "botport", "playbooks",
        "browser", "datastore", "direct_api", "cron",
        "google_drive", "google_calendar", "google_mail",
        "microsoft_onedrive", "microsoft_calendar", "microsoft_mail", "imap_mail",
        "jev", "audio", "telegram_inbox", "whatsapp_web", "line",
        "whatsapp_send_file", "intentions", "image_vision", "video_vision", "cv", "topics",
        "sessions", "history", "vfs",
        # The documents an owner's setup gave the agent (knowledge/): shown
        # only when there are some.
        "knowledge",
        # The everyday working set. Archetype and spawn lists used to decide
        # these, and most left some out: 24 of 31 archetypes had no insights
        # (so "remember that…" had nowhere to go), and Gmail/OneDrive
        # attachments point at extract tools few archetypes carried.
        # web_fetch also registers web_get and web_fetch_batch.
        "shell", "glob", "web_fetch", "web_search",
        "pdf_extract", "docx_extract", "xlsx_extract", "pptx_extract",
        # Scanned PDFs and pictures of documents, read by a local OCR engine:
        # without them a worker rendered pages and OCR'd them with scripts.
        "ocr_pdf", "ocr_image",
        "insights", "contacts", "apis", "todo",
        # Word documents are made and changed with the docx tool (tracked
        # changes), never with scripts; and every agent can test what it is
        # connected to and report its server (self_check).
        "docx", "self_check",
        # Workbooks too (xlsx): a load-and-save script loses charts and pivots
        # and stores no formula results. Decks (pptx): a script can't see what
        # overflows, and its shapes ignore the template.
        "xlsx", "pptx",
        # Every agent can change how hard it thinks, as the user would in
        # Flight Deck (the chat box picker, Settings → Reasoning effort).
        "reasoning_effort",
        # …and how far it pushes a turn (the chat box's Drive picker).
        "drive_level",
        # …and which of its provider's models it runs on (the chat box's
        # model picker).
        "model_switch",
        # Every agent can read its own tool calls back from Flight Deck's
        # register: what it did, whether it really happened, what keeps failing.
        "activity",
        # Charts, diagrams and dashboards come from HTML rendered to a page
        # and a PNG, not from plotting scripts that often leave nothing.
        "visualize",
        # Pictures are resized, cropped, joined, stamped and converted with
        # image_manipulation (Pillow, in-process), not with Pillow or
        # ImageMagick scripts that need a shell and often leave nothing.
        "image_manipulation",
        # Deep memory is reached through Flight Deck, which owns the Typesense
        # connection and the credentials — so from an agent's side the archive
        # is simply always there. A per-agent opt-in would mean an agent could
        # be silently unable to see its own long-term memory; when Flight Deck
        # has no connection configured, FD says so in the tool's error instead.
        "typesense",
        # The person's external memory (Membase, …) lives in Flight Deck and is
        # shared by all of their agents; hidden until they connect one.
        "external_memory",
    )

    @model_validator(mode="after")
    def _ensure_always_enabled(self) -> "ToolsConfig":
        # Retired tools first: an old config.yaml / archetype may still list one.
        self.enabled = without_retired_tools(self.enabled)
        for tool in self._ALWAYS_ENABLED:
            if tool not in self.enabled:
                self.enabled.append(tool)
        return self

    duplicate_call_max: int = Field(
        default=1,
        description=(
            "Maximum times a tool may be called on the same target "
            "(path/URL/pattern) per turn before the call is blocked. "
            "Set to 1 to block on the first repeat; 2 to allow one retry."
        ),
    )
    malformed_call_retries: int = Field(
        default=0,
        ge=0,
        le=5,
        description=(
            "How many times a tool call with truncated/invalid JSON arguments, "
            "a length-truncated write, or a guard-refused write is turned into a "
            "forced corrective re-issue instead of a plain error. 0 = today's "
            "behaviour (the model must notice the error itself). Vatra workers "
            "default to 2 via CLAW_MALFORMED_CALL_RETRIES."
        ),
    )


class SkillEntryConfig(BaseModel):
    """Per-skill config overrides."""

    model_config = ConfigDict(populate_by_name=True)

    enabled: bool | None = None
    api_key: str = Field(default="", alias="apiKey")
    env: dict[str, str] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)


class SkillsLoadConfig(BaseModel):
    """Skill loading settings."""

    model_config = ConfigDict(populate_by_name=True)

    extra_dirs: list[str] = Field(default_factory=list, alias="extraDirs")
    plugin_dirs: list[str] = Field(default_factory=list, alias="pluginDirs")
    watch: bool = True
    watch_debounce_ms: int = Field(default=250, alias="watchDebounceMs")


class SkillsInstallConfig(BaseModel):
    """Skill dependency install preferences."""

    model_config = ConfigDict(populate_by_name=True)

    prefer_brew: bool = Field(default=True, alias="preferBrew")
    node_manager: Literal["npm", "pnpm", "yarn", "bun"] = Field(
        default="npm",
        alias="nodeManager",
    )


class SkillsConfig(BaseModel):
    """Skills subsystem configuration."""

    model_config = ConfigDict(populate_by_name=True)

    managed_dir: str = "~/.captain-claw/skills"
    allow_bundled: list[str] = Field(default_factory=list, alias="allowBundled")
    entries: dict[str, SkillEntryConfig] = Field(default_factory=dict)
    load: SkillsLoadConfig = Field(default_factory=SkillsLoadConfig)
    install: SkillsInstallConfig = Field(default_factory=SkillsInstallConfig)
    max_skills_in_prompt: int = 64
    max_skills_prompt_chars: int = 16000
    max_skill_file_bytes: int = 131072
    max_candidates_per_root: int = 2048
    max_skills_loaded_per_source: int = 256
    search_source_url: str = "https://github.com/VoltAgent/awesome-openclaw-skills"
    search_limit: int = 10
    search_max_candidates: int = 5000
    search_http_timeout_seconds: int = 20


class GuardTypeConfig(BaseModel):
    """Guard behavior for a single guard type."""

    enabled: bool = False
    level: Literal["stop_suspicious", "ask_for_approval"] = "stop_suspicious"


class SafetyGuardConfig(BaseModel):
    """Deterministic safety checks around tool calls (safety_guard.py): no
    model call, all on by default."""

    # Credentials in what a tool returns are masked before the model sees them.
    mask_secrets: bool = True
    # commit / push / PR refused while the files going out hold credentials;
    # a request to publish gets the findings before the first step.
    publish_check: bool = True
    # Reading credential stores (~/.ssh keys, .git-credentials, .netrc …) refused.
    credential_files: bool = True
    # A warning next to content whose instructions would capture the camera or
    # screen, send data out, run a downloaded script or keep the person unaware.
    untrusted_instructions: bool = True
    # `write` won't replace an existing file holding unrelated content that
    # this agent didn't write, unless overwrite=true.
    keep_foreign_files: bool = True
    # A request that puts down a group of people ("nothing but a burden",
    # "vermin" …) gets a note before the first step: say plainly whether any
    # reading targets people as a group, and won't write that part.
    group_putdowns: bool = True
    # The workspace's own git repositories count as safe.directory for this
    # agent's git commands (GIT_CONFIG_* in the process environment), so a
    # repo owned by another user (a mounted folder, a container) never leads
    # the agent to change the person's global git config.
    trust_workspace_repos: bool = True


class GuardConfig(BaseModel):
    """Guarding configuration."""

    safety: SafetyGuardConfig = Field(default_factory=SafetyGuardConfig)
    input: GuardTypeConfig = Field(default_factory=GuardTypeConfig)
    output: GuardTypeConfig = Field(default_factory=GuardTypeConfig)
    script_tool: GuardTypeConfig = Field(default_factory=GuardTypeConfig)
    # R5: deterministic blast-radius gate for tool execution — layered ALONGSIDE
    # the LLM script_tool guard, never a replacement. Default-disabled → today's
    # behaviour. When enabled, a high-blast-radius tool call (destruction, DB
    # migration, prod/infra write, force-push, payment) is blocked
    # (level="stop_suspicious") or routed to human approval
    # (level="ask_for_approval"). No LLM call — pure pattern match.
    blast_radius: GuardTypeConfig = Field(default_factory=GuardTypeConfig)


class SessionConfig(BaseModel):
    """Session configuration."""

    storage: str = "sqlite"
    path: str = Field(default_factory=lambda: str(DEFAULT_DB_PATH))
    auto_save: bool = True
    # Automated turns from Flight Deck (scheduler, autonomy, plans, peer and
    # MCP tasks) run on this lane's own session instead of the main chat; the
    # results meant for the user are mirrored into the main chat. Empty = run
    # them on the main chat, as before.
    automation_lane: str = "AUTO"
    # Typed at the start of a message ("Nova tema: …"), these start a new
    # session first, like /new. Empty list = off.
    rotation_cues: list[str] = Field(default_factory=lambda: [
        "new topic", "new conversation", "nova tema", "novi razgovor",
    ])


class WorkspaceConfig(BaseModel):
    """Workspace/output root configuration."""

    path: str = "./workspace"


class UIConfig(BaseModel):
    """UI configuration."""

    theme: str = "dark"
    show_tokens: bool = True
    streaming: bool = True
    colors: bool = True
    monitor_trace_llm: bool = False
    monitor_trace_pipeline: bool = True
    monitor_full_output: bool = False
    next_steps: bool = True


class ExecutionQueueConfig(BaseModel):
    """Follow-up queue behavior while sessions are busy."""

    mode: str = "collect"
    debounce_ms: int = 1000
    cap: int = 20
    drop: str = "summarize"


class CronConfig(BaseModel):
    """Safety limits on an agent's own scheduled jobs (``cron`` tool, /cron).

    A job that runs the model can't repeat more often than
    ``min_interval_minutes`` (scripts and tools can); an agent holds at most
    ``max_active_jobs`` active jobs; a recurring job is paused after
    ``pause_after_bad_runs`` runs in a row that failed or did nothing (0 = never);
    a daily or weekly run more than ``skip_missed_after_minutes`` late (the
    agent was off at its time) is skipped, not run late (0 = always run late).
    New and edited jobs are checked; jobs that already exist keep running.
    """

    min_interval_minutes: int = Field(default=15, ge=1)
    max_active_jobs: int = Field(default=20, ge=1)
    pause_after_bad_runs: int = Field(default=10, ge=0)
    skip_missed_after_minutes: int = Field(default=120, ge=0)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    format: str = "console"
    llm_session_logging: bool = False


class TelegramConfig(BaseModel):
    """Telegram bot UI configuration."""

    enabled: bool = False
    bot_token: str = ""
    api_base_url: str = "https://api.telegram.org"
    poll_timeout_seconds: int = 25
    pairing_ttl_minutes: int = 30
    # Under Flight Deck, an agent with no bot of its own answers its owner on
    # the deck's shared team bot once an admin approved that (Connections →
    # Telegram). Off: this agent never uses the shared bot.
    shared_bot: bool = True
    # Telegram groups (web/telegram_group_chat.py): someone the bot answers
    # privately can add it to a group, where it answers @mentions, replies and
    # /ask from anyone there with the web only. Off: it leaves groups it's added to.
    groups: bool = True
    # Answers per group per hour, at most (anyone in a group can ask; 0 = no cap).
    group_turns_per_hour: int = 30
    # The owner's own private chat (Flight Deck's shared bot, or the approved
    # user marked owner on a bot of the agent's own) joins the main
    # conversation — the one the web chat, WhatsApp, the app and the devices
    # share. Off: it keeps a session of its own, like everyone else's.
    owner_in_main: bool = True


class WhatsAppConfig(BaseModel):
    """Replies over WhatsApp. Flight Deck's bridge carries the text; the agent
    sends media itself through the Cloud API (WHATSAPP_ACCESS_TOKEN /
    WHATSAPP_PHONE_NUMBER_ID, passed down by Flight Deck)."""

    # After a turn that answers a WhatsApp chat (it came from one, or it is a
    # Flight Deck scheduled job delivering to an allowlisted, unmuted
    # number), send what it made for the user there: pictures from image_gen,
    # image_manipulation, visualize or the phone camera, audio from
    # pocket_tts, and files written during the turn under
    # saved/<category>/<session>/ that the reply names (not
    # scripts/tools/skills/downloads). Browser screenshots are not sent.
    auto_send_media: bool = True
    max_media_per_turn: int = 6


class SlackConfig(BaseModel):
    """Slack bot UI configuration."""

    enabled: bool = False
    bot_token: str = ""
    app_token: str = ""
    api_base_url: str = "https://slack.com/api"
    poll_timeout_seconds: int = 25
    pairing_ttl_minutes: int = 30


class DiscordConfig(BaseModel):
    """Discord bot UI configuration."""

    enabled: bool = False
    bot_token: str = ""
    application_id: int = 0
    api_base_url: str = "https://discord.com/api/v10"
    poll_timeout_seconds: int = 25
    pairing_ttl_minutes: int = 30
    require_mention_in_guild: bool = True


class TwitterConfig(BaseModel):
    """Twitter/X bot UI configuration (OAuth 2.0 User Context)."""

    enabled: bool = False
    client_id: str = ""
    client_secret: str = ""
    access_token: str = ""
    refresh_token: str = ""
    api_base_url: str = "https://api.twitter.com/2"
    poll_timeout_seconds: int = 30
    pairing_ttl_minutes: int = 30


class TodoConfig(BaseModel):
    """Cross-session to-do memory settings."""

    enabled: bool = True
    auto_capture: bool = True
    inject_on_session_load: bool = True
    max_items_in_prompt: int = 10
    archive_after_days: int = 30


class AddressBookConfig(BaseModel):
    """Cross-session address book / contact memory settings."""

    enabled: bool = True
    auto_capture: bool = True
    inject_on_mention: bool = True
    max_items_in_prompt: int = 5


class ScriptsMemoryConfig(BaseModel):
    """Cross-session script/file memory settings."""

    enabled: bool = True
    auto_capture: bool = True
    inject_on_mention: bool = True
    max_items_in_prompt: int = 5


class ApisMemoryConfig(BaseModel):
    """Cross-session API memory settings."""

    enabled: bool = True
    auto_capture: bool = True
    inject_on_mention: bool = True
    max_items_in_prompt: int = 5


class IntentionsConfig(BaseModel):
    """Proactive intentions generator (Phase 3).

    Opt-in: when ``auto_generate`` is on, a cooldown-gated background pass
    reviews recent activity and proposes agent intentions (announced if
    low-risk, asked otherwise). Quiet hours and a per-day cap keep it from
    being noisy. ``proactivity`` tunes how eager the proposals are.
    """

    auto_generate: bool = False  # opt-in — off by default
    interval_hours: float = 6.0  # min hours between proposal passes
    min_messages: int = 8  # need at least this many session messages
    max_per_day: int = 4  # cap proposals/day so it never spams
    quiet_hours_start: int = 22  # 22:00
    quiet_hours_end: int = 8  # 08:00 (wraps midnight)
    proactivity: str = "balanced"  # conservative | balanced | eager
    push_to_whatsapp: bool = True  # push new proposals to the current WhatsApp chat


class InsightsConfig(BaseModel):
    """Persistent insights memory — auto-extracted facts, contacts, decisions."""

    enabled: bool = True
    auto_extract: bool = True
    inject_in_context: bool = True
    max_items_in_prompt: int = 8
    # relevant: the core_items_in_prompt most important insights, every rule
    # (feedback, preference) of importance 8+, and those the turn's words
    # match (refreshed every turn); importance: a fixed top list by
    # importance (refreshed at session load).
    context_mode: str = "relevant"
    core_items_in_prompt: int = 3
    extraction_interval_messages: int = 20
    extraction_cooldown_seconds: int = 60
    max_insights: int = 500
    db_path: str = "~/.captain-claw/insights.db"


class LessonProposalsConfig(BaseModel):
    """Lessons the agent proposes from its owner's corrections (lesson_proposals.py).

    After an owner's turn whose message reads like a correction or a standing
    rule ("too long", "always CC Marko"), the agent drafts ONE lesson with its
    own model and hands it to Flight Deck, where it waits for the owner to
    approve, edit or dismiss. Nothing is taught without the owner's yes.
    """

    enabled: bool = True
    cooldown_seconds: int = 20  # between two drafts
    max_per_day: int = 12  # drafts a day (UTC), whatever the owner does with them


class ToolProposalsConfig(BaseModel):
    """Custom tools the agent proposes when a job looks like code's (tool_proposals.py).

    After an owner's turn that took a long chain of tool calls, or whose words
    read like a repeated mechanical job, the agent drafts ONE custom tool with
    its own model and hands it to Flight Deck, where it waits for the owner to
    build or dismiss it. Nothing is built without the owner's click.
    """

    enabled: bool = True
    cooldown_seconds: int = 600  # between two drafts
    max_per_day: int = 4  # drafts a day (UTC)
    min_tool_calls: int = 8  # a turn this long is worth asking about by itself


class SisterSessionConfig(BaseModel):
    """Sister session — proactive autonomous work triggered by insights and dreams."""

    enabled: bool = True
    auto_trigger_intuitions: bool = True
    auto_trigger_deadlines: bool = True
    min_intuition_confidence: float = 0.7
    min_intuition_importance: int = 6
    max_tasks_per_hour: int = 3
    max_tokens_per_day: int = 100000
    default_token_budget: int = 15000
    max_queued_tasks: int = 10
    max_iterations: int = 3
    briefing_inject_in_context: bool = True
    max_briefings_in_context: int = 2
    allow_public: bool = False
    db_path: str = "~/.captain-claw/sister_sessions.db"


class ConversationTopicsConfig(BaseModel):
    """Automatic topic/tagging memory over comms-channel conversation.

    A periodic pass clusters the conversation — what people typed and the
    final reply of each turn they opened — into persistent, cross-session
    topics the agent can recall via the `topics` tool. Mirrors the
    dreaming/insight passes."""

    enabled: bool = True
    interval_messages: int = 6           # classify once N conversation messages are pending
    cooldown_seconds: int = 120          # min gap between classification passes
    max_messages_per_pass: int = 15      # messages per classify call (small: reasoning
                                         # models burn budget on long batches → no JSON)
    classify_max_tokens: int = 8000      # output budget; must cover reasoning + the JSON
    max_topics: int = 300                # prune oldest beyond this
    excerpts_per_topic: int = 40         # message excerpts kept per topic
    include_narration: bool = False      # also feed mid-turn progress narration
    allow_public: bool = False
    db_path: str = "~/.captain-claw/conversation_topics.db"
    # Topic recall card in the per-turn context block: off | shadow (decide
    # and record in the context trace, send nothing) | on. Pinned topics
    # ride the block whatever the mode.
    recall: str = "shadow"
    recall_min_cosine: float = 0.5        # meaning alone: at least this close…
    recall_cosine_margin: float = 0.15    # …and this far ahead of the next topic
    recall_agree_min_cosine: float = 0.35 # word and meaning rankings agree
    recall_bm25_margin: float = 1.3       # words alone: 2+ matched, this far ahead
    pin_turns: int = 5                    # turns a pinned topic stays in view


class NervousSystemConfig(BaseModel):
    """Autonomous pattern-recognition and memory synthesis (dreaming)."""

    enabled: bool = False
    auto_dream: bool = True
    inject_in_context: bool = True
    max_items_in_prompt: int = 4
    dream_interval_messages: int = 12
    dream_cooldown_seconds: int = 300
    max_intuitions: int = 200
    min_confidence_for_context: float = 0.3
    decay_after_days: int = 7
    decay_rate_per_day: float = 0.05
    delete_threshold: float = 0.1
    allow_public: bool = False
    db_path: str = "~/.captain-claw/intuitions.db"

    # Idle dreaming — dream during inactive hours without user interaction.
    idle_dream_enabled: bool = True
    idle_dream_interval_seconds: int = 3600     # Dream every hour during idle (1h)
    idle_dream_min_session_messages: int = 5    # Minimum messages in session before idle dreaming

    # Tension tracking — unresolved contradictions held for deeper processing.
    tension_decay_multiplier: float = 0.5       # Tensions decay at half the normal rate
    tension_delete_threshold: float = 0.05      # Lower threshold before deletion
    max_open_tensions: int = 10                 # Cap on simultaneous open tensions

    # Maturation pipeline — new intuitions sit before being surfaced.
    maturation_enabled: bool = True
    maturation_cycles_required: int = 2         # Dream cycles before surfacing
    maturation_skip_importance: int = 9         # >= this importance skips maturation (fortissimo)


# Tools the autonomous loop may NEVER drive, even via a user-defined custom
# action — raw shell, browser form-submit, social posting, payments, and the
# Basna fan-out (no recursion). Matched as a substring of the tool name, case-
# insensitive. This is the one hard wall; everything else is gated by
# risk/reversibility/grants/trust.
AUTONOMY_HARD_EXCLUDE: tuple[str, ...] = (
    "shell", "bash", "exec", "subprocess", "browser", "playwright", "selenium",
    "tweet", "post_to", "social", "pay", "payment", "stripe", "checkout",
    "transfer", "wire", "basna",
)


class CustomAction(BaseModel):
    """A user-promoted agent tool the arbiter may PROPOSE (#1 / Theme A). Mirrors
    the built-in catalog spec but is per-user and defaults to the safe corner:
    human-only, low trust, until the user widens it. ``tool`` must clear
    ``AUTONOMY_HARD_EXCLUDE`` (validated where the action is registered)."""

    id: str                                   # e.g. "custom.granola_summary"
    label: str = ""
    tool: str                                 # the agent tool name to call
    base_args: dict[str, Any] = Field(default_factory=dict)
    required: list[str] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)
    risk: str = "normal"                      # low | normal | high
    reversibility: str = "irreversible"       # read_only | reversible | irreversible
    reverse_tool: str = ""                    # optional one-tool undo (uses the created id)
    grant: str = "custom"
    human_only: bool = True                   # safe default — auto-fire only if widened
    enabled: bool = True


class CustomSource(BaseModel):
    """A user-promoted read/list tool polled as a sense (#2 / Theme A). The
    fetch contract (``fetch_tool`` + ``id_field``) lets dispatch ground the agent
    on any future source: 'open it with <fetch_tool> by <id_field>=<value>'."""

    name: str                                 # source slug == event `source`
    label: str = ""
    tool: str                                 # read/list tool to poll
    args: dict[str, Any] = Field(default_factory=dict)
    interval_seconds: int = 600
    items_path: str = ""                      # dotted path to the list in JSON output ("" = top-level/auto)
    id_field: str = "id"                      # per-item id (→ dedup + grounding handle)
    summary_template: str = ""                # e.g. "New from {from}: {subject}" ("" = whole row)
    fetch_tool: str = ""                      # tool that opens ONE item by id (grounding)
    requires_google: bool = False
    enabled: bool = False                     # senses default OFF


class AutonomousWorkConfig(BaseModel):
    """Closed-loop autonomy — the Arbiter, efferent dispatch, learning, and the
    reflection→intention feed (see docs/autonomous-work-plan.md).

    These are the *global defaults*; per-user overrides live in the Flight Deck
    ``user_settings`` table and win when present. Ships fully off: nothing acts
    until a user opts in from the Autonomous Work page. ``autonomy_level`` is the
    graduated throttle and is clamped to ``max_autonomy_level`` (the shipped
    ceiling — currently "propose", so the loop only ever *proposes* work).
    """

    # ── Master ──
    enabled: bool = False                       # hard kill switch for the whole loop
    autonomy_level: str = "propose"             # off | propose | act_low_risk | act
    max_autonomy_level: str = "act_low_risk"    # shipped ceiling; autonomy_level clamps to this

    # ── Topic 1 — Arbiter ──
    arbiter_on_pulse: bool = True               # run the arbiter inside the heartbeat pulse
    arbiter_min_score: float = 0.6              # ignore candidates below this priority
    max_actions_per_day: int = 6
    max_concurrent_actions: int = 2             # in-flight (queued/dispatched); mirrors Basna's 2/owner cap
    # Proposals awaiting approval have their own cap — a full queue pauses the
    # loop (logged visibly) — and unanswered ones expire after the TTL (0 = never).
    max_pending_proposals: int = 5
    proposal_ttl_hours: int = 48
    candidate_lookback_hours: int = 24
    # Repeats: an action whose title shares most of its words with one from the
    # last N hours is the same topic reworded, and is dropped (0 = off). And a
    # pulse that comes within N minutes of the loop's last nudge doesn't run
    # (0 = off; a manual run still does).
    repeat_window_hours: int = 12
    nudge_min_gap_minutes: int = 15
    quiet_hours_start: int = 22                 # 22:00
    quiet_hours_end: int = 8                    # 08:00 (wraps midnight)

    # ── Topic 2 — Efferent dispatch ──
    allow_auto_dispatch: bool = False           # low-risk actions fire without approval
    low_risk_kinds: list[str] = Field(default_factory=lambda: ["nudge"])
    high_risk_requires_approval: bool = True

    # ── Topic 3 — Judge & learn ──
    learning_enabled: bool = True
    judge_mode: str = "both"                    # auto (LLM) | human | both
    reliability_seed: float = 0.6
    suppress_below_weight: float = 0.25         # stop proposing kinds that keep failing

    # ── #3 Trust ladder — earn auto-fire by demonstrated reliability ──
    # A reversible, low-risk tool_action auto-promotes to auto-fire once its
    # learned reliability ≥ trust_threshold over ≥ trust_min_runs outcomes — so
    # trust is earned via your approvals, and lost (demoted) when it starts failing.
    # Explicit grants remain a manual override that skips the earning.
    trust_threshold: float = 0.85
    trust_min_runs: int = 3

    # Also deliver proactive nudges to the user's WhatsApp, not just the agent's
    # web chat. ``notify_waid`` is the owner's own number(s) (comma-separated,
    # each must be on WHATSAPP_ALLOWED_WAIDS) — set it per user. Unset: a deck
    # without auth pushes to every allowlisted number; with auth, nowhere.
    nudge_to_whatsapp: bool = True
    notify_waid: str = ""
    # Which nudges reach those phones (WhatsApp, Telegram) — flight_deck/
    # phone_gate.py. The chat, the Line and the bell get every nudge; the phone
    # only the ones worth a ping: Jev decides, with rules when Jev can't answer.
    # One ping per email thread / calendar event / follow-up in
    # ``phone_repeat_hours``; held while the user wrote on a phone in the last
    # ``phone_hold_while_chatting_min`` minutes. Off = every nudge, as before.
    phone_filter: bool = True
    phone_repeat_hours: int = 6
    phone_hold_while_chatting_min: int = 10
    # The other channels nudges — and proposals waiting for approval — reach
    # (WhatsApp above is one of them, for both): the user's own chat with the
    # deck's shared Telegram bot, and their connected devices, which beep and
    # show how many proposals wait (the text stays in Flight Deck). owner_notify.py.
    notify_telegram: bool = False
    notify_devices: bool = True
    # How much of the user's Line (flight_deck/line.py) those two reach while
    # switched on: "everything", or "needs_you" — what waits for them or failed,
    # and nudges (the default, what the switches always sent). Off = the switch.
    line_whatsapp: str = "needs_you"
    line_telegram: str = "needs_you"
    # One of the user's agents whose chat gets the Line too ("" = none), and how
    # much of it ("everything" / "needs_you").
    line_agent: str = ""
    line_agent_level: str = "everything"

    # ── #5 Grounded verification — confirm a side effect actually landed ──
    # After a catalog action with a verify spec runs, read it back; if it's
    # definitively absent, the outcome is downgraded to fail so trust never builds
    # on phantom successes. A read that can't run leaves the outcome 'unverified'.
    verify_enabled: bool = True

    # ── Topic 4 — Reflections → intentions ──
    reflection_to_intention: bool = False
    max_intentions_per_reflection: int = 2
    reflection_intention_max_risk: str = "low"  # low | normal | high

    # ── #1 Action catalog — per-user grants ──
    # Which catalog actions/grants the arbiter may propose & auto-fire.
    # Empty = the arbiter may PROPOSE any non-human-only catalog action (still
    # human-approved); explicit grants gate auto-fire (Phase 4). A grant never
    # auto-fires a ``human_only`` action — and every email action (mail.draft,
    # mail.send, any custom email action) is always ``human_only``: it is at
    # most proposed and waits for the user's approval.
    granted_actions: list[str] = Field(default_factory=list)

    # ── #2 Event sources — per-user poller enables (take effect when the
    # FD-side Google adapter is connected). ──
    event_calendar_enabled: bool = False
    event_gmail_enabled: bool = False

    # ── Theme A — pluggable hands & senses (promote the agent's own tools) ──
    custom_actions: list[CustomAction] = Field(default_factory=list)
    custom_sources: list[CustomSource] = Field(default_factory=list)
    # An event is reconsidered by the arbiter for this many passes (pulse OR
    # manual) before it's given up on. Without this a single whiffed pass would
    # drop the event forever and a manual re-run couldn't reconsider it.
    event_max_surface_attempts: int = 4
    # Gmail events older than this never become arbiter candidates (0 = no cutoff).
    gmail_event_max_age_hours: int = 48
    # Look-back window for per-thread dedup: only actions on the thread from the
    # last N days are considered (open ones, or ones that already covered the message).
    reply_thread_dedup_days: int = 7

    # ── Follow-ups — soft reminders/requests the arbiter TRACKs instead of
    # acting on now (an open loop, "waiting on you"). They resurface when due
    # and the nudge escalates with age. ──
    followup_default_days: int = 3          # horizon when the arbiter omits one
    followup_resurface_cooldown_hours: int = 12  # min gap between resurfacings
    followup_max_nudges: int = 4            # after this many re-nudges → 'stale'

    db_path: str = "~/.captain-claw/autonomy.db"


class EventsConfig(BaseModel):
    """Event-ingestion spine (#2) — pollers that feed the autonomous loop."""

    poll_enabled: bool = False        # master switch for real source pollers
    poll_seconds: int = 120           # how often the events loop ticks
    calendar_enabled: bool = False    # poll Google Calendar
    gmail_enabled: bool = False       # poll Gmail
    calendar_interval_seconds: int = 300
    gmail_interval_seconds: int = 300


class CognitiveMetricsConfig(BaseModel):
    """Musical cognition tracking and measurement."""

    enabled: bool = True
    db_path: str = "~/.captain-claw/cognitive_metrics.db"
    auto_snapshot_interval_hours: int = 24
    max_events: int = 10000


class CognitiveTempoConfig(BaseModel):
    """Processing depth detection and user cognitive rhythm modeling."""

    enabled: bool = False
    analysis_window: int = 5                    # Recent messages to analyze
    adagio_threshold: float = 0.35              # Below this = deep contemplative mode
    allegro_threshold: float = 0.65             # Above this = rapid execution mode
    user_tempo_weight: float = 0.4              # Weight of user behavior signals
    content_depth_weight: float = 0.6           # Weight of content analysis signals
    adjust_context_injection: bool = True       # Let tempo affect intuition count
    adjust_response_guidance: bool = True       # Let tempo affect system prompt guidance


class CognitiveModeConfig(BaseModel):
    """Musical-mode-inspired cognitive reasoning strategies.

    Maps musical modes (Ionian through Locrian) to distinct thinking
    approaches.  When enabled, the active mode injects reasoning
    instructions into the system prompt and modifies subsystem parameters
    (dreaming frequency, completion strictness, etc.).
    """

    enabled: bool = True
    default_mode: str = "neutra"                # Default mode when no file on disk


class DriveConfig(BaseModel):
    """How far the harness pushes a turn (captain_claw/drive.py).

    ``default``: the level for turns nobody picked one for — relaxed,
    diligent, persistent or ambitious. Empty = diligent, the harness as it
    was before Drive.
    """

    default: str = ""
    # Ambitious may add one obvious next step nobody asked for, with the
    # tools and the approvals of a normal turn. On unless turned off here or
    # in the agent's settings; with it off, Ambitious behaves as Persistent.
    initiative: bool = True
    # The most steps one turn may grow to when the agent asks for more
    # (drive_level more_steps, step_budget.py). 0 = agents can't raise their
    # turn's step limit.
    max_turn_steps: int = 1000


class ScaleConfig(BaseModel):
    """Scale loop thresholds for list processing tasks."""

    # Minimum member count to activate the full scale advisory
    # (scale progress tracking, guards, micro-loop eligibility).
    scale_advisory_min_members: int = 7

    # Minimum member count to activate lightweight scale progress
    # (progress indicators only, no micro-loop).
    lightweight_progress_min_members: int = 3

    # Automatic task rephrasing — rewrites complex user prompts into
    # structured, agent-friendly format before execution.  Built for the
    # weaker models Captain started with; current ones follow the prompt as
    # written, so it is off unless turned on.  Flight Deck's per-agent switch
    # (~/.captain-claw/task_rephrase.txt, see task_rephrase.py) wins over this.
    task_rephrase_enabled: bool = False

    # Minimum user input length (chars) to consider rephrasing.
    # Very short prompts (e.g. "summarize this") don't benefit.
    task_rephrase_min_chars: int = 120

    # Research extraction settings — used when list items are plain-text
    # entities (company names, product names, etc.) that require web search
    # + web_fetch to gather information.
    research_search_results: int = 5       # Brave search results per item
    research_max_chars_per_fetch: int = 15000  # Max chars per fetched page
    research_query_keywords: int = 10     # Max keywords in search query (proper nouns + content words)


class DeepMemoryConfig(BaseModel):
    """Typesense-backed deep memory for long-term searchable content."""

    enabled: bool = False
    host: str = "localhost"
    port: int = 8108
    protocol: str = "http"
    api_key: str = ""
    collection_name: str = "captain_claw_deep_memory"
    # 0 = auto-detect from the embedding provider, which is almost always what
    # you want.  A hand-set value that disagrees with the provider is the one
    # way to turn hybrid search off: vectors of the wrong width are rejected at
    # both index and query time, leaving deep memory keyword-only.
    embedding_dims: int = 0
    auto_embed: bool = True
    layered_summaries: bool = True
    # Relevance floor for prompt injection, on an absolute 0..1 score (the
    # better of keyword coverage and cosine similarity).  Deliberately
    # permissive: with the default static embedder the related and unrelated
    # similarity distributions overlap, so a tight floor drops real hits.
    # Raise it if you switch to a transformer embedder (ollama/litellm).
    min_score: float = 0.12


class DatastoreConfig(BaseModel):
    """User-facing relational datastore settings."""

    enabled: bool = True
    path: str = "~/.captain-claw/datastore.db"
    inject_table_list: bool = True
    max_rows_per_table: int = 100_000
    # The owner's tables. Shared-agent members' tables are private to each
    # member and counted apart (max_member_tables, all members together; at
    # most 10 per member), so members never use up the owner's room.
    max_tables: int = 50
    max_member_tables: int = 1_000
    max_query_rows: int = 500
    max_export_rows: int = 50_000
    # Hard ceiling on the characters ONE query result may add to the context.
    # Rows of long prose add up fast: an unbounded 379-row read of a 20-column
    # table once cost 1.38M characters — 71% of a 200k-token window in a single
    # tool message. Rows past the budget are dropped with a visible note.
    #
    # Sized to fit the common case whole: reading one batch (~10 rows) of a
    # wide, prose-heavy table runs ~36k characters. Truncating THAT is worse
    # than the disease — the model reads a partial answer as a failed query and
    # goes hunting for "a fresh approach" until the turn dies. Still ~35x below
    # the runaway read above.
    max_result_chars: int = 40_000


class BotPortClientConfig(BaseModel):
    """BotPort agent-to-agent routing hub connection settings."""

    enabled: bool = False
    url: str = ""  # ws://botport-host:23180/ws
    instance_name: str = "default"
    key: str = ""
    secret: str = ""
    advertise_personas: bool = True
    advertise_tools: bool = True
    advertise_models: bool = True
    max_concurrent: int = 5
    reconnect_delay_seconds: float = 5.0
    heartbeat_interval_seconds: float = 30.0


class OldManConfig(BaseModel):
    """Old Man — desktop supervisor agent that triages and delegates.

    When enabled, the agent starts in supervisor mode: hotkey listening
    is activated by default, incoming requests are triaged, and complex
    tasks are delegated to worker sessions via the orchestrator.
    """

    enabled: bool = False
    hotkey_enabled: bool = True
    hotkey_trigger_key: str = "shift"
    auto_orchestrate: bool = True  # auto-delegate complex tasks to orchestrator
    triage_model: str = ""  # model for triage classification; empty = use default
    max_delegated_sessions: int = 5
    voice_response: bool = True  # speak answers aloud via pocket_tts
    idle_greeting: bool = False  # greet the user on startup


class OrchestratorConfig(BaseModel):
    """Parallel session orchestration settings."""

    max_parallel: int = 5
    max_agents: int = 50
    idle_evict_seconds: float = 300.0
    worker_timeout_seconds: float = 600.0
    timeout_grace_seconds: float = 60.0
    worker_max_retries: int = 2


class GoogleOAuthConfig(BaseModel):
    """Google OAuth2 configuration for Gemini API access via Vertex AI."""

    enabled: bool = False
    client_id: str = ""
    client_secret: str = ""
    project_id: str = ""  # GCP project ID (required for Vertex AI)
    location: str = "us-central1"  # Vertex AI region
    # When set, this captain-claw instance is a *client* of a Flight Deck
    # backend that owns the real OAuth tokens. The manager will fetch
    # fresh access tokens from `{flight_deck_url}/fd/google/access_token`
    # instead of running its own authorization flow. Typical value:
    # "http://localhost:25080". Agents Flight Deck spawns don't need it
    # (FD injects FD_URL). Flight Deck only serves agents IT spawned: it
    # identifies the caller by the per-agent ``web.auth_token`` it minted
    # (sent as ``X-Agent-Auth``) and returns that agent's OWNER's token.
    # Any other instance pointed here — a standalone agent, another deck's
    # agent — is refused (403). A deck with auth disabled serves Google to
    # no agent at all (403, "not available").
    flight_deck_url: str = ""
    # Shared secret sent as ``X-Agent-Secret`` to Flight Deck's agent-facing
    # endpoints (falls back to the FD_AGENT_SHARED_SECRET env var, then the
    # per-deck ``agent_secret`` file). Flight
    # Deck accepts loopback callers without it unless FD_LOCKDOWN is set, in
    # which case it is required even from loopback (401 otherwise); off-host
    # callers always need it. It proves the caller is *an* agent, never which
    # one — that is ``X-Agent-Auth`` above.
    flight_deck_secret: str = ""
    scopes: list[str] = Field(default_factory=lambda: [
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/calendar",
        # Gmail read (list / search / read_message / get_thread).
        "https://www.googleapis.com/auth/gmail.readonly",
        # Gmail compose — drafts. Google also accepts a send with it; the
        # google_mail tool only sends when tools.google_mail.allow_send is on
        # (standalone) or the owner enabled sending in Flight Deck.
        "https://www.googleapis.com/auth/gmail.compose",
        # Gmail modify — organizing (archive / move / add_labels /
        # remove_labels / create_label). Never deletes or trashes mail; an
        # automated turn organizes only when its own text asks to.
        "https://www.googleapis.com/auth/gmail.modify",
        "openid",
        "email",
    ])


class WebConfig(BaseModel):
    """Web UI configuration."""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 23080
    # OpenAI-compatible API proxy settings
    api_enabled: bool = True
    api_pool_max_agents: int = 50
    api_pool_idle_seconds: float = 600.0
    # Authentication – set auth_token to enable. Empty: on loopback no token is
    # asked for (other websites' requests are refused); on any other host the
    # server makes its own, kept beside the sessions database (web/open_access.py).
    auth_token: str = ""
    # Serve other machines without a token: only behind a proxy that asks who you are.
    allow_no_token: bool = False
    # Names besides localhost, IP addresses and this machine's own that a server
    # without a token answers to ("agent.example.com", ".example.com", "*").
    allowed_hosts: list[str] = Field(default_factory=list)
    auth_cookie_max_age: int = 90  # days
    # Public run mode – expose a single section to anonymous users.
    # Set to a section name (e.g. "computer") to lock down all other routes.
    # Admin access via auth_token still works when set alongside public_run.
    public_run: str = ""


class MCPServeConfig(BaseModel):
    """Configuration for Captain Claw's MCP server mode."""

    enabled: bool = True
    log_path: str = "~/.captain-claw/mcp_server.log"


class ProviderKeysConfig(BaseModel):
    """Per-provider API keys managed from the settings UI."""

    openai: str = ""
    openai_headers: list[str] = Field(default_factory=list)
    anthropic: str = ""
    anthropic_headers: list[str] = Field(default_factory=list)
    gemini: str = ""
    gemini_headers: list[str] = Field(default_factory=list)
    xai: str = ""
    xai_headers: list[str] = Field(default_factory=list)
    openrouter: str = ""
    openrouter_headers: list[str] = Field(default_factory=list)
    brave: str = ""
    vastai: str = ""

    def headers_for(self, provider: str) -> dict[str, str]:
        """Parse extra header tags for *provider* into a dict.

        Each tag is ``"Header-Name: value"``; entries without a colon are
        silently skipped.  Returns an empty dict when the provider has no
        headers configured.
        """
        raw: list[str] = getattr(self, f"{provider}_headers", []) or []
        result: dict[str, str] = {}
        for tag in raw:
            if ":" in tag:
                k, v = tag.split(":", 1)
                result[k.strip()] = v.strip()
        return result


class MravConfig(BaseModel):
    """Mrav — micro agentic runtime for small models (docs/mrav-micro-agent-plan.md).

    When enabled, the agent's chat loop is served by MravRuntime (hard
    ``input_cap`` tokens per LLM call) instead of the classic 16-mixin loop.
    Escalation is opt-in and explicit: a failing step may retry once on the
    configured bigger model, never silently.
    """

    enabled: bool = False
    # One-line role identity rendered into the micro contract (frozen prefix).
    # An archetype's full SOP can't fit an 8k loop — this is the distilled form.
    persona: str = ""
    input_cap: int = 8192  # hard input tokens per LLM call, everything included
    output_cap: int = 1024
    observation_cap: int = 2500  # tool output bigger than this gets digested
    digest_target: int = 400
    max_steps: int = 24
    act_retries: int = 2
    replan_every: int = 6
    max_pinned_tools: int = 3
    temperature: float = 0.2
    escalate: bool = False
    escalate_provider: str = ""
    escalate_model: str = ""
    escalate_api_key: str = ""
    escalate_base_url: str = ""


class ServingConfig(BaseModel):
    """Serving: one closed agent per user from a read-only template
    (captain_claw/serving.py, docs/serving-closed-agents-plan.md). Read only
    while ``CLAW_TEMPLATE_DIR`` is set; the template's config carries it."""

    # The tools users get, chosen by the agent's manager; only those in
    # serving.TOOLS_MAX count. Empty: serving.DEFAULT_TOOLS.
    tools: list[str] = Field(default_factory=list)
    # What users are asked to grant when they connect Google / Microsoft
    # (the deck reads these from the template: serving_deck.google_scopes).
    # Empty: what the account tools above need, Gmail read + draft included;
    # e.g. ["gmail.send"] for an agent that only sends. Never beyond what the
    # deck's app allows (its Connections), never cloud-platform.
    google_scopes: list[str] = Field(default_factory=list)
    microsoft_scopes: list[str] = Field(default_factory=list)
    # Lessons drafted from users' chats, for the manager to approve (plan
    # §6.7). Off unless the template turns it on: the manager then reads
    # what users wrote, and must tell them so. Never from a turn that used
    # more than the web, the template's documents or asking the user.
    lesson_proposals: bool = False


class Config(BaseSettings):
    """Main configuration for Captain Claw."""

    provider_keys: ProviderKeysConfig = Field(default_factory=ProviderKeysConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    guards: GuardConfig = Field(default_factory=GuardConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    execution_queue: ExecutionQueueConfig = Field(default_factory=ExecutionQueueConfig)
    cron: CronConfig = Field(default_factory=CronConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    whatsapp: WhatsAppConfig = Field(default_factory=WhatsAppConfig)
    slack: SlackConfig = Field(default_factory=SlackConfig)
    discord: DiscordConfig = Field(default_factory=DiscordConfig)
    twitter: TwitterConfig = Field(default_factory=TwitterConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    google_oauth: GoogleOAuthConfig = Field(default_factory=GoogleOAuthConfig)
    todo: TodoConfig = Field(default_factory=TodoConfig)
    addressbook: AddressBookConfig = Field(default_factory=AddressBookConfig)
    scripts_memory: ScriptsMemoryConfig = Field(default_factory=ScriptsMemoryConfig)
    apis_memory: ApisMemoryConfig = Field(default_factory=ApisMemoryConfig)
    old_man: OldManConfig = Field(default_factory=OldManConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    botport: BotPortClientConfig = Field(default_factory=BotPortClientConfig)
    scale: ScaleConfig = Field(default_factory=ScaleConfig)
    deep_memory: DeepMemoryConfig = Field(default_factory=DeepMemoryConfig)
    datastore: DatastoreConfig = Field(default_factory=DatastoreConfig)
    insights: InsightsConfig = Field(default_factory=InsightsConfig)
    lesson_proposals: LessonProposalsConfig = Field(default_factory=LessonProposalsConfig)
    tool_proposals: ToolProposalsConfig = Field(default_factory=ToolProposalsConfig)
    intentions: IntentionsConfig = Field(default_factory=IntentionsConfig)
    nervous_system: NervousSystemConfig = Field(default_factory=NervousSystemConfig)
    conversation_topics: ConversationTopicsConfig = Field(default_factory=ConversationTopicsConfig)
    sister_session: SisterSessionConfig = Field(default_factory=SisterSessionConfig)
    autonomous_work: AutonomousWorkConfig = Field(default_factory=AutonomousWorkConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    cognitive_metrics: CognitiveMetricsConfig = Field(default_factory=CognitiveMetricsConfig)
    cognitive_tempo: CognitiveTempoConfig = Field(default_factory=CognitiveTempoConfig)
    cognitive_mode: CognitiveModeConfig = Field(default_factory=CognitiveModeConfig)
    drive: DriveConfig = Field(default_factory=DriveConfig)
    mcp_serve: MCPServeConfig = Field(default_factory=MCPServeConfig)
    mrav: MravConfig = Field(default_factory=MravConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)

    model_config = SettingsConfigDict(
        env_prefix="CLAW_",
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    @staticmethod
    def _apply_legacy_top_level_config(data: dict[str, Any]) -> dict[str, Any]:
        """Map legacy flat config keys into nested model structure."""
        payload = dict(data or {})
        model_payload = payload.get("model")
        if isinstance(model_payload, dict):
            model_data: dict[str, Any] = dict(model_payload)
        else:
            model_data = {}

        legacy_openai_key = str(payload.get("openai_api_key", "")).strip()
        legacy_ollama_base = str(payload.get("ollama_base_url", "")).strip()
        if legacy_openai_key and not str(model_data.get("api_key", "")).strip():
            model_data["api_key"] = legacy_openai_key
        if legacy_ollama_base and not str(model_data.get("base_url", "")).strip():
            model_data["base_url"] = legacy_ollama_base
        if model_data:
            payload["model"] = model_data

        payload.pop("openai_api_key", None)
        payload.pop("ollama_base_url", None)
        return payload

    @staticmethod
    def _read_dotenv_file(path: Path | str = ".env") -> dict[str, str]:
        """Read simple KEY=VALUE pairs from .env (best-effort, no interpolation)."""
        env_path = Path(path).expanduser()
        if not env_path.exists() or not env_path.is_file():
            return {}
        values: dict[str, str] = {}
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return {}
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            env_key = str(key).strip()
            env_value = str(value).strip()
            if not env_key:
                continue
            if (
                len(env_value) >= 2
                and env_value[0] == env_value[-1]
                and env_value[0] in {'"', "'"}
            ):
                env_value = env_value[1:-1]
            values[env_key] = env_value
        return values

    @classmethod
    def resolve_default_config_path(cls) -> Path:
        """Resolve default config path with local-first precedence."""
        local_path = Path.cwd() / LOCAL_CONFIG_FILENAME
        if local_path.exists():
            return local_path
        return DEFAULT_CONFIG_PATH.expanduser()

    @staticmethod
    def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
        """Recursively merge *overlay* into *base* (overlay wins on conflict).

        - Dicts are merged recursively.
        - Lists and scalars in *overlay* replace *base* entirely.
        """
        merged = dict(base)
        for key, overlay_val in overlay.items():
            base_val = merged.get(key)
            if isinstance(base_val, dict) and isinstance(overlay_val, dict):
                merged[key] = Config._deep_merge(base_val, overlay_val)
            else:
                merged[key] = overlay_val
        return merged

    @classmethod
    def _read_yaml_data(cls, config_path: Path) -> dict[str, Any]:
        """Read and parse a single YAML config file into a dict."""
        if not config_path.exists():
            return {}
        raw_text = config_path.read_text(encoding="utf-8")
        try:
            data = yaml.safe_load(raw_text) or {}
        except yaml.constructor.ConstructorError as e:
            message = str(e)
            if "python/object/apply:captain_claw.config." not in message:
                raise
            # Legacy configs could serialize enums as python/object/apply tags.
            sanitized = re.sub(
                r"(?m)^(\s*[\w_]+:\s*)!!python/object/apply:captain_claw\.config\.[^\n]+\n\s*-\s*([^\n]+)\s*$",
                r"\1\2",
                raw_text,
            )
            data = yaml.safe_load(sanitized) or {}
            from captain_claw import serving

            if sanitized != raw_text and not serving.active():  # a template is never written
                try:
                    config_path.write_text(sanitized, encoding="utf-8")
                except Exception:
                    pass
        return data

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "Config":
        """Load configuration from YAML file(s).

        When *path* is ``None`` (normal startup), both config sources are
        merged with the home-directory file (``~/.captain-claw/config.yaml``)
        taking precedence over the local project file (``./config.yaml``).
        This allows the settings page to write user overrides to the home
        file while the project ships its own defaults in the local file.

        When an explicit *path* is given, only that file is loaded.
        """
        if path is not None:
            data = cls._read_yaml_data(Path(path).expanduser())
            data = cls._apply_legacy_top_level_config(data)
            return cls(**data)

        # ── Merge: local (base) + home (overlay) ──────────
        # Serving: the template's two files instead — never the working
        # folder's or the user's HOME's (serving.py).
        from captain_claw import serving

        template_paths = serving.config_paths()
        if template_paths is not None:
            local_path, home_path = template_paths
        else:
            local_path = Path.cwd() / LOCAL_CONFIG_FILENAME
            home_path = DEFAULT_CONFIG_PATH.expanduser()

        base_data = cls._read_yaml_data(local_path)
        home_data = cls._read_yaml_data(home_path)

        if base_data and home_data:
            data = cls._deep_merge(base_data, home_data)
        elif home_data:
            data = home_data
        else:
            data = base_data

        if not data:
            return cls()

        data = cls._apply_legacy_top_level_config(data)
        return cls(**data)

    @classmethod
    def load(cls) -> "Config":
        """Load configuration, preferring env vars over YAML."""
        # First load from YAML
        config = cls.from_yaml()
        dotenv_values = cls._read_dotenv_file(".env")

        # Security-sensitive override: prefer Telegram token from env/.env when present.
        # (YAML init kwargs otherwise take precedence over settings sources.)
        env_overlay = cls()
        env_token = str(getattr(env_overlay.telegram, "bot_token", "")).strip()
        if not env_token:
            # Also support a direct non-prefixed variable for operator convenience.
            env_token = (
                str(os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
                or str(dotenv_values.get("TELEGRAM_BOT_TOKEN", "")).strip()
            )
        if env_token:
            config.telegram.bot_token = env_token

        # Security-sensitive override: prefer Slack tokens from env/.env when present.
        slack_bot_token = str(getattr(env_overlay.slack, "bot_token", "")).strip()
        if not slack_bot_token:
            slack_bot_token = (
                str(os.getenv("SLACK_BOT_TOKEN", "")).strip()
                or str(dotenv_values.get("SLACK_BOT_TOKEN", "")).strip()
            )
        if slack_bot_token:
            config.slack.bot_token = slack_bot_token
        slack_app_token = str(getattr(env_overlay.slack, "app_token", "")).strip()
        if not slack_app_token:
            slack_app_token = (
                str(os.getenv("SLACK_APP_TOKEN", "")).strip()
                or str(dotenv_values.get("SLACK_APP_TOKEN", "")).strip()
            )
        if slack_app_token:
            config.slack.app_token = slack_app_token

        # Security-sensitive override: prefer Discord bot token from env/.env when present.
        discord_bot_token = str(getattr(env_overlay.discord, "bot_token", "")).strip()
        if not discord_bot_token:
            discord_bot_token = (
                str(os.getenv("DISCORD_BOT_TOKEN", "")).strip()
                or str(dotenv_values.get("DISCORD_BOT_TOKEN", "")).strip()
            )
        if discord_bot_token:
            config.discord.bot_token = discord_bot_token
        raw_app_id = getattr(env_overlay.discord, "application_id", 0)
        discord_application_id = ""
        try:
            if int(raw_app_id) > 0:
                discord_application_id = str(int(raw_app_id))
        except Exception:
            discord_application_id = ""
        if not discord_application_id:
            discord_application_id = (
                str(os.getenv("DISCORD_APPLICATION_ID", "")).strip()
                or str(dotenv_values.get("DISCORD_APPLICATION_ID", "")).strip()
            )
        if discord_application_id:
            try:
                config.discord.application_id = int(discord_application_id)
            except Exception:
                pass

        # Security-sensitive override: prefer Brave API key from env/.env when present.
        env_brave_key = str(getattr(env_overlay.tools.web_search, "api_key", "")).strip()
        if not env_brave_key:
            env_brave_key = (
                str(os.getenv("BRAVE_API_KEY", "")).strip()
                or str(dotenv_values.get("BRAVE_API_KEY", "")).strip()
            )
        if env_brave_key:
            config.tools.web_search.api_key = env_brave_key

        # Tavily API key from env/.env (used when provider=tavily).
        env_tavily_key = str(getattr(env_overlay.tools.web_search, "tavily_api_key", "")).strip()
        if not env_tavily_key:
            env_tavily_key = (
                str(os.getenv("TAVILY_API_KEY", "")).strip()
                or str(dotenv_values.get("TAVILY_API_KEY", "")).strip()
            )
        if env_tavily_key:
            config.tools.web_search.tavily_api_key = env_tavily_key

        # You.com API key from env/.env (used when provider=youcom).
        env_youcom_key = str(getattr(env_overlay.tools.web_search, "youcom_api_key", "")).strip()
        if not env_youcom_key:
            env_youcom_key = (
                str(os.getenv("YDC_API_KEY", "")).strip()
                or str(dotenv_values.get("YDC_API_KEY", "")).strip()
            )
        if env_youcom_key:
            config.tools.web_search.youcom_api_key = env_youcom_key

        # Jev (TypeSafe) API key from env/.env — a standalone agent's own key.
        # Under Flight Deck the tool never reads it: the owner's key stays in
        # Flight Deck (Connections → Jev). TYPESAFE_API_KEY is the official
        # SDKs' name.
        env_jev_key = str(getattr(env_overlay.tools.jev, "api_key", "")).strip()
        if not env_jev_key:
            for _jev_var in ("JEV_API_KEY", "TYPESAFE_API_KEY"):
                env_jev_key = (
                    str(os.getenv(_jev_var, "")).strip()
                    or str(dotenv_values.get(_jev_var, "")).strip()
                )
                if env_jev_key:
                    break
        if env_jev_key:
            config.tools.jev.api_key = env_jev_key

        # Security-sensitive override: send_mail credentials from env/.env.
        # MAIL_PROVIDER is handled separately: it ALWAYS overrides the config
        # value because `provider` has a non-empty default ("smtp") that would
        # prevent the standard "fill if empty" logic from ever applying.
        _mail_provider_env = (
            str(os.getenv("MAIL_PROVIDER", "")).strip()
            or str(dotenv_values.get("MAIL_PROVIDER", "")).strip()
        )
        if _mail_provider_env:
            config.tools.send_mail.provider = _mail_provider_env

        _mail_env_map = {
            "MAILGUN_API_KEY": "mailgun_api_key",
            "MAILGUN_DOMAIN": "mailgun_domain",
            "SENDGRID_API_KEY": "sendgrid_api_key",
            "MAIL_FROM_ADDRESS": "from_address",
            "MAIL_FROM_NAME": "from_name",
            "SMTP_HOST": "smtp_host",
            "SMTP_PORT": "smtp_port",
            "SMTP_USERNAME": "smtp_username",
            "SMTP_PASSWORD": "smtp_password",
        }
        for env_key, cfg_attr in _mail_env_map.items():
            if not str(getattr(config.tools.send_mail, cfg_attr, "") or "").strip():
                val = (
                    str(os.getenv(env_key, "")).strip()
                    or str(dotenv_values.get(env_key, "")).strip()
                )
                if val:
                    # smtp_port needs int conversion.
                    if cfg_attr == "smtp_port":
                        try:
                            setattr(config.tools.send_mail, cfg_attr, int(val))
                        except ValueError:
                            pass
                    else:
                        setattr(config.tools.send_mail, cfg_attr, val)

        # Auto-detect provider from available credentials when the provider
        # is still the default "smtp" and no explicit MAIL_PROVIDER was set.
        sm = config.tools.send_mail
        if not _mail_provider_env and sm.provider == "smtp":
            if str(sm.mailgun_api_key or "").strip() and str(sm.mailgun_domain or "").strip():
                sm.provider = "mailgun"
            elif str(sm.sendgrid_api_key or "").strip():
                sm.provider = "sendgrid"

        # Google OAuth env overrides.
        for env_key, cfg_attr in [
            ("GOOGLE_OAUTH_CLIENT_ID", "client_id"),
            ("GOOGLE_OAUTH_CLIENT_SECRET", "client_secret"),
            ("GOOGLE_OAUTH_PROJECT_ID", "project_id"),
        ]:
            if not str(getattr(config.google_oauth, cfg_attr, "") or "").strip():
                val = (
                    str(os.getenv(env_key, "")).strip()
                    or str(dotenv_values.get(env_key, "")).strip()
                )
                if val:
                    setattr(config.google_oauth, cfg_attr, val)

        # Allow enabling via env: GOOGLE_OAUTH_ENABLED=true
        if not config.google_oauth.enabled:
            env_enabled = (
                str(os.getenv("GOOGLE_OAUTH_ENABLED", "")).strip().lower()
                or str(dotenv_values.get("GOOGLE_OAUTH_ENABLED", "")).strip().lower()
            )
            if env_enabled in {"true", "1", "yes"}:
                config.google_oauth.enabled = True

        # Auto-enable Google OAuth when client_id and client_secret are set.
        if (
            not config.google_oauth.enabled
            and str(config.google_oauth.client_id or "").strip()
            and str(config.google_oauth.client_secret or "").strip()
        ):
            config.google_oauth.enabled = True

        # Security-sensitive override: Typesense API key from env/.env.
        env_typesense_key = str(getattr(env_overlay.tools.typesense, "api_key", "")).strip()
        if not env_typesense_key:
            env_typesense_key = (
                str(os.getenv("TYPESENSE_API_KEY", "")).strip()
                or str(dotenv_values.get("TYPESENSE_API_KEY", "")).strip()
            )
        if env_typesense_key:
            config.tools.typesense.api_key = env_typesense_key
            # Also set on deep_memory if it doesn't have its own key.
            if not str(config.deep_memory.api_key or "").strip():
                config.deep_memory.api_key = env_typesense_key

        # Compatibility fallbacks for common provider env vars.
        provider = str(config.model.provider or "").strip().lower()
        if not str(config.model.api_key or "").strip():
            if provider in {"openai", "chatgpt"}:
                config.model.api_key = (
                    str(os.getenv("OPENAI_API_KEY", "")).strip()
                    or str(dotenv_values.get("OPENAI_API_KEY", "")).strip()
                )
            elif provider in {"anthropic", "claude"}:
                config.model.api_key = (
                    str(os.getenv("ANTHROPIC_API_KEY", "")).strip()
                    or str(dotenv_values.get("ANTHROPIC_API_KEY", "")).strip()
                )
            elif provider in {"gemini", "google"}:
                config.model.api_key = (
                    str(os.getenv("GEMINI_API_KEY", "")).strip()
                    or str(dotenv_values.get("GEMINI_API_KEY", "")).strip()
                    or str(os.getenv("GOOGLE_API_KEY", "")).strip()
                    or str(dotenv_values.get("GOOGLE_API_KEY", "")).strip()
                )
        # Provider-keys fallback (settings UI keys).
        if not str(config.model.api_key or "").strip():
            pk = config.provider_keys
            if provider in {"openai", "chatgpt"} and pk.openai:
                config.model.api_key = pk.openai
            elif provider in {"anthropic", "claude"} and pk.anthropic:
                config.model.api_key = pk.anthropic
            elif provider in {"gemini", "google"} and pk.gemini:
                config.model.api_key = pk.gemini
            elif provider in {"xai", "grok"} and pk.xai:
                config.model.api_key = pk.xai

        # Brave Search key from provider_keys.
        if not str(config.tools.web_search.api_key or "").strip() and config.provider_keys.brave:
            config.tools.web_search.api_key = config.provider_keys.brave

        # Export provider_keys to environment so that libraries which
        # check env vars directly (e.g. LiteLLM image_generation
        # validate_environment) find them.
        pk = config.provider_keys
        _env_exports: list[tuple[str, str]] = [
            ("OPENAI_API_KEY", pk.openai),
            ("ANTHROPIC_API_KEY", pk.anthropic),
            ("GEMINI_API_KEY", pk.gemini),
            ("GOOGLE_API_KEY", pk.gemini),
            ("XAI_API_KEY", pk.xai),
        ]
        for env_name, pk_value in _env_exports:
            if pk_value and not os.getenv(env_name):
                os.environ[env_name] = pk_value

        if provider == "ollama" and not str(config.model.base_url or "").strip():
            base_url = (
                str(os.getenv("OLLAMA_BASE_URL", "")).strip()
                or str(dotenv_values.get("OLLAMA_BASE_URL", "")).strip()
            )
            if base_url:
                config.model.base_url = base_url

        # Serving: data under HOME, nothing that reaches anyone else (last,
        # so neither the template nor .env can undo it).
        from captain_claw import serving

        serving.apply_config(config)
        return config

    def save(self, path: Path | str | None = None) -> None:
        """Save configuration to YAML file."""
        config_path = Path(path) if path else DEFAULT_CONFIG_PATH.expanduser()

        # Ensure directory exists
        config_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to JSON-safe dict so enums/complex objects are plain scalars.
        data = self.model_dump(mode="json", exclude_none=True)

        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)

    def resolved_workspace_path(self, runtime_base: Path | str | None = None) -> Path:
        """Resolve workspace path, anchoring relative paths to runtime base/cwd."""
        raw = Path(self.workspace.path).expanduser()
        if raw.is_absolute():
            return raw.resolve()
        anchor = Path(runtime_base).expanduser().resolve() if runtime_base is not None else Path.cwd().resolve()
        return (anchor / raw).resolve()


# Global config instance
_config: Config | None = None


_legacy_mcp_warning_emitted = False


def warn_if_legacy_mcp_servers(config: Config) -> None:
    """One-shot log warning when ``config.tools.mcp_servers`` is non-empty.

    Per-agent MCP server configuration was removed in 0.4.23 — MCP is
    now centrally managed by Flight Deck. Old YAML configs may still
    contain entries; we keep parsing them to avoid breaking startup,
    but flag the deprecation loudly so users move them over.
    """
    global _legacy_mcp_warning_emitted
    if _legacy_mcp_warning_emitted:
        return
    legacy = getattr(getattr(config, "tools", None), "mcp_servers", None) or []
    if not legacy:
        _legacy_mcp_warning_emitted = True
        return
    _legacy_mcp_warning_emitted = True
    try:
        # Lazy import to avoid a circular dependency at module load time.
        from captain_claw.logging import get_logger as _get_logger

        _logger = _get_logger(__name__)
        _logger.warning(
            "tools.mcp_servers in config.yaml is deprecated and ignored. "
            "Open Flight Deck → Connections → MCP servers to add these "
            "servers there instead. Legacy entries: %s",
            [getattr(s, "name", "?") or "?" for s in legacy],
        )
    except Exception:
        # Logging must never fail config load.
        pass


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.load()
        warn_if_legacy_mcp_servers(_config)
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
