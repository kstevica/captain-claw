# An agent process without LiteLLM — plan

Draft, 2026-12-09. **Plan only, no code yet.** The owner picks an option (§5) before
anything is built.

**Goal:** an agent process stays under about 200 MB after its first turns, on every OS.
LiteLLM is the largest single piece of an agent's memory. It loads at the first model call
and never leaves.

Other work already cuts the idle process: lazy imports of the desktop-control libraries,
OpenCV and the office libraries, the hotkey listener in one process only, and a lazily
loaded or shared embedding model. This plan is only about the model call.

---

## 1. Measured

**Mac, 2026-12-09.** Python 3.11, LiteLLM 1.83.14 (the version `uv.lock` pins), main at
5fc54238. Each figure is the median of 3 fresh interpreters, each with a throwaway HOME.
A fake local model server answers every call: 150 words streamed, then one tool call,
then usage. Memory is USS (`psutil`'s `memory_full_info().uss`).

**Inside an agent.** The interpreter first imports `captain_claw.web_server`,
`captain_claw.agent` and `captain_claw.llm`: 134 MB. Then:

| What runs | Added memory | Wall time |
|---|---|---|
| `import httpx` (already loaded by the agent) | +0 MB | — |
| `import openai` (OpenAI's SDK) | +10 MB | 0.1 s |
| `import litellm` | +140 MB (1,482 more modules) | 0.7 s |
| Today's provider (`LiteLLMProvider`), OpenAI-compatible server: 3 streamed turns with a tool call, plus `count_tokens` | **+152 MB** | 0.87 s |
| Today's provider, Anthropic: the same | **+143 MB** | 0.85 s |
| A plain httpx client: 3 streamed OpenAI-format calls and 3 streamed Anthropic calls, every SSE event parsed | **+2 MB** | 0.04 s |

**Bare interpreter** (16 MB at start), for scale:

| What runs | Added memory |
|---|---|
| `import httpx` | +11 MB |
| `import openai` | +29 MB |
| `import litellm` | +168 MB |
| LiteLLM, 3 streamed OpenAI-format calls | +180 MB |
| A plain httpx client, 3 OpenAI + 3 Anthropic streamed calls | +16 MB |
| One tiktoken table: `cl100k_base` / `o200k_base` | +48 MB / +92 MB |

**Elsewhere:**

- LiteLLM 1.113 alone is about 232 MB, against about 177 MB for 1.83. Upgrades make it
  worse.
- On Linux, the serving plan's P0 (`docs/serving-closed-agents-plan.md` §4, LiteLLM 1.112)
  measured a plain process at 188 MB idle and 482 MB after its first turn. Its first turn
  also took 3.8 s of CPU, most of it loading LiteLLM and the rest of the model path.
- LiteLLM takes 69 MB on disk, and the `mcp` extra comes with it.

**What this says:**

- **The client itself is cheap; LiteLLM is not.** Talking to both wire formats over httpx
  costs an agent about 2 MB, because the agent already loads httpx.
- **Every wake pays again.** Idle agents sleep (`agent_idle.py`), so a woken agent pays
  LiteLLM's ~0.8 s (more on small ARM boards) before its first reply.
- **Token counting must not load a tiktoken table.** One table alone is 48–92 MB.

---

## 2. Where LiteLLM is used

### 2.1 Every turn: the chat path

| Where | What | Notes |
|---|---|---|
| `llm/__init__.py` `_acompletion_tolerant` | `acompletion` | The one door for every `LiteLLMProvider` call: heal-and-retry on 400s |
| `LiteLLMProvider.complete` | `acompletion`, or sync `completion` in a thread for Gemini | Non-streamed calls: side calls, judges, planners |
| `LiteLLMProvider.complete_streaming` | `acompletion(stream=True)` | Text-only streams |
| `LiteLLMProvider.complete_with_callback` | `acompletion(stream=True, stream_options.include_usage)` | The agent's main turn: text, tool calls, reasoning and usage |
| `LiteLLMProvider.count_tokens` | `token_counter` | Called by `agent_session_mixin._count_tokens` on every message |
| `_teach_litellm_reasoning` | `litellm.register_model` | Gets new Claude models past LiteLLM's own parameter check |
| `_allow_reasoning_effort` | `allowed_openai_params` | Gets `reasoning_effort` past the same check |
| `llm/anthropic_tool_search.py` `install()` | Wraps `AnthropicConfig.extract_response_content` and `ModelResponseIterator.chunk_parser` | Keeps the tool-search result blocks that LiteLLM drops. Depends on LiteLLM's private classes. |
| `web/chat_handler.py` `_generate_task_name` | `acompletion` | A 25-token naming call on chat turns |
| `llm/vision.py` `known_vision_model` | `litellm.supports_vision` | Fallback for a model name the regexes don't know. It runs at agent start (`agent_model_mixin`), so an unknown local model loads LiteLLM before any call. |
| `serving.py` `quiet_litellm` | LiteLLM's logging switches | Keeps a served user's messages out of LiteLLM's log lines |
| `exceptions.py` `retry_after` | `litellm_response_headers` on an error | Reads `retry-after` |

### 2.2 Sometimes, in an agent process

| Where | What |
|---|---|
| `tools/image_ocr.py`, `tools/browser_vision.py`, `web/rest_visualization_style.py` | Sync `completion` with an image, on the agent's model |
| `tools/stt.py` | Sync `completion` with audio, Gemini only |
| `tools/image_gen.py`, `games/llm_image_provider.py` | `image_generation` |
| `semantic_memory.py` `_LiteLLMEmbeddingProvider` | `embedding`, only when memory embeddings are set to `litellm` (the default, `auto`, uses model2vec) |

### 2.3 Outside agent processes

- `flight_deck/app_manifest_authoring.py`: a fallback `litellm.completion`.
- `bench/run_once.py`: `litellm.cost_per_token`.
- `serving_fork.py`: the forking parent imports LiteLLM and reserves itself for forking.
- About 26 Flight Deck files build providers with `create_provider`. So Flight Deck loads
  LiteLLM too, and gets the same saving.

### 2.4 Not LiteLLM today

These providers already talk to their servers directly:

- `OllamaProvider` (native `/api/chat`)
- `ChatGPTResponsesProvider` (Codex Responses API)
- `ClaudeCLIProvider` and `AntigravityCLIProvider` (CLIs)
- `LiteRTProvider` (in-process)
- `BrowserProvider` (deck broker)

Prices are Captain's own (`flight_deck/pricing.py`, `instructions/model_prices.json`), not
LiteLLM's. Errors are sorted by status code and provider text
(`_heal_request_kwargs`, `exceptions.is_busy`), never by LiteLLM's exception types.

### 2.5 Providers and features that go through LiteLLM

`create_provider` sends `openai`, `anthropic`, `gemini`, `xai` and `openrouter` to
`LiteLLMProvider`. DeepSeek and every local server (llama.cpp, vLLM, SGLang, MLX,
LM Studio) run as `openai` with a `base_url`.

| Wire format | Providers | Features in use |
|---|---|---|
| **OpenAI Chat Completions** | OpenAI, OpenAI-compatible local servers, DeepSeek, OpenRouter, xAI | SSE streaming; streamed tool-call deltas by index; `reasoning_content` / `reasoning` deltas; usage on a final chunk with no choices; `tool_choice`; `max_tokens` or `max_completion_tokens`; `reasoning_effort`; `extra_body` fields (`thinking`, `chat_template_kwargs`, `reasoning`); images as data URIs; `extra_headers`; `response_format` |
| **Anthropic Messages** | Anthropic | System split at the cache marker with `cache_control`; history cache breakpoints (at most 4); tool use and tool results; images; `thinking` and `output_config.effort`; native tool search (`server_tool_use` and its result blocks); cache read and write usage |
| **Gemini** | Gemini (Google AI Studio key) | Today through LiteLLM's translation to `generateContent`, sync in a thread; `thinkingConfig`; `modalities: ["text"]`; thought signatures that LiteLLM hides in tool-call ids (`<id>__thought__<signature>`) |

Captain already builds every request in OpenAI's message shape
(`_convert_messages_for_openai_style`). It reads every response through `_obj_get`, so a
plain dict works as well as LiteLLM's objects. The work is in the two translations LiteLLM
does in between: OpenAI shape → Anthropic Messages, and OpenAI shape → Gemini.

---

## 3. The options

### (a) A thin native client for the chat path

A new module, `captain_claw/llm/wire.py`, with one function:
`acompletion(**kwargs)`.

- **It takes the same kwargs Captain builds today:** LiteLLM's call shape (`model` with a
  provider prefix, `api_base`, `api_key`, `extra_body`, `extra_headers`, `timeout`,
  `stream`, `stream_options`).
- **It returns what the code already reads:** an OpenAI-shaped dict, or an async iterator
  of chunk dicts.
- **What stays as it is:** the heal-and-retry logic, the reasoning plans, cache marking and
  the stream collector. Only the transport changes.

Two wire formats over the agent's existing httpx:

1. **OpenAI Chat Completions.** It strips the prefix, merges `extra_body` into the body,
   drops LiteLLM-only keys, posts to `{base}/chat/completions` and relays SSE `data:`
   lines.
2. **Anthropic Messages.** It translates the request and turns the event stream back into
   OpenAI-shaped chunks. Usage is folded exactly as LiteLLM 1.83 does it: `prompt_tokens`
   includes cache reads and writes, which `input_tokens_total` expects.

Gemini goes to its OpenAI-compatible endpoint, with thought signatures carried in the
tool-call id as LiteLLM does it now (phase A4). Until then a Gemini agent falls back to
LiteLLM.

LiteLLM stays installed and is imported lazily, only for what's left: image generation, the
`litellm` embedding mode, uncovered providers, and the fallback switch.

| | |
|---|---|
| **Saves** | About 150 MB per agent from its first call (measured: +2 MB instead of +143–152 MB). On every OS, the desktop app included. About 0.8 s of CPU on each start and wake. Flight Deck saves the same once. |
| **Risk** | **Medium.** Tool calls, streaming and usage can break per provider, in ways LiteLLM now hides (§6). Differential tests against LiteLLM and a per-deck switch back limit it. |
| **Effort** | **Medium.** About 1,000–1,500 lines with tests, in 5 PRs (§4). The 19 test files that mention LiteLLM, most of them patching `litellm.acompletion`, move to the new function: a mechanical change. |

### (b) One model gateway per deck; agents speak only the OpenAI format

The planned inference-pools gateway (a Go process that Flight Deck starts, with an
OpenAI-compatible door) would translate to Anthropic and Gemini. Agents would talk to it
alone.

- **It saves nothing on its own.** An agent that calls the gateway through LiteLLM (`openai/`
  prefix) still loads all of LiteLLM: +168 MB bare. The saving needs a native OpenAI client
  in the agent, which is half of (a).
- **The gateway's own design already rejects this.** Behind an OpenAI door, a Claude model
  loses prompt-cache markers, signed thinking and native tool search. The pools draft
  recommends an Anthropic pass-through door instead, which needs the agent's Anthropic
  wire: the other half of (a).
- **The desktop app gets no gateway** in that draft, so its agents still need a direct
  client.
- **It adds a service on every model call's critical path.** Its pool and routing
  questions are still open.

| | |
|---|---|
| **Saves** | The same as (a), but only once the gateway exists, and never on the desktop app |
| **Risk** | **High.** A new process on the critical path, translation losses for Anthropic and Gemini |
| **Effort** | **Large.** The gateway, plus most of (a) anyway |

### (c) The P9 forked start for every agent on Linux decks

Today the forked start serves only served users (`serving_fork.py`). Here the deck would
start every agent from the preloaded parent: imports done, `gc.freeze()`, fork.

- **What a child shares:** LiteLLM's pages and most of everything else. P0 measured
  482 → 125 MB per user after one turn, and 3.8 → 0.2 s of CPU on the first turn.
- **macOS and Windows:** nothing changes. Fork after the system libraries load crashes on
  macOS, and Windows has no fork. The desktop app and Mac decks keep the full cost.

What it needs beyond P9:

- **A spawn path for regular agents** through the forker: their env, home, port and
  sandbox flags.
- **An audit of import-time paths** for modules outside `ENTRY_MODULES`. Personal agents
  load browser, mail, WhatsApp and desktop tools that serving never loads.
- **A rule for agents that can't fork:** their own Python, Docker or cabins.
- **A parent restart on every code update.** Until then, children run the old code.
- **The parent's fixed cost:** about 430 MB once. It pays off from the second agent.

| | |
|---|---|
| **Saves** | Most of each agent's memory on Linux (≈ ¾ per agent in P0), nothing on macOS or Windows |
| **Risk** | **Medium.** Fork safety (threads, native libraries) for every agent on a deck; one parent that all agent starts depend on |
| **Effort** | **Medium.** P9 exists; the spawn path and the module audit are new |

### Side by side

| | (a) native client | (b) gateway | (c) fork every Linux agent |
|---|---|---|---|
| LiteLLM's ~150 MB per agent, macOS | **gone** | stays until the agent has a native client | stays |
| The same, Linux | **gone** | as above | shared with the parent |
| Rest of the process, Linux | unchanged | unchanged | **mostly shared** |
| Desktop app | **yes** | no | no |
| First call after a start or wake | **−0.8 s** | same as (a), once built | **−3.6 s** (P0) |
| Risk | medium | high | medium |
| Effort | medium | large | medium |
| Depends on | nothing | the gateway and (a) | P9 |

---

## 4. Recommendation: (a) now, (c) later on Linux decks with many agents, (b) when pools come

- **(a) is the only option that meets the goal on every OS.** It is also the base for the
  other two.
  - Its two wire formats are exactly the gateway's two doors (OpenAI door, Anthropic
    pass-through), so (b) later needs no agent changes beyond a `base_url`.
  - A forked parent without LiteLLM is about 150 MB smaller, and so is a child's first turn.
- **(c) is worth doing afterwards** where many agents share one Linux box (a small ARM
  board, a VPS). It saves the rest of the process too.
- **(b) belongs to the inference-pools work.** Built for memory alone, it would cost the
  most and save the least.

### Phases for (a)

Each phase is one PR, behind a switch:

- `CAPTAIN_LLM_CLIENT=native|litellm` in the agent's environment
- a per-deck setting that Flight Deck passes to its agents

Default `litellm` until A2 has run on a test deck; then `native`.

**A1. The seam and the OpenAI wire.**

1. Add `llm/wire.py` `acompletion()`. Point `_acompletion_tolerant`, `LiteLLMProvider`'s
   imports and `_generate_task_name` at it. Prefixes `openai/`, `openrouter/` and `xai/`
   go native. Everything else still calls LiteLLM.
2. Add one shared `httpx.AsyncClient` per process:
   - keep-alive;
   - the TLS context from `http_tls`;
   - proxy settings from the environment;
   - connect timeout 10 s, read timeout = the call's `timeout`.
3. Raise errors that carry `status_code`, `response.headers` and the provider's error
   text, so the heal matchers, `is_busy` and `retry_after` work unchanged.
4. Make `count_tokens` use `len(text) // 4`, as the Ollama, ChatGPT and LiteRT providers
   already do. No tiktoken table. Check the compaction tests.
5. In `vision.known_vision_model`, drop the `litellm.supports_vision` fallback. Use the
   catalog's `vision` flags (`tier_presets.json`, `model_prices.json`) and the regexes.
6. Add a test: after a turn on a covered provider, `"litellm" not in sys.modules`.

**A2. The Anthropic wire.**

1. Translate the request:
   - system blocks with `cache_control`;
   - tool calls → `tool_use`, consecutive tool results → one user turn of `tool_result`
     blocks;
   - images → base64 sources;
   - stored `server_blocks` passed through;
   - `thinking` / `output_config` passed through;
   - `tool_choice` mapped (`required` → `any`, a named function → `tool`).
2. Translate the stream back into OpenAI-shaped chunks:
   - text, `input_json_delta`, `thinking_delta` → `reasoning_content`;
   - `message_delta` stop reasons → `stop` / `tool_calls` / `length`;
   - usage with cache tokens;
   - `event: error` → an error with the provider's text.
3. Read the native tool-search blocks straight from the stream. This removes
   `anthropic_tool_search.install()` and its patch of LiteLLM's private classes.

**A3. Side calls in the agent process.**

- `image_ocr`, `browser_vision` and `rest_visualization_style` call `wire.acompletion`
  (non-streamed, with images).
- STT's Gemini audio call follows in A4.
- `image_gen`, the game image provider and the `litellm` embedding mode stay on LiteLLM,
  imported only when used.

**A4. Gemini.**

1. Use Google's OpenAI-compatible endpoint, and reasoning's existing `gemini-compat`
   transport for thinking levels.
2. Carry the thought signature on tool calls in the call id, the way LiteLLM does now, so
   stored sessions keep working across the switch.
3. Replace the sync-completion-in-a-thread workaround with the normal streamed path.

**A5. LiteLLM becomes optional.**

- `litellm[mcp]` moves to an extra (`captain-claw[litellm]`) for image generation and the
  `litellm` embedding mode.
- `serving_fork.ENTRY_MODULES` drops `litellm`, `openai` and `tiktoken`.
- Code that only works around LiteLLM goes: `_teach_litellm_reasoning`,
  `_allow_reasoning_effort`, `quiet_litellm`, `LITELLM_LOCAL_MODEL_COST_MAP`.
- The desktop wheel shrinks by LiteLLM's ~69 MB and its dependencies.

---

## 5. Decision for the owner

Which option should be built?

1. **(a) native client, phases A1–A5** (recommended)
2. **(c) forked start for every agent on Linux decks** (Linux only)
3. **(b) gateway first** (waits for the inference-pools decisions)
4. **(a), then (c)** right after A2

Smaller questions, with defaults if unanswered:

- **Token counting:** `len // 4` (default, as other providers), or keep an exact count
  for Anthropic and OpenAI at ~48–92 MB?
- **Gemini in A1–A3:** stays on LiteLLM until A4 (default), or goes native in A1 through
  the compatible endpoint?
- **The switch's default** after A2 on a test deck: `native` (default) or opt-in per deck?

---

## 6. Risks and how each is checked

LiteLLM does several things today that nobody wrote down. Each one becomes a fixture.

| Risk | Check |
|---|---|
| **Tool calls assembled differently.** Some servers send the id only on the first chunk, whole arguments in one chunk, or no `index`. | Recorded SSE fixtures from llama.cpp, vLLM, OpenRouter (with its SSE comment lines), DeepSeek (`reasoning_content`), Anthropic (thinking, tool use, tool search, mid-stream error) |
| **Request shape drifts.** LiteLLM merges consecutive same-role messages for Anthropic, drops empty text blocks (Anthropic refuses them), may clean up tool-call ids from another provider after a model switch, and adds `anthropic-beta` headers for some features. | **Differential tests:** a fake server records the HTTP request from LiteLLM 1.83 and from the native client for the same kwargs. The JSON bodies and headers must match (except LiteLLM-only keys), and so must the parsed `LLMResponse`. Cases: plain text, tool loop, images, cache marks, each reasoning plan, forced `tool_choice`, `max_completion_tokens`, `extra_body`, server blocks. |
| **Usage shifts**, so run cost and plan limits shift. Anthropic folds cache tokens into `prompt_tokens`; OpenAI's cached tokens arrive in `prompt_tokens_details`. | Usage cases in the differential tests; `test_stream_usage.py` against the native stream |
| **Error text changes**, so a heal stops firing. The matchers read the provider's text; LiteLLM wraps it but keeps it. | Each heal test (`test_tool_choice_selfheal`, `test_output_budget_selfheal`, `test_reasoning_effort_none`, …) runs on both clients |
| **Hidden retries.** OpenAI's SDK under LiteLLM may retry 429s and 5xx on its own. | Find out what LiteLLM 1.83 does for `openai/` today and keep the same count, or leave retries to Captain's own `is_busy` / `retry_after` handling and say so |
| **Token counts move**, so compaction starts at a slightly different point. | Compaction tests; one long session replayed on both clients |
| **Gemini thought signatures** missing on a tool loop: 400s. | A4 fixtures with signatures; a session started on LiteLLM continued on the native client |
| **Keys go where they shouldn't.** | The native client keeps `_resolve_api_key` and the env-key guard (`set_env_key_guard`, `WITHHELD_KEY`) unchanged: a key from the environment goes only to its own provider. A test per provider. |
| **Logs carry a served user's messages.** | The native client never logs request or response bodies. `test_serving_logs.py` runs on it. |

**Live check before the default flips:** on a test deck with the owner's keys, one
tool-loop turn per provider: Anthropic (cache, thinking, tool search), OpenAI, DeepSeek,
OpenRouter, xAI, a local llama.cpp model. Then the memory probe from §1: a woken agent's
first turn adds under 5 MB.

---

## 7. How the numbers in §1 were measured

- A fake model server (stdlib `http.server`) on localhost streams OpenAI and Anthropic
  SSE: 150 words, one tool call, then usage.
- Each scenario runs in a fresh `python -I` with these environment settings:
  - a new temporary `HOME` and `TMPDIR`;
  - `LITELLM_LOCAL_MODEL_COST_MAP=True`;
  - `OPENBLAS_NUM_THREADS=1`.
- USS is read after `gc.collect()`, before and after the scenario. Each figure is the
  median of 3 runs; the 3 runs' added memory was within 2 MB of each other.
- "Inside an agent" imports `captain_claw.web_server`, `captain_claw.agent` and
  `captain_claw.llm` first. A running agent's idle memory is higher (about 200–275 MB:
  server, sessions, embedding model). The table measures only what the model call adds.
