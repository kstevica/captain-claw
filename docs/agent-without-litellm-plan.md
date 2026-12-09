# An agent process without LiteLLM — plan

Rev 5, 2026-12-09. **R1, R2 and R4 are built** (§7), with the switch off by default.
R3 is parked (owner, 2026-12-09).

**Goal:** an agent process stays under about 200 MB after its first turns. LiteLLM is the
largest single piece of an agent's memory. It loads at the first model call and never
leaves.

**Decision (owner, 2026-12-09):** one LiteLLM per deck, in a service of its own: the
**model relay**. An agent keeps building its calls exactly as today. A stand-in
`acompletion()` sends each call to the relay, and the relay runs it through LiteLLM and
streams the answer back. No agent imports LiteLLM.

Rev 1 compared three other options. They are kept in §8, with why each was not picked.

Other work already cuts the idle process: lazy imports of the desktop-control libraries,
OpenCV and the office libraries, the hotkey listener in one process only, and a lazily
loaded or shared embedding model. This plan is only about the model call.

---

## 1. Measured

**Mac, 2026-12-09.** Apple M5 Pro, Python 3.11, LiteLLM 1.83.14 (the version `uv.lock`
pins), main at 5fc54238. A fake local model server answers every call: 150 words
streamed, then one tool call, then usage. Memory is USS (`psutil`'s
`memory_full_info().uss`). Each memory figure is the median of 3 fresh interpreters, each
with a throwaway HOME.

### 1.1 Memory

**Inside an agent.** The interpreter first imports `captain_claw.web_server`,
`captain_claw.agent` and `captain_claw.llm`: 134 MB. Then:

| What runs | Added memory | Wall time |
|---|---|---|
| `import httpx` (already loaded by the agent) | +0 MB | — |
| `import litellm` | +140 MB (1,482 more modules) | 0.7 s |
| Today's provider (`LiteLLMProvider`), OpenAI-compatible server: 3 streamed turns with a tool call, plus `count_tokens` | **+152 MB** | 0.87 s |
| Today's provider, Anthropic: the same | **+143 MB** | 0.85 s |
| An httpx client streaming 3 OpenAI-format and 3 Anthropic calls, every SSE event parsed (what the stand-in does) | **+2 MB** | 0.04 s |

**Bare interpreter** (16 MB at start):

| What runs | Added memory |
|---|---|
| `import litellm` | +168 MB |
| LiteLLM, 3 streamed OpenAI-format calls | +180 MB (196 MB in all) |
| One tiktoken table: `cl100k_base` / `o200k_base` | +48 MB / +92 MB |

**Elsewhere:**

- LiteLLM 1.113 alone is about 232 MB, against about 177 MB for 1.83. Upgrades make it
  worse.
- On Linux, the serving plan's P0 (`docs/serving-closed-agents-plan.md` §4, LiteLLM 1.112)
  measured a plain process at 188 MB idle and 482 MB after its first turn. Its first turn
  also took 3.8 s of CPU, most of it loading LiteLLM and the rest of the model path.

### 1.2 CPU per streamed chunk

20 streamed calls in a row, after a warm-up call. Process CPU time divided by the chunks
received:

| Streaming through | CPU per chunk | Chunks per second, one core |
|---|---|---|
| A plain relay: httpx, SSE lines read, nothing parsed | 7 µs | ~145,000 |
| LiteLLM, OpenAI format | 185 µs | ~5,400 |
| LiteLLM, OpenAI format, each chunk also turned into JSON for a client (`model_dump` + `json.dumps`) | 200 µs | ~5,000 |
| LiteLLM, Anthropic | 229 µs | ~4,400 |

**Many at once, in one process.** The fake server sends every chunk immediately, so this
is a burst, the worst case. A ticker measured how late the event loop got to it:

| Streams at once | Chunks | CPU | Event-loop delay, typical / worst |
|---|---|---|---|
| 100 | 15,300 | 3.0 s | 75 ms / 2.7 s |
| 200 | 30,600 | 6.2 s | 1.4 s / 3.0 s |

### 1.3 What this says

- **The client in the agent is cheap; LiteLLM is not.** The agent already loads httpx, so
  the stand-in costs about 2 MB.
- **Every wake pays again today.** Idle agents sleep (`agent_idle.py`), so a woken agent
  pays LiteLLM's ~0.8 s (more on small ARM boards) before its first reply. With the relay,
  LiteLLM is already loaded.
- **The relay's limit is CPU, not the extra hop.** LiteLLM spends about 200 µs per streamed
  chunk. This is not new work: every agent already spends it in its own process. The relay
  only puts it in one place. Async doesn't help, because it is CPU on one thread: a
  saturated worker slows every stream on it.
- **Rough capacity:** 100 agents streaming at the same moment, at about 50 tokens a second
  each, make about 5,000 chunks a second: one core of LiteLLM on this Mac. Small ARM boards
  are several times slower per chunk (an estimate, not measured).
- **Token counting must not load a tiktoken table.** One table alone is 48–92 MB.

---

## 2. Where LiteLLM is used

### 2.1 Every turn: the chat path

| Where | What | With the relay |
|---|---|---|
| `llm/__init__.py` `_acompletion_tolerant` | `acompletion` | Calls the stand-in. The heal-and-retry logic stays in the agent. |
| `LiteLLMProvider.complete` / `complete_streaming` / `complete_with_callback` | `acompletion`; for Gemini, sync `completion` in a thread | The stand-in. Gemini's thread moves into the relay (§3.6). |
| `LiteLLMProvider.count_tokens` | `token_counter`, on every message (`agent_session_mixin._count_tokens`) | `len(text) // 4`, as the Ollama, ChatGPT and LiteRT providers already do |
| `_teach_litellm_reasoning` | `litellm.register_model` | Runs in the relay (§3.6) |
| `_allow_reasoning_effort` | `allowed_openai_params` | Unchanged: a call argument, passed through |
| `llm/anthropic_tool_search.py` `install()` | Wraps LiteLLM's private Anthropic parsers to keep tool-search result blocks | The hook runs in the relay. The kept blocks come back with the answer (§3.6). |
| `web/chat_handler.py` `_generate_task_name` | `acompletion`, a 25-token naming call on chat turns | The stand-in |
| `llm/vision.py` `known_vision_model` | `litellm.supports_vision`, at agent start, for model names the regexes don't know | The catalog's `vision` flags (`tier_presets.json`, `model_prices.json`) |
| `serving.py` `quiet_litellm` | LiteLLM's logging switches | Always on in the relay |
| `exceptions.py` `retry_after` | `litellm_response_headers` on an error | The stand-in's error carries `response.headers` |

### 2.2 Sometimes, in an agent process

| Where | What |
|---|---|
| `tools/image_ocr.py`, `tools/browser_vision.py`, `web/rest_visualization_style.py` | Sync `completion` with an image |
| `tools/stt.py` | Sync `completion` with audio, Gemini only |
| `tools/image_gen.py`, `games/llm_image_provider.py` | `image_generation` |
| `semantic_memory.py` `_LiteLLMEmbeddingProvider` | `embedding`, only when memory embeddings are set to `litellm` (the default, `auto`, uses model2vec) |

### 2.3 Outside agent processes

- About 26 Flight Deck files build providers with `create_provider`, so Flight Deck loads
  LiteLLM too.
- `flight_deck/app_manifest_authoring.py` has a fallback `litellm.completion`.
- `bench/run_once.py` uses `litellm.cost_per_token`.
- `serving_fork.py`: the forking parent imports LiteLLM.

### 2.4 Not LiteLLM, and untouched

These providers already talk to their servers directly:

- `OllamaProvider`
- `ChatGPTResponsesProvider`
- `ClaudeCLIProvider` and `AntigravityCLIProvider`
- `LiteRTProvider`
- `BrowserProvider`

Prices are Captain's own (`flight_deck/pricing.py`, `instructions/model_prices.json`).
Errors are sorted by status code and provider text (`_heal_request_kwargs`,
`exceptions.is_busy`), never by LiteLLM's exception types.

**Providers through LiteLLM:** `openai` (with DeepSeek and every local OpenAI-compatible
server: llama.cpp, vLLM, SGLang, MLX, LM Studio), `anthropic`, `gemini`, `xai`,
`openrouter`. All of them go through the relay, unchanged. The relay runs the same LiteLLM
call with the same arguments, so:

- tool calls, streaming, prompt caching, thinking and usage behave as today;
- so do Gemini's thought signatures, which LiteLLM carries in the tool-call id.

---

## 3. Shape

```
agent process                               model relay (own process, N workers)
─────────────                               ─────────────────────────────────────
builds kwargs as today (heals, reasoning,   POST /v1/acompletion
cache marks)                                  → check the caller and the target
llm/relay_client.acompletion(**kwargs) ──►    → litellm.acompletion(**kwargs)
collector reads dicts  ◄── SSE chunks ───     ← chunk.model_dump() per SSE line
                                                  … then `event: done` with extras
                                            Flight Deck starts it, watches it,
                                            sends it who may call (control token)
```

### 3.1 The relay

- **What it is:** `python -m captain_claw.model_relay`, a small ASGI app on uvicorn. Both
  are already dependencies.
- **How it runs:** in its own process, never inside the Flight Deck server. That server
  already relays every chat socket token by token, so a busy relay there would stall the
  UI, chat and scheduler. It would also make every deck restart cut every model call in
  flight.
- **Who runs it:** Flight Deck starts it, restarts it when it exits and shows its health.
  The PTY daemon (`captain_claw/terminal/daemon.py`) and the serving forker
  (`flight_deck/serving_forker.py`) are the precedents.
- **What it imports:** LiteLLM and nothing of the agent beyond `captain_claw.llm`'s helpers
  it needs (§3.6).
- **Its environment:** it starts with no provider keys, and LiteLLM's price list comes from
  its package (`LITELLM_LOCAL_MODEL_COST_MAP=True`). A call without a key never picks up a
  key from the relay's environment.
- **It never logs request or response bodies.** Only metadata: agent, model, status,
  tokens, time to first token, duration.

### 3.2 Workers

- **One worker is one process with one event loop**, at about 200–230 MB. LiteLLM with
  calls made is 196 MB in a bare interpreter; the web server on top is not yet measured.
- **Each worker has its own port.** Flight Deck assigns each agent a worker when it
  spawns the agent, round-robin, and keeps the assignment. This works the same on macOS,
  Linux and Windows. Shared-port load balancing (`SO_REUSEPORT`) only balances on Linux.
- **Default worker count:** 1, and 2 from about 50 agents. The console lets an admin set
  it. R3's load test replaces this guess with measured numbers per machine type.
- **On a busy worker,** the console shows event-loop delay, streams in flight and chunks
  per second per worker. Flight Deck warns when a worker's delay stays over 250 ms.

### 3.3 The protocol

`POST /v1/acompletion`, JSON. Its body has two parts:

- **The OpenAI Chat Completions request** at the top level: `model`, `messages`, `tools`,
  `tool_choice`, `stream`, `stream_options`, `max_tokens` or `max_completion_tokens`,
  `temperature`, `reasoning_effort`, `response_format`, plus the provider fields LiteLLM
  takes beside them (`thinking`, `output_config`, `thinkingConfig`, `modalities`).
- **A `route` object:** `model` with LiteLLM's provider prefix, `api_base`, `api_key`,
  `extra_body`, `extra_headers`, `timeout`, `allowed_openai_params`.
- **A `relay` object**, optional: the relay's own flags. `sync` runs LiteLLM's sync
  `completion` in a thread (the Gemini path, §3.6).

The relay calls `litellm.acompletion(**body, **route)`. Keeping the route apart from the
OpenAI request lets a later gateway read the same body (§7, R5).

**Not streamed:** the answer is the response's `model_dump()` as JSON.

**Streamed:** SSE, one line per chunk:

1. `data:` with the chunk's `model_dump(exclude_none=True)`, the usage chunk included;
2. then `event: done`, with what the agent needs from the relay's side: the tool-search
   blocks kept for this answer.

The agent's collector already reads both shapes through `_obj_get`, so dicts work
unchanged. `chat_handler._generate_task_name` reads `resp.choices[0].message.content` by
attribute; it moves to `_obj_get`.

**Errors:**

- **Before the first chunk:** the HTTP status is the provider's (400, 401, 429, 529, …).
  The body holds:
  - `message`: LiteLLM's full error text, which includes the provider's own words;
  - `type`: LiteLLM's exception class name;
  - `headers`: `retry-after` and the provider's rate-limit headers.
- **Mid-stream:** an `event: error` with the same fields. The stand-in raises at that
  point of the iteration, as LiteLLM raises today, so the collector keeps the partial
  answer.

The stand-in raises `RelayCallError` with `.status_code`, `.response.headers` and
`str(err)` = `message`. So `_heal_request_kwargs`, `is_busy`, `retry_after` and
`_context_overflow` work unchanged.

**Cancelling:** when the agent stops a turn, the stand-in closes the connection. The
relay then closes the upstream stream, so nobody pays for tokens no one reads.

**Limits:**

- **Request size:** a cap of 64 MB (prompts run 0.2–0.6 MB; images add more).
- **No relay-wide timeout:** the call's own `timeout` applies, so long planning calls
  aren't cut.
- **Backpressure:** an agent that reads slowly makes the relay buffer, up to a cap per
  stream. Past it, the relay ends the stream with an error.

### 3.4 The stand-in in the agent

`captain_claw/llm/relay_client.py`:

- **`acompletion(**kwargs)`:** the same signature `_acompletion_tolerant` calls today.
- **Connection:** one `httpx.AsyncClient` per event loop, with keep-alive, never through
  the host's HTTP proxy (the relay is on 127.0.0.1). Read timeout = the call's `timeout`
  plus a margin.
- **A worker that doesn't answer** (connection refused, e.g. while it restarts): retry for
  up to 30 s with backoff, then raise. The agent's normal model-error handling takes over.
  There is **no** fallback to a local LiteLLM on a relay deck. One relay outage would
  otherwise make every agent load LiteLLM at once: ~150 MB each, 15 GB for 100 agents.
- **No relay configured** (`CAPTAIN_LLM_RELAY_URL` unset): import LiteLLM locally,
  exactly as today. This covers:
  - the standalone CLI;
  - the benchmark runner (`captain-claw-once`);
  - agents on other machines (agent links, remote boards);
  - any deck with the relay switched off.

`llm/__init__.py` gets one function, `_completion_entry()`, that returns the stand-in or
LiteLLM's `acompletion`. Every caller in §2.1 uses it.

### 3.5 Who may call, and what

Built in R2 (§7):

- **Only this deck's agents may call.** Each call carries the agent's `X-Agent-Auth`
  (its own web token) and, when it has one, `X-Agent-Secret`
  (`fd_client.flight_deck_headers()`). The relay checks them against a snapshot Flight
  Deck sends it: the SHA-256 of each agent's web token → slug and owner, and the hash of
  the deck's agent secret. This is the same rule as `flight_deck/agent_identity.py`. A
  browser request is refused. An agent without a web token keeps its own LiteLLM.
- **A served user's process calls only its template's models.** Its sandbox lets it reach
  the relay's port, so the relay holds it to the (provider, endpoint) pairs of its
  template's models, the way the sandbox holds it to their ports. The pairs are spelled as
  `flight_deck/endpoints.endpoint_of` spells them, so `localhost` and `127.0.0.1`, or a
  provider's own URL and none, are the same place. They are worked out at the process's
  start, from the same model and environment as its sandbox, and kept in its registry
  entry. Any other endpoint is refused, LiteLLM's local defaults included.
- **A process agent on the deck's own host may call any endpoint.** It can reach any
  endpoint itself, so a list would add nothing. It would also have to follow every route
  an agent picks at run time: model switches, escalation, overrides and tier sets.
- **The snapshot comes only from Flight Deck.** It is sent to `PUT /control/snapshot` with
  a control token, which Flight Deck makes in a 0600 file in its data folder and passes to
  the relay by path. Agents never get it, and the agents' token can't send a snapshot.
  This works the same on every platform, with no second listener.
  - The snapshot lives only in memory. A relay without one answers 503 `RelayNotReady`,
    and the stand-in waits, as it waits for a relay that isn't answering (30 s).
  - Its version is a hash of its content, which `/health` reports. Flight Deck sends a
    changed snapshot at each watch (10 s), and at once when an agent starts.
- **Keys stay where they are for now.** An agent sends its own key, as it sends it to the
  provider today. Moving keys out of agents into the relay is R5, with the inference
  pools.
- **Serving decks:** a served user's sandbox (`serving_deck.sandbox_flags`, `--connect`)
  gets the relay's port. The model servers' ports stay: since R4 the LiteLLM tools (OCR,
  speech, …) go through the relay, but Ollama and the other providers that don't use
  LiteLLM still call the model servers directly.
- **Where a call goes is where LiteLLM sends it.** LiteLLM's `completion` takes
  `base_url` over `api_base`, so the check does too. Its embedding and image calls take
  only `api_base`, so the relay takes `base_url` out of them before the check (R4).

### 3.6 What moves into the relay

- **Registering new Claude models.** The relay runs `_teach_litellm_reasoning` for
  Anthropic calls that carry `thinking` or `output_config`. The agent stops calling it.
- **Anthropic tool search.**
  - The relay installs `anthropic_tool_search.install()`.
  - The blocks kept for an answer go back in `event: done`, or in the JSON for a call that
    isn't streamed.
  - The stand-in hands them to `anthropic_tool_search._keep`, so `split_tool_calls` finds
    them in the agent as today.
- **Gemini's sync call in a thread.** It runs in the relay, on a bounded thread pool of
  its own. R2 first checks whether 1.83's `acompletion` now gives whole answers for
  Gemini; if it does, the workaround goes.
- **Quiet logging.** `quiet_litellm` and its switches are always on in the relay.

### 3.7 Restarts

- **A Flight Deck restart doesn't touch the relay.** It keeps serving with its last
  snapshot. Agents spawned after the restart get their snapshot entry when Flight Deck is
  back.
- **A relay update** (new code or a new LiteLLM), per worker:
  1. the old worker stops listening;
  2. the new one binds the same port (`SO_REUSEADDR`);
  3. the old one finishes its streams in flight, up to 10 minutes, then exits.
  The gap is milliseconds, and the stand-in's connect retry covers it.
- **A worker that crashes** is restarted by Flight Deck. Its streams in flight end with an
  error, and the agent's own retry takes over.

### 3.8 Flight Deck's own calls

Flight Deck builds providers in about 26 places (Basna, Code, Dubina, beings, council,
anonymize, …). They go through the relay too (R4), so the Flight Deck process drops
LiteLLM as well: about 150 MB once.

### 3.9 Desktop app

The desktop app runs Flight Deck and its agents on one machine, so it gets the relay with
1 worker.

- **With one agent,** the total is about 50 MB more than today: relay ~200 MB plus the
  agent's +2 MB, against the agent's +150 MB today. Each process is still under the goal.
- **From two agents on,** the total is lower.

---

## 4. Expected result

| | Today | With the relay |
|---|---|---|
| An agent's first model call | +143–152 MB, ~0.85 s CPU | +2 MB, ~0.04 s |
| An agent woken from sleep, first reply | pays LiteLLM's load again | no load |
| 100 agents on one deck, after their first turns | ~15 GB of LiteLLM (100 × ~150 MB) | 1–2 workers, ~200–460 MB |
| Flight Deck process | +~150 MB of LiteLLM | none, after R4 |
| CPU per streamed chunk | ~200 µs, in each agent | ~200 µs in the relay + ~7 µs in the agent |
| Tool calls, streaming, usage, caching | LiteLLM | the same LiteLLM, same arguments |

---

## 5. Risks and how each is checked

| Risk | Check |
|---|---|
| **A worker saturates** and every stream on it slows. | Per-worker delay and chunks per second in the console, a warning past 250 ms. R3 load test at real token rates (fake servers sending 30–80 tokens a second) with 100, 300 and 500 agents, on this Mac and on a small ARM board. Worker defaults set from it. |
| **The relay is down** and every agent's call fails. | Flight Deck restarts it. The stand-in retries for 30 s. The agent's normal model-error handling covers the rest. A test: kill a worker mid-turn, check that the turn continues after the restart. |
| **Something is lost in the round trip.** LiteLLM objects become JSON and then dicts: reasoning fields, `thinking_blocks`, provider-specific fields, ids carrying Gemini signatures, usage with cache tokens. | **Differential tests:** the same fake-server fixtures through direct LiteLLM and through the relay must give the same parsed `LLMResponse`: content, tool calls, reasoning, finish reason, usage, server blocks. Cases: text, tool loop, images, cache marks, each reasoning plan, forced `tool_choice`, `max_completion_tokens`, `extra_body`, tool search, a mid-stream error. |
| **A heal stops firing** because error text or status changed on the way. | Every heal test (`test_tool_choice_selfheal`, `test_output_budget_selfheal`, `test_reasoning_effort_none`, `test_llm_reasoning_fallback`, …) also runs with an in-process relay in front of the patched LiteLLM. |
| **Token counts move**, so compaction starts at a slightly different point. | Compaction tests; one long session replayed with both counts |
| **Stopping a turn** keeps the upstream call running. | A test: close the stand-in mid-stream; the fake server sees the connection closed |
| **A caller or target that shouldn't be served.** | Tests for each rule in §3.5: no headers, another deck's token, a browser request, an `api_base` outside the snapshot |
| **Logs carry a served user's messages.** | `test_serving_logs.py` runs against the relay; the relay logs no bodies |
| **Memory isn't what §4 promises.** | The §1 probe as a test: with a relay configured, after a turn, `"litellm" not in sys.modules`, and USS grows under 5 MB |

**Live check before the default flips:** on a test deck with the owner's keys, one
tool-loop turn per provider: Anthropic (cache, thinking, tool search), OpenAI, DeepSeek,
OpenRouter, xAI, Gemini, a local llama.cpp model.

---

## 6. The owner's answers (2026-12-09)

1. **Token counting:** `len // 4` in the agent, as the other providers do.
2. **Desktop app:** the relay always runs there once the switch is on, from the first
   agent.
3. **Switch default:** on for every deck after R2 has run on a test deck for a week. Until
   then it is off, and a deck turns it on in its admin settings or with `FD_LLM_RELAY=1`.
4. **Keys out of agents (R5):** with the inference pools.

---

## 7. Phases

Each phase is one PR. The switch is a per-deck setting, `llm_relay: off | on`; Flight Deck
passes `CAPTAIN_LLM_RELAY_URL` to the agents it spawns. Default `off` until R2 has run on
a test deck.

**R1. The relay and the stand-in, chat path.**

- `captain_claw/model_relay/` with one worker, the protocol in §3.3, errors and cancelling.
- `llm/relay_client.py` and `_completion_entry()`. `_acompletion_tolerant`,
  `LiteLLMProvider` and `_generate_task_name` use them.
- `count_tokens` becomes `len // 4`. Vision drops `litellm.supports_vision`.
- Flight Deck starts and watches the relay, and passes the URL and headers to the agents
  it spawns.
- Tests: the differential fixtures, the heal tests through an in-process relay, and the
  memory test.

*Built in R1*, also:

- From R2: the tool-search blocks and model registration run in the relay (§3.6), and
  so does Gemini's sync call; a stream that breaks after it started ends with
  `event: error`, raised in the agent where it broke.
- The switch is the admin setting `llm_relay_enabled`; `FD_LLM_RELAY=1` or `0` decides
  for the deck instead. Turned off, it applies to agents as they start, and the relay
  keeps running while an agent started with it is alive.
- The relay outlives a Flight Deck restart, as the agents do. A Flight Deck that starts
  finds it again (state file and `/health`), and replaces one from older code on the
  same port with the same token.
- Vision reads `supports_vision` from the model map file LiteLLM ships, without
  importing it. The catalog's flags replace that in R4, when agents stop installing
  LiteLLM.
- Not yet: Docker agents and a serving deck's users' processes call LiteLLM themselves
  (the relay listens on 127.0.0.1, and the serving sandbox needs its port first: R2).

**R2. Everything else the chat path needs.**

- Tool-search blocks and model registration in the relay (§3.6), and Gemini.
- Mid-stream errors and backpressure.
- The access snapshot (§3.5).
- The serving sandbox's connect port.
- Then a week on a test deck, and the default flips to `on`.

*Built in R2*:

- **Who may call, and where** (§3.5). The relay checks each call against Flight Deck's
  snapshot. The snapshot is sent with a control token rather than over a local socket,
  for the reasons in §3.5. An agent the relay doesn't know yet waits, as for a relay
  that isn't answering.
- **The agent's endpoint settings go with its call.** In the agent's own process,
  LiteLLM read `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` and their kin when a call named
  no endpoint. The relay's environment has none of them, so the stand-in now sends the
  agent's value with the call. It uses the same names in the same order as LiteLLM, and
  a test keeps that list equal to Flight Deck's.
- **Backpressure.** A task of its own reads each stream from the provider. Past 32 MB
  the agent hasn't read, the relay closes the provider's stream and ends the answer with
  `RelayBackpressure`. A stopped turn closes the provider's stream.
- **Serving decks run the relay.** Their users' processes get its address, and their
  sandbox gets its port.
- **Restarts.**
  - A relay that ends is started again on its port, so agents already running find it.
    The connections it closed itself wait out TIME_WAIT there, so the port probe binds
    with `SO_REUSEADDR` (not on Windows), as the relay's server does.
  - The relay mark in a registry entry, and a served process's endpoints, now survive
    the start paths' read-merge-save, which used to keep only the pid.
- **Tests:**
  - Each refusal: no identity, another agent, another deck's secret, no snapshot yet, a
    browser, the agents' token on the control route, an endpoint outside a served
    process's list.
  - A stopped turn closes the provider's stream, and an unread stream is ended at the cap.
  - The relay's log holds no words of a call, in-process and in a real relay process.
  - An agent process grows under 5 MB over 240 calls (measured: 0.25 MB).
  - A relay killed with agents connected comes back on its port with its snapshot.
- **End to end on a throwaway deck,** with a fake model server:
  - a spawned agent's turn went through the relay, named by the snapshot;
  - each refusal held against the real relay;
  - after the relay was killed, Flight Deck started it again on its port within 11 s, and
    the agent's waiting call went through.
- **Not yet:**
  - The Gemini whole-answer check needs a real key, so it is part of the live check in §5.
  - Docker agents still call LiteLLM themselves, because the relay listens on 127.0.0.1.

**R3. Workers and load.**

- N workers with Flight Deck's assignment and the update drain (§3.2, §3.7).
- Health in the console.
- The load test on this Mac and a small ARM board, then worker defaults set from it.

**R4. Side calls and Flight Deck's own calls.**

- The relay adds `/v1/completion` (sync callers), `/v1/image_generation` and
  `/v1/embedding`, the same way.
- `image_ocr`, `browser_vision`, `rest_visualization_style`, STT, `image_gen`, the game
  image provider and the `litellm` embedding mode use them.
- Flight Deck's `create_provider` users go through the relay.
- `serving_fork.ENTRY_MODULES` drops `litellm`, `openai` and `tiktoken`.
- Agents no longer need LiteLLM installed: `litellm[mcp]` moves to the relay's extra.
  The desktop app still ships it, for its relay.

*Built in R4*:

- **The relay runs LiteLLM's other calls.**
  - `POST /v1/image_generation` and `POST /v1/embedding` take the same body and checks as
    `/v1/acompletion`: the token, the snapshot, where the call goes.
  - A sync `completion` (a picture or audio read) is `/v1/acompletion` with
    `relay.sync`, as Gemini's call already was. No new route was needed for it.
  - Each runs LiteLLM's sync function on a thread pool of the relay's own. The pool now
    belongs to the app, so one app that ends no longer stops another's.
- **One switch for the call sites.** `llm/model_calls.py` has `completion`,
  `image_generation` and `embedding`. They use the relay when the process has one, else
  LiteLLM in the process as before. Through the relay, an answer is a dict that also
  reads like LiteLLM's objects (`response.choices[0].message.content`), so the callers'
  `getattr` code is unchanged.
  - The callers: `image_ocr`, `browser_vision`, the visualization style read, Gemini
    speech-to-text, `image_gen`, the game image provider, the `litellm` embedding mode
    and the legacy manifest authoring fallback.
  - The game image provider no longer puts its key in the environment when it uses the
    relay. The relay's environment is shared by every agent, and its LiteLLM takes the
    key from the call.
  - The `litellm` embedding mode now sends its endpoint as `api_base`. LiteLLM's
    embedding doesn't take `base_url`, so a configured endpoint used to be skipped.
- **Flight Deck's own calls** go through the relay while the switch is on.
  - Flight Deck lists itself in the snapshot under a caller token made for each run.
  - It hands that token to its own stand-in in code (`relay_client.use`), never through
    its environment, which its children inherit.
  - With the switch off, or when the relay can't start, Flight Deck uses LiteLLM in its
    own process again. While the relay restarts, its calls wait, as agents' calls do.
  - Measured on a throwaway deck, after three of Flight Deck's own calls (macOS
    `footprint`, since another process's USS isn't readable there): 410 MB with the
    switch off, up from 263 MB before the calls, with LiteLLM's native libraries mapped.
    With the switch on: 266 MB, and none of them mapped.
- **A serving deck's forking parent** leaves out `litellm`, `openai` and `tiktoken` while
  the deck runs the relay (`CAPTAIN_SERVING_FORK_RELAY=1` in the parent's environment).
  Measured on this Mac with a throwaway HOME: the parent's USS went from 227.6 MB to
  98.5 MB, and its module count from 2,753 to 1,285.
- **An agent works with no LiteLLM installed.** A test runs an agent process in which
  Python can't find `litellm`, `openai` or `tiktoken`. Its chat calls, streamed calls,
  token counts, picture read, image, embeddings and speech-to-text all come back through
  the relay.
- **Tests:**
  - Each side call goes through an in-process relay, with LiteLLM's own response types.
  - A provider's refusal reaches the tool with its status.
  - An embedding works from sync code and from a thread that runs an event loop.
  - A served process's side calls are held to its endpoints, and a `base_url` can't get
    one past.
  - Flight Deck's own call goes through under its token, and through a real relay
    process.
  - The fork parent's module list follows the relay.
- **End to end on a throwaway deck,** with a fake model server:
  - Flight Deck's own call (an archetype draft) went through the relay, named
    `flight-deck`;
  - a picture read, an image and embeddings went through from a process without
    LiteLLM, as a spawned agent;
  - a caller the snapshot didn't list was refused;
  - a spawned agent's turn went through the relay;
  - the relay's log held no key or words of a call.
- **Not yet, and why:**
  - **`litellm[mcp]` stays a dependency of agents.** The switch is still off by default
    (owner decision #3, §6), so agents on a default deck still run LiteLLM themselves.
    It moves to the relay's extra after the default flips. `mcp` must then stay a direct
    dependency.
  - **The spawn path must wait for the relay before the packaging change.** An agent
    spawned in the second or two before Flight Deck's relay is up gets no relay address
    and keeps its own LiteLLM. Flight Deck's own start brings the relay up before it
    starts agents again; a spawn request made during those seconds does not wait. With
    LiteLLM no longer installed for agents, such a spawn has to wait for the relay.
  - **Vision for models outside the name list** still reads LiteLLM's model map file.
    The catalog's flags replace it with the packaging change. Without that file, such a
    model counts as not seeing images until its switch is set.

**R5. Later, with the inference pools.**

- Keys stay in the relay or gateway, and agents send a key reference.
- The relay becomes, or sits behind, the pools gateway. Its body is already an OpenAI
  request plus a route.
- If the relay's CPU becomes the limit, a native client for the OpenAI and Anthropic
  formats replaces LiteLLM inside the relay, for the formats it covers. That would cost
  about 7 µs per chunk instead of ~200 µs. Agents don't change.

---

## 8. Options not picked (rev 1)

- **(a) A native client in each agent** (OpenAI and Anthropic formats over httpx, no
  hop).
  - It has the lowest CPU and needs no service.
  - But it re-implements LiteLLM's translation in every agent, so tool calls, streaming
    and usage could break per provider.
  - Kept as R5's option inside the relay, where only one process would carry that risk.
- **(b) The inference-pools gateway first.** It saves nothing until agents stop importing
  LiteLLM, and its design is still open. The relay comes first and can become the
  gateway's first form (R5).
- **(c) The forked start (P9) for every agent on Linux decks.** It shares most of each
  process on Linux and does nothing on macOS or Windows. It still fits with the relay:
  the forked parent no longer needs LiteLLM. Worth doing later where many agents share one
  Linux machine.

---

## 9. How the numbers in §1 were measured

- A fake model server (stdlib `http.server`) on localhost streams OpenAI and Anthropic
  SSE: 150 words, one tool call, then usage.
- **Memory:** each scenario runs in a fresh `python -I` with these settings:
  - a new temporary `HOME` and `TMPDIR`;
  - `LITELLM_LOCAL_MODEL_COST_MAP=True`;
  - `OPENBLAS_NUM_THREADS=1`.
  USS is read after `gc.collect()`, before and after the scenario. Each figure is the
  median of 3 runs, which were within 2 MB of each other.
- **"Inside an agent"** imports `captain_claw.web_server`, `captain_claw.agent` and
  `captain_claw.llm` first. A running agent's idle memory is higher (about 200–275 MB:
  server, sessions, embedding model). The tables measure only what the model call adds.
- **CPU per chunk** is `time.process_time()` over 20 sequential streamed calls after one
  warm-up call. The concurrency rows run 100 or 200 calls with `asyncio.gather` while a
  10 ms ticker records how late it wakes.
