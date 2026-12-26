# Architecture

[← README](../../README.md) · [All guides](README.md)

Where each part of Captain Claw lives in the code.

A Flight Deck runs each process agent as a process of its own. Two kinds of deck add to that in 0.9.4: an ordinary deck can give an agent a **public page** (`FD_PUBLIC_AGENTS=1`), where visitors with no account chat with the same agent process, each kept to their own conversations, files and memory; a **serving deck** (`FD_SERVING=1`) is a separate deployment that starts one closed process per outside user from a read-only template, sandboxed on Linux, and shows only the Admin console. See [Public agents](public-agents.md) and [docs/serving-closed-agents-plan.md](../serving-closed-agents-plan.md).

| Component | Path |
|---|---|
| Agent (14-mixin composition) | `captain_claw/agent.py` |
| LLM providers | `captain_claw/llm/` |
| 91 tools + registry (tool search: `captain_claw/tool_search.py`) | `captain_claw/tools/` |
| Flight Deck (FastAPI + React) | `captain_claw/flight_deck/` |
| Device bridge (StickS3 / StopWatch / PaperColor / Waveshare, `/device/ws`) + OTA store + backgrounds | `captain_claw/flight_deck/device_bridge.py`, `device_firmware.py`, `device_backgrounds.py` |
| Device firmware (PlatformIO, every device) | `firmware/device/` |
| Kiosk File and Data libraries | `captain_claw/flight_deck/file_library.py`, `data_library.py` |
| Scheduled tasks | `captain_claw/flight_deck/fd_scheduler.py` |
| Admin console | `flight-deck/src/components/console/` |
| Reasoning effort per vendor | `captain_claw/llm/reasoning.py` |
| Payments (opt-in) | `captain_claw/payments/` |
| HUD for smart glasses (`/hud/`) | `flight-deck/src/hud/` |
| Agent links (inbound `/link/ws` + HTTP + webhooks, outbound connector) | `captain_claw/flight_deck/agent_link.py`, `agent_link_http.py`, `agent_link_out.py` |
| WhatsApp Web (linked-device service, supervisor, routes, auto-replies) | `captain_claw/flight_deck/whatsapp_web/`, `whatsapp_web_supervisor.py`, `whatsapp_web_routes.py`, `whatsapp_web_autoreply.py` |
| Owner notifications (WhatsApp, Telegram, devices, the bell) | `captain_claw/flight_deck/owner_notify.py` |
| Memory guard; model relay (one LiteLLM for the deck's agents) | `captain_claw/flight_deck/agent_memory_guard.py`; `llm_relay.py`, `captain_claw/model_relay/` |
| One deck per shared data folder | `captain_claw/flight_deck/deck_claim.py` |
| Idle-agent sleep and pre-wake | `captain_claw/flight_deck/agent_idle.py` |
| Tool-call register (store, routes; agent-side recorder and digest) | `captain_claw/flight_deck/tool_audit_store.py`, `tool_audit_routes.py`; `captain_claw/tool_audit.py`, `tool_audit_digest.py` |
| Onboarding (setup and reading, knowledge browser, lessons, exams, practice) | `captain_claw/flight_deck/agent_preset*.py`, `agent_knowledge.py`, `agent_lessons.py`, `agent_onboarding.py`, `agent_exam.py`, `agent_exam_loop.py`, `agent_exam_progress.py`, `agent_practice.py` |
| Knowledge bases (store, tables, groups, from an agent, from a data room) | `captain_claw/flight_deck/knowledge_bases.py`, `kb_tables.py`, `kb_groups.py`, `kb_from_agent.py`, `kb_from_room.py`; `flight-deck/src/components/library/KnowledgeBases.tsx` |
| Knowledge and lessons on the agent | `captain_claw/tools/knowledge.py`, `captain_claw/lessons.py` |
| Taskboard (sweeps, turn ingest, triage, next steps, threads, hand-over, proof; agent-side turn register) | `captain_claw/flight_deck/taskboard*.py`, `flight-deck/src/components/taskboard/`; `captain_claw/turn_register.py` |
| Confinement on sign-in decks | `captain_claw/deck_confine.py` |
| Your own AI keys | `captain_claw/flight_deck/byok.py` |
| First Mate (store, supervisor loop, runs, events, drafting, trust, checks, Line posts, weekly report, routes) | `captain_claw/flight_deck/first_mate_*.py`, `flight-deck/src/pages/FirstMatePage.tsx`, `flight-deck/src/components/firstMate/`; agent tool `captain_claw/tools/first_mate.py` |
| Bat (store, loop, judge, nested runs, course checks) | `captain_claw/flight_deck/bat_*.py` |
| List funnel (engine, extraction, expert agent, test sets) | `captain_claw/flight_deck/funnel.py`, `funnel_extract.py`, `funnel_expert.py`, `funnel_eval.py` |
| Web searches and pages in the person's Chrome (deck side; agent side; extension) | `captain_claw/flight_deck/browser_search.py`, `browser_fetch.py`; `captain_claw/tools/web_chrome.py`, `web_blocked.py`; `browser-extension/chrome/search.js`, `pages.js`, `lib/settle.js` |
| Recordings in Captain for Chrome | `captain_claw/flight_deck/browser_recordings.py`; `browser-extension/chrome/recorder.js`, `recorder-page.js` |
| Captain for Mac and Captain for Windows (the apps) | `captain-for-mac/` (Swift), `captain-for-windows/` (C#, .NET 10) |
| Captain for Mac and Windows on the deck (pairing, asks and downloads; the `mac` tool's calls, away mode, Turbo, Live view, voice, recordings) | `captain_claw/flight_deck/browser_clip.py`; `mac_hands.py`, `mac_away.py`, `mac_turbo.py`, `mac_stream.py`, `mac_voice.py`, `mac_recordings.py` |
| Working the owner's computer, agent side (the `mac` tool, the count under a reply, app playbooks) | `captain_claw/tools/mac.py`, `captain_claw/mac_ledger.py`, `captain_claw/mac_playbooks.py`; `captain_claw/instructions/mac_playbooks/`, `windows_playbooks/` |
| A2A (other people's agents, the door for your own agents and public agents, the wire format; the `a2a` tool) | `captain_claw/flight_deck/a2a_remotes.py`, `a2a_client.py`, `a2a_door.py`, `a2a_wire.py`, `agent_a2a.py`, `public_agent_a2a.py`; `captain_claw/tools/a2a.py` |
| Agent families | `captain_claw/flight_deck/agent_family.py`, `family_carrier.py` |
| Approvals, secret entry, "Why did this happen?" | `captain_claw/flight_deck/approvals.py`, `approval_routes.py`, `agent_secret.py`, `why.py`; `captain_claw/tools/request_secret.py`, `browser_live.py` |
| Nudges to phones; scheduled-task pause for people away | `captain_claw/flight_deck/phone_gate.py`; `idle_pause.py` |
| Profile researcher | `captain_claw/flight_deck/profile_sources.py`, `profile_research.py`, `profile_routes.py` |
| Pictures in replies | `captain_claw/reply_images.py` |
| HTML to page and PNG (`visualize` tool) | `captain_claw/tools/visualize.py` |
| Word tracked changes (`docx` tool) | `captain_claw/docx_ops.py` |
| Excel on the file's XML, with a formula engine (`xlsx` tool) | `captain_claw/xlsx_ops.py`, `xlsx_formula.py` |
| PowerPoint on the deck's own layouts, with text measured (`pptx` tool) | `captain_claw/pptx_ops.py` |
| Crew (approval, CLIs, logins, tasks, runner, routes, environments, terminal, files, folders, models through the deck) | `captain_claw/flight_deck/crew_*.py`, `flight-deck/src/components/crew/`; agent side `captain_claw/tools/crew.py`, `captain_claw/crew_client.py` |
| Forge agents (plans, app handshake, contract) | `captain_claw/flight_deck/agent_forge.py`, `agent_handshake.py`, `captain_claw/instructions/forge/`, `flight-deck/src/components/forge/` |
| Updating the deck (engine, guard, routes) | `captain_claw/flight_deck/deck_update.py`, `deck_update_guard.py`, `deck_update_routes.py` |
| OneDrive VFS mounts | `captain_claw/onedrive_client.py` |
| Anonymization engine (detectors, the trusted-model lane, Office files, scans, the privacy gate's rules) | `captain_claw/anonymize/` |
| Anonymization on the deck (vaults, routes, trusted model, name pack, files and folders, whole-chat restore, privacy gate; agent-side gate client) | `captain_claw/flight_deck/anonymize_*.py`, `flight-deck/src/components/anonymize/`; `captain_claw/anonymize_gate_client.py`, `captain_claw/tools/anonymize.py` |
| Data rooms (store, intake, job, sweep and leak check, "Same party?", file descriptions, inbox, tasks, export, the `/fd/mcp-rooms` MCP endpoint) | `captain_claw/flight_deck/rooms_*.py`, `flight-deck/src/components/rooms/` |
| Bat (plan, loop, judge, store) | `captain_claw/flight_deck/bat_*.py` |
| Step limit an agent can raise; ceiling on thinking | `captain_claw/step_budget.py`; `captain_claw/llm/thinking_watch.py` |
| Fabrication guard | `captain_claw/fabrication_guard.py` |
| Safety guards (secrets masked, publish check, credential stores, warnings beside untrusted instructions, foreign files kept) | `captain_claw/safety_guard.py` |
| Team up (helpers that are copies of the agent, the board, run history; the `team` tool; the Team panel) | `captain_claw/team_up.py`, `captain_claw/tools/team.py`, `flight-deck/src/components/agents/team/` |
| Keep on course (task anchor, Jev's course check; for Basna and Vatra workers) | `captain_claw/task_course.py`, `jev_course.py`; `captain_claw/flight_deck/run_course.py` |
| Shared agents (shares, Everyone on this deck, members' privacy) | `captain_claw/flight_deck/agent_sharing.py`, `agent_sharing_routes.py` |
| Public agents (codes, the visitor line, the Public console, Owner chat, MCP for other AI agents, visitors' own accounts and Chrome, notifications, scheduled tasks; agent-side visitor tools) | `captain_claw/flight_deck/public_*.py`, `visitor_*.py`, `flight-deck/src/public/` (the visitor's page, `/a/<address>`), `flight-deck/src/components/publicAgents/`; `captain_claw/tools/visitor_memory.py`, `visitor_schedule.py` |
| Creators and Studio (who may publish, caps, terms, the creator's page, what Studio may call) | `captain_claw/flight_deck/creators.py`, `creator_*.py`, `studio_guard.py`, `studio_draft.py`; `flight-deck/src/components/studio/` |
| Sign-up (limits, email confirmation) | `captain_claw/flight_deck/signup.py` |
| Apps for visitors and members (store, builds by Code's pipeline, app check, Entries, the coding-agent skill; the `apps` tool) | `captain_claw/flight_deck/agent_apps.py`, `agent_apps_routes.py`, `agent_app_builds.py`, `app_check.py`, `app_entries.py`, `app_skill.py`; `captain_claw/tools/apps.py` |
| Serving decks (a separate deployment: one process per outside user from a read-only template, sandboxed launcher, forking parent, connect links, lessons, signed releases; agent side) | `captain_claw/flight_deck/serving_*.py`, `xtool_launch.py`; `captain_claw/serving.py` |
| Memory handed back to the system on Linux (`CAPTAIN_MALLOC_TUNE`) | `captain_claw/malloc_tune.py` |
| Lupa research desk (on the Flight Deck API) | `lupa/` |
| DAG orchestrator | `captain_claw/session_orchestrator.py` |
| Semantic memory (vector + BM25) | `captain_claw/semantic_memory.py`, `semantic_vectors.py` |
| Deep memory (Typesense) | `captain_claw/deep_memory.py` |
| Insights (fact extraction) | `captain_claw/insights.py` |
| Nervous system (dreaming) | `captain_claw/nervous_system.py` |
| Cognitive tempo | `captain_claw/cognitive_tempo.py` |
| MCP server | `captain_claw/mcp_serve.py` |
| BotPort client (agent, legacy) | `captain_claw/botport_client.py` |
| BotPort link (Flight Deck ⇄ other decks) | `captain_claw/flight_deck/botport_link.py`, `botport_routes.py` |
| BotPort hub | `botport/botport/` |
| Web UI + REST API (access token: `open_access.py`) | `captain_claw/web/` |
| Prompt templates (~100 files) | `captain_claw/instructions/` |
| Config (Pydantic) | `captain_claw/config.py` |

For every command, tool and config key, see [USAGE.md](../../USAGE.md).
