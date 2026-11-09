#!/usr/bin/env bash
# The tutorial videos' demo deck: a throwaway Flight Deck set up as Northwind
# Advisory's admin would, with Maya Novak (a kiosk user) and her agents, which
# are real Captain agents running on a scripted model (fake_model.py). Seeds
# what the agents already did, then records scenes or stays up. See README.md.
#
#   flight-deck/e2e/tutorial/run.sh                 # deck up and seeded; Ctrl-C stops it
#   SCENES=03 flight-deck/e2e/tutorial/run.sh       # record scenes (comma list), then stop
#   KEEP_RUN=1 flight-deck/e2e/tutorial/run.sh      # the last run's deck again, as it was left
#
# Needs: uv (the repo's env), node 22+, Playwright (PLAYWRIGHT_MODULE), ffmpeg.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
RUN="${TUTORIAL_RUN_DIR:-$HERE/.run}"
FD_PORT=${FD_PORT:-25291}
MODEL_PORT=${MODEL_PORT:-26990}
APIS_PORT=${APIS_PORT:-26991}   # fake_apis.py: Telegram, Jev and Soniox, as the deck sees them
MCP_PORT=${MCP_PORT:-26993}     # demo_mcp.py: the tender portal's MCP server (Chapter 14)
FD="http://127.0.0.1:$FD_PORT"
MODEL_URL="http://127.0.0.1:$MODEL_PORT/v1"
PASSWORD=northwind-demo-2026   # a test fixture of this throwaway deck, nothing else
export BASE="$FD"

PIDS=()
# FD-spawned agents outlive FD, and their command line doesn't name this deck:
# find them by their working folder, which is inside $RUN.
stop_agents() {
  for p in $(pgrep -f captain-claw-web 2>/dev/null); do
    case "$(lsof -a -p "$p" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')" in "$RUN"/*) kill "$p" 2>/dev/null || true;; esac
  done
}
cleanup() {
  stop_agents
  for p in ${PIDS[@]+"${PIDS[@]}"}; do pkill -P "$p" 2>/dev/null || true; kill "$p" 2>/dev/null || true; done
}
trap cleanup EXIT

stop_agents   # a previous run's, if it was killed hard
# A deck that just stopped can still hold its ports for a moment.
for _ in $(seq 1 40); do
  lsof -nP -iTCP:"$FD_PORT" -iTCP:"$MODEL_PORT" -iTCP:"$APIS_PORT" -iTCP:"$MCP_PORT" -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 0.5
done
# KEEP_RUN=1: the last run's deck as it was left (its agents start again with
# it), for scenes that build on state made once, like a read or an exam.
if [ -n "${KEEP_RUN:-}" ] && [ -d "$RUN/fd-data" ]; then KEEP=1; else
  # A published custom tool's versions are read-only (Chapter 25).
  KEEP=; [ -d "$RUN" ] && chmod -R u+w "$RUN"; rm -rf "$RUN"; mkdir -p "$RUN/fd-data"; fi
cd "$REPO"
uv run python "$HERE/fake_model.py" "$MODEL_PORT" "$RUN/model-requests.jsonl" >"$RUN/model.log" 2>&1 & PIDS+=($!)
python3 "$HERE/fake_apis.py" "$APIS_PORT" >"$RUN/apis.log" 2>&1 & PIDS+=($!)
python3 "$HERE/demo_mcp.py" http "$MCP_PORT" >"$RUN/mcp.log" 2>&1 & PIDS+=($!)
# bin/: northwind-handbook-mcp, the stdio MCP server Chapter 14 adds by name.
PATH="$HERE/bin:$PATH" FD_TELEGRAM_API_BASE="http://127.0.0.1:$APIS_PORT" \
FD_JEV_BASE_URL="http://127.0.0.1:$APIS_PORT/jev" SONIOX_API_BASE="http://127.0.0.1:$APIS_PORT/soniox" \
FD_DATA_DIR="$RUN/fd-data" FD_AUTH_ENABLED=true FD_JWT_SECRET=tutorial-only-not-a-secret \
  uv run python -m captain_claw.flight_deck.server --host 127.0.0.1 --port "$FD_PORT" >"$RUN/fd.log" 2>&1 & PIDS+=($!)
for _ in $(seq 1 120); do curl -fsS "$FD/fd/auth/status" >/dev/null 2>&1 && break; sleep 0.5; done

# JSON bodies are built by Python from arguments, never by nesting shell quotes.
body() { python3 -c 'import json,sys; it=iter(sys.argv[1:]); print(json.dumps({k: json.loads(v) if v[:1] in "[{" or v in ("true","false") or v.isdigit() else v for k, v in zip(it, it)}))' "$@"; }
field() { python3 -c 'import json,sys; d=json.load(sys.stdin)
for k in sys.argv[1].split("."): d=d[k]
print(d)' "$1"; }
post() { curl -fsS -X POST "$FD$1" -H 'Content-Type: application/json' -d "$2"; }
login() { post /fd/auth/login "$(body email "$1" password "$PASSWORD")" | field access_token; }

if [ -z "$KEEP" ]; then
# ── The admin's setup ──
# The admin: Lena Park, Northwind's operations lead (lib.cjs PEOPLE.admin).
post /fd/auth/register "$(body email lena@northwind.example.com password "$PASSWORD" display_name 'Lena Park')" >/dev/null
ADMIN=$(login lena@northwind.example.com)
api() { curl -fsS -X "$1" "$FD$2" -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' -d "$3"; }
# Kiosk mode for the users marked for it. The deck keeps its default name,
# "Captain": the videos are about Captain, not Northwind's branding.
api PUT /fd/admin/config '{"kiosk_mode":"selected"}' >/dev/null
# Placeholder OAuth clients: enough for "set up by your admin, press Connect".
# TUTORIAL_GOOGLE_FILE (Chapter 17): a real Google OAuth client's JSON, kept
# outside the repo (a Web application client in Testing, with the demo account
# as a test user and $FD/fd/google/callback as a redirect URI), with the scopes
# the chapter uses. It goes in on stdin, never on a command line.
if [ -n "${TUTORIAL_GOOGLE_FILE:-}" ]; then
  python3 - "$TUTORIAL_GOOGLE_FILE" <<'EOF' | curl -fsS -X POST "$FD/fd/google/config" \
      -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' --data-binary @- >/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
c = d.get("web") or d.get("installed") or d
g = "https://www.googleapis.com/auth/"
print(json.dumps({"client_id": c["client_id"], "client_secret": c["client_secret"], "scopes": [
    "openid", "email", "profile", g + "drive.file", g + "gmail.readonly", g + "gmail.compose",
    g + "gmail.send", g + "gmail.modify", g + "calendar"]}))
EOF
  echo "google client set (from TUTORIAL_GOOGLE_FILE)"
else
  api POST /fd/google/config '{"client_id":"demo.apps.googleusercontent.com","client_secret":"demo-secret"}' >/dev/null
fi
api POST /fd/microsoft/config '{"client_id":"00000000-0000-0000-0000-000000000000","client_secret":"demo-secret","tenant":"common"}' >/dev/null
# The team Telegram bot, written straight to the deck's settings. Its token is a
# placeholder: the deck talks to fake_apis.py, never to Telegram.
python3 - "$RUN/fd-data/flight-deck.db" <<'EOF'
import json, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("INSERT INTO system_settings (key, value, updated_at) VALUES (?, ?, datetime('now'))"
           " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
           ("fd:telegram-shared", json.dumps({"token": "123456:demo", "enabled": True, "auto_approve": True,
                                              "bot_username": "NorthwindTeamBot", "bot_name": "Northwind"})))
db.commit()
EOF

# ── The team's models (only when a real key is given) ──
# TUTORIAL_KEY_FILE: a file holding an Anthropic key, kept outside the repo.
# Published as the team tier set, so what Captain writes itself (Forge plans,
# a new agent from the picker) runs on a real model. Maya's three demo agents
# keep the scripted model. The key goes in on stdin, never on a command line.
if [ -n "${TUTORIAL_KEY_FILE:-}" ]; then
  python3 - "$TUTORIAL_KEY_FILE" <<'EOF' | curl -fsS -X PUT "$FD/fd/admin/shared-tier-sets" \
      -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' --data-binary @- >/dev/null
import json, sys
key = open(sys.argv[1]).read().strip()
tier = lambda model, out: {"provider": "anthropic", "model": model, "api_key": key, "base_url": "",
                           "input_ctx": 200000, "output_ctx": out}
print(json.dumps({"defaultSetId": "northwind", "sets": [{
    "id": "northwind", "name": "Northwind", "forgeTier": "reason", "envVars": [],
    "tiers": {"reason": tier("claude-sonnet-5-5", 16000), "balanced": tier("claude-sonnet-5-5", 16000),
              "fast": tier("claude-haiku-5-5", 8000), "longctx": tier("claude-sonnet-5-5", 16000)}}]}))
EOF
  echo "team tier set published (anthropic)"
fi

# ── Maya and her agents: real agents on the scripted model ──
# NO_MAYA=1 leaves her out: chapter 2 has her join through an invitation.
if [ -z "${NO_MAYA:-}" ]; then
MAYA_ID=$(api POST /fd/admin/users "$(body email maya@northwind.example.com password "$PASSWORD" display_name 'Maya Novak' \
  role user kiosk true must_change_password false)" | field user.id)
# Premium: the free plan stops at 2 agents and 5 new ones an hour, too few for
# re-takes. Its daily allowance (300 messages) still shows the allowance bar.
api PUT "/fd/admin/users/$MAYA_ID" '{"plan":"premium"}' >/dev/null
MAYA=$(login maya@northwind.example.com)
spawn() {  # name, description
  curl -fsS -X POST "$FD/fd/spawn-process" -H "Authorization: Bearer $MAYA" -H 'Content-Type: application/json' \
    -d "$(body name "$1" description "$2" provider openai model demo-model base_url "$MODEL_URL" \
          provider_api_key sk-demo-local max_context 160000)" >/dev/null
}
spawn "Research Assistant" "Market and competitor research"
# Chapter 17 (both files given): the Inbox Assistant runs on the team's real
# model, since it reads the demo account's real calendar and inbox. Made from
# an archetype: only that resolves the team's tier (a bare spawn takes this
# machine's own default model). The seed
# leaves it alone (REAL_INBOX).
if [ -n "${TUTORIAL_GOOGLE_FILE:-}" ] && [ -n "${TUTORIAL_KEY_FILE:-}" ]; then
  export REAL_INBOX=1
  curl -fsS -X POST "$FD/fd/spawn-process" -H "Authorization: Bearer $MAYA" -H 'Content-Type: application/json' \
    -d "$(body name "Inbox Assistant" description "Morning email summaries and reply drafts" archetype inbox-manager)" >/dev/null
else
  spawn "Inbox Assistant" "Morning email summaries and reply drafts"
fi
spawn "Proposal Writer" "Client proposals in the Northwind style"

running() { curl -fsS "$FD/fd/processes" -H "Authorization: Bearer $MAYA" | python3 -c '
import json, sys
ps = json.load(sys.stdin)
ps = ps.get("processes", ps) if isinstance(ps, dict) else ps
print(sum(1 for p in ps if p.get("status") == "running"))'; }
for _ in $(seq 1 120); do [ "$(running)" -ge 3 ] && break; sleep 1; done
echo "agents running: $(running)"

[ -z "${NO_SEED:-}" ] && node "$HERE/seed.cjs"
fi
# ADMIN_SEED=1 (the admin video): Northwind's other members, a month of
# history, invites, waitlist applications (seed_admin.py).
if [ -n "${ADMIN_SEED:-}" ]; then
  uv run python "$HERE/seed_admin.py" "$FD" "$RUN/fd-data/flight-deck.db"
fi
fi   # not KEEP

if [ -n "${SCENES:-}" ]; then
  node "$HERE/record.cjs" "$SCENES"
else
  echo "Demo deck up at $FD (Maya: maya@northwind.example.com). Ctrl-C stops it."
  wait
fi
