#!/usr/bin/env bash
# partner.sh: a BotPort hub and a second Flight Deck for the admin video's
# bonus B1 (connecting decks). Run it beside run.sh (the Northwind deck); Ctrl-C
# stops both.
#
#   - the hub (botport/, this repository's own) at ws://botport.northwind.localhost:23181/ws,
#     auth on, with two decks added the way its dashboard adds them:
#     "northwind" and "lindqvist";
#   - Lindqvist Logistics' deck on :25292 (Northwind's client): one admin,
#     one agent on the scripted model (Route Planner), connected to the hub
#     and exposing it;
#   - Northwind's join code in .run/botport/northwind.join, for the take to paste.
#
# Everything lives under .run/ (the hub's database, the partner deck's data),
# and the passwords and the hub's admin token are this throwaway setup's own.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
RUN="${TUTORIAL_RUN_DIR:-$HERE/.run}"
HUB_PORT=${HUB_PORT:-23181}
PARTNER_PORT=${PARTNER_PORT:-25292}
MODEL_URL="http://127.0.0.1:${MODEL_PORT:-26990}/v1"   # run.sh's fake_model.py
HUB="http://127.0.0.1:$HUB_PORT"
HUB_WS="ws://botport.northwind.localhost:$HUB_PORT/ws"
PARTNER="http://127.0.0.1:$PARTNER_PORT"
TOKEN=tutorial-hub-only-not-a-secret
PASSWORD=lindqvist-demo-2026
PY="${UV_PROJECT_ENVIRONMENT:-$REPO/.venv}/bin/python"

PIDS=()
cleanup() {
  for p in $(pgrep -f captain-claw-web 2>/dev/null); do
    case "$(lsof -a -p "$p" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')" in "$RUN/partner"/*) kill "$p" 2>/dev/null || true;; esac
  done
  for p in ${PIDS[@]+"${PIDS[@]}"}; do kill "$p" 2>/dev/null || true; done
}
trap cleanup EXIT

# ── The hub ──
mkdir -p "$RUN/botport" "$RUN/partner/fd-data"
cat > "$RUN/botport/config.yaml" <<EOF
server:
  host: "127.0.0.1"
  port: $HUB_PORT
  dashboard_enabled: true
  admin_token: "$TOKEN"
  data_dir: "$RUN/botport"
auth:
  enabled: true
  keys: []
logging:
  file: "$RUN/botport/botport.log"
EOF
(cd "$REPO/botport" && PYTHONPATH="$REPO/botport" exec "$PY" -m botport -c "$RUN/botport/config.yaml") \
  >"$RUN/botport/hub.out" 2>&1 & PIDS+=($!)
for _ in $(seq 1 60); do curl -fsS "$HUB/healthz" >/dev/null 2>&1 && break; sleep 0.5; done

# A deck's key, made the way the dashboard's Decks → Add Flight Deck makes it.
# Run again, the hub keeps its decks: a key is made only once (its secret with it).
add_deck() {  # name label description → credentials JSON (or "" when it exists)
  curl -fsS -X POST "$HUB/api/decks" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"name": sys.argv[1], "label": sys.argv[2], "description": sys.argv[3]}))' "$1" "$2" "$3")" \
    2>/dev/null || true
}
NW=$(add_deck northwind "Northwind Advisory" "Public-sector consulting, Aarhus")
LQ=$(add_deck lindqvist "Lindqvist Logistics" "Northwind's client: warehousing and delivery")
if [ -n "$NW" ]; then
  python3 - "$NW" "$HUB_WS" > "$RUN/botport/northwind.join" <<'EOF'
import base64, json, sys
c = json.loads(sys.argv[1])["credentials"]
raw = json.dumps({"u": sys.argv[2], "n": c["deck_name"], "k": c["key"], "s": c["secret"]}).encode()
print("bpj1." + base64.urlsafe_b64encode(raw).decode().rstrip("="))
EOF
  echo "northwind's join code: $RUN/botport/northwind.join"
fi

# ── Lindqvist Logistics' deck ──
(cd "$REPO" && FD_DATA_DIR="$RUN/partner/fd-data" FD_AUTH_ENABLED=true FD_JWT_SECRET=partner-only-not-a-secret \
  exec "$PY" -m captain_claw.flight_deck.server --host 127.0.0.1 --port "$PARTNER_PORT") \
  >"$RUN/partner/fd.log" 2>&1 & PIDS+=($!)
for _ in $(seq 1 120); do curl -fsS "$PARTNER/fd/auth/status" >/dev/null 2>&1 && break; sleep 0.5; done
body() { python3 -c 'import json,sys; it=iter(sys.argv[1:]); print(json.dumps(dict(zip(it, it))))' "$@"; }
curl -fsS -X POST "$PARTNER/fd/auth/register" -H 'Content-Type: application/json' \
  -d "$(body email karl@lindqvist-logistics.example password "$PASSWORD" display_name 'Karl Lindqvist')" >/dev/null 2>&1 || true
KARL=$(curl -fsS -X POST "$PARTNER/fd/auth/login" -H 'Content-Type: application/json' \
  -d "$(body email karl@lindqvist-logistics.example password "$PASSWORD")" | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
papi() { curl -fsS -X "$1" "$PARTNER$2" -H "Authorization: Bearer $KARL" -H 'Content-Type: application/json' -d "$3"; }
if ! papi GET /fd/processes '' | grep -q '"Route Planner"'; then
  papi POST /fd/spawn-process "$(python3 -c 'import json,sys; print(json.dumps({"name": "Route Planner",
    "description": "Delivery routes and fleet schedules", "provider": "openai", "model": "demo-model",
    "base_url": sys.argv[1], "provider_api_key": "sk-demo-local", "max_context": 160000}))' "$MODEL_URL")" >/dev/null
fi
if [ -n "$LQ" ]; then
  papi PUT /fd/botport/config "$(python3 -c 'import json,sys; c=json.loads(sys.argv[1])["credentials"]
print(json.dumps({"enabled": True, "url": sys.argv[2], "deck_name": c["deck_name"], "key": c["key"],
                  "secret": c["secret"], "expose": ["*"], "allow_outbound": True}))' "$LQ" "$HUB_WS")" >/dev/null
fi
echo "Hub up at $HUB (dashboard token: $TOKEN); Lindqvist Logistics' deck at $PARTNER. Ctrl-C stops both."
wait
