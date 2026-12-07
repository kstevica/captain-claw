#!/usr/bin/env bash
# Captain for Firefox: the Chrome extension's code with Firefox's manifest
# (captain_claw/flight_deck/browser_firefox.py puts the two together).
#
#   scripts/firefox-extension.sh build [folder]   the unsigned build (default build/captain-for-firefox)
#   scripts/firefox-extension.sh lint             Mozilla's checks on it
#   scripts/firefox-extension.sh run              Firefox with it loaded, for trying (gone when Firefox closes)
#   scripts/firefox-extension.sh sign             Mozilla signs it → browser-extension/firefox/signed/
#
# sign: unlisted (not on addons.mozilla.org's listings — Flight Deck hands it
# out at /fd/clip/extension.xpi). It needs an API key of the account the add-on
# belongs to, in the environment (addons.mozilla.org → Developer Hub → Manage
# API Keys):
#
#   export WEB_EXT_API_KEY=user:12345:67
#   export WEB_EXT_API_SECRET=…
#
# Mozilla signs each version once: bump "version" in
# browser-extension/chrome/manifest.json (Firefox's build takes it from there)
# before signing a change. Commit the new .xpi: decks hand out what their
# checkout has. Older ones in signed/ are removed.
#
# web-ext comes from npm (npx web-ext@10) unless WEB_EXT names another.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILDER="$ROOT/captain_claw/flight_deck/browser_firefox.py"
SIGNED="$ROOT/browser-extension/firefox/signed"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
read -r -a WEB_EXT <<< "${WEB_EXT:-npx --yes web-ext@10}"

build() {
  local out="${1:-$ROOT/build/captain-for-firefox}"
  "$PY" "$BUILDER" build "$out" >&2
  echo "$out"
}

cmd="${1:-}"
case "$cmd" in
  build)
    build "${2:-}"
    ;;
  lint)
    dir="$(build)"
    "${WEB_EXT[@]}" lint --source-dir "$dir" --warnings-as-errors=false
    ;;
  run)
    dir="$(build)"
    "${WEB_EXT[@]}" run --source-dir "$dir" --browser-console
    ;;
  sign)
    if [ -z "${WEB_EXT_API_KEY:-}" ] || [ -z "${WEB_EXT_API_SECRET:-}" ]; then
      echo "Set WEB_EXT_API_KEY and WEB_EXT_API_SECRET first (addons.mozilla.org → Developer Hub → Manage API Keys)." >&2
      exit 2
    fi
    version="$("$PY" "$BUILDER" version)"
    if ls "$SIGNED"/*-"$version".xpi >/dev/null 2>&1; then
      echo "Version $version is signed already — bump it in browser-extension/chrome/manifest.json first." >&2
      exit 2
    fi
    dir="$(build)"
    mkdir -p "$SIGNED"
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    # The key and secret are read from the environment (never on the command line).
    "${WEB_EXT[@]}" sign --channel=unlisted --source-dir "$dir" --artifacts-dir "$tmp"
    got="$(ls "$tmp"/*.xpi 2>/dev/null | head -1 || true)"
    if [ -z "$got" ]; then
      echo "Mozilla sent no signed file back." >&2
      exit 1
    fi
    find "$SIGNED" -maxdepth 1 -name '*.xpi' -delete
    cp "$got" "$SIGNED/captain-for-firefox-$version.xpi"
    echo "Signed: browser-extension/firefox/signed/captain-for-firefox-$version.xpi — commit it."
    ;;
  *)
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
