#!/bin/bash
# Is a build of Captain for Mac what it says it is, and fit to hand out?
#
#   checks/release_check.sh                 the build in out/ (after ./build.sh)
#   checks/release_check.sh --release       …and it must be signed with a Developer ID and notarized
#   checks/release_check.sh [--release] "/path/to/Captain for Mac.app"
#                                           any copy of the app (the zip and its description aren't checked then)
#
# Reads only; changes nothing but a temporary folder it removes. Exit 0 when every check passed.
set -uo pipefail
RELEASE=false
APP=""
for a in "$@"; do
  case "$a" in
    --release) RELEASE=true ;;
    *) APP="$a" ;;
  esac
done
# A path given is read from where the person stands, not from this checkout.
if [ -n "$APP" ] && [[ "$APP" != /* ]]; then APP="$PWD/$APP"; fi
cd "$(dirname "$0")/.."
OWN=false
if [ -z "$APP" ]; then APP="out/Captain for Mac.app"; OWN=true; fi
BIN="$APP/Contents/MacOS/CaptainForMac"
FAILED=0
ok()   { echo "ok    $1"; }
bad()  { echo "FAIL  $1"; FAILED=$((FAILED + 1)); }
note() { echo "note  $1"; }
plist() { /usr/libexec/PlistBuddy -c "Print :$1" "$APP/Contents/Info.plist" 2>/dev/null; }

[ -x "$BIN" ] || { echo "FAIL  no app at \"$APP\" (run ./build.sh first, or give a path)"; exit 1; }

# ── What it says it is ──
VERSION="$(plist CFBundleShortVersionString)"
[[ "$VERSION" =~ ^[0-9]+(\.[0-9]+){0,3}$ ]] && ok "version $VERSION (build $(plist CFBundleVersion))" || bad "the version isn't dotted numbers: \"$VERSION\""
[ "$(plist CFBundleIdentifier)" = "com.captainclaw.formac" ] && ok "bundle id com.captainclaw.formac" || bad "bundle id is \"$(plist CFBundleIdentifier)\""
[ -n "$(plist NSMicrophoneUsageDescription)" ] && [ -n "$(plist NSSpeechRecognitionUsageDescription)" ] \
  && ok "says why it wants the microphone and speech recognition" || bad "a usage description is missing"
ARCHS="$(lipo -archs "$BIN" 2>/dev/null)"
[[ "$ARCHS" == *arm64* && "$ARCHS" == *x86_64* ]] && ok "runs on Apple silicon and Intel ($ARCHS)" || bad "not universal: $ARCHS"

# ── Its signature ──
codesign --verify --deep --strict "$APP" 2>/dev/null && ok "the signature is whole: nothing in the app changed since it was signed" || bad "the signature doesn't verify"
INFO="$(codesign -dvv "$APP" 2>&1)"
FLAGS="$(echo "$INFO" | sed -n 's/.*flags=\([^ ]*\).*/\1/p' | head -1)"
[[ "$FLAGS" == *runtime* ]] && ok "hardened runtime on ($FLAGS)" || bad "hardened runtime off ($FLAGS)"
ENT="$(codesign -d --entitlements - --xml "$APP" 2>/dev/null | plutil -convert json -o - - 2>/dev/null || echo '{}')"
KEYS="$(echo "$ENT" | /usr/bin/python3 -c 'import json,sys; print(" ".join(sorted(k for k,v in json.load(sys.stdin).items() if v)))' 2>/dev/null)"
[ "$KEYS" = "com.apple.security.device.audio-input" ] && ok "one entitlement, the microphone" || bad "entitlements are not just the microphone: \"$KEYS\""
AUTHORITY="$(echo "$INFO" | sed -n 's/^Authority=//p' | head -1)"
TEAM="$(echo "$INFO" | sed -n 's/^TeamIdentifier=//p' | head -1)"
SIGNED_DEVID=false
if [[ "$FLAGS" == *adhoc* ]]; then
  note "signed ad hoc: for the Mac it was built on. macOS asks for its permissions again after each build."
elif [[ "$AUTHORITY" == "Developer ID Application:"* ]]; then
  SIGNED_DEVID=true
  ok "signed by $AUTHORITY (team $TEAM)"
  echo "$INFO" | grep -q '^Timestamp=' && ok "carries Apple's timestamp" || bad "no secure timestamp (notarization needs one)"
else
  note "signed by \"$AUTHORITY\" — not a Developer ID"
fi
NOTARIZED=false
STAPLED=false
if $SIGNED_DEVID; then
  # Two questions: does macOS know Apple notarized it (what the app itself reads), and is the ticket in the app.
  codesign --verify --test-requirement="=notarized" "$APP" >/dev/null 2>&1 && NOTARIZED=true
  xcrun stapler validate "$APP" >/dev/null 2>&1 && STAPLED=true
  if $STAPLED; then NOTARIZED=true; ok "notarized, and the ticket is stapled into the app"
  elif $NOTARIZED; then note "notarized, but the ticket isn't stapled into the app: a Mac that is offline can't check it"
  else note "not notarized"; fi
  SPCTL="$(spctl -a -t exec -vv "$APP" 2>&1)"
  echo "$SPCTL" | grep -q 'accepted' && ok "macOS would open it: $(echo "$SPCTL" | sed -n 's/^source=//p')" || note "macOS would not open it without \"Open Anyway\": $(echo "$SPCTL" | head -1)"
fi

# ── What the app says of itself matches ──
ABOUT="$("$BIN" --about 2>/dev/null)"
SAYS="$(echo "$ABOUT" | /usr/bin/python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["version"], d["signed"], str(d["notarized"]).lower(), str(d["hardened"]).lower())' 2>/dev/null)"
WANT_KIND="other"; [[ "$FLAGS" == *adhoc* ]] && WANT_KIND="adhoc"; $SIGNED_DEVID && WANT_KIND="developer_id"
[ "$SAYS" = "$VERSION $WANT_KIND $NOTARIZED true" ] && ok "Settings › About will say the same: $SAYS" || bad "the app reads itself as \"$SAYS\", the tools as \"$VERSION $WANT_KIND $NOTARIZED true\""
OUT="$("$BIN" --selftest-hands 2>&1)"; CODE=$?
[ $CODE -eq 2 ] && [[ "$OUT" == *"only in a debug build"* ]] && ok "it has no command-line way to read the screen or act" || bad "the release build answered a development flag (exit $CODE)"

# ── The zip a deck hands out, and its description ──
if $OWN; then
  ZIP="out/Captain-for-Mac.zip"; DESC="out/Captain-for-Mac.json"
  if [ -f "$ZIP" ] && [ -f "$DESC" ]; then
    SHA="$(shasum -a 256 "$ZIP" | cut -d' ' -f1)"
    TOLD="$(/usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["version"], d["sha256"], str(d["notarized"]).lower(), d["signed"])' "$DESC" 2>/dev/null)"
    [ "$TOLD" = "$VERSION $SHA $NOTARIZED $AUTHORITY" ] && ok "the description beside the zip is that zip's: $VERSION, ${SHA:0:12}…" || bad "the description doesn't match the zip: \"$TOLD\""
    VZIP="out/Captain-for-Mac-$VERSION.zip"
    [ -f "$VZIP" ] && ( cd out && shasum -a 256 -c "Captain-for-Mac-$VERSION.zip.sha256" >/dev/null 2>&1 ) && ok "the release zip and its .sha256 agree" || bad "no release zip for $VERSION, or its .sha256 doesn't match"
    TMP="$(mktemp -d)"
    if ditto -x -k "$ZIP" "$TMP" 2>/dev/null && codesign --verify --deep --strict "$TMP/Captain for Mac.app" 2>/dev/null \
       && [ "$(codesign -dvvv "$TMP/Captain for Mac.app" 2>&1 | sed -n 's/^CDHash=//p')" = "$(codesign -dvvv "$APP" 2>&1 | sed -n 's/^CDHash=//p')" ]; then
      ok "unzipped, it is the same app and its signature still verifies"
    else
      bad "the zip doesn't unpack to the same, validly signed app"
    fi
    rm -rf "$TMP"
  else
    bad "out/ has no zip or no description of it"
  fi
fi

if $RELEASE; then
  $SIGNED_DEVID && ok "fit to hand out: signed with a Developer ID" || bad "not for a release: it isn't signed with a Developer ID"
  $STAPLED && ok "fit to hand out: notarized, ticket stapled" || bad "not for a release: it isn't notarized with the ticket stapled"
fi
echo
[ $FAILED -eq 0 ] && echo "All checks passed." || echo "$FAILED check(s) failed."
exit $((FAILED > 0))
