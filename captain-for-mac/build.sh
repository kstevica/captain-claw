#!/bin/bash
# Build "Captain for Mac.app" (and a zip of it the deck hands out) into out/.
#
#   ./build.sh
#       release build, ad-hoc signed: for the Mac it was built on. macOS asks for the
#       app's permissions again after every such build.
#
#   SIGN_ID="Developer ID Application: Name (TEAMID)" ./build.sh
#       signed with that identity from your keychain: permissions stay granted across
#       updates, and people can see who made the app.
#
#   SIGN_ID="…" NOTARY_PROFILE="captain-notary" ./build.sh
#       …and sent to Apple to be notarized, then stapled, so it opens without "Open Anyway".
#       The profile is made once, by you, in Terminal (it asks for an app-specific password
#       and keeps it in your keychain; this script never sees it):
#           xcrun notarytool store-credentials captain-notary --apple-id <you> --team-id <TEAMID>
#
# Out: out/Captain for Mac.app, out/Captain-for-Mac.zip (what a deck hands out),
# out/Captain-for-Mac.json (what that zip is: version, build, who signed it, its sha256),
# out/Captain-for-Mac-<version>.zip and .sha256 (for a GitHub release).
# checks/release_check.sh says whether a build is fit to hand out.
set -euo pipefail
cd "$(dirname "$0")"
VERSION="${VERSION:-0.2.0}"
BUILD="${BUILD:-$(date +%Y%m%d%H%M)}"
SIGN_ID="${SIGN_ID:-}"
NOTARY_PROFILE="${NOTARY_PROFILE:-}"
APP="out/Captain for Mac.app"
ZIP="out/Captain-for-Mac.zip"
ENTITLEMENTS="Support/CaptainForMac.entitlements"

[[ "$VERSION" =~ ^[0-9]+(\.[0-9]+){0,3}$ ]] || { echo "VERSION must be dotted numbers (got \"$VERSION\")" >&2; exit 1; }
if [ -n "$NOTARY_PROFILE" ] && [ -z "$SIGN_ID" ]; then
  echo "NOTARY_PROFILE needs SIGN_ID: Apple notarizes only what is signed with a Developer ID." >&2; exit 1
fi

LOG="$(mktemp)"
swift build -c release --arch arm64 --arch x86_64 >"$LOG" 2>&1 || { grep -E "error|warning: unre" "$LOG" | head -40; echo "swift build failed (log: $LOG)" >&2; exit 1; }
BIN="$(swift build -c release --arch arm64 --arch x86_64 --show-bin-path)/CaptainForMac"
[ -x "$BIN" ] || { echo "build failed: no $BIN" >&2; exit 1; }

rm -rf "$APP" out/Captain-for-Mac.zip out/Captain-for-Mac.json out/Captain-for-Mac-*.zip out/Captain-for-Mac-*.zip.sha256
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/CaptainForMac"
sed -e "s/__VERSION__/$VERSION/" -e "s/__BUILD__/$BUILD/" Support/Info.plist > "$APP/Contents/Info.plist"
cp ../desktop/icons/icon.icns "$APP/Contents/Resources/AppIcon.icns"

# The hardened runtime always; a real identity gets Apple's timestamp (notarization needs it).
if [ -n "$SIGN_ID" ]; then
  codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$SIGN_ID" "$APP" >/dev/null
else
  codesign --force --options runtime --timestamp=none --entitlements "$ENTITLEMENTS" --sign - "$APP" >/dev/null
fi
codesign --verify --deep --strict "$APP"

pack() { ( cd out && rm -f Captain-for-Mac.zip && ditto -c -k --keepParent "Captain for Mac.app" Captain-for-Mac.zip ); }
pack

NOTARIZED=false
if [ -n "$NOTARY_PROFILE" ]; then
  echo "Sending the build to Apple to be notarized (this takes a few minutes)…"
  NOTARY_LOG="$(mktemp -t captain-notary)"
  # notarytool can end without an error when Apple says no: the word that counts is "status: Accepted".
  if ! xcrun notarytool submit "$ZIP" --keychain-profile "$NOTARY_PROFILE" --wait 2>&1 | tee "$NOTARY_LOG" \
     || ! grep -q 'status: Accepted' "$NOTARY_LOG"; then
    rm -f "$ZIP" "$NOTARY_LOG"            # a zip Apple didn't accept is not left where a deck hands it out
    echo "Apple did not accept the build. See why:  xcrun notarytool log <the id above> --keychain-profile \"$NOTARY_PROFILE\"" >&2
    exit 1
  fi
  rm -f "$NOTARY_LOG"
  # The ticket goes into the app itself, so it opens on a Mac that is offline; then the zip is made again.
  xcrun stapler staple "$APP"
  xcrun stapler validate "$APP"
  pack
  NOTARIZED=true
fi

# Who signed it, as the signature says ("" for an ad-hoc build).
SIGNED="$(codesign -dvv "$APP" 2>&1 | sed -n 's/^Authority=//p' | head -1)"
SHA="$(shasum -a 256 "$ZIP" | cut -d' ' -f1)"
esc() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'; }
printf '{"version": "%s", "build": "%s", "signed": "%s", "notarized": %s, "sha256": "%s"}\n' \
  "$VERSION" "$BUILD" "$(esc "$SIGNED")" "$NOTARIZED" "$SHA" > out/Captain-for-Mac.json
cp "$ZIP" "out/Captain-for-Mac-$VERSION.zip"
( cd out && shasum -a 256 "Captain-for-Mac-$VERSION.zip" > "Captain-for-Mac-$VERSION.zip.sha256" )

echo "Built $APP ($VERSION, $BUILD) and $ZIP"
if [ -z "$SIGN_ID" ]; then
  echo "Signed ad hoc: fine for this Mac. To hand it out, build with SIGN_ID (and NOTARY_PROFILE)."
elif [ "$NOTARIZED" = false ]; then
  echo "Signed by: $SIGNED — not notarized (set NOTARY_PROFILE to notarize)."
else
  echo "Signed by: $SIGNED — notarized and stapled."
fi
