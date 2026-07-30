#!/usr/bin/env bash
# Build, sign, notarize, and package MILK Transcribe into dist/.
#
# Optional distribution credentials:
#   SIGN_IDENTITY   Developer ID Application identity or SHA-1 hash
#   NOTARY_PROFILE  notarytool keychain profile (requires SIGN_IDENTITY)
#   NOTARY_KEYCHAIN file-based keychain containing the profile (CI only)
#   APPLE_TEAM_ID   expected ten-character signing team ID
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

[ "$#" -eq 0 ] || fail "usage: scripts/package.sh"
[ -z "${NOTARY_PROFILE:-}" ] || [ -n "${SIGN_IDENTITY:-}" ] \
  || fail "NOTARY_PROFILE requires SIGN_IDENTITY"
[ -z "${NOTARY_KEYCHAIN:-}" ] || [ -n "${NOTARY_PROFILE:-}" ] \
  || fail "NOTARY_KEYCHAIN requires NOTARY_PROFILE"
[ -z "${APPLE_TEAM_ID:-}" ] || [ -n "${SIGN_IDENTITY:-}" ] \
  || fail "APPLE_TEAM_ID requires SIGN_IDENTITY"
validate_build_environment

NOTARY_ARGUMENTS=()
if [ -n "${NOTARY_PROFILE:-}" ]; then
  NOTARY_ARGUMENTS=(--keychain-profile "$NOTARY_PROFILE")
  if [ -n "${NOTARY_KEYCHAIN:-}" ]; then
    [ -e "$NOTARY_KEYCHAIN" ] \
      || fail "notary keychain not found: $NOTARY_KEYCHAIN"
    NOTARY_ARGUMENTS+=(--keychain "$NOTARY_KEYCHAIN")
  fi
fi

CONFIG="Release"
DIST="$ROOT_DIR/dist"
DERIVED="$(mktemp -d)"
OUTPUT="$(mktemp -d "$ROOT_DIR/.dist-build.XXXXXX")"
DMG_STAGE=""
PREVIOUS_DIST=""

cleanup() {
  local status=$?
  local cleanup_failed=0
  trap - EXIT

  if ! rm -rf "$DERIVED"; then
    warn "could not remove temporary build files at $DERIVED"
    cleanup_failed=1
  fi
  if [ -n "$DMG_STAGE" ] && ! rm -rf "$DMG_STAGE"; then
    warn "could not remove temporary DMG files at $DMG_STAGE"
    cleanup_failed=1
  fi
  if [ -n "$OUTPUT" ] && ! rm -rf "$OUTPUT"; then
    warn "could not remove temporary package files at $OUTPUT"
    cleanup_failed=1
  fi

  if [ "$status" -ne 0 ] \
    && [ -n "$PREVIOUS_DIST" ] \
    && [ -d "$PREVIOUS_DIST" ] \
    && [ ! -e "$DIST" ]; then
    mv "$PREVIOUS_DIST" "$DIST" \
      || warn "could not restore the previous dist directory"
  fi

  if [ "$status" -eq 0 ] && [ "$cleanup_failed" -ne 0 ]; then
    status=1
  fi
  exit "$status"
}
trap cleanup EXIT

info "Building $APP_DISPLAY_NAME ($CONFIG, arm64)"
build_app "$CONFIG" "$DERIVED"
SOURCE_APP="$(app_path "$CONFIG" "$DERIVED")"
APP="$OUTPUT/$APP_NAME.app"
ditto "$SOURCE_APP" "$APP"

if [ -n "${SIGN_IDENTITY:-}" ]; then
  info "Signing app with Developer ID and hardened runtime"
  codesign \
    --force \
    --options runtime \
    --timestamp \
    --entitlements "$ENTITLEMENTS_PATH" \
    --sign "$SIGN_IDENTITY" \
    "$APP"
  validate_developer_id_signature "$APP"
else
  info "Applying an ad-hoc signature for local package validation"
  codesign \
    --force \
    --options runtime \
    --entitlements "$ENTITLEMENTS_PATH" \
    --sign - \
    "$APP"
  validate_app "$APP"
  warn "Developer ID credentials are absent; artifacts cannot be published."
fi

VERSION="$(bundle_value "$APP" CFBundleShortVersionString)"
ZIP="$OUTPUT/$ARTIFACT_PREFIX-$VERSION-macOS-arm64.zip"

create_zip() {
  rm -f "$ZIP"
  (
    cd "$OUTPUT" || exit 1
    ditto -c -k --keepParent "$APP_NAME.app" "$(basename "$ZIP")"
  )
  unzip -tq "$ZIP" >/dev/null || fail "ZIP integrity check failed"
}

info "Creating $(basename "$ZIP")"
create_zip

if [ -n "${NOTARY_PROFILE:-}" ]; then
  info "Notarizing the app archive"
  xcrun notarytool submit "${NOTARY_ARGUMENTS[@]}" --wait "$ZIP"
  xcrun stapler staple "$APP"
  xcrun stapler validate "$APP"
  spctl --assess --type execute --verbose=4 "$APP"
  validate_developer_id_signature "$APP"

  # ZIP containers cannot carry a stapled ticket. Recreate the archive after
  # stapling the app so downloads contain the final notarized bundle.
  create_zip
fi

DMG="$OUTPUT/$ARTIFACT_PREFIX-$VERSION-macOS-arm64.dmg"
DMG_STAGE="$(mktemp -d)"
ditto "$APP" "$DMG_STAGE/$APP_NAME.app"
ln -s /Applications "$DMG_STAGE/Applications"

info "Creating $(basename "$DMG")"
hdiutil create \
  -volname "$APP_DISPLAY_NAME" \
  -srcfolder "$DMG_STAGE" \
  -ov \
  -format UDZO \
  "$DMG" \
  >/dev/null
hdiutil verify "$DMG" >/dev/null

if [ -n "${SIGN_IDENTITY:-}" ]; then
  info "Signing $(basename "$DMG")"
  codesign --force --timestamp --sign "$SIGN_IDENTITY" "$DMG"
  codesign --verify --strict --verbose=2 "$DMG"
fi

if [ -n "${NOTARY_PROFILE:-}" ]; then
  info "Notarizing and stapling $(basename "$DMG")"
  xcrun notarytool submit "${NOTARY_ARGUMENTS[@]}" --wait "$DMG"
  xcrun stapler staple "$DMG"
  xcrun stapler validate "$DMG"
  spctl \
    --assess \
    --type open \
    --context context:primary-signature \
    --verbose=4 \
    "$DMG"
  hdiutil verify "$DMG" >/dev/null
fi

if [ -z "${SIGN_IDENTITY:-}" ] || [ -z "${NOTARY_PROFILE:-}" ]; then
  printf '%s\n' \
    "These artifacts are for local validation only." \
    "Do not publish them: they are not both Developer ID-signed and notarized." \
    >"$OUTPUT/VALIDATION_ONLY"
fi

(
  cd "$OUTPUT" || exit 1
  shasum -a 256 "$(basename "$ZIP")" "$(basename "$DMG")" >SHA256SUMS
  shasum -a 256 -c SHA256SUMS
)

if [ -e "$DIST" ]; then
  PREVIOUS_PLACEHOLDER="$(mktemp -d "$ROOT_DIR/.dist-previous.XXXXXX")"
  rmdir "$PREVIOUS_PLACEHOLDER"
  PREVIOUS_DIST="$PREVIOUS_PLACEHOLDER"
  mv "$DIST" "$PREVIOUS_DIST"
fi
mv "$OUTPUT" "$DIST"
OUTPUT=""
if [ -n "$PREVIOUS_DIST" ]; then
  rm -rf "$PREVIOUS_DIST" \
    || warn "new package is valid, but the previous dist remains at $PREVIOUS_DIST"
fi
PREVIOUS_DIST=""

info "Packaged $APP_DISPLAY_NAME $VERSION into dist/"
ls -1 "$DIST"
