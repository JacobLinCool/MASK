#!/usr/bin/env bash
# Validate release automation and static distribution metadata.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

[ "$#" -eq 0 ] || fail "usage: scripts/check.sh"
have shellcheck || fail "shellcheck not found — install with: brew install shellcheck"
have actionlint || fail "actionlint not found — install with: brew install actionlint"
validate_xcodegen

info "Checking shell scripts"
bash -n "$ROOT_DIR"/scripts/*.sh
shellcheck -x -P "$ROOT_DIR/scripts" "$ROOT_DIR"/scripts/*.sh

info "Checking property lists and release metadata"
plutil -lint \
  "$APP_DIR/MilkTranscribeApp/Info.plist" \
  "$ENTITLEMENTS_PATH" \
  "$APP_DIR/MilkTranscribeApp/en.lproj/Localizable.strings" \
  "$APP_DIR/MilkTranscribeApp/zh-Hant.lproj/Localizable.strings" \
  >/dev/null

info "Checking UI localization coverage"
swift "$ROOT_DIR/scripts/check-localizations.swift"

[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP_DIR/MilkTranscribeApp/Info.plist")" \
  = "\$(MARKETING_VERSION)" ] \
  || fail "Info.plist must source its marketing version from MARKETING_VERSION"
[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$APP_DIR/MilkTranscribeApp/Info.plist")" \
  = "\$(CURRENT_PROJECT_VERSION)" ] \
  || fail "Info.plist must source its build number from CURRENT_PROJECT_VERSION"
[ "$(/usr/libexec/PlistBuddy -c 'Print :com.apple.security.device.audio-input' "$ENTITLEMENTS_PATH")" \
  = "true" ] \
  || fail "audio-input entitlement must be enabled"
if /usr/libexec/PlistBuddy \
  -c "Print :com.apple.security.get-task-allow" \
  "$ENTITLEMENTS_PATH" >/dev/null 2>&1; then
  fail "distribution entitlements must not contain get-task-allow"
fi

git -C "$ROOT_DIR" ls-files --error-unmatch Package.resolved >/dev/null \
  || fail "Package.resolved must be tracked"
[ -s "$ROOT_DIR/Package.resolved" ] || fail "Package.resolved is empty"

info "Checking GitHub Actions workflows"
actionlint "$ROOT_DIR"/.github/workflows/*.yml

info "Release automation passed static validation"
