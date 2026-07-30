#!/usr/bin/env bash
# Shared build, bundle, and signature validation for MILK Transcribe.

APP_NAME="MILK Transcribe"
APP_DISPLAY_NAME="MILK Transcribe"
# shellcheck disable=SC2034 # Used by scripts that source this shared file.
ARTIFACT_PREFIX="MILK Transcribe"
APP_CATEGORY="public.app-category.productivity"
SCHEME="MilkTranscribe"
PROJECT="Apps/MilkTranscribe/MilkTranscribe.xcodeproj"
DEFAULT_BUNDLE_ID="com.jacoblincool.MilkTranscribe"
BUNDLE_ID="${BUNDLE_ID:-$DEFAULT_BUNDLE_ID}"
XCODEGEN_REQUIRED_VERSION="2.45.4"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$ROOT_DIR/Apps/MilkTranscribe"
ENTITLEMENTS_PATH="$APP_DIR/MilkTranscribeApp/MilkTranscribe.entitlements"

info() { printf '\033[1;34m==>\033[0m %s\n' "$1"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$1" >&2; }
fail() {
  printf '\033[1;31merror:\033[0m %s\n' "$1" >&2
  exit 1
}

have() { command -v "$1" >/dev/null 2>&1; }

validate_xcodegen() {
  have xcodegen || fail "xcodegen not found — install version $XCODEGEN_REQUIRED_VERSION"

  local version_output version
  version_output="$(xcodegen --version)" \
    || fail "could not determine the installed XcodeGen version"
  version="${version_output##* }"
  [ "$version" = "$XCODEGEN_REQUIRED_VERSION" ] \
    || fail "XcodeGen $XCODEGEN_REQUIRED_VERSION is required; found $version"
}

validate_xcode() {
  have xcodebuild || fail "xcodebuild not found — install Xcode 26 or later"

  local version_output version_line major
  version_output="$(xcodebuild -version 2>/dev/null)" \
    || fail "full Xcode is not selected — install Xcode 26+, then select it with xcode-select"
  version_line="${version_output%%$'\n'*}"
  [[ "$version_line" =~ ^Xcode[[:space:]]+([0-9]+)(\.[0-9]+)*$ ]] \
    || fail "could not determine the selected Xcode version"
  major="${BASH_REMATCH[1]}"
  [ "$major" -ge 26 ] \
    || fail "Xcode 26 or later is required; selected: $version_line"
}

validate_build_environment() {
  [[ "$BUNDLE_ID" =~ ^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$ ]] \
    || fail "invalid BUNDLE_ID '$BUNDLE_ID'"

  if [ -n "${APPLE_TEAM_ID:-}" ]; then
    [[ "$APPLE_TEAM_ID" =~ ^[A-Z0-9]{10}$ ]] \
      || fail "APPLE_TEAM_ID must be a 10-character Apple team ID"
  fi
  if [ -n "${APP_VERSION:-}" ]; then
    [[ "$APP_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
      || fail "APP_VERSION must use X.Y.Z format"
  fi
  if [ -n "${BUILD_NUMBER:-}" ]; then
    [[ "$BUILD_NUMBER" =~ ^[1-9][0-9]*$ ]] \
      || fail "BUILD_NUMBER must be a positive integer"
  fi
}

ensure_project() {
  validate_xcodegen
  [ -f "$ROOT_DIR/Package.resolved" ] \
    || fail "tracked Package.resolved is required"

  (cd "$APP_DIR" && xcodegen generate --quiet)

  # The app project references the repository as a local Swift package. Give
  # Xcode its own copy of the repository lockfile so release builds can refuse
  # dependency re-resolution.
  local resolved_dir
  resolved_dir="$APP_DIR/MilkTranscribe.xcodeproj/project.xcworkspace/xcshareddata/swiftpm"
  mkdir -p "$resolved_dir"
  cp "$ROOT_DIR/Package.resolved" "$resolved_dir/Package.resolved"
}

# build_app <Debug|Release> <derived-data-path>
build_app() {
  local configuration="$1"
  local derived_data="$2"

  case "$configuration" in
    Debug | Release) ;;
    *) fail "unknown configuration '$configuration' (use Debug or Release)" ;;
  esac

  validate_xcode
  validate_build_environment
  ensure_project

  local -a settings=(
    "PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE_ID"
    "CODE_SIGN_STYLE=Manual"
    "CODE_SIGN_IDENTITY=-"
    "DEVELOPMENT_TEAM="
    "ENABLE_HARDENED_RUNTIME=YES"
    "CODE_SIGN_INJECT_BASE_ENTITLEMENTS=NO"
  )

  [ -z "${APP_VERSION:-}" ] || settings+=("MARKETING_VERSION=$APP_VERSION")
  [ -z "${BUILD_NUMBER:-}" ] || settings+=("CURRENT_PROJECT_VERSION=$BUILD_NUMBER")

  (
    cd "$ROOT_DIR" || exit 1
    # The lockfile pins the reviewed mlx-swift CudaBuild plugin (a no-op on
    # macOS) and mlx-swift-lm's pure SwiftSyntax HuggingFace macros. These flags
    # suppress Xcode's interactive trust prompts for those exact revisions.
    xcodebuild \
      -project "$PROJECT" \
      -scheme "$SCHEME" \
      -configuration "$configuration" \
      -derivedDataPath "$derived_data" \
      -destination 'generic/platform=macOS' \
      -onlyUsePackageVersionsFromResolvedFile \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "ARCHS=arm64" \
      "ONLY_ACTIVE_ARCH=NO" \
      "${settings[@]}" \
      -quiet \
      build
  )
}

app_path() {
  printf '%s/Build/Products/%s/%s.app\n' "$2" "$1" "$APP_NAME"
}

bundle_value() {
  /usr/libexec/PlistBuddy -c "Print :$2" "$1/Contents/Info.plist"
}

validate_app_metadata() {
  local app="$1"
  [ -d "$app" ] || fail "app bundle not found: $app"
  [ -f "$app/Contents/Info.plist" ] || fail "app has no Info.plist: $app"
  [ -x "$app/Contents/MacOS/$APP_NAME" ] \
    || fail "app has no executable: $app"

  local actual_bundle_id display_name category version build architectures
  actual_bundle_id="$(bundle_value "$app" CFBundleIdentifier)" \
    || fail "could not read bundle ID from $app"
  [ "$actual_bundle_id" = "$BUNDLE_ID" ] \
    || fail "bundle ID mismatch: expected $BUNDLE_ID, found $actual_bundle_id"

  display_name="$(bundle_value "$app" CFBundleDisplayName)" \
    || fail "could not read display name from $app"
  [ "$display_name" = "$APP_DISPLAY_NAME" ] \
    || fail "display name mismatch: expected $APP_DISPLAY_NAME, found $display_name"

  category="$(bundle_value "$app" LSApplicationCategoryType)" \
    || fail "could not read app category from $app"
  [ "$category" = "$APP_CATEGORY" ] \
    || fail "app category mismatch: expected $APP_CATEGORY, found $category"

  version="$(bundle_value "$app" CFBundleShortVersionString)" \
    || fail "could not read app version from $app"
  [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
    || fail "app version must use X.Y.Z: $version"
  [ -z "${APP_VERSION:-}" ] || [ "$version" = "$APP_VERSION" ] \
    || fail "app version mismatch: expected $APP_VERSION, found $version"

  build="$(bundle_value "$app" CFBundleVersion)" \
    || fail "could not read app build number from $app"
  [[ "$build" =~ ^[1-9][0-9]*$ ]] \
    || fail "app build number must be a positive integer: $build"
  [ -z "${BUILD_NUMBER:-}" ] || [ "$build" = "$BUILD_NUMBER" ] \
    || fail "app build mismatch: expected $BUILD_NUMBER, found $build"

  architectures="$(lipo -archs "$app/Contents/MacOS/$APP_NAME")" \
    || fail "could not inspect app architecture"
  [ "$architectures" = "arm64" ] \
    || fail "MILK Transcribe releases must contain exactly arm64; found: $architectures"

  [ -f "$app/Contents/Resources/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" ] \
    || fail "app is missing the MLX Metal library"
  [ -f "$app/Contents/Resources/MilkTranscribe_MilkTranscribeServer.bundle/Contents/Resources/Resources/openapi.json" ] \
    || fail "app is missing the HTTP API schema"
  [ -f "$app/Contents/Resources/MilkTranscribe_MilkTranscribeServer.bundle/Contents/Resources/Resources/docs.html" ] \
    || fail "app is missing the HTTP API documentation"
}

validate_app_signature() {
  local app="$1"
  codesign --verify --deep --strict --verbose=2 "$app" \
    || fail "code signature validation failed: $app"

  local actual_entitlements expected_entitlements
  actual_entitlements="$(mktemp)"
  codesign -d --entitlements "$actual_entitlements" --xml "$app" 2>/dev/null \
    || {
      rm -f "$actual_entitlements"
      fail "could not read signed entitlements from $app"
    }

  if /usr/libexec/PlistBuddy \
    -c "Print :com.apple.security.get-task-allow" \
    "$actual_entitlements" >/dev/null 2>&1; then
    rm -f "$actual_entitlements"
    fail "distribution signature must not contain get-task-allow"
  fi

  expected_entitlements="$(plutil -convert xml1 -o - "$ENTITLEMENTS_PATH")" \
    || {
      rm -f "$actual_entitlements"
      fail "could not normalize expected entitlements"
    }
  [ "$(plutil -convert xml1 -o - "$actual_entitlements")" = "$expected_entitlements" ] \
    || {
      rm -f "$actual_entitlements"
      fail "signed entitlements differ from $ENTITLEMENTS_PATH"
    }
  rm -f "$actual_entitlements"
}

validate_app() {
  validate_app_metadata "$1"
  validate_app_signature "$1"
}

validate_developer_id_signature() {
  local app="$1"
  validate_app "$app"

  local signature_details team_id
  signature_details="$(codesign -dvv "$app" 2>&1)"
  [[ "$signature_details" = *"Authority=Developer ID Application:"* ]] \
    || fail "app is not signed with a Developer ID Application certificate"
  [[ "$signature_details" = *"flags="*"(runtime)"* ]] \
    || fail "Developer ID signature is missing hardened runtime"
  [[ "$signature_details" = *"Timestamp="* ]] \
    || fail "Developer ID signature is missing a secure timestamp"

  team_id="$(sed -n 's/^TeamIdentifier=//p' <<<"$signature_details")"
  [ -n "$team_id" ] || fail "Developer ID signature has no TeamIdentifier"
  [ -z "${APPLE_TEAM_ID:-}" ] || [ "$team_id" = "$APPLE_TEAM_ID" ] \
    || fail "signing team mismatch: expected $APPLE_TEAM_ID, found $team_id"
}
