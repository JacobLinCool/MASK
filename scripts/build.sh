#!/usr/bin/env bash
# Build and validate MILK Transcribe. Usage: scripts/build.sh [Debug|Release]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

[ "$#" -le 1 ] || fail "usage: scripts/build.sh [Debug|Release]"
CONFIG="${1:-Release}"
DERIVED_DATA="${DERIVED_DATA_PATH:-$APP_DIR/DerivedData}"

info "Building $APP_NAME ($CONFIG, arm64)"
build_app "$CONFIG" "$DERIVED_DATA"
APP="$(app_path "$CONFIG" "$DERIVED_DATA")"
validate_app "$APP"
info "Built $APP"
