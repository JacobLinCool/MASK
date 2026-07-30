#!/usr/bin/env bash
# Generate the Xcode project with the pinned XcodeGen and dependency lockfile.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

[ "$#" -eq 0 ] || fail "usage: scripts/generate.sh"
ensure_project
info "Generated $PROJECT with XcodeGen $XCODEGEN_REQUIRED_VERSION"
