#!/usr/bin/env bash
# Runs an SBF build: scripts/sbf-cache.sh <target-dir>... -- <command...>
# (bridge/scripts/build-sbf.sh, build-carryover.sh). The target directories name where the build writes; nothing is
# shared between checkouts here, so this runs <command> as it is.
set -euo pipefail
while [ $# -gt 0 ] && [ "$1" != -- ]; do shift; done
[ $# -ge 2 ] || { echo "usage: scripts/sbf-cache.sh <target-dir>... -- <command...>" >&2; exit 2; }
shift
exec env -u __CARGO_DEFAULT_LIB_METADATA -u RUSTC_WORKSPACE_WRAPPER -u CARGO_BUILD_BUILD_DIR "$@"
