#!/usr/bin/env bash
# Builds the bridge program (Agave 4.0.0 toolchain) into target/deploy:
# amoeba_bridge.so, the production build as futures/scripts/build-sbf.sh
# builds the futures program (SBPF v1 on platform-tools v1.53). Only the
# LiteSVM tests load it (integration/); it is never deployed without the
# owner. Then the carryover program (scripts/build-carryover.sh), which the
# same tests load.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/share/solana/install/releases/4.0.0/solana-release/bin:$PATH"
# Intermediates: in an agent worktree the futures program's shared SBF
# directory, whose crates.io crates (the same versions, features and release
# profile as here) are already built; else target/ here. Artifacts always land
# in this tree's target/deploy. sbf-cache.sh makes a shared target directory
# build this tree's sources (../../scripts/sbf-cache.sh).
build="${AMEBA_CARGO_CACHE:+$AMEBA_CARGO_CACHE/futures/sbf-futures}"; build="${build:-$here/target/sbf}"
"$here/../scripts/sbf-cache.sh" "$build" -- env CARGO_TARGET_DIR="$build" cargo-build-sbf \
  --manifest-path "$here/programs/bridge/Cargo.toml" \
  --arch v1 --tools-version v1.53 --sbf-out-dir "$here/target/deploy" \
  -- --locked -q -j "${JOBS:-$(( ($(nproc) + 1) / 2 ))}"
sha256sum "$here"/target/deploy/amoeba_bridge.so
"$here/scripts/build-carryover.sh"
