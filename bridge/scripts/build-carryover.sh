#!/usr/bin/env bash
# Builds the carryover program v2 (Agave 4.0.0 toolchain, SBPF v1 on
# platform-tools v1.53, as scripts/build-sbf.sh builds the bridge) into
# target/deploy/amoeba_carryover.so and prints its sha256 and size. The
# mainnet upgrade of 6EkSbgEH... is the owner's (carryover/MAINNET.md).
#
#   scripts/build-carryover.sh            in an agent worktree: on the shared SBF cache
#   CARRYOVER_CLEAN=1 scripts/build-carryover.sh
#                                         reproducible: a fresh target dir of its own
#   CARRYOVER_ARCH=v3 scripts/build-carryover.sh
#                                         SBPF v3 into target/deploy-v3 (devnet on Agave
#                                         4.5 refuses to deploy SBPF v1; mainnet, 4.4, takes it)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/share/solana/install/releases/4.0.0/solana-release/bin:$PATH"
jobs="${JOBS:-$(( ($(nproc) + 1) / 2 ))}"
arch="${CARRYOVER_ARCH:-v1}"
out="$here/target/deploy"; [ "$arch" = v1 ] || out="$here/target/deploy-$arch"
args=(--manifest-path "$here/programs/carryover/Cargo.toml"
      --arch "$arch" --tools-version v1.53 --sbf-out-dir "$out"
      -- --locked -q -j "$jobs")
if [ -n "${CARRYOVER_CLEAN:-}" ]; then
  build="$(mktemp -d)"; trap 'rm -rf "$build"' EXIT
  env -u RUSTC_WORKSPACE_WRAPPER -u __CARGO_DEFAULT_LIB_METADATA CARGO_TARGET_DIR="$build" cargo-build-sbf "${args[@]}"
else
  build="${AMEBA_CARGO_CACHE:+$AMEBA_CARGO_CACHE/futures/sbf-futures}"; build="${build:-$here/target/sbf}"
  "$here/../scripts/sbf-cache.sh" "$build" -- env CARGO_TARGET_DIR="$build" cargo-build-sbf "${args[@]}"
fi
so="$out/amoeba_carryover.so"
sha256sum "$so"
stat -c '%s bytes' "$so"
