#!/usr/bin/env bash
# Rebuild the Core B four-RTX-3060 stress image from the pinned sources in this
# directory and compare every artifact with expected.sha256 (README.md).
#
#   tensor/tests/testnet/cb/pinned/build.sh OUT [all|ordering|sink|clock|host]
#
# "all" (the default) builds every artifact and assembles OUT as the runtime
# bundle the stress runs used (bin/, driver/, evidence/, profile.json,
# rolling_release.py, README.md, SHA256SUMS). The other targets build only
# their artifacts into OUT/bin (or OUT/driver). An existing artifact is never
# overwritten.
#
# Toolchain: CUDA 12.9.86 (TENSOR_CUDA_HOME; default /usr/local/cuda-12.9, else
# /usr/local/cuda; build-production.sh always sets it).
# No NVIDIA DOCA: both cubins compile with -DTC_GPUNETIO=0 (the transport without
# its GPUNetIO queues, net/no_gpunetio.cuh; production's packets go through the
# UDP bridge), so the DOCA headers are neither needed nor checked. The host
# pieces were built with Ubuntu 22.04's GCC 11.4.0 and OpenSSL 3.0 headers.
# PINNED_ANY_CUDA=1 allows another nvcc; its cubins will not match the hashes.
# PINNED_GPUNETIO=1 compiles both cubins the old way, with the pinned DOCA 3.5
# headers (TENSOR_GPUNETIO_ROOT, required then; checked against ordering/scripts/gpunetio-headers.sha256):
# a comparison build only (the same device code is expected; build-production.sh
# never passes it).
#
# Development images (loss and repair tests and others):
#   EXPECT=none                  skip the comparison with expected.sha256 (print the hashes)
#   PINNED_REUSE=BUNDLE          with "all": copy every artifact not named in PINNED_BUILD from
#   PINNED_BUILD="ordering ..."  an existing bundle instead of compiling it (default: build all)
#   PINNED_ORDERING_DEFINES=...  extra -D flags for the ordering cubin (e.g. the deliberately
#                                broken -DTC_RECOVERY_MUTANT_POSITION_ONLY=1)
#   PINNED_PROFILE_OVERLAY=FILE  JSON {"environment": {...}} merged into the bundle's profile.json
#   SINK_EXTRA_ENTRIES=a,b       (sink) kernels added to --entries (comma list)
#   SINK_EXTRA_FLAGS="-D..."     (sink) extra nvcc flags, e.g. -DTC_LIVE_SINK_MUTANT=1
#   TC_TRAFFIC_ROOTS=R TC_TRAFFIC_SESSIONS=S
#                                the many-account switch for BOTH cubins at once (ordering and
#                                sink get the same -DTC_TRAFFIC_ROOTS/-DTC_TRAFFIC_SESSIONS;
#                                tensor/release/docs/building.md). Unset: the 2-root, 8-session
#                                image, byte-identical to the build without this option.
#   TC_LAZY_HOT_CAP=N            lazy Ed25519 tables per cache, power of two >= 64 (default 1024)
#   TC_INGRESS_FACT_CAP=N TC_INGRESS_KEY_CAP=N
#                                lazy registry fact and key slots (131072 each by default)
#   TC_OPENED_KEY_POOL=N TC_ROOT_CHANGE_POOL=N TC_FALCON_KEY_POOL=N
#                                physical key entries (4096, 2048, 4096 by default), each capped
#                                at its logical slot count by the kernel
#   PINNED_SPLIT_COMPILE=N       development builds only (EXPECT=none): append --split-compile N to
#                                the ordering and sink nvcc calls (parallel optimisation phase)
#   TC_TEST_FAUCET=0|1           the test faucet (tensor/release/docs/building.md 2.4): unset or 0
#                                compiles it out (the sources' default since 30 November, a production
#                                build: every deposit is UNKNOWN_OP and the sink refuses an opening with the
#                                faucet flag); 1 compiles it in (dev and tests ask for it). Given to both
#                                cubins (only the sink executes cash).
#   TC_RANGES=0|1                Authenticate capped limits, execute ranges in the funded sink, and set TC_TERM_RANGES.
#   TC_OPEN_CLIENTS=0|1          any client (tensor/release/docs/building.md 2.4): 1 builds the ordering
#                                cubin's leader to take API requests from any source address and answer each
#                                at the address it came from, and sets TC_TERM_OPEN_CLIENTS=1 in the bundle's
#                                profile (the driver then binds the leader's API socket to
#                                TC_TERM_API_BIND_IPV4, default 127.0.0.1, and registers no peer slot 5);
#                                unset or 0, the one registered client (peer slot 5) as before.
#   TC_ROW_PROOFS=0|1            row proofs (tensor/release/docs/state-commitments.md): 1 builds both cubins
#                                to send, with each committed reply row, its receipt leaf's preimage and audit
#                                path to the certified receipt root (TC/api-proof/v1), adds the sink's row-proof
#                                entries and sets TC_TERM_ROW_PROOFS=1 in the bundle's profile (the driver then
#                                attaches the proof board; the gateway requires a proof for every applied row);
#                                unset or 0, replies as before (TC/api-result/v2 alone).
#   TC_CREDIT=0|1                staked AMBA backs the house maker (tensor/release/docs/markets.md,
#                                "Credit"): 1 builds both cubins with -DTC_CREDIT=1 (the sink executes the
#                                credit line; the ordering module's leader places the credit import, op 7) and sets
#                                TC_TERM_CREDIT=1 in the bundle's profile (the driver then passes the opening's credit
#                                words and exports them: format v5); unset or 0, byte for byte the build without it.
#   TC_ORACLE_CASH=0|1           users' collateral into the oracle and back (tensor/release/docs/oracle.md 8; needs
#                                TC_CREDIT=1): 1 builds both cubins with -DTC_ORACLE_CASH=1 (the sink executes OP_ORACLE_IN
#                                and the payout import OP_ORACLE_OUT; the ordering module admits the cash op and places
#                                the import) and sets TC_TERM_ORACLE_CASH=1 in the bundle's profile (the driver passes the
#                                opening's two oracle words and exports them: format v6); unset or 0, byte for byte the
#                                build without it.
#   TC_MARKET_TRANSFER=0|1       funded Format B shared USDC, with MAX_TRANSFER_MARKETS set to the
#                                deployment capacity (or supply TC_TRANSFER_GROUP, the binary G, to size it).
#   SINK_EXTRA_FLAGS with -DTC_SPOT=1  the AMBA/USDC spot market's sink (TC_SPOT): the engine's switches (TC_ENGINE,
#                                TC_INDEX_PAR, TC_CO_*, and the two that need them) are dropped from the recorded
#                                arguments, so it matches on the S5a walk (a development build: EXPECT=none).
#   SINK_EXTRA_FLAGS with -DTC_UNIFIED=1  the unified engine's sink (TC_UNIFIED): the same switches dropped, its
#                                sections on the scalar S5a walk until the lanes are ported (EXPECT=none).
#   TC_CUDA_ARCH=sm_NN           the cards' SASS target for the ordering, sink, key-holder and ingress cubins
#                                (default sm_86, the RTX 3060/3090 the pinned hashes were made for; e.g. sm_89 for
#                                RTX 4080/4090). Any other value is a development build (EXPECT=none) and is
#                                recorded in the bundle's profile.json ("cuda_arch").
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?usage: build.sh OUT [all|ordering|sink|clock|host]}
what=${2:-all}
case "$what" in all|ordering|sink|clock|host) ;; *) echo "unknown target $what" >&2; exit 2 ;; esac
arch=${TC_CUDA_ARCH:-sm_86}
[[ $arch =~ ^sm_[0-9]{2,3}$ ]] || { echo "TC_CUDA_ARCH is sm_NN (e.g. sm_86, sm_89)" >&2; exit 2; }
if [[ $arch != sm_86 && ${EXPECT:-pinned} != none ]]; then
  echo "TC_CUDA_ARCH=$arch: the pinned hashes are sm_86's; set EXPECT=none" >&2; exit 2
fi
traffic=
if [[ -n ${TC_TRAFFIC_ROOTS:-}${TC_TRAFFIC_SESSIONS:-} ]]; then
  [[ ${TC_TRAFFIC_ROOTS:-} =~ ^[1-9][0-9]*$ && ${TC_TRAFFIC_SESSIONS:-} =~ ^[1-9][0-9]*$ ]] \
    || { echo "TC_TRAFFIC_ROOTS and TC_TRAFFIC_SESSIONS go together (positive integers)" >&2; exit 2; }
  traffic="-DTC_TRAFFIC_ROOTS=$TC_TRAFFIC_ROOTS -DTC_TRAFFIC_SESSIONS=$TC_TRAFFIC_SESSIONS"
fi
if [[ -n ${TC_MARKET_ACCOUNTS:-} ]]; then
  traffic+=" -DTC_MARKET_ACCOUNTS=$TC_MARKET_ACCOUNTS"
fi
if [[ ${TC_CB_100K_SCALE:-0} == 1 ]]; then
  traffic+=" -DTC_CB_100K_SCALE=1"
  for pool in TC_MAX_MARKETS HOT_MARKET_SLOTS; do
    if [[ -n ${!pool:-} ]]; then
      [[ ${!pool} =~ ^[1-9][0-9]*$ ]] || { echo "$pool must be positive" >&2; exit 2; }
      traffic+=" -D$pool=${!pool}"
    fi
  done
  SINK_EXTRA_ENTRIES="${SINK_EXTRA_ENTRIES:+$SINK_EXTRA_ENTRIES,}tc_live_sink_bind_hot_slot,tc_live_sink_bind_compressed_market,tc_live_sink_dehydrate_market,tc_live_sink_hydrate_market,tc_live_sink_market_vram_stats"
fi
if [[ -n ${TC_MARKET_ORDERS:-} ]]; then  # the book's slots (tc.cuh; default 4,096), recorded in the profile below
  traffic+=" -DTC_MARKET_ORDERS=$TC_MARKET_ORDERS"
fi
if [[ ${TC_CB_LAZY_KEY_TABLES:-0} == 1 ]]; then
  hot=${TC_LAZY_HOT_CAP:-1024}
  [[ $hot =~ ^[1-9][0-9]*$ ]] && (( hot >= 64 && (hot & (hot - 1)) == 0 )) \
    || { echo "TC_LAZY_HOT_CAP must be a power of two >= 64" >&2; exit 2; }
  traffic+=" -DTC_CB_LAZY_KEY_TABLES=1 -DTC_LAZY_HOT_CAP=$hot"
fi
for pool in TC_INGRESS_FACT_CAP TC_INGRESS_KEY_CAP TC_OPENED_KEY_POOL TC_ROOT_CHANGE_POOL TC_FALCON_KEY_POOL; do
  if [[ -n ${!pool:-} ]]; then
    [[ ${!pool} =~ ^[1-9][0-9]*$ ]] || { echo "$pool must be positive" >&2; exit 2; }
    traffic+=" -D$pool=${!pool}"
  fi
done
if [[ ${TC_AUTH_MERKLE_AUTHORITY:-0} == 1 ]]; then
  traffic+=" -DTC_AUTH_MERKLE_AUTHORITY=1"
fi
if [[ -n ${TC_TEST_FAUCET:-} ]]; then
  [[ $TC_TEST_FAUCET == 0 || $TC_TEST_FAUCET == 1 ]] || { echo "TC_TEST_FAUCET is 0 or 1" >&2; exit 2; }
  traffic+=" -DTC_TEST_FAUCET=$TC_TEST_FAUCET"
fi
ranges=0
if [[ -n ${TC_RANGES:-} ]]; then
  [[ $TC_RANGES == 0 || $TC_RANGES == 1 ]] || { echo "TC_RANGES is 0 or 1" >&2; exit 2; }
  ranges=$TC_RANGES
  if [[ $ranges == 1 ]]; then
    traffic+=" -DTC_RANGES=1"
    if [[ -n ${PINNED_REUSE:-} ]]; then PINNED_BUILD=" ${PINNED_BUILD:-} sink ordering"; fi
    SINK_EXTRA_ENTRIES="${SINK_EXTRA_ENTRIES:+$SINK_EXTRA_ENTRIES,}tc_live_sink_ranges,tc_live_sink_rg_paths"
  fi
fi

open_clients=0
if [[ -n ${TC_OPEN_CLIENTS:-} ]]; then
  [[ $TC_OPEN_CLIENTS == 0 || $TC_OPEN_CLIENTS == 1 ]] || { echo "TC_OPEN_CLIENTS is 0 or 1" >&2; exit 2; }
  open_clients=$TC_OPEN_CLIENTS
  PINNED_ORDERING_DEFINES="${PINNED_ORDERING_DEFINES:-} -DTC_OPEN_CLIENTS=$TC_OPEN_CLIENTS"
fi

row_proofs=0
if [[ -n ${TC_ROW_PROOFS:-} ]]; then
  [[ $TC_ROW_PROOFS == 0 || $TC_ROW_PROOFS == 1 ]] || { echo "TC_ROW_PROOFS is 0 or 1" >&2; exit 2; }
  row_proofs=$TC_ROW_PROOFS
  if [[ $row_proofs == 1 ]]; then
    traffic+=" -DTC_CB_ROW_PROOFS=1"
    SINK_EXTRA_ENTRIES="${SINK_EXTRA_ENTRIES:+$SINK_EXTRA_ENTRIES,}tc_live_sink_row_proofs,tc_live_sink_row_proof_stats,tc_live_sink_row_tamper,tc_live_sink_row_proof_ring,tc_live_sink_row_proof_pass"
  fi
fi

credit=0
if [[ -n ${TC_CREDIT:-} ]]; then
  [[ $TC_CREDIT == 0 || $TC_CREDIT == 1 ]] || { echo "TC_CREDIT is 0 or 1" >&2; exit 2; }
  credit=$TC_CREDIT
  if [[ $credit == 1 ]]; then
    [[ ${EXPECT:-pinned} == none ]] || { echo "TC_CREDIT=1 is a development build: set EXPECT=none" >&2; exit 2; }
    traffic+=" -DTC_CREDIT=1"   # both cubins, as the other switches above
  fi
fi
oracle_cash=0
if [[ -n ${TC_ORACLE_CASH:-} ]]; then
  [[ $TC_ORACLE_CASH == 0 || $TC_ORACLE_CASH == 1 ]] || { echo "TC_ORACLE_CASH is 0 or 1" >&2; exit 2; }
  oracle_cash=$TC_ORACLE_CASH
  if [[ $oracle_cash == 1 ]]; then
    [[ $credit == 1 ]] || { echo "TC_ORACLE_CASH=1 needs TC_CREDIT=1 (the oracle's totals follow the credit line)" >&2; exit 2; }
    traffic+=" -DTC_ORACLE_CASH=1"   # both cubins
  fi
fi

# The ordering module does not execute futures. Keep these switches sink-local.
if [[ ${TC_RELIST:-0} == 1 ]]; then
  SINK_EXTRA_FLAGS="${SINK_EXTRA_FLAGS:-} -DTC_RELIST=1"
  SINK_EXTRA_ENTRIES="${SINK_EXTRA_ENTRIES:+$SINK_EXTRA_ENTRIES,}tc_live_sink_relist_end_fields"
fi
if [[ -n ${TC_COMPACT_STACK:-} ]]; then
  SINK_EXTRA_FLAGS="${SINK_EXTRA_FLAGS:-} -DTC_COMPACT_STACK=$TC_COMPACT_STACK"
fi
market_transfer=${TC_MARKET_TRANSFER:-0}
case "$market_transfer" in
  1)
    [[ ${TC_COLLATERAL:-1} == 1 && ${TC_FORMAT_B:-1} == 1 && ${TC_TEST_FAUCET:-0} == 0 ]] ||
      { echo "TC_MARKET_TRANSFER needs funded format B with the faucet disabled" >&2; exit 2; }
    if [[ -n ${TC_TRANSFER_GROUP:-} ]]; then
      peers=$(python3 -B - "$here/bundle/driver" "$TC_TRANSFER_GROUP" <<'PYGROUP'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from bridge_validators import parse_group
print(len(parse_group(Path(sys.argv[2]).read_bytes())["peers"]))
PYGROUP
      )
      MAX_TRANSFER_MARKETS=${MAX_TRANSFER_MARKETS:-$peers}
      [[ $MAX_TRANSFER_MARKETS =~ ^[1-9][0-9]*$ && $MAX_TRANSFER_MARKETS -ge $peers ]] ||
        { echo "the transfer registry exceeds its allocation" >&2; exit 2; }
    fi
    [[ ${MAX_TRANSFER_MARKETS:-} =~ ^[1-9][0-9]*$ ]] ||
      { echo "set MAX_TRANSFER_MARKETS to the deployment registry capacity" >&2; exit 2; }
    [[ -n ${TC_TRAFFIC_ROOTS:-} ]] || { echo "transfers require funded service traffic dimensions" >&2; exit 2; }
    traffic+=" -DTC_COLLATERAL=1 -DTC_FORMAT_B=1 -DTC_MARKET_TRANSFER=1 -DMAX_TRANSFER_MARKETS=$MAX_TRANSFER_MARKETS -DTC_SERVICE_OPENING=1"
    SINK_EXTRA_ENTRIES="${SINK_EXTRA_ENTRIES:+$SINK_EXTRA_ENTRIES,}tc_live_sink_transfer_journal,tc_live_sink_transfer_recover,tc_live_sink_upgrade_transfer,tc_live_sink_transfer_replay_mode,tc_live_sink_transfer_replay_range,tc_live_sink_transfer_replay_end,tc_live_sink_transfer_cut,tc_live_sink_bridge_config,tc_live_sink_bridge_turn,tc_live_sink_bridge_opened,tc_live_sink_checkpoint_size,tc_live_sink_checkpoint_layout,tc_live_sink_checkpoint_attach,tc_live_sink_checkpoint_stats,tc_live_sink_checkpoint_committed,tc_live_sink_authority,tc_live_sink_root_leaves,tc_live_sink_open_sessions,tc_live_sink_check_opening,tc_live_sink_end_fields"
    # The native archive library and both device ABIs are a single profile. Reuse the clock independently.
    if [[ -n ${PINNED_REUSE:-} ]]; then PINNED_BUILD="${PINNED_BUILD:-} host sink ordering"; fi
    ;;
  0) ;;
  *) echo "TC_MARKET_TRANSFER is 0 or 1" >&2; exit 2 ;;
esac

pick() { # <explicit value> <candidate dirs...>: the first existing one
  local given=$1; shift
  if [[ -n $given ]]; then echo "$given"; return; fi
  local c
  for c; do [[ -d $c ]] && { echo "$c"; return; }; done
  echo "$1"
}
cuda=$(pick "${TENSOR_CUDA_HOME:-}" /usr/local/cuda-12.9 /usr/local/cuda)
gpunetio=${PINNED_GPUNETIO:-0}
[[ $gpunetio == 0 || $gpunetio == 1 ]] || { echo "PINNED_GPUNETIO is 0 or 1" >&2; exit 2; }
doca=
if [[ $gpunetio == 1 ]]; then doca=${TENSOR_GPUNETIO_ROOT:?PINNED_GPUNETIO=1 needs TENSOR_GPUNETIO_ROOT (the pinned DOCA 3.5 headers)}; fi
nvcc=$cuda/bin/nvcc
version=$("$nvcc" --version | tail -2 | tr '\n' ' ')
case "$version" in
  *V12.9.86*) ;;
  *) [[ ${PINNED_ANY_CUDA:-0} == 1 ]] || { echo "need CUDA 12.9.86, found: $version" >&2; exit 1; } ;;
esac
if [[ $gpunetio == 1 ]]; then (cd "$doca" && sha256sum --check --status "$here/ordering/scripts/gpunetio-headers.sha256"); fi

if [[ $what == all ]]; then test ! -e "$out" || { echo "$out exists" >&2; exit 1; }; fi
mkdir -p "$out/bin" "$out/driver"
out=$(cd "$out" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/pinned-build.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/tmp"
fresh() { test ! -e "$1" || { echo "refusing to overwrite $1" >&2; exit 1; }; }
split=
if [[ -n ${PINNED_SPLIT_COMPILE:-} ]]; then
  [[ ${EXPECT:-pinned} == none ]] || { echo "PINNED_SPLIT_COMPILE is for development builds (EXPECT=none)" >&2; exit 1; }
  split="--split-compile ${PINNED_SPLIT_COMPILE}"
fi

# nvcc seeds the names of internal-linkage device symbols (_INTERNAL_xxxxxxxx_,
# _GLOBAL__N__xxxxxxxx_) from the absolute path of the main source file. The
# pinned cubins were compiled at tmpfs and cache paths that no longer exist, so
# this wrapper runs nvcc's own command list (nvcc -dryrun) with the source path
# given to cicc replaced by the original one. Nothing else changes; with
# PINNED_PLAIN_NVCC=1 nvcc runs directly and only that 8-hex seed differs.
# Usage: PINNED_REAL_SRC=<file passed to nvcc> PINNED_ORIG_SRC=<original path> nvcc-at <nvcc args>
cat > "$work/nvcc-at" <<NVCC
#!/usr/bin/env bash
set -euo pipefail
if [[ \${PINNED_PLAIN_NVCC:-0} == 1 ]]; then exec "$nvcc" "\$@"; fi
script=\$(mktemp "$work/tmp/nvcc-at.XXXXXX")
"$nvcc" -dryrun "\$@" 2> "\$script.dry"
python3 -I - "\$script.dry" "\$script" "\$PINNED_REAL_SRC" "\$PINNED_ORIG_SRC" <<'PY'
import re, shlex, sys
dry, script, real, orig = sys.argv[1:]
lines, swapped = [], 0
for line in open(dry).read().splitlines():
    if not line.startswith("#\$ "):
        continue
    line = line[3:]
    env = re.match(r"^([A-Za-z_]+)=(.*)\$", line)
    if env:
        lines.append(f"export {env.group(1)}={shlex.quote(env.group(2).strip())}")
        continue
    for option in ("--orig_src_file_name", "--orig_src_path_name"):
        old = f'{option} "{real}"'
        swapped += line.count(old)
        line = line.replace(old, f'{option} "{orig}"')
    lines.append(line)
if swapped == 0:
    sys.exit(f"nvcc-at: no --orig_src option named {real}")
open(script, "w").write("set -e\n" + "\n".join(lines) + "\n")
PY
bash "\$script"
NVCC
chmod +x "$work/nvcc-at"
ordering_orig=/run/user/1001/core-b-adjacent-repair.Tt1ZXH/tree/crates/tensor-gpu/kernels/protocol/core_b_term_bridge_selftest.cu
# The sink's recorded argument names .../latency-independent-commit-publication-3060/tensor/...;
# that "tensor" was a symlink and nvcc records the resolved path.
sink_orig=/dev/shm/tensor-independent-commit-publication-v1/tensor/tests/core_b_live_sink.cu

# Ordering cubin: what the cache's packed-rebuild/build-source.sh did for the
# "adjacent" variant, on the already patched tree (v1 snapshot + window,
# packed, four-waves, adjacent patches). nvcc emits PTX for sm_86 with
# TC_CB_TERM_INLINE_WAL_PREPARE=1, then ptxas -O1 makes the cubin.
build_ordering() {
  local image=$out/bin/source-core-b-adjacent-3060.cubin
  fresh "$image"
  local grant_entry=''
  if [[ " ${PINNED_ORDERING_DEFINES:-} " == *' -DTC_CB_EDGE_GRANT_FORWARD=1 '* ]]; then
    grant_entry=',tc_term_edge_grant_forward'
  fi
  if [[ " ${PINNED_ORDERING_DEFINES:-} " == *' -DTC_CB_TERM_RANGE_RING=1 '* ]]; then
    grant_entry+=',tc_term_busy_stats'  # the ring's BUSY replies (core_b_external_api_source.cuh)
  fi
  if [[ " ${PINNED_ORDERING_DEFINES:-} " == *' -DTC_WORM_GUARD=1 '* ]]; then
    grant_entry+=',tc_term_worm_placement_stats,tc_term_worm_source,tc_term_worm_vote_stats,tc_term_worm_sealed'  # TC_WORM_GUARD
    if [[ " ${PINNED_ORDERING_DEFINES:-} " == *' -DTC_OPEN_CLIENTS=1 '* ]]; then grant_entry+=',tc_term_worm_operator'; fi
  fi
  if [[ $market_transfer == 1 ]]; then grant_entry+=',tc_term_transfer_profile,tc_term_bridge_attach,tc_term_bridge_turn'; fi
  if [[ " ${PINNED_ORDERING_DEFINES:-} " == *' -DTC_WORM_VM=1 '* ]]; then
    grant_entry+=',tc_term_worm_vm_ticks'  # TC_WORM_VM: the leader's tick groups (core_b_external_api_receive.cuh)
    grant_entry+=',tc_term_worm_vm_arm'    # and its idle ticks, armed by the driver (worm_vm_host.py Arm)
    # an open leader names the operator as the groups' client (the guard's entry, when the guard is not built)
    if [[ " ${PINNED_ORDERING_DEFINES:-} " == *' -DTC_OPEN_CLIENTS=1 '* && \
          " ${PINNED_ORDERING_DEFINES:-} " != *' -DTC_WORM_GUARD=1 '* ]]; then grant_entry+=',tc_term_worm_operator'; fi
  fi
  cat > "$work/nvcc-ptx" <<NVCC
#!/usr/bin/env bash
set -euo pipefail
args=()
for arg; do
  case "\$arg" in
    -cubin) args+=(-ptx) ;;
    -arch=sm_80) args+=(-arch=$arch) ;;
    --entries=*) args+=("\$arg$grant_entry") ;;
    *) args+=("\$arg") ;;
  esac
done
exec "$work/nvcc-at" -DTC_CB_TERM_INLINE_WAL_PREPARE=1 ${PINNED_ORDERING_DEFINES:-} $traffic ${split:-} "\${args[@]}"
NVCC
  chmod +x "$work/nvcc-ptx"
  (
    while read -r name; do unset "$name"; done < <(compgen -e | grep '^TC_TERM_BUILD_' || true)
    export TC_TERM_BUILD_GRID_RETAINED_STAGE=1 TC_TERM_BUILD_GRID_HEADER_PLAN=1 TC_TERM_BUILD_TAP1_RX=1
    export TC_TERM_BUILD_EXTERNAL_API=1 TC_TERM_BUILD_EAGER_EXEC=1 TC_TERM_BUILD_EXEC_SPILL=1 TC_TERM_BUILD_EXEC_WIDTH=8192
    export TC_TERM_BUILD_FLIGHT=8 TC_TERM_BUILD_REUSE_PREPARE=1 TC_TERM_BUILD_REUSE_PROPOSAL=1
    export TC_TERM_BUILD_BATCH_BODY_VERIFY=1 TC_TERM_BUILD_WARP_COLLECTOR=1 TC_TERM_BUILD_LONG_CORPUS=1
    export TC_TERM_BUILD_API_GRID_RX=1 TC_TERM_BUILD_EXTENDED_CORPUS=${PINNED_EXTENDED_CORPUS:-1} TC_TERM_BUILD_API_WORD_PREFIX=0
    export TMPDIR=$work/tmp TENSOR_NVCC=$work/nvcc-ptx TC_TERM_BUILD_GPUNETIO=$gpunetio
    if [[ $gpunetio == 1 ]]; then export TENSOR_GPUNETIO_ROOT=$doca; else unset TENSOR_GPUNETIO_ROOT; fi
    export PINNED_REAL_SRC=$here/ordering/crates/tensor-gpu/kernels/protocol/core_b_term_bridge_selftest.cu
    export PINNED_ORIG_SRC=$ordering_orig
    bash "$here/ordering/tests/cb_term_fixture_build.sh" live-stream "$work/source.ptx"
  )
  mkdir -p "$out/build"
  install -m 0644 "$work/source.ptx" "$out/build/source-core-b-adjacent-3060.ptx"
  "$cuda/bin/ptxas" -arch "$arch" -O1 "$work/source.ptx" -o "$work/source.cubin"
  install -m 0644 "$work/source.cubin" "$image"
  build_key_holder
}

# The validators' key holders' card module (protocol/key_holder.cu; pinned/bundle/driver/validator_keys.py --card):
# hot-key grants made on the card that holds the validator's keys. Small and standalone.
build_key_holder() {
  local image=$out/bin/key-holder-3060.cubin
  fresh "$image"
  (cd "$here/ordering/crates/tensor-gpu/kernels" &&
     "$nvcc" -cubin -std=c++17 -O3 -arch="$arch" protocol/key_holder.cu -o "$work/key-holder.cubin")
  install -m 0644 "$work/key-holder.cubin" "$image"
}

# Execution cubin: one nvcc call with the recorded argument list, the source
# path pointed at the pinned sink tree and the recorded DOCA include paths
# replaced by -DTC_GPUNETIO=0 (with PINNED_GPUNETIO=1: pointed at $doca).
build_sink() {
  local image=$out/bin/sink-private-fast-commit-3060.cubin
  fresh "$image"
  local args=()
  mapfile -d '' args < <(python3 -I - "$here" "$doca" "$work/sink.cubin" "${SINK_EXTRA_ENTRIES:-}" "${SINK_EXTRA_FLAGS:-} $traffic" "$arch" <<'PY'
import json, os, sys
here, doca, target, entries, flags, arch = sys.argv[1:]
old_doca = "/opt/doca-3.5.0098"  # the DOCA prefix recorded in sink-original-nvcc-arguments.json
args = json.load(open(f"{here}/sink-original-nvcc-arguments.json"))
out = []
for i, arg in enumerate(args):
    if not doca and (arg == "-I" and args[i + 1].startswith(old_doca) or args[i - 1] == "-I" and arg.startswith(old_doca)):
        if arg != "-I" and "-DTC_GPUNETIO=0" not in out:
            out.append("-DTC_GPUNETIO=0")  # in place of the DOCA include paths: no NVIDIA DOCA (net/no_gpunetio.cuh)
        continue
    if i and args[i - 1] == "-o":
        arg = target
    elif arg.endswith("/tensor/tests/core_b_live_sink.cu"):
        arg = f"{here}/sink/tests/core_b_live_sink.cu"
    elif arg.startswith(old_doca):
        arg = doca + arg[len(old_doca):]
    elif arg.startswith("--entries=") and entries:
        arg = "--entries=" + ",".join(dict.fromkeys((arg[len("--entries="):] + "," + entries).split(",")))
    elif arg == "-arch=sm_86":
        arg = f"-arch={arch}"
    elif arg == "-DTC_CB_TERM_EXTENDED_CORPUS=1" and os.environ.get("PINNED_EXTENDED_CORPUS", "1") == "0":
        continue  # 513 ranges (TC_CB_TERM_LONG_CORPUS), as the ordering build
    out.append(arg)
assert out.count(target) == 1 and out.count(f"{here}/sink/tests/core_b_live_sink.cu") == 1
assert not any(arg.startswith(old_doca) for arg in out) if not doca else "-DTC_GPUNETIO=0" not in out
if flags:
    extra = flags.split()
    if any(arg.startswith("-Xptxas=-O") for arg in extra):
        out = [arg for arg in out if not arg.startswith("-Xptxas=-O")]
    if "-DTC_SPOT=1" in extra or "-DTC_UNIFIED=1" in extra:
        # The spot market (TC_SPOT; docs/markets.md): its sink matches on the S5a
        # walk, so the engine and the futures' margin machinery built on it are left out (each refuses TC_SPOT until
        # ported: engine/window.cuh, contested.cuh, tc/switches_core_b.cuh), with the two switches that need them.
        # The unified engine (TC_UNIFIED; the unified contract section 14) the same way: its
        # sections run on the scalar S5a walk until the lanes are ported (slice U3).
        strip = ("-DTC_ENGINE", "-DTC_ENGINE_RESIDENT", "-DTC_INDEX_PAR", "-DTC_CB_EXEC_OPENING_MAP",
                 "-DTC_CB_EXEC_OVERLAP_AUTH_MATCH", "-DTC_PACKED_PENDING_REPLACE")
        if "-DTC_UNIFIED=1" in extra:
            # The unified engine's state root is the engine root from its kept trees (commitment/unified.cuh, through
            # auth::commitment_kept): the market's grid root accelerations over MarketState are left out too.
            strip += ("-DTC_BOOK_ROOT_GRID", "-DTC_CB_GRID_C2_PRICE", "-DTC_CB_DISJOINT_ROOT_FORESTS",
                      "-DTC_CB_PARALLEL_KEPT_SLOTS")
        out = [arg for arg in out if arg.split("=")[0] not in strip and not arg.startswith("-DTC_CO_")]
        extra = [arg for arg in extra if arg.split("=")[0] not in strip and not arg.startswith("-DTC_CO_")]
        # The engine's own kernels (engine/five_stack.cuh, bilateral_tick.cuh) are not in such a sink: the driver calls
        # them only with TC_TERM_LIVE_FIVE_STACK or TC_TERM_LIVE_BILATERAL set, which a spot profile leaves unset.
        gone = {"tc_stack_enable", "tc_stack_engagement", "tc_bilateral_control", "tc_bilateral_stats"}
        if "-DTC_UNIFIED=1" in extra:
            # TC_CB_PARALLEL_KEPT_SLOTS is stripped above, and with it its counter kernel: the driver runs it only with
            # TC_TERM_TEST_KEPT_SLOT_STATS=1, which production's profiles keep off. ptxas refuses an --entries name
            # the module does not define (the first card run of the unified bundle, 10 December).
            gone.add("tc_live_kept_slot_stats")
        out = ["--entries=" + ",".join(n for n in arg[len("--entries="):].split(",") if n not in gone)
               if arg.startswith("--entries=") else arg for arg in out]
    at = out.index(f"{here}/sink/tests/core_b_live_sink.cu")
    out[at:at] = extra
sys.stdout.write("\0".join(out) + "\0")
PY
  )
  TMPDIR=$work/tmp PINNED_REAL_SRC=$here/sink/tests/core_b_live_sink.cu PINNED_ORIG_SRC=$sink_orig \
    "$work/nvcc-at" ${split:-} "${args[@]}"
  install -m 0644 "$work/sink.cubin" "$image"
}

# Observer clock: tests/core_b_live_clock.cu (identical in both snapshots). sm_80 SASS runs on every 8.x card (the
# 30- and 40-series), so those builds keep it byte for byte; another major version (Blackwell's sm_120, 2 December:
# cuModuleLoad error 209, no binary for the GPU) gets the cards' own arch.
build_clock() {
  fresh "$out/bin/receipt-clock.cubin"
  mkdir -p "$work/clock"
  cp "$here/ordering/tests/core_b_live_clock.cu" "$work/clock/"
  local clock_arch=sm_80
  [[ $arch == sm_8? ]] || clock_arch=$arch
  (cd "$work/clock" && TMPDIR=$work/tmp "$nvcc" -cubin -arch=$clock_arch core_b_live_clock.cu -o clock.cubin)
  install -m 0644 "$work/clock/clock.cubin" "$out/bin/receipt-clock.cubin"
}

# Host pieces. Names and working directories matter: the object files record
# the source file name, so each is compiled under the name it was built with.
build_host() {
  local f
  for f in bin/cb-term-api-body-bound-gap-3060 bin/libudp-wire-clock-3060.so \
           bin/libastra-tap1-ready-wal-64accbef.so bin/libastra-tap1-archive-ready.so \
           bin/libterm-mapped-echo-integration.so driver/libnotice-graph.so driver/ingress-probe-sm86.cubin \
           bin/rx-ingest.cubin bin/libnodisk-vote.so; do
    fresh "$out/$f"
  done
  local h=$work/host
  mkdir -p "$h/tests/bridge" "$h/crates/tensor-gpu/kernels/net"
  cp "$here/host/cb_term_api_body_bound.cc" "$here/host/atomics.c" "$here/host/mapped_echo_atomic.c" \
     "$here/host/notice-graph.cc" "$here/host/ingress-probe.cu" "$here/host/bootstrap_tcp.h" "$h/"
  cp "$here/host/native_vote.c" "$h/native.c"
  cp "$here/host/nodisk_vote.c" "$h/"
  cp "$here/host/udp_bridge.cc" "$here/host/rx_ring_abi.h" "$here/host/bootstrap_tcp.h" "$h/tests/bridge/"
  cp -R "$here/host/udp_bridge" "$h/tests/bridge/"  # udp_bridge.cc's parts (its #include "udp_bridge/...")
  cp "$here/ordering/crates/tensor-gpu/kernels/net/wire_abi.h" "$h/crates/tensor-gpu/kernels/net/"
  (
    cd "$h"
    c++ -std=c++17 -O2 -pthread cb_term_api_body_bound.cc -lcrypto -o client
    g++ -std=c++17 -O2 -fPIC -shared -pthread -I"$cuda/include" tests/bridge/udp_bridge.cc \
        -L"$cuda/lib/stubs" -lcuda -o bridge.so
    gcc -shared -O2 -fPIC native.c -o wal.so
    gcc -shared -O2 -fPIC nodisk_vote.c -o nodisk.so -lpthread  # TC_TERM_NODISK only; not in the tag's image
    gcc -shared -O2 -fPIC -nostdlib atomics.c -o archive.so
    gcc -shared -O2 -fPIC mapped_echo_atomic.c -o echo.so
    g++ -O3 -shared -fPIC -I"$cuda/include" notice-graph.cc -L"$cuda/lib/stubs" -lcuda -o notice.so
    TMPDIR=$work/tmp "$nvcc" -cubin -arch="$arch" ingress-probe.cu -o probe.cubin
    # The mapped receive ring's ingest kernel (not in the
    # pinned image; the tag's profile never loads it).
    TMPDIR=$work/tmp "$nvcc" -cubin -arch="$arch" -O3 -Itests/bridge "$here/host/rx_ingest.cu" -o ingest.cubin
  )
  install -m 0755 "$h/client" "$out/bin/cb-term-api-body-bound-gap-3060"
  install -m 0755 "$h/bridge.so" "$out/bin/libudp-wire-clock-3060.so"
  install -m 0755 "$h/wal.so" "$out/bin/libastra-tap1-ready-wal-64accbef.so"
  install -m 0755 "$h/nodisk.so" "$out/bin/libnodisk-vote.so"
  install -m 0755 "$h/archive.so" "$out/bin/libastra-tap1-archive-ready.so"
  install -m 0755 "$h/echo.so" "$out/bin/libterm-mapped-echo-integration.so"
  install -m 0755 "$h/notice.so" "$out/driver/libnotice-graph.so"
  install -m 0644 "$h/probe.cubin" "$out/driver/ingress-probe-sm86.cubin"
  install -m 0644 "$h/ingest.cubin" "$out/bin/rx-ingest.cubin"
}

# Copy one part's artifacts from PINNED_REUSE instead of compiling them.
reuse() {
  local f files=()
  case "$1" in
    host) files=(bin/cb-term-api-body-bound-gap-3060 bin/libudp-wire-clock-3060.so
                 bin/libastra-tap1-ready-wal-64accbef.so bin/libastra-tap1-archive-ready.so
                 bin/libterm-mapped-echo-integration.so driver/libnotice-graph.so driver/ingress-probe-sm86.cubin) ;;
    clock) files=(bin/receipt-clock.cubin) ;;
    sink) files=(bin/sink-private-fast-commit-3060.cubin) ;;
    ordering) files=(bin/source-core-b-adjacent-3060.cubin); mkdir -p "$out/build" ;;
  esac
  for f in "${files[@]}"; do fresh "$out/$f"; cp -p "$PINNED_REUSE/$f" "$out/$f"; done
  if [[ $1 == ordering ]]; then   # a bundle from before the key holders has none: build it
    if [[ -e $PINNED_REUSE/bin/key-holder-3060.cubin ]]; then
      fresh "$out/bin/key-holder-3060.cubin"; cp -p "$PINNED_REUSE/bin/key-holder-3060.cubin" "$out/bin/"
    else build_key_holder; fi
  fi
}
part() { # part: build it, or reuse it when PINNED_REUSE is set and PINNED_BUILD does not name it
  if [[ -n ${PINNED_REUSE:-} && " ${PINNED_BUILD:-} " != *" $1 "* ]]; then reuse "$1"; else "build_$1"; fi
}

case "$what" in
  all) part host; part clock; part sink; part ordering ;;
  ordering) build_ordering ;;
  sink) build_sink ;;
  clock) build_clock ;;
  host) build_host ;;
esac

if [[ $what == all ]]; then
  # The runtime bundle: the pinned text files, then a SHA256SUMS over every
  # file, written the way stage-adjacent.py wrote the stress bundle's.
  cp -R "$here/bundle/." "$out/"
  if [[ -n ${PINNED_PROFILE_OVERLAY:-} ]]; then
    python3 -I - "$out/profile.json" "$PINNED_PROFILE_OVERLAY" <<'PY'
import json, sys
profile, overlay = sys.argv[1:]
data = json.load(open(profile))
data["environment"].update(json.load(open(overlay))["environment"])
open(profile, "w").write(json.dumps(data, indent=2) + "\n")
PY
  fi
  spot=0
  [[ " ${SINK_EXTRA_FLAGS:-} " == *' -DTC_SPOT=1 '* ]] && spot=1
  unified=0
  [[ " ${SINK_EXTRA_FLAGS:-} " == *' -DTC_UNIFIED=1 '* ]] && unified=1
  python3 -I - "$out/profile.json" "$open_clients" "$row_proofs" "${TC_MARKET_ORDERS:-}" "$arch" "$credit" \
    "$oracle_cash" "$market_transfer" "${MAX_TRANSFER_MARKETS:-0}" "$spot" "${TC_RELIST:-0}" "$ranges" "$unified" <<'PY'
import json, sys
profile, open_clients, row_proofs, orders, arch, credit, oracle_cash, transfer, capacity, spot, relist, ranges, unified = sys.argv[1:]
data = json.load(open(profile))
if relist == "1":
    data["environment"]["TC_TERM_RELIST"] = "1"
    data["environment"]["TC_STACK_BYTES"] = "fit"
data["market_transfer"] = int(transfer)
data["environment"]["TC_TERM_MARKET_TRANSFER"] = transfer
if transfer == "1":
    data["max_transfer_markets"] = int(capacity)
    data["bridge_board_version"] = 3
    # No disk on the voting path (TC_TERM_NODISK) is allowed: a debit leaves a validator as a signed fact only once
    # one of its certified checkpoints holds it (bundle/driver/bridge_validators.py BoardHost.covered), so a chain
    # reopened from a checkpoint after a whole-box power loss holds every debit a destination could have credited.
    data["environment"].update(TC_SERVICE_OPENING="1", TC_TERM_LIVE_ROLE="all", TC_TERM_FUNDED_PACKED_ARCHIVE="0",
                               TC_TERM_TAP1_RX_MASK="0", TC_TERM_TAP1_PROFILE_MASK="0")
if credit == "1" or "TC_TERM_CREDIT" in data["environment"]:
    data["environment"]["TC_TERM_CREDIT"] = credit   # the driver's half: the opening's and the export's credit words
if oracle_cash == "1" or "TC_TERM_ORACLE_CASH" in data["environment"]:
    data["environment"]["TC_TERM_ORACLE_CASH"] = oracle_cash   # the driver's half: the oracle's two words (format v6)
if arch != "sm_86":
    data["cuda_arch"] = arch  # the cubins' SASS target (TC_CUDA_ARCH); absent: sm_86
if open_clients == "1" or "TC_TERM_OPEN_CLIENTS" in data["environment"]:
    data["environment"]["TC_TERM_OPEN_CLIENTS"] = open_clients  # the driver's half of the build's switch
if row_proofs == "1" or "TC_TERM_ROW_PROOFS" in data["environment"]:
    data["environment"]["TC_TERM_ROW_PROOFS"] = row_proofs      # the driver's and the gateway's half
if ranges == "1":
    data["environment"]["TC_TERM_RANGES"] = "1"
if orders:
    data["environment"]["TC_MARKET_ORDERS"] = orders  # the book's slots: the driver's and the gateway's capacity
if spot == "1":
    # A spot sink (TC_SPOT): no engine, so none of its modes (their kernels are not in the module). Its background
    # checkpoints are the profile's, as every market's (the sink's spot layout: checkpoint_export.SPOT_LAYOUT,
    # docs/markets.md).
    data["spot"] = 1
    for name in ("TC_TERM_LIVE_FIVE_STACK", "TC_TERM_LIVE_BILATERAL"):
        data["environment"].pop(name, None)
    # Its card memory (docs/markets.md), sized for AMBA's volume, the
    # spot bundle's alone (the futures keep every throughput setting; no production profile names these, so the spot
    # market's term takes them from its bundle):
    # - the per-thread stack every thread of the card reserves (limit x 80 SMs x 1,536) at the spot sink's deepest
    #   frame, tc_live_sink_pipeline_drain's 9,272 bytes (sm_89, CUDA 12.9): 9,472 (12,288 reserved 1,440 MiB a process,
    #   9,472 reserves 1,110); the validator's driver refuses a module with a deeper frame at load
    #   (gpu_fixture_driver.check_stack), never runs it short;
    # - the leader's inbound API ring: 16,384 records a lane (two lanes of 1,536-byte records: 48 MiB, not 768);
    # - the leader's API source ring: 32 slots (the range ring's least; each up to a range's 2 MiB arena).
    # The client role's stack is every bundle's (TC_STACK_BYTES_CLIENT=fit, pinned/bundle/profile.json).
    data["environment"].update(TC_STACK_BYTES="9472", TC_TERM_API_RX_CAPACITY="16384", TC_TERM_API_SOURCE_SLOTS="32")
if unified == "1":
    # The unified engine's sink (TC_UNIFIED; the unified contract section 14): no futures
    # engine either, so none of its modes. At step A it is the AMBA market's pipeline in the spot bundle's place
    # (contract section 18), so it takes the spot bundle's card memory (the stack at the same deepest frame, the
    # leader's API rings), and the driver and the replay take the engine's sizes from its flags.
    data["unified"] = 1
    for name in ("TC_TERM_LIVE_FIVE_STACK", "TC_TERM_LIVE_BILATERAL"):
        data["environment"].pop(name, None)
    data["environment"].update(TC_STACK_BYTES="9472", TC_TERM_API_RX_CAPACITY="16384", TC_TERM_API_SOURCE_SLOTS="32")
    import os, re
    flags = os.environ.get("SINK_EXTRA_FLAGS", "")
    for define, name in (("TC_UNIFIED_SECTIONS", "TC_TERM_UNIFIED_SECTIONS"),
                         ("TC_UNIFIED_FUTURE_SLOTS", "TC_TERM_UNIFIED_FUTURE_SLOTS")):
        found = re.findall(r"-D" + define + r"=(\d+)", flags)
        if found:
            data["environment"][name] = found[-1]
    # The spot house (contract 21, TC_UNIFIED_SPOT_HOUSE): the 35-word section header the driver, the replay and the
    # gateway read (unified_state.spot_house).
    if re.findall(r"-DTC_UNIFIED_SPOT_HOUSE=1\b", flags):
        data["environment"]["TC_TERM_UNIFIED_SPOT_HOUSE"] = "1"
open(profile, "w").write(json.dumps(data, indent=2) + "\n")
PY
  mv "$out/build" "$work/build"
  python3 -I - "$out" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
root = Path(sys.argv[1])
rows = [f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}"
        for p in sorted(root.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY
  mkdir -p "$out.build"
  if compgen -G "$work/build/*" > /dev/null; then mv "$work/build/"* "$out.build/"; fi  # empty when the ordering cubin was reused
  check_root=$work/check
  mkdir -p "$check_root"
  ln -s "$out/bin" "$check_root/bin"; ln -s "$out/driver" "$check_root/driver"; ln -s "$out.build" "$check_root/build"
else
  check_root=$out
fi

echo "nvcc: $version"
status=0
if [[ ${EXPECT:-pinned} == none ]]; then
  echo "EXPECT=none: development image, not compared with $here/expected.sha256:"
  # Single targets (sink, clock, host) have no build/ directory: list only what exists.
  (cd "$check_root" && find -L $(for d in bin driver build; do [[ -e $d ]] && echo "$d"; done) -type f \
     \( -name '*.cubin' -o -name '*.so' -o -name '*.ptx' -o -name 'cb-term-*' \) -exec sha256sum {} + | sort -k2)
else
  echo "compare with $here/expected.sha256:"
  (cd "$check_root" && sha256sum --check --ignore-missing "$here/expected.sha256") || status=$?
fi
if [[ $what == all ]]; then
  echo "bundle: $out (bin/cb-term-api-body-bound-replies-3060, the v1 client, is not rebuilt: no source; the profile does not run it)"
  echo "intermediate PTX: $out.build/"
fi
exit "$status"
