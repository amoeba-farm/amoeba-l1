#!/usr/bin/env bash
# Build the four-RTX-3060, 1,024-account card-ordered qualification profile.
# Supply PINNED_REUSE to reuse a previous bundle's clock.
# TC_TEST_FAUCET=1 compiles the test faucet in (dev and tests); unset or 0, out (pinned/build.sh; production profile).
# TC_OPEN_CLIENTS=1 builds the leader for any client (pinned/build.sh; production profile).
# TC_CREDIT=1 builds the credit line into both cubins (pinned/build.sh: staked AMBA backs the house maker,
# docs/markets.md; the production-credit profile); unset or 0, the build without it.
# TC_ORACLE_CASH=1 (with TC_CREDIT=1) builds oracle cash into both cubins (pinned/build.sh; docs/oracle.md;
# the production-credit profile); unset or 0, the build without it.
set -euo pipefail
out=${1:?usage: build-sparse-arrival.sh NEW_OUTPUT_DIRECTORY}
[[ ${TC_CREDIT:-0} == 0 || ${TC_CREDIT:-0} == 1 ]] || { echo "TC_CREDIT is 0 or 1" >&2; exit 2; }
[[ ${TC_ORACLE_CASH:-0} == 0 || ${TC_ORACLE_CASH:-0} == 1 ]] || { echo "TC_ORACLE_CASH is 0 or 1" >&2; exit 2; }
cb=$(cd -- "$(dirname -- "$0")/.." && pwd)
# Genesis binds the public root roster. Keep the measured signed requests
# intact when qualifying another existing roster.
export EXPECT=none TC_TRAFFIC_ROOTS=${TC_TRAFFIC_ROOTS:-1024} TC_TRAFFIC_SESSIONS=${TC_TRAFFIC_SESSIONS:-2048}
if (( TC_TRAFFIC_ROOTS > 1024 )); then
  cap=1024
  while (( cap < TC_TRAFFIC_ROOTS )); do cap=$(( cap * 2 )); done
  export TC_MARKET_ACCOUNTS=${TC_MARKET_ACCOUNTS:-$cap}
  # TC_WIDE_BOOK=1: four resting-order slots a market account (tc.cuh TC_MARKET_ORDERS; 524,288 at 100,000).
  # Off by default (4,096): the wide book is not yet cleared on the cards (docs/runtime.md).
  if [[ ${TC_WIDE_BOOK:-0} == 1 ]]; then export TC_MARKET_ORDERS=${TC_MARKET_ORDERS:-$(( 4 * TC_MARKET_ACCOUNTS ))}; fi
  export TC_CB_100K_SCALE=${TC_CB_100K_SCALE:-1}
  export TC_CB_LAZY_KEY_TABLES=${TC_CB_LAZY_KEY_TABLES:-1}
  export TC_AUTH_MERKLE_AUTHORITY=${TC_AUTH_MERKLE_AUTHORITY:-1}
  export TC_CB_INDEX_RECEIPT_QUERIES=${TC_CB_INDEX_RECEIPT_QUERIES:-1}
  export TC_CB_INDEX_QUERY_KEYS=${TC_CB_INDEX_QUERY_KEYS:-1}
  export TC_CB_SPARSE_NORMALIZATION=${TC_CB_SPARSE_NORMALIZATION:-1}
fi
ordering=(
  TC_CB_TERM_ARRIVAL TC_CB_TERM_ARRIVAL_MIXED TC_CB_TERM_MIXED_LEASE_CLOSE
  TC_CB_TERM_MAILBOX_BODY_GROUPS TC_CB_TERM_MIXED_NATIVE_RX TC_CB_TERM_ARRIVAL_INTERIOR
  TC_CB_TERM_MIXED_API_GRID_RX TC_CB_TERM_MIXED_BULK_LEASE TC_CB_TERM_MIXED_RETAIN_HEAD
  TC_CB_TERM_MIXED_EXTENT_REPAIR TC_CB_TERM_MIXED_GRID_PREFIX TC_CB_TERM_MIXED_SPAN_TX
)
sink=(
  TC_PACKED_ENDPOINT_LOCAL_WIDTH TC_PACKED_CAPACITY_SHAPE TC_PACKED_VISIT_REDUCTION
  TC_CB_TEST_PARALLEL_OPENING TC_CB_ROLLING_FRAME_PREHASH TC_PACKED_ENDPOINT_UPPER
  TC_PACKED_PENDING_REPLACE TC_PACKED_OCCUPANCY_SUMMARY TC_CB_TERM_MAILBOX_BODY_GROUPS
  TC_PARSED_TRADE_ID TC_CB_FROZEN_TRADE_FACTS TC_CB_FROZEN_TRADE_PROJECTION
  TC_PACKED_SHARED_ENDPOINTS TC_CB_DIRECT_ROLL_CUTS TC_CB_CUT_BANK_AHEAD
  TC_CB_TERM_OVERLAP_INGRESS_SEAL TC_CB_DISJOINT_ROOT_FORESTS TC_CB_SPARSE_RETRY_FACTS
  TC_CB_SPARSE_ADMISSION TC_CB_SPARSE_UNRESOLVED_TRADE TC_CB_SPARSE_NONCE_CONFLICT
  TC_CB_SPARSE_GRANT_RETRY TC_CB_MIXED_SPARSE_NONCE TC_CB_PARALLEL_KEPT_SLOTS
  TC_CB_REFUSAL_EQUIVALENCE
)
# Controls apply_with refuses (a replayed grant, a bad root signature, a keyless slot) are no barrier
# (30 November; parallel/admit.cuh TC_CB_REFUSED_CONTROLS). TC_CB_REFUSED_CONTROLS=0: the admission before.
if [[ ${TC_CB_REFUSED_CONTROLS:-1} == 1 ]]; then sink+=(TC_CB_REFUSED_CONTROLS); fi
# New card-ordered builds always settle admission before entering the matcher.
# An explicit 0 enables the older scheduling policies for paired comparisons.
strict=${TC_CB_EDGE_SIGNATURE:-1}
[[ $strict == 0 || $strict == 1 ]] || exit 2
delivery=${TC_CB_EDGE_RELIABLE_DENIAL:-1}
[[ $delivery == 0 || $delivery == 1 ]] || exit 2
if [[ $strict == 1 ]]; then
  export TC_CB_INGRESS_AUTH=1 TC_CB_VERIFY_FIRST_ON_REPLAY=1 TC_CB_PARALLEL_SIGNATURE_FAMILIES=1
  export TC_CB_TERM_ACK_LOOKAHEAD=${TC_CB_TERM_ACK_LOOKAHEAD:-1}
  export TC_CB_FOREGROUND_PROJECTION=${TC_CB_FOREGROUND_PROJECTION:-1}
  export TC_CB_PROJECT_POINTS=${TC_CB_PROJECT_POINTS:-1}
  export TC_CB_REUSE_OPENING_VERDICTS=${TC_CB_REUSE_OPENING_VERDICTS:-1}
  ordering+=(TC_CB_EDGE_SIGNATURE)
  if [[ $delivery == 1 ]]; then ordering+=(TC_CB_EDGE_RELIABLE_DENIAL); fi
  grid_prefix=${TC_CB_EDGE_GRID_PREFIX:-1}
  if [[ ${TC_CB_EDGE_DIRECT_DENIAL:-$grid_prefix} == 1 ]]; then ordering+=(TC_CB_EDGE_DIRECT_DENIAL); fi
  sink+=(TC_CB_CHECK_BEFORE_MATCH)
  if [[ ${TC_CB_EDGE_REGISTRY_PROBE:-1} == 1 ]]; then
    ordering+=(TC_CB_EDGE_REGISTRY_PROBE)
    sink+=(TC_CB_EDGE_REGISTRY_PROBE)
  fi
  grant_forward=${TC_CB_EDGE_GRANT_FORWARD:-$grid_prefix}
  [[ $grant_forward == 0 || $grant_forward == 1 ]] || exit 2
  if [[ $grid_prefix == 1 ]]; then
    ordering+=(TC_CB_EDGE_GRID_PREFIX)
    if [[ $grant_forward == 1 ]]; then ordering+=(TC_CB_EDGE_GRANT_FORWARD); fi
  elif [[ $grant_forward == 1 ]]; then
    echo 'grant forwarding requires checked grid prefix ownership' >&2
    exit 2
  fi
  if [[ ${TC_CB_EDGE_STRIPED_CRYPTO:-$grid_prefix} == 1 ]]; then ordering+=(TC_CB_EDGE_STRIPED_CRYPTO); fi
fi
extra_entries=
if [[ ${TC_CB_INGRESS_AUTH:-0} == 1 ]]; then
  ordering+=(TC_CB_INGRESS_AUTH)
  sink+=(TC_CB_INGRESS_AUTH)
  extra_entries+=,tc_live_ingress_auth_config,tc_live_ingress_auth_stats,tc_live_ingress_auth_owned_kat
fi
if [[ ${TC_CB_TERM_READY_COMMIT_CREDIT:-0} == 1 ]]; then ordering+=(TC_CB_TERM_READY_COMMIT_CREDIT); fi
if [[ ${TC_CB_VERIFY_FIRST_ON_REPLAY:-0} == 1 ]]; then
  sink+=(TC_CB_VERIFY_FIRST_ON_REPLAY)
  extra_entries+=,tc_live_verify_first_on_replay
fi
if [[ ${TC_CB_TERM_ACK_LOOKAHEAD:-0} == 1 ]]; then
  ordering+=(TC_CB_TERM_ACK_LOOKAHEAD)
  sink+=(TC_CB_TERM_ACK_LOOKAHEAD)
  extra_entries+=,tc_live_ack_lookahead_stats
fi
if [[ ${TC_CB_FOREGROUND_PROJECTION:-0} == 1 ]]; then
  [[ ${TC_CB_TERM_ACK_LOOKAHEAD:-0} == 1 ]] || { echo 'foreground projection needs ACK lookahead' >&2; exit 1; }
  sink+=(TC_CB_FOREGROUND_PROJECTION)
  extra_entries+=,tc_live_foreground_projection
fi
if [[ ${TC_CB_PROJECT_SEALED_LEADER:-0} == 1 ]]; then
  [[ ${TC_CB_TERM_ACK_LOOKAHEAD:-0} == 1 ]] || { echo 'sealed ingress requires ACK lookahead' >&2; exit 1; }
  ordering+=(TC_CB_PROJECT_SEALED_LEADER)
fi
if [[ ${TC_CB_REFINE_RECEIPT_VISIBILITY:-0} == 1 ]]; then
  sink+=(TC_CB_REFINE_RECEIPT_VISIBILITY)
  extra_entries+=,tc_live_receipt_visibility_stats
fi
if [[ ${TC_CB_FIRST_NONCE_SOURCE:-0} == 1 ]]; then sink+=(TC_CB_FIRST_NONCE_SOURCE); fi
if [[ ${TC_CB_INDEX_QUERY_KEYS:-0} == 1 ]]; then
  [[ ${TC_CB_INDEX_RECEIPT_QUERIES:-0} == 1 ]] || { echo 'receipt-query keys require the indexed lookup' >&2; exit 1; }
  sink+=(TC_CB_INDEX_QUERY_KEYS)
fi
if [[ ${TC_CB_INDEX_RECEIPT_QUERIES:-0} == 1 ]]; then
  sink+=(TC_CB_INDEX_RECEIPT_QUERIES)
  extra_entries+=,tc_live_indexed_query_stats
fi
if [[ ${TC_CB_PROJECT_POINTS:-0} == 1 ]]; then
  [[ ${TC_CB_TERM_ACK_LOOKAHEAD:-0} == 1 ]] || { echo 'projected points require ACK lookahead' >&2; exit 1; }
  sink+=(TC_CB_PROJECT_POINTS)
fi
if [[ ${TC_CB_GROUP_OBSERVED_SIGNERS:-0} == 1 ]]; then
  sink+=(TC_CB_GROUP_OBSERVED_SIGNERS)
  extra_entries+=,tc_live_observed_signers
fi
if [[ ${TC_CB_PARALLEL_SIGNATURE_FAMILIES:-0} == 1 ]]; then
  sink+=(TC_CB_PARALLEL_SIGNATURE_FAMILIES)
  extra_entries+=,tc_live_signature_family_warps
fi
if [[ ${TC_CB_SPARSE_NORMALIZATION:-0} == 1 ]]; then sink+=(TC_CB_SPARSE_NORMALIZATION); fi
if [[ ${TC_CB_REUSE_OPENING_VERDICTS:-0} == 1 ]]; then sink+=(TC_CB_REUSE_OPENING_VERDICTS); fi
if [[ ${TC_CB_ADAPTIVE_OPENING_VERIFY:-0} == 1 || ${TC_CB_VERIFY_FIRST_ON_REPLAY:-0} == 1 || ${TC_CB_TERM_ACK_LOOKAHEAD:-0} == 1 ||
      ${TC_CB_REUSE_OPENING_VERDICTS:-0} == 1 || ${TC_CB_SPARSE_NORMALIZATION:-0} == 1 ]]; then
  sink+=(TC_CB_PREVERIFY_NONCE_CONTENDERS TC_CB_ADAPTIVE_OPENING_VERIFY)
elif [[ ${TC_CB_PREVERIFY_NONCE_CONTENDERS:-0} == 1 ]]; then
  sink+=(TC_CB_PREVERIFY_NONCE_CONTENDERS)
fi
if [[ ${TC_CB_100K_SCALE:-0} == 1 ]]; then
  extra_entries+=,tc_live_sink_set_market,tc_live_sink_bind_genesis,tc_live_sink_bind_market_state,tc_live_sink_init_market,tc_live_sink_select_market
fi
# The worm view (tensor/worm/README.md): the maker model's read-only view of the committed book. Off by default.
if [[ ${TC_WORM_VIEW:-0} == 1 ]]; then
  sink+=(TC_WORM_VIEW)
  extra_entries+=,tc_live_sink_worm_view,tc_live_sink_worm_attach
fi
# The worm guard (docs/worm.md): WORM and WORM_PLACE events. Off by default.
if [[ ${TC_WORM_GUARD:-0} == 1 ]]; then
  sink+=(TC_WORM_GUARD)
  ordering+=(TC_WORM_GUARD)
  extra_entries+=,tc_live_sink_worm_assign,tc_live_sink_worm_slot
fi
# Worm VM v2 in core B (docs/worm.md, section 6): kinds 19-21 and the leader's tick groups (22, 23), the v2 bank in
# the state, the authority fold while a worm is active. Off by default; the market's opening
# (tc_live_sink_worm_vm_open) names its owners' funds, allocations and parameters.
if [[ ${TC_WORM_VM:-0} == 1 ]]; then
  sink+=(TC_WORM_VM)
  ordering+=(TC_WORM_VM)
  extra_entries+=,tc_live_sink_worm_vm_open,tc_live_sink_worm_vm_read
  # Slice 3 (recovery): the bank's section at a term end, and its place in a checkpoint's snapshot.
  extra_entries+=,tc_live_sink_worm_vm_export,tc_live_sink_worm_vm_layout
  # The integrated tick's phase times (TEST evidence: service/test_worm_vm_card.sh latency).
  extra_entries+=,tc_live_sink_worm_vm_timing
fi
# Step 5, the proposed state (docs/worm.md): followers run v12's speculation
# (off under TC_CB_CHECK_BEFORE_MATCH) and the worm view may read its result. Its own switch, off by default.
if [[ ${TC_WORM_PROPOSED:-0} == 1 ]]; then
  [[ ${TC_WORM_VIEW:-0} == 1 ]] || { echo "TC_WORM_PROPOSED needs TC_WORM_VIEW" >&2; exit 2; }
  sink+=(TC_WORM_PROPOSED)
  extra_entries+=,tc_live_sink_worm_proposed
fi
# No disk on the path (docs/runtime.md; the production profile): the
# ordering cubin with the vote ring and the held body ack (TC_TERM_NODISK), its fast key from the issued Falcon
# secret (TC_TERM_NODISK_ISSUED_KEY: the key holders), and the bundle's environment switched to it below.
nodisk=${TC_TERM_NODISK:-0}
# Shared USDC keeps it: a transfer's signed fact leaves a
# validator only once one of its certified checkpoints holds the debit (bundle/driver/bridge_validators.py
# BoardHost.covered), and the source journal is committed (fsync) before that.
[[ $nodisk == 0 || $nodisk == 1 ]] || exit 2
if [[ $nodisk == 1 ]]; then ordering+=(TC_TERM_NODISK TC_TERM_NODISK_ISSUED_KEY); fi
printf -v PINNED_ORDERING_DEFINES -- '-D%s=1 ' "${ordering[@]}"
printf -v SINK_EXTRA_FLAGS -- '-D%s=1 ' "${sink[@]}"
SINK_EXTRA_FLAGS+='-DTC_PACKED_ENDPOINT_ROOM_BITS=37'
# Service mode (service/build-markets.sh): one market a build, e.g. -DTC_SERVICE_MARKET=2 for both cubins.
PINNED_ORDERING_DEFINES+=" ${EXTRA_ORDERING_DEFINES:-}"
SINK_EXTRA_FLAGS+=" ${EXTRA_SINK_FLAGS:-}"
export PINNED_ORDERING_DEFINES SINK_EXTRA_FLAGS
# tc_live_sink_result_board/_fault: result certificates (docs/receipts.md).
# tc_live_sink_bridge_config/_turn: the bridge on the validators (docs/bridge.md).
# tc_live_sink_authority/_open_sessions: the carried authority (docs/runtime.md);
# tc_live_sink_opened_check: what the state root binds of the term's OPENs (checked at a service term's end).
# tc_live_sink_bridge_opened: the term's opened keys for the validator's own bridge observer.
# tc_live_sink_bridge_pending: the keys waiting to open keyless slots, for the same observer (opening deposits).
# tc_live_sink_root_leaves/_end_fields/_check_opening: the term-end statement and the opening check
# (docs/runtime.md).
# tc_live_sink_checkpoint_*: background checkpoints (docs/runtime.md).
export SINK_EXTRA_ENTRIES=tc_live_sink_checkpoint_size,tc_live_sink_checkpoint_attach,tc_live_sink_checkpoint_stats,tc_live_sink_checkpoint_layout,tc_live_sink_checkpoint_committed,tc_live_sink_authority,tc_live_sink_open_sessions,tc_live_sink_root_leaves,tc_live_sink_end_fields,tc_live_sink_check_opening,tc_live_sink_opened_check,tc_live_sink_result_board,tc_live_sink_result_fault,tc_live_sink_bridge_config,tc_live_sink_bridge_turn,tc_live_sink_bridge_opened,tc_live_sink_bridge_pending,tc_live_copy_ahead_stats,tc_live_follower_exec_mode,tc_live_retry_facts,tc_live_kept_slot_stats,tc_live_refusal_equivalence_stats$extra_entries
if [[ ${TC_MARKET_TRANSFER:-0} == 0 && ${TC_TEST_FAUCET:-0} == 0 &&
      " $SINK_EXTRA_FLAGS " == *' -DTC_SERVICE_OPENING=1 '* && " $SINK_EXTRA_FLAGS " != *' -DTC_SPOT=1 '* &&
      " $SINK_EXTRA_FLAGS " != *' -DTC_UNIFIED=1 '* ]]; then
  # (A spot sink has no shared USDC registry to activate: core_b_live_sink.cu leaves the kernel out under TC_SPOT; a
  # unified sink has none either: one chain, one balance an account.)
  SINK_EXTRA_ENTRIES+=,tc_live_sink_activate_transfer
fi
# The adoption (the unified contract 16): a spot sink built for its chain's last term
# (TC_SPOT_TERMINAL) ends it terminal; a unified sink takes an adoption term's record before its opening check.
if [[ " $SINK_EXTRA_FLAGS " == *' -DTC_SPOT_TERMINAL=1 '* ]]; then SINK_EXTRA_ENTRIES+=,tc_live_sink_end_terminal; fi
if [[ " $SINK_EXTRA_FLAGS " == *' -DTC_UNIFIED=1 '* ]]; then SINK_EXTRA_ENTRIES+=,tc_live_sink_adoption; fi
# The engine's worm on a unified chain (-DTC_UNIFIED_WORM_VM=1, docs/worm.md 6.8): where its
# worm work is, read by the host's stall check (worm_vm_host.py Stall). Only that sink defines it.
if [[ " $SINK_EXTRA_FLAGS " == *' -DTC_UNIFIED_WORM_VM=1 '* ]]; then SINK_EXTRA_ENTRIES+=,tc_live_sink_worm_vm_trace; fi
export PINNED_PROFILE_OVERLAY="$cb/traffic/arrival-mixed-profile.json"
if [[ $strict == 1 ]]; then
  overlay=$(mktemp)
  trap 'rm -f -- "$overlay"' EXIT
  python3 - "$PINNED_PROFILE_OVERLAY" "$overlay" "$delivery" "$TC_CB_TERM_ACK_LOOKAHEAD" "$grant_forward" <<'PYCONF'
import json, sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_bytes())
config['environment'].update(TC_TERM_EDGE_SIGNATURE='1', TC_TERM_VERIFY_FIRST_ON_REPLAY='5',
    TC_TERM_TEST_INGRESS_SIGNATURES='1', TC_TERM_TEST_PRIVATE_PREFIX='0',
    TC_TERM_TEST_FAST_PRIVATE_COMMIT='0', TC_TERM_SIGNATURE_FAMILY_WARPS='auto',
    TC_TERM_LEADER_VERIFY_FIRST_ON_REPLAY='5', TC_TERM_LEADER_ACK_LOOKAHEAD='0',
    TC_TERM_TEST_MIXED_PINNED_NATIVE='1', TC_TERM_TEST_MIXED_PREPARED_EMPTY='1',
    TC_TERM_FUNDED_PREPARE_PATHS='1', TC_TERM_FUNDED_ARCHIVE_FAST='1',
    TC_TERM_FUNDED_ARCHIVE_WORKERS='4', TC_TERM_LIVE_EXEC_SPILL='1', TC_TERM_LIVE_EAGER_EXEC='1',
    TC_TEST_OVERLAP_INPUT_TILES='1', TC_TERM_TEST_INPUT_LOOKAHEAD='1',
    TC_TERM_API_GRID_BLOCKS='12', TC_TERM_LIVE_EXEC_DIAG='0',
    TC_TERM_LIVE_ROLE='all', TC_TERM_LIVE_EXEC_BLOCKS_BY_ROLE='12,20,20,20',
    TC_TERM_LIVE_ACK_LOOKAHEAD='2' if sys.argv[4] == '1' else '0',
    TC_TERM_FOREGROUND_PROJECTION='0',
    TC_TERM_TEST_SPARSE_RETRY_FACTS='1', TC_TERM_TEST_KEPT_SLOT_STATS='1',
    TC_TERM_TEST_REFUSAL_EQUIVALENCE_STATS='1', TC_TERM_TEST_INGRESS_AUTH_BLOCKS='16',
    TC_TERM_TEST_BULK_LAUNCH_WAKE_US='100', TC_TERM_TEST_BULK_LAUNCH_IDLE_US='100',
    TC_TERM_TEST_BULK_DRAIN_TURNS='4', TC_TERM_MIXED_EXTENT_REPAIR='1',
    TC_TERM_MIXED_GRID_PREFIX='2', TC_TERM_MIXED_SPAN_TX='1', TC_TERM_TEST_SPAN_BLOCKS='16',
    TC_TERM_TEST_MAILBOX_BODY_GROUPS='0', TC_TERM_MIXED_RETAIN_HEAD='1')
config['environment']['TC_TERM_EDGE_GRANT_FORWARD'] = sys.argv[5]
config['environment']['TC_TERM_EDGE_RELIABLE_DENIAL'] = sys.argv[3]
if sys.argv[3] == '1':
    config['environment'].update(TC_TERM_SEPARATE_REPAIR_RX='1', TC_TERM_API_REPLY_REPAIR='1')
Path(sys.argv[2]).write_text(json.dumps(config))
PYCONF
  export PINNED_PROFILE_OVERLAY=$overlay
fi
if [[ $nodisk == 1 ]]; then
  # The bundle's environment runs it: the vote ring (every validator, the leader included) instead of the native
  # vote WAL and the leader's synchronous vote file, the held body ack instead of the durable readback before
  # PREPARE. The archive switches stay: they now name the background archive (paths prepared before intake, O_DSYNC
  # writes and readback, four writers), which nothing on the path waits for. TC_TERM_NODISK_ARCHIVE_BYTES bounds its
  # memory (design R4, 4 GiB; a validator never waits for it). The interval of the background checkpoints:
  # TC_TERM_CHECKPOINT_S (10 s; 0 = none; "Background checkpoints").
  nodisk_overlay=$(mktemp)
  python3 - "$PINNED_PROFILE_OVERLAY" "$nodisk_overlay" <<'PYND'
import json, sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_bytes())
config['environment'].update(TC_TERM_NODISK='1', TC_TERM_NODISK_LIBRARY='/CORE_B_BUNDLE/bin/libnodisk-vote.so',
    TC_NATIVE_WAL_MASK='0', TC_TERM_LIVE_FLUSH_DURABLE_VOTE='0', TC_TERM_WAIT_ECHO_ROLES='0',
    TC_TERM_FUNDED_MAPPED_BODY_ECHO='0', TC_TERM_NODISK_ARCHIVE_BYTES=str(4 << 30), TC_TERM_CHECKPOINT_S='10')
Path(sys.argv[2]).write_text(json.dumps(config))
PYND
  [[ $PINNED_PROFILE_OVERLAY == "$cb/traffic/arrival-mixed-profile.json" ]] || rm -f -- "$PINNED_PROFILE_OVERLAY"
  export PINNED_PROFILE_OVERLAY=$nodisk_overlay
  trap 'rm -f -- "$nodisk_overlay"' EXIT
fi
if [[ -n ${PINNED_REUSE:-} ]]; then export PINNED_BUILD="${PINNED_BUILD:-host sink ordering}"; fi
bash "$cb/pinned/build.sh" "$out" all
python3 -B "$out/rolling_release.py" --check
