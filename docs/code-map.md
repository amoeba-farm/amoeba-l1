# Code map: where to read first

This page is a guided tour of the code. For each part of the system it names the file to open first and the
functions, kernels or classes to search for inside it. It does not repeat the rules: each section links the
document that explains them. Read [overview.md](overview.md) and [consensus.md](consensus.md) before this page.

## How the tree is laid out

Most production code sits under `tests/testnet/cb/`. The name is historical: this is the pinned production build,
and the `tests/` prefix, the `core_b_` file prefix and the `_fixture` and `_selftest` suffixes are left over from
how it was developed. Those files run in production.

"Core B" is the name of the current pipeline: the leader orders requests into ranges, the validators vote on the
order, and each validator executes a range only after it is decided. Files named `core_b_*` belong to it.

The GPU code is two separate modules, each with its own copy of the headers it includes:

| Short name | Folder | Built as |
|---|---|---|
| `ordering/` | `tests/testnet/cb/pinned/ordering/` | The ordering module: ingress, ranges, votes, certificates. Root file `crates/tensor-gpu/kernels/protocol/core_b_term_bridge_selftest.cu` |
| `sink/` | `tests/testnet/cb/pinned/sink/` | The execution module: authorization, matching, collateral, state roots, receipts. Root file `tests/core_b_live_sink.cu` |

Below, `ordering/K/` and `sink/K/` stand for `ordering/crates/tensor-gpu/kernels/` and
`sink/crates/tensor-gpu/kernels/`. A header with the same name in both modules may differ slightly; read the copy
in the module you are studying.

Each module exports its entry points as `extern "C" __global__` kernels. Searching a root file for `__global__`
(for the sink, its root and the parts folder beside it) gives the list of what the host driver can launch.

The large files, and where to start inside them:

| File | Size | Start at |
|---|---|---|
| `sink/tests/core_b_live_sink.cu` and its parts in `sink/tests/core_b_live_sink/` | ~270-line root, 14 parts (~3.6k lines in all; see the end of this page) | `tc_live_sink_init` (`init.cuh`), then `tc_live_sink_execute` (calls `execute_commit`) and `tc_live_sink_commit_turn` (calls `accept_commit`), both in `accept_execute.cuh` |
| `sink/K/protocol/core_b_exec.cuh` | ~3.9k lines | The header comment (the execution job, step by step), then `exec_walk` and `exec_state_root` |
| `sink/K/protocol/auth.cuh` | ~2.7k lines | `State`, `apply_with`, `apply_key`, `commitment_kept` |
| `sink/K/tc.cuh` | ~2k lines | `MarketState`, `apply_event`, `validate`, `do_limit` |
| `ordering/K/protocol/core_b_term_stream_fixture.cuh` | ~1.7k lines | `offer`, `data`, `dispatch_frame`, `stage`, `apply`, `certify` |
| `ordering/K/protocol/actor.cuh` and its 15 parts in `actor/` | ~8.8k lines in all | Skip on a first read: it is the earlier HotStuff design, compiled in but not run (see the end of this page) |
| `tests/testnet/cb/service/service.py` | ~5.4k lines | The module docstring, then the classes `Hub`, `Chain` and `Api` |
| `tests/testnet/cb/pinned/bundle/driver/cb_term_stream_gpu.py` | ~3.1k lines | `HostFiles`, `OpaqueLaunchWorker` (host side of the term stream) |

## Consensus: ranges, votes, certificates

Rules: [consensus.md](consensus.md).

| What | Read first | Search for |
|---|---|---|
| Range chain, vote messages, quorum by weight | `ordering/K/protocol/core_b_term_prefix.cuh` | `term_range_name`, `term_quorum`, `term_verify_prefix`, `term_prepare_intent`, `term_commit_intent` |
| The live pipeline: propose, stage, vote, apply certificates | `ordering/K/protocol/core_b_term_stream_fixture.cuh` | `offer`, `data`, `dispatch_frame`, `stage`, `apply`, `apply_checked`, `certify` |
| Wire formats of proposals, votes, proofs | `ordering/K/protocol/core_b_term_wire.cuh` | `put_proposal`, `take_proposal`, `put_vote`, `decode_vote` |
| Certificate verification on the card | `ordering/K/protocol/core_b_term_verify.cuh` | `term_verify_prefix_block` |
| Range bodies and their hashing | `ordering/K/protocol/proposal_fragments.cuh`, `ordering/K/protocol/core_b_term_body.cuh` | `body_leaf`, `hash_pair` |
| The range ring (a term without a fixed length) | `ordering/K/protocol/core_b_term_range_ring.cuh` | The header comment, `TC_CB_TERM_RANGE_RING` |
| Vote durability without disk | `ordering/K/protocol/core_b_native_wal.cuh`; host writer `tests/testnet/cb/pinned/host/nodisk_vote.c` | `nd_offer`, `nd_ack` |
| Loss and repair inside a term | `ordering/K/protocol/core_b_term_recovery_fixture.cuh` | `recovery` |
| Committee configuration | `ordering/K/protocol/committee.cuh` | `configure` |

## Requests: ingress and wire formats

Rules: [transactions.md](transactions.md).

| What | Read first | Search for |
|---|---|---|
| The leader assembling client requests into a range | `ordering/tests/core_b_external_api_source.cuh` | `assemble`, `receive_repair`, `result_word` |
| Receiving datagrams on the grid | `ordering/tests/core_b_external_api_grid_receive.cuh`, `ordering/tests/core_b_external_api_receive.cuh` | `assemble_arrival`, `compact_extent` |
| Signature checks at the leader's edge | `tests/testnet/cb/pinned/core_b_ingress_auth.cuh`, `ordering/tests/core_b_external_api_edge_auth.cuh` | `TC_CB_INGRESS_AUTH` |
| A request's signed bytes | `sink/K/protocol/auth_wire.cuh` | `parse`, `begin`, `finish`, `signing_chain` |
| A small client that builds and sends requests | `tests/testnet/cb/service/l1_client.py` | `test_trade`, `test_session`, `main` |

## Accounts, keys and authorization

Rules: [keys-and-identity.md](keys-and-identity.md).

| What | Read first | Search for |
|---|---|---|
| Account and session state, applying key and session requests | `sink/K/protocol/auth.cuh` | `State`, `apply_with`, `apply_key`, `open_funded`, `seal` |
| Validator hot keys and their grants | `ordering/K/protocol/hot_key.cuh` | `hot_derive`, `make_hot_grant`, `accept_hot_grant`, `bind_grants` |
| The key holder's card module | `ordering/K/protocol/key_holder.cu` | `tc_key_holder_grant`, `tc_key_holder_slh_keygen`, `tc_key_holder_slh_sign` |
| The key holder process | `tests/testnet/cb/pinned/bundle/driver/validator_keys.py` | `KeyHolder`, `CardKeys`, `serve` |
| Signature schemes on the card | `sink/K/crypto/ed25519.cuh`, `sink/K/crypto/falcon_verify.cuh`, `sink/K/crypto/slh_dsa.cuh` | Each file's header comment |
| SLH-DSA on the host (FIPS 205) | `crates/tensor-slh/src/fips205.rs` | `keygen`, `sign_with_r`, `verify` |

## Execution: matching, collateral, settlement

Rules: [markets.md](markets.md).

| What | Read first | Search for |
|---|---|---|
| The rules in scalar form (the reference) | `sink/K/tc.cuh` | `MarketState`, `validate`, `apply_event`, `do_limit`, `do_cancel`, `do_cash`, `co_free`, `co_invariants` |
| The execution job for one decided range | `sink/K/protocol/core_b_exec.cuh` | `exec_walk`, `exec_state_root`, `arrival_get` |
| The parallel engine that must equal the scalar rules | `sink/K/engine/lanes.cuh`, `sink/K/engine/contested.cuh` | `walk_events`, `classify`, `co_verify` |
| Parallel admission and replay | `sink/K/parallel/admit.cuh`, `sink/K/parallel/history.cuh` | `settle_walk` |
| Close and settlement on the card | `sink/crates/tensor-gpu/settle/settle.cuh`, `sink/crates/tensor-gpu/settle/chain.cuh` | `settle_pass`, `co_payout`, `settle_scalar`, `credit_settle` |
| The house maker's credit line | `sink/K/tc.cuh`, `sink/crates/tensor-gpu/settle/chain.cuh`; pool service `model/src/credit.rs` | `credit_withdraw`, `credit_settle`, `Pool` |
| The AMBA/USDC spot market ([markets.md](markets.md)) | `sink/K/tc/market.cuh`, `sink/tests/core_b_spot.cuh`; replay `tests/testnet/cb/traffic/oracle.py`; service `tests/testnet/cb/service/service_spot.py`; driver `tests/testnet/cb/pinned/bundle/driver/spot_state.py` | `TC_SPOT`, `spot_free_quote`, `spot_roll_tick`, `roll`, `export_market`, `opening_market`, `SpotBook`, `SpotMarket` |
| USDC between markets (shared USDC) | `sink/K/transfer.cuh`, `sink/K/protocol/bridge_chain.cuh`, `sink/tests/core_b_transfer_activation.cuh`; service `tests/testnet/cb/service/shared_usdc.py` | `TC_MARKET_TRANSFER`, `advance_out`, `transfer_refusal`, `apply_transfer_credit`, `upgrade` |
| Quarter markets: names, listing ahead, the credit pool's split | `tests/testnet/cb/service/service.py`, `oracle_gateway.py`, `service_api.py`, `credit_gateway.py`; `model/src/credit.rs` | `market_name`, `trading_opens`, `not_trading`, `lister`, `open` |
| Tiled Merkle trees and the book check carried between ranges (consensus-identical execution speed work) | `sink/K/protocol/core_b_window_tree_tiled.cuh`, `sink/K/protocol/core_b_checked_book.cuh`, `sink/K/protocol/core_b_exec/authority_tiles.cuh` | `CheckedBookCache`, each file's header comment |

## State roots, receipts, row proofs, checkpoints

Rules: [state-commitments.md](state-commitments.md), [receipts.md](receipts.md).

| What | Read first | Search for |
|---|---|---|
| The state root | `sink/K/protocol/auth.cuh`, `sink/K/commitment/market.cuh` | `commitment`, `commitment_kept`, `market_root`, `market_root_kept` |
| Receipt leaves and the receipt root | `sink/K/commitment/format_b.cuh`, `sink/K/protocol/receipts.cuh` | `event_leaf`, `receipt_leaf`, `window_range` |
| Result certificates and the term-end statement | `ordering/K/protocol/core_b_result_certificate.cuh` | `result_cert`, `reply_ready`, `tc_term_end_sign` |
| Row proofs on the card | `sink/tests/core_b_row_proofs.cuh`, `sink/tests/core_b_proof_pass_row.cuh` | `tc_live_sink_row_proofs` (in `core_b_live_sink/attach_kernels.cuh`) |
| Checking a reply as a client | `tests/testnet/cb/service/row_proofs.py`; `tests/testnet/cb/service/service.py` | `verify_row`, `multiproof_root`; `verify_certificate` |
| A new term's opening checked on the card | `sink/tests/core_b_live_sink/opening_check.cuh`, `term_end.cuh` | `tc_live_sink_check_opening`, `term_end` |
| Background checkpoints and term-end exports | `tests/testnet/cb/pinned/bundle/driver/cb_live_term_gpu.py`, `tests/testnet/cb/pinned/bundle/driver/checkpoint_export.py` | `Checkpointer`, `state_roots`, `snapshot_roots` |
| Choosing the state the next term opens with | `tests/testnet/cb/pinned/bundle/driver/service_state.py` | `recovery_verdict`, `checkpoint_verdict` |

## Bridge to Solana

Rules: [bridge.md](bridge.md).

| What | Read first | Search for |
|---|---|---|
| The Solana vault program | `bridge/programs/bridge/src/processor.rs` | `deposit`, `release`, `set_attesters`, `attested_weight` |
| The carryover program (balances carried from the old Solana system) | `bridge/programs/carryover/src/processor.rs` | `add_entry`, `seal`, `claim` |
| Deposits applied on the card | `sink/K/protocol/bridge_chain.cuh` | `apply_bridge_deposit`, `deposit_refusal`, `QUORUM` |
| Withdraw facts and releases on the card | `sink/tests/core_b_bridge_sink.cuh`, `sink/tests/core_b_bridge_facts.cuh` | `observe`, `write_facts`, `release`, `scan` |
| Signing facts with the bridge key | `ordering/K/protocol/core_b_bridge_sign.cuh` | `tc_term_bridge_turn` |
| The service's side: watching Solana, relaying withdrawals | `tests/testnet/cb/service/bridge.py`, `tests/testnet/cb/pinned/bundle/driver/bridge_validators.py` | `Bridge`, `ValidatorBridge`, `check_withdraw_request`, `release_message` |
| Program tests | `bridge/integration/tests/bridge.rs` | Test names |

## Oracle and settlement values

Rules: [oracle.md](oracle.md); the channel brief is `heads/docs/lta-spec.md`.

| What | Read first | Search for |
|---|---|---|
| Shared oracle arithmetic (Solana program, chain and API compute the same numbers) | `heads/src/lib.rs`, `heads/src/median.rs`, `heads/src/settle.rs` | `weighted_median`, `settle_component`, `settlement_value` |
| The oracle service a validator runs | `model/src/bin/tensor-oracle-svc.rs` | `main`, `run` |
| The oracle's rules on the CPU | `model/src/oracle/rules.rs`, `model/src/intake.rs`, `model/src/pipe.rs` | `Intake`, `Pipe` |
| The gateway's oracle side | `tests/testnet/cb/service/oracle_gateway.py` | `ChainOracle`, `apply_import`, `apply_mark` |
| Handing checked values to the card | `tests/testnet/cb/pinned/bundle/driver/oracle_ring.py` | `Ring`, `RingFile` |
| Imports checked on the card | `sink/crates/tensor-gpu/settle/chain.cuh`, `sink/crates/tensor-gpu/settle/chain_auth.cuh` | `ring_check`, `import_request`, `apply_import` |
| Board definitions: what a board measures, as data | `model/src/board.rs`, `model/boards/`; `tests/testnet/cb/service/oracle_gateway.py`, `index_feed.py` | `BoardDef`, `setup`, `board_for`, `adopt_board`, `FETCHERS`, `BoardSource` |
| The house's revenue into its market's board | `sink/crates/tensor-gpu/settle/chain.cuh`; `tests/testnet/cb/service/house_revenue.py`; `model/src/oracle/rewards.rs`, `model/src/user.rs` | `house_revenue`, `house_revenue_reason`, `Sweeper`, `revenue_submission` |

## Worms: the house worm (maker slot 0) and the Worm VM v2

Rules: [worm.md](worm.md).

| What | Read first | Search for |
|---|---|---|
| The guard every worm quote passes on the card | `sink/crates/tensor-gpu/worm/worm.cuh`, `sink/crates/tensor-gpu/slots/bank.cuh` | `guard`, `reference`, `guard_valid` |
| The sink's worm entry points | `sink/tests/core_b_worm_guard.cuh`, `sink/tests/core_b_worm_view.cuh` | `tc_live_sink_worm_assign`, `tc_live_sink_worm_slot` |
| The model runtime | `worm/worm.cu` | `worm_init`, `worm_tick`, `Mailbox` |
| Loading it into a validator process | `tests/testnet/cb/pinned/bundle/driver/worm_host.py` | `Worm`, `Mailbox` |
| Installing the house worm from the service | `tests/testnet/cb/service/house_worm.py` | `HouseWorm`, `Guard`, `install` |
| Worm VM v2: the machine (reference and CUDA) | `crates/tensor-worm-vm/src/vm.rs`, `crates/tensor-gpu/kernels/worm_vm/worm_vm.cuh`, `worm_vm_sdk/worm_sdk.py` | Each file's header comment |
| Worm VM v2 on the chain: the bank, the tick, the wire | `sink/crates/tensor-gpu/worm_vm/coreb/` (`bank.cuh`, `tick.cuh`, `wire.cuh`, `carry.cuh`), Rust reference `crates/tensor-worm-vm/src/coreb/`, `crates/tensor-gpu/kernels/worm_vm/coreb/API.md` | `fund`, `owner_ops`, `registry`, `control` |
| Worm VM v2 requests and proofs in the execution module | `sink/crates/tensor-gpu/worm/worm_vm_auth.cuh`, `worm_vm_fund.cuh`, `worm_vm_proof.cuh`, `sink/tests/core_b_worm_vm.cuh` | `apply_worm_vm_fund`, `fund_refusal` |
| Worm VM v2 in the driver and the service | `tests/testnet/cb/pinned/bundle/driver/worm_vm_host.py`, `worm_vm_section.py`; `tests/testnet/cb/service/service_market.py` | `WormVm` |

## Host side: network, driver, key holders

Rules: [runtime.md](runtime.md).

| What | Read first | Search for |
|---|---|---|
| UDP byte pipe between sockets and GPU rings | `tests/testnet/cb/pinned/host/udp_bridge.cc` (parts in `udp_bridge/`), `tests/testnet/cb/pinned/host/rx_ingest.cu` | The header comments; the ring layout in `rx_ring_abi.h` |
| Peer transport on the card | `ordering/K/protocol/peer_transport.cuh`, `ordering/K/net/no_gpunetio.cuh` | `TC_GPUNETIO` |
| Starting a term's four validators and the observer | `tests/testnet/cb/pinned/bundle/driver/cb_term_bridge_process_gpu.py` | The module docstring |
| One validator's host loop | `tests/testnet/cb/pinned/bundle/driver/cb_live_term_gpu.py` | `Live`, `Checkpointer` |
| Loading cubins and launching kernels | `tests/testnet/cb/pinned/bundle/driver/gpu_fixture_driver.py` | `Gpu` |
| Validators on separate hosts | `tests/testnet/cb/pinned/bundle/driver/multihost.py` | `Roster`, `Link`, `Hub` |
| The bundle's runtime settings | `tests/testnet/cb/pinned/bundle/profile.json`, `tests/testnet/cb/pinned/bundle/rolling_release.py` | `TC_TERM_` |

## The service: gateway, terms, HTTP API

Rules: [runtime.md](runtime.md) sections 5 and 7.

| What | Read first | Search for |
|---|---|---|
| Process layout and start-up | `tests/testnet/cb/service/service.py`, `tests/testnet/cb/service/start.sh` | The module docstring, `main` |
| One market's term supervisor | `tests/testnet/cb/service/service.py` (class `Chain`) | `start_term`, `end_term`, `supervise`, `on_certificate`, `on_proof`, `replay_market` |
| Shared state across markets | `tests/testnet/cb/service/service.py` (class `Hub`) | `bind`, `reserve`, `chain` |
| The HTTP API | `tests/testnet/cb/service/service.py` (classes `Api`, `Handler`) | `route`, `do_POST`, `submit`, `withdraw`, `book`, `account` |
| Framing a request and checking a result | `tests/testnet/cb/service/service.py` | `frame`, `submission`, `chain_outcome`, `verify_certificate` |
| Building a term's genesis | `tests/testnet/cb/service/genesis.py` | `build`, `opening_hash`, `holder_authority`, `check_opening` |

## Build chain

Rules: [building.md](building.md).

| Step | File |
|---|---|
| 1. Pick the profile, clear the caller's switches | `tests/testnet/cb/service/build-production.sh`, `tests/testnet/cb/service/profiles/production.json` |
| 2. Turn switches into compiler defines | `tests/testnet/cb/harden/build-sparse-arrival.sh` |
| 3. Compile the host pieces and the GPU modules (clock, execution, ordering, key holder), write `SHA256SUMS` | `tests/testnet/cb/pinned/build.sh`, `tests/testnet/cb/pinned/sink-original-nvcc-arguments.json` |
| 3a. The ordering module's own build script | `ordering/tests/cb_term_fixture_build.sh` |
| Toolchain | `scripts/install-cuda.sh`, `scripts/build-falcon-reference.sh` |

## Models, vectors and proofs

| What | Where |
|---|---|
| CPU reference model of markets, collateral, oracle and credit (Rust) | `model/src/`, tests in `model/tests/` |
| Consensus state-machine model and checker | `tests/chain_model/` |
| Maker-slot and commitment reference with property tests | `tests/slots_model/` |
| Test vectors the GPU suites check against | `tests/*_vectors.py`, `tests/vectors/`, `model/vectors/` |
| Lean proofs of pipeline lemmas | `tests/*.lean` |
| Read-only history reader (replays certified history for display) | `crates/tensor-view/` |

## Built but not run in production

These files are compiled into the modules but the production path never calls them. Skip them on a first read.
[consensus.md](consensus.md) ("Other designs in the tree") has the full list.

- `ordering/K/protocol/actor.cuh`, `hotstuff.cuh`, `replica.cuh`: a per-market Basic HotStuff with view changes.
- `ordering/K/protocol/fallback.cuh`, `restart.cuh`: Falcon-signed votes, halt and fallback regimes.

## Long headers split into topic files

Seven long headers are split into topic files, each in a folder named after the header beside it. The header
itself keeps its opening comment, its checks and its own `#include` lines, and includes its parts in order. Each
part starts with a comment naming the header it belongs to, and nothing else includes it. Put the parts back in
place of their `#include` lines (without that comment) and you get the old header byte for byte. The compiler
sees the same text, so the built modules do not change.

| Header | Parts, in order | Where to look |
|---|---|---|
| `sink/K/protocol/core_b_exec.cuh` | `core_b_exec/`: `work`, `lane`, `verify`, `match_auth`, `walk`, `opening_checks`, `state_root`, `run` | `exec_walk` in `walk.cuh`, `exec_state_root` in `state_root.cuh`, `run_exec_job` in `run.cuh`, `exec_queue` and `arrival_get` in `lane.cuh` |
| `sink/K/parallel/admit.cuh` | `admit/`: `work`, `stage_a`, `stage_b`, `mixed`, `window` | The header comment (stages A, B and C), then `window` in `window.cuh` |
| `sink/K/protocol/auth.cuh` | `auth/`: `sessions`, `state`, `falcon_scratch`, `record`, `key_open`, `backup`, `apply_with`, `commitment` | `State` in `state.cuh`, `apply_with` in `apply_with.cuh`, `apply_key` in `key_open.cuh`, `commitment_kept` in `commitment.cuh` |
| `ordering/K/protocol/auth.cuh` | `auth/`: `state`, `record`, `apply_with`, `commitment` | As in the execution module (no KEY, OPEN or backup parts) |
| `sink/K/tc.cuh`, `ordering/K/tc.cuh` | `tc/`: `switches_slices`, `switches_core_b`, `types`, `sha256`, `market`, `events` | `MarketState` in `types.cuh`, `do_limit`, `validate` and `apply_event` in `events.cuh`, `co_free` in `market.cuh` |
| `sink/K/engine/contested.cuh` | `contested/`: `scans`, `levels`, `ip_core` | `ip_core` and `classify` in `ip_core.cuh`; the admission check (`co_verify`) stays in the header |

The line counts in the table of large files above are those of the headers before the split.
## The two split files: `core_b_live_sink.cu` and `udp_bridge.cc`

These two files were too long to read in one piece, so their code lives in parts. Each root file keeps its
leading comment and `#include`s its parts in order; each part opens with a short comment naming what it holds.
The parts are not headers: each one is included once, from its root, at that point (some inside the root's
anonymous namespace or `extern "C"` block, some inside an `#if`), and does not compile on its own. Replacing each
part's `#include` line with the part minus its opening comment gives the earlier single file byte for byte, so the
compiler sees the same code. Searching for `__global__` (the sink's kernels) or `tc_bridge_` (the bridge's C API)
now means searching the root file and its folder together.

The sink's root keeps its path and name because nvcc derives the names of internal-linkage device symbols from
the root file's path. The `#include`s of other headers stay in the root, between the parts, because a quoted
include is looked up next to the file that names it.

| Part (`sink/tests/core_b_live_sink/`) | Holds |
|---|---|
| `globals.cuh` | The module's sizes and switches, `Row`, `Local`, the validator, committee and scratch globals |
| `row_proofs_state.cuh`, `row_proofs_build.cuh` | Row proofs: device state, audit paths, the proof pass, `build_row_proofs` |
| `materialize.cuh` | Receipt witnesses, mailbox item helpers, body materialization |
| `attach_kernels.cuh` | Small setup and statistics kernels (outbox, result board, row proof and receipt attachments) |
| `market_slots.cuh` | `tc_live_sink_set_market` and the market slot kernels |
| `authority.cuh` | Settlement, credit and oracle words, `open_carried`, `authority_readback` |
| `term_end.cuh`, `opening_check.cuh` | The term-end statement and the opening check (`tc_live_sink_check_opening`) |
| `init.cuh` | `tc_live_sink_init` and the private state banks |
| `accept_execute.cuh` | `accept_commit`, `speculate`, `execute_commit` and their kernels |
| `checkpoint.cuh`, `pipeline.cuh` | Background checkpoints; `pipeline_turn` and the pipeline kernels |
| `readback_kernels.cuh` | Status, row, book and test readback kernels |

| Part (`tests/testnet/cb/pinned/host/udp_bridge/`) | Holds |
|---|---|
| `bridge_state.inc` | Sizes, counters, the fragment trace, the test impairment's parser, the `Bridge` struct |
| `receive.inc` | Sockets and the inbound path, including the mapped receive ring |
| `send.inc` | The outbound path, pacing and the per-peer transmit threads |
| `relay.inc` | The opt-in body relay between hosts |
| `transmit_loop.inc` | `dispatch_out`, the outbound poll, the I/O threads, `release` |
| `setup.inc` | What `tc_bridge_create` and `tc_bridge_start` set up |
| `c_api.inc` | The exported C API (`tc_bridge_*`) |

`pinned/build.sh` copies the bridge's folder next to `udp_bridge.cc` when it stages the host sources; the sink
compiles in place.
## The host driver's split files

Four long driver files in `tests/testnet/cb/pinned/bundle/driver/` are split by topic. Each original file is still
the entry point: everything else imports it, and it re-exports every name its modules define, so
`from cb_term_funded_stream_gpu import Bodies` works as before. The code was moved without changes. To find a name,
open the module that defines it.

| Entry point (imported by the rest) | Module | What it holds |
|---|---|---|
| `cb_term_stream_gpu.py` (~2.4k lines) | itself | `run_stream_endpoint`, `run_stream_owner`: one validator's ordering loop. Checks read and patch this file's text, so it stays here |
| | `cb_term_stream_host.py` | Stopping on SIGTERM (`ServiceStop`, `service_stop_export`), `HostFiles`, `IngressGraphCredit`, `OpaqueLaunchWorker`, `close_wait`, the fragment trace (`frag_trace_*`) |
| | `cb_term_stream_report.py` | The audits after the loop (`audit_client`, `audit_wal`, `audit_wal_ring`, `journal_record`), `nodisk_report`, `stream_report` |
| `cb_term_funded_stream_gpu.py` (imports and re-exports only) | `cb_term_funded_archive.py` | Archive files and records, `ArchiveServer`, `BackgroundArchive`, `LagHistogram`, `FixedVoteLog` |
| | `cb_term_funded_setup.py` | `upload`, the range ring (`range_ring`, `ring_setup`, `ring_stats`), `manifest_rows`, `nodisk_authority`, `identity`, `patch_sink_roster` |
| | `cb_term_funded_bodies.py` | `Bodies` (~1.4k lines, one class) |
| `multihost.py` (`main`; `current` and `endpoint_link` keep the process's link) | `multihost_roster.py` | `Roster`, `make_key`, `make_roster`, `layout_roster` |
| | `multihost_channel.py` | `pack`, `unpack`, `Session`, `Channel`, and the endpoint's `FileLink` and `Link` |
| | `multihost_hub.py` | Side files and mirrors (`side_files`, `MirrorSide`), `Hub`, `Agent` |
| | `multihost_launch.py` | `Launcher`, `Remote`, `Services`, `RemoteService` |
| `cb_live_term_gpu.py` (`Checkpointer`) | `cb_live_term_openings.py` | The opening's words (`opening_economics`, `credit_opening`, `oracle_opening`, `transfer_opening`), `add_summary` |
| | `cb_live_term_listener.py` | `Live` (~1.5k lines, one class), `optional_listener` |

`run_stream_owner`, `Bodies` and `Live` are each one long function or class, so their modules stay over 1,000 lines.
`cb_live_term_gpu.py` and `cb_live_term_listener.py` import each other: each does so at its end, after its own
definitions, so either one can be imported first. `Checkpointer` stays in `cb_live_term_gpu.py` because it looks up
`Thread` in that module's globals.
## The service's modules

`tests/testnet/cb/service/service.py` is the service's entry point (`python3 service.py ...`, run by `start.sh`).
Its code is split across six modules beside it (the spot market's and the revenue sender's are two more); `service.py` imports each one and re-exports every name, so
`import service` gives the whole service as one namespace. Class `Chain` is defined in `service.py` from two halves
(`ChainLink`, `ChainTerms`) that hold its methods.

| File | Size | What it holds | Search for |
|---|---|---|---|
| `service.py` | ~1k lines | The module docstring (the process layout), the named profiles, class `Chain` (its `__init__` and the supervisor loop), `main` | `market_environment`, `service_refusals`, `supervise`, `main` |
| `service_wire.py` | ~0.4k lines | Datagram tags and sizes, link timings, frames, result certificates, request builders, admission codes | `frame`, `submission`, `chain_outcome`, `verify_certificate`, `parse_request` |
| `service_market.py` | ~1k lines | The reader's replay of a market and its authority, what a term's end carries forward, one term, the shared hub | `Authority`, `Market`, `carried_roots`, `Term`, `Pending`, `Hub` |
| `service_link.py` | ~1k lines | `Chain`'s keys and requests, the datagram link, replies, certificates, row proofs, repair (class `ChainLink`) | `on_datagram`, `on_certificate`, `on_proof`, `commit`, `repairer`, `submit` |
| `service_terms.py` | ~1.2k lines | `Chain`'s genesis, term start and end, the next term's opening state, halts, restart recovery (class `ChainTerms`) | `start_term`, `end_term`, `chain_state`, `resume_point`, `replay_market` |
| `service_api.py` | ~1k lines | The HTTP API's logic (class `Api`) | `market_view`, `account`, `relay`, `withdraw`, `faucet` |
| `service_http.py` | ~0.4k lines | The HTTP handlers and the server | `Handler`, `route`, `do_POST`, `stream` |
| `service_spot.py` | ~0.5k lines | The AMBA/USDC spot market's replay and API shapes | `SpotMarket` |
| `service_guard.py` | ~0.4k lines | Gateway admission limits: per-term budgets kept below the chain's per-term pools, per-account caps on shared tables | `Guard`, `guard_of` |
| `house_revenue.py` | ~0.1k lines | The house's revenue sender (`OP_HOUSE_REVENUE`) | `Sweeper` |
### The actor's pieces (`protocol/actor/`)

`actor.cuh` (about 8.8k lines, in `ordering/K/protocol/` and `sink/K/protocol/`) is now a short list of includes. Its
code is in `protocol/actor/`, cut between whole top-level blocks. Each piece is an exact slice of the old single
file, with a two- or three-line header comment added. The compiler sees the same text: the preprocessed output of
each production build is byte for byte what it was. Both modules use the same piece names and the same cut points;
only a few lines inside the pieces differ between them, as they did before.

| Piece, in include order | What it holds |
|---|---|
| `actor_lazy_tentative.cuh` | The leader's tentative state, copied lazily from the execution job (`TC_LAZY_TENTATIVE`) |
| `actor_types.cuh` | `ActorSlot`, `ActorError`, the batch and Core B hooks, `Intake`, the `Actor` struct |
| `actor_emit_stage.cuh` | Keys and grants, `emit`, `emit_command`, history fetches, `actor_stage`, `actor_settle` |
| `actor_catchup.cuh` | Catch-up from a peer's journal: `catchup_find` to `catchup_drive` |
| `actor_journal_checkpoints.cuh` | `serve_journal`, pins, checkpoints and conflicts, evidence, `actor_acknowledge`, `actor_replay` |
| `actor_init_output.cuh` | `actor_init`, `synchronize_view`, `publish_output`, `resume_output` |
| `actor_intake.cuh` | Request intake: `add_request`, `intake_request`, `intake_key`, `intake_flush` |
| `actor_tail_stream.cuh` | The carried tail and the stream: `carry_tail`, `base_stream`, `follow_proposal` |
| `actor_tentative_receipts.cuh` | Receipt audits, `finish_tentative`, `accept_tentative`, `take_receipt` |
| `actor_history_audit.cuh` | History while halted, `certified_fetch`, leaf fates, `audit_from_history` |
| `actor_held_windows.cuh` | Window acknowledgements, held windows, `rerun_window` |
| `actor_accept_message.cuh` | `accept_message` |
| `actor_leader_execution.cuh` | `proposal_basis`, `expected_leader`, `emit_window`, `execution_step`, `work_pending` |
| `actor_handoff_restart.cuh` | `checkpoint_handoff`, `actor_halt`, `actor_restart`, `actor_slot*`, `actor_hold` |
| `actor_drive.cuh` | `drive_timeout`, `drive`, `actor_step` |
