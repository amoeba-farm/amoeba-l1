// Part of tc.cuh, included only from there (at file scope).
// Build switches and their defaults (directives only): the batch path (S1 to S5), Core B, its chained
// decisions, catch-up and pipeline options, more S5c options, node time, collateral, the credit line, shared USDC and oracle cash.

// The batch path. OFF by default; with 0
// every kernel preprocesses to exactly the source it had before (directives only here).
//   TC_BATCH_PATH (S1): a validator takes requests a batch at a time. One grid job a batch
//     (protocol/batch_intake.cuh) parses, looks up session keys, verifies, makes ids and arrival
//     leaves, drops copies, spent and conflicting nonces (earliest arrival wins), compacts by prefix
//     sum and makes the batch's tree root; the lane, per batch, assigns the arrival range, appends the
//     batch root to the arrival log (now a log of batches) and queues one signature of it. S1 still
//     hands the kept requests to the pool one at a time on the lane.
//   TC_BATCH_POOL (S2, with TC_BATCH_PATH): the job writes the kept requests into the pool itself
//     (pool, arrival entries, admission index); the pool's compaction after a commit runs as a grid
//     job by prefix sum, from facts noted at the commit.
//   TC_TEST_BATCH_FEED (TEST ONLY, with TC_LOAD_SOURCE): the load source hands each validator whole
//     batches of its backlog at the start of its turn (runtime.cu), in place of frames.
//   TC_TEST_BATCH_COMPARE (TEST ONLY): every batch is also pooled by the serial pool_request, which
//     decides; the job's kept set and every grid compaction's keep flags are compared with it.
//   TC_TEST_BATCH_ADVERSARY (TEST ONLY): the job's decoded input is changed on purpose (a bad
//     signature, copies inside a batch and of the pool, nonce conflicts signed with the session's key),
//     and the feed offers again from 64 back now and then (copies across batches, spent nonces).
#ifndef TC_BATCH_PATH
#define TC_BATCH_PATH 0
#endif
#ifndef TC_BATCH_POOL
#define TC_BATCH_POOL 0
#endif
#if TC_BATCH_POOL && !TC_BATCH_PATH
#error "TC_BATCH_POOL is slice S2 of TC_BATCH_PATH"
#endif
#ifndef TC_TEST_BATCH_FEED
#define TC_TEST_BATCH_FEED 0
#endif
#ifndef TC_TEST_BATCH_COMPARE
#define TC_TEST_BATCH_COMPARE 0
#endif
#ifndef TC_TEST_BATCH_ADVERSARY
#define TC_TEST_BATCH_ADVERSARY 0
#endif
//   TC_BATCH_RECEIPTS (S4, with TC_BATCH_PATH): no receipt an event and no receipt window; one receipt tree over a
//     node's events and one signature, made on the grid at the leader's proposal (batch_intake.cuh).
#ifndef TC_BATCH_RECEIPTS
#define TC_BATCH_RECEIPTS 0
#endif
//   TC_BATCH_EXEC (S5, with TC_BATCH_RECEIPTS): the leader takes a window the grid ran whole (every event
//     applied) in one step: the job writes its events into the stream; the lane marks the pool and moves counts.
#ifndef TC_BATCH_EXEC
#define TC_BATCH_EXEC 0
#endif
#if TC_BATCH_RECEIPTS && !TC_BATCH_PATH
#error "TC_BATCH_RECEIPTS is slice S4 of TC_BATCH_PATH"
#endif
#if (TC_TEST_BATCH_FEED || TC_TEST_BATCH_COMPARE || TC_TEST_BATCH_ADVERSARY) && !TC_BATCH_PATH
#error "the batch path's TEST switches need TC_BATCH_PATH"
#endif
// The batch path, slice S3 (dissemination). OFF by default;
// with 0 every kernel preprocesses to exactly the source it had before (directives only here).
//   TC_BATCH_WIRE (with TC_BATCH_POOL): batches travel as real frames. A client or gateway sends one batch
//     message (count, offsets, the requests; up to TC_BATCH_WIRE_BYTES, 1 MiB by default) to every
//     validator; its frames are taken many a receive call, straight into a batch store (no assembly
//     slot), and the S1 job takes each batch from there. A leader's proposal names each whole batch it
//     ordered by the root over the requests its own job kept (a reference part), not by their bytes; a
//     follower whose own job kept the same set (same root) takes it from its store on the grid; one
//     that does not asks the leader for its kept set, checks its root on the grid, and takes that.
//   TC_TEST_BATCH_WITHHOLD (TEST ONLY): the load source never sends batch TC_TEST_BATCH_WITHHOLD (its
//     index, from 0) to validator TC_TEST_BATCH_WITHHOLD_FROM (default 2), so that validator must fetch it.
#ifndef TC_BATCH_WIRE
#define TC_BATCH_WIRE 0
#endif
#if TC_BATCH_WIRE && (!TC_BATCH_POOL || TC_TEST_BATCH_FEED || TC_TEST_BATCH_COMPARE || !TC_PROPOSAL_FRAGMENTS || !TC_STREAM_RING)
#error "TC_BATCH_WIRE (S3) needs TC_BATCH_POOL, TC_PROPOSAL_FRAGMENTS and TC_STREAM_RING, and replaces TC_TEST_BATCH_FEED"
#endif
//   TC_TEST_WIRE_OVERSIZE (TEST ONLY): validator 0's Nth wire proposal header claims more bytes than in_bound allows.
//   TC_TEST_RROOT_FLIP (TEST ONLY, with TC_BATCH_RECEIPTS): validator 0's Nth signed receipt root has a bit flipped.
#if defined(TC_TEST_RROOT_FLIP) && !(TC_BATCH_WIRE && TC_BATCH_RECEIPTS)
#error "TC_TEST_RROOT_FLIP needs TC_BATCH_WIRE and TC_BATCH_RECEIPTS"
#endif
#if defined(TC_TEST_WIRE_OVERSIZE) && !TC_BATCH_WIRE
#error "TC_TEST_WIRE_OVERSIZE is a TEST switch of TC_BATCH_WIRE"
#endif
#if defined(TC_TEST_BATCH_WITHHOLD) && !TC_BATCH_WIRE
#error "TC_TEST_BATCH_WITHHOLD is a TEST switch of TC_BATCH_WIRE"
#endif
// Core B (docs/consensus.md). OFF by default; with 0 every kernel preprocesses to exactly
// the source it had before (directives only). Ordering apart from data: a proposal names the leader's pooled batches
// (reference parts) with their order root and the newest result the leader executed; a follower votes iff it holds
// every batch, made the order root itself and computed the carried result itself; nothing is executed before the
// vote; each decided node is executed after its decision by one grid job on the one decided state, and its result
// (state root, receipt root) is signed and sent as a result vote (a quorum: the result certificate).
//   TC_TEST_COREB_BAD_RESULT=k (TEST ONLY): validator 0's k-th proposal carries a wrong result digest (no votes).
//   TC_TEST_COREB_NO_ANSWER (TEST ONLY): no validator answers a kept-set request from validator
//     TC_TEST_BATCH_WITHHOLD_FROM (with TC_TEST_BATCH_WITHHOLD: that validator cannot fetch the batch: no vote from it).
#ifndef TC_CORE_B
#define TC_CORE_B 0
#endif
// Opt-in: let the Core B execution job pack unchunked v2 level leaves for the word hasher.
#ifndef TC_CB_PACKED_PRICE_LEAF
#define TC_CB_PACKED_PRICE_LEAF 0
#endif
// Use the grid book check's FIFO ranks to pack the same v2 leaves in parallel.
#ifndef TC_CB_GRID_PRICE_PACK
#define TC_CB_GRID_PRICE_PACK 0
#endif
// Expand independent SHA-256 message schedules for densely occupied v2 price leaves.
#ifndef TC_CB_GRID_PRICE_SHA
#define TC_CB_GRID_PRICE_SHA 0
#endif
// TC_INTAKE_VERIFY_EACH: the batch intake job's signature stage one thread a request (fast::verify_prepared, the same
// verifier and candidate keys as the warp form) instead of one warp a request. ON by default in a core B build.
#ifndef TC_INTAKE_VERIFY_EACH
#define TC_INTAKE_VERIFY_EACH TC_CORE_B
#endif
#if TC_INTAKE_VERIFY_EACH && !TC_BATCH_PATH
#error "TC_INTAKE_VERIFY_EACH is the batch intake job's (TC_BATCH_PATH)"
#endif
#if TC_CORE_B && !(TC_BATCH_WIRE && TC_BATCH_EXEC && TC_FORMAT_B && TC_STREAM_RING && TC_S5C_LEAF_RING && \
                   defined(TC_SETTLE_REPLAY_PAR) && TC_SETTLE_REPLAY_PAR && TC_SIGN_JOB)
#error "TC_CORE_B needs TC_BATCH_WIRE, TC_BATCH_EXEC, TC_FORMAT_B, TC_STREAM_RING, TC_S5C_LEAF_RING, TC_SETTLE_REPLAY_PAR, TC_SIGN_JOB"
#endif
#if (defined(TC_TEST_COREB_BAD_RESULT) || defined(TC_TEST_COREB_NO_ANSWER)) && !TC_CORE_B
#error "TC_TEST_COREB_* are TEST switches of TC_CORE_B"
#endif
// Core B, chained decisions (docs/consensus.md). OFF by default; with 0 every
// kernel preprocesses to the source it had. One proposal a view, carrying its parent's certificate; one vote kind
// (PREPARE); a QC on x locks x's parent and decides x's grandparent g when g, parent(x), x are of consecutive views
// (the three-chain); every QC learned moves the view past it; the leader proposes as soon as it holds QC(v-1)
// (execution and compaction run beside), excluding what its chain already names. Timeouts, TCs, terms: unchanged.
//   TC_CORE_B_CHAIN_TWO (OFF; an option, not chosen): decide parent(x) on QC(x) when x is of the view after
//     it (two-chain). Safe only with these three premises, each in the code (note section 3.2): (1) a TC names the
//     highest QC its signers reported and a TC-justified proposal's justify must be it (highest_report_at,
//     justified); (2) no vote after one's own timeout of the view (record_vote, timeout_sent); (3) the vote raises
//     the voter's highest QC to the proposal's justify (prepare under TC_CORE_B_CHAIN). Break any one and two
//     validators can decide conflicting nodes (the model's attacks, tests/cb_chain_model.py --attacks).
#ifndef TC_CORE_B_CHAIN
#define TC_CORE_B_CHAIN 0
#endif
#ifndef TC_CORE_B_CHAIN_TWO
#define TC_CORE_B_CHAIN_TWO 0
#endif
#if TC_CORE_B_CHAIN && !TC_CORE_B
#error "TC_CORE_B_CHAIN is core B's (TC_CORE_B)"
#endif
// TC_RVOTE_DEEP (on with TC_CORE_B_CHAIN): the result votes' transport sized for several nodes decided at once, and
// never dropping a vote of a decided node (core_b_result.cuh): signing queue, outgoing and incoming rings sized from the
// execution queue (EXEC_QUEUE), outgoing votes held (not replaced) while their transport slot is still being sent,
// certificates kept by position in a searched table (not position mod 16, where positions 1,032 / 2,056 / ... collide).
#ifndef TC_RVOTE_DEEP
#define TC_RVOTE_DEEP TC_CORE_B_CHAIN
#endif
// TC_CORE_B_AVAIL (on with TC_CORE_B_CHAIN): availability promises. Each
// validator signs, at its intake of a batch, "I hold the batch whose kept set has root R" (domain batch-avail/v1, the
// kept root proposals name) and sends it to the others; a leader names a batch only once it holds promises for it
// from validators whose weight, with its own, reaches the quorum. When a leader may name a batch changes, not what a
// validator may vote for (it still holds every named batch itself).
#ifndef TC_CORE_B_AVAIL
#define TC_CORE_B_AVAIL TC_CORE_B_CHAIN
#endif
#if TC_CORE_B_AVAIL && !TC_CORE_B
#error "TC_CORE_B_AVAIL is core B's"
#endif
// TC_AVAIL_PROMPT (on with TC_CORE_B_AVAIL): a promise is put to signing at the
// intake that makes it, and a signed one is sent at the turn's start and between frames (with TC_SEND_ON_RELEASE it
// leaves at once), not only from drive at the turn's end. What a promise is and when a leader may name a batch: unchanged.
#ifndef TC_AVAIL_PROMPT
#define TC_AVAIL_PROMPT TC_CORE_B_AVAIL
#endif
#if TC_AVAIL_PROMPT && !TC_CORE_B_AVAIL
#error "TC_AVAIL_PROMPT is TC_CORE_B_AVAIL's"
#endif
// TC_POOL_WINDOWS (default 2): the pool is TC_POOL_WINDOWS x H requests. Two
// windows hold one decision in flight and the next one arriving. The chained rule keeps more named and not yet compacted:
// when the leader of view v proposes on QC(v-1), QC(v-1) has decided the node of view v-3, and the nodes of views v-2,
// v-1 and v are named and undecided (three, each at most H events); the decided ones wait for execution and compaction
// beside. The chained builds use 5: the three undecided nodes plus today's two windows (decided-not-compacted and
// arriving). TC_POOL_SOFT_WINDOWS (default TC_POOL_WINDOWS): with TC_ORDER_RING, a client batch is admitted up to that
// many windows only; above it only while a reference to a batch not held here waits (a pending proposal names a batch
// this validator lacks), so the reserve is there for named batches and arrivals cannot take it.
#ifndef TC_POOL_WINDOWS
#define TC_POOL_WINDOWS 2
#endif
#ifndef TC_POOL_SOFT_WINDOWS
#define TC_POOL_SOFT_WINDOWS TC_POOL_WINDOWS
#endif
#if TC_POOL_SOFT_WINDOWS > TC_POOL_WINDOWS || TC_POOL_WINDOWS < 2
#error "TC_POOL_SOFT_WINDOWS <= TC_POOL_WINDOWS, TC_POOL_WINDOWS >= 2"
#endif
#if TC_CORE_B_CHAIN_TWO && !TC_CORE_B_CHAIN
#error "TC_CORE_B_CHAIN_TWO is an option of TC_CORE_B_CHAIN"
#endif
// TC_CORE_B_CATCHUP (on with TC_CORE_B; protocol/core_b_catchup.cuh): a validator behind on a core B
// chain learns the decided headers from its peers (each with the certificates that decide it, checked as live ones),
// fetches each decided node's events by its order root from the peers' stream rings (checked by the VERIFY job),
// stages each node and its decision through the replica's own checks, executes them with the execution job, checks
// every carried result digest against its own results, and votes again only once it is at the head. Every validator
// serves the decided headers and bodies it still holds in memory. With it off every kernel preprocesses as before.
//   TC_TEST_CBC_LIAR=v (TEST ONLY): validator v serves its first decided header with a bad commit certificate and
//     every third body with one byte flipped: the catching-up validator must refuse both and use another peer.
// ON with TC_CORE_B (coordinator, 21 November: without it a follower that misses one node starts the journal catch-up,
// which cannot read a B chain, and never votes again: p4-1m #2). A core B
// build without it does not compile.
#ifndef TC_CORE_B_CATCHUP
#define TC_CORE_B_CATCHUP TC_CORE_B
#endif
#if TC_CORE_B && !TC_CORE_B_CATCHUP
#error "TC_CORE_B needs TC_CORE_B_CATCHUP: the journal catch-up cannot serve a core B chain"
#endif
#if TC_CORE_B_CATCHUP && !(TC_CORE_B && TC_PROPOSAL_FRAGMENTS && TC_STREAM_RING)
#error "TC_CORE_B_CATCHUP is core B's catch-up (TC_CORE_B, TC_PROPOSAL_FRAGMENTS, TC_STREAM_RING)"
#endif
#if defined(TC_TEST_CBC_LIAR) && !TC_CORE_B_CATCHUP
#error "TC_TEST_CBC_LIAR is a TEST switch of TC_CORE_B_CATCHUP"
#endif
#if TC_CB_CHAIN_RECEIPT_ROOTS && (!TC_CORE_B_CHAIN || TC_CB_EXEC_LEGACY)
#error "TC_CB_CHAIN_RECEIPT_ROOTS requires the canonical Core B chained executor"
#endif
#if TC_CB_CHAIN_SPEC_EXEC && (!TC_CORE_B_CHAIN || (!TC_CB_EXEC_WORKER && !TC_CB_TERM_SHADOW_WIRE) || TC_CB_EXEC_LEGACY)
// The term fixture leases the same canonical kernels directly from its own mailbox.
#error "TC_CB_CHAIN_SPEC_EXEC requires the dedicated canonical Core B chained executor"
#endif
#if TC_CB_CHAIN_CLIENT_PROOFS && (!TC_CORE_B_CHAIN || TC_CORE_B_CHAIN_TWO)
#error "TC_CB_CHAIN_CLIENT_PROOFS requires the Core B three-chain"
#endif
// Chained pipeline experiments: different GPU workers and payload preparation
// schedule the same proof, order payload and result checks.
#if (TC_CB_CERTIFIED_ANCHOR || TC_CB_PREPARE_AHEAD || TC_CB_FOREIGN_RANGES) && !TC_CORE_B_CHAIN
#error "The Core B order pipeline requires TC_CORE_B_CHAIN"
#endif
#if TC_CB_FOREIGN_RANGES && !TC_JOBS_CHAIN
#error "TC_CB_FOREIGN_RANGES requires COPY followed by ORDER in the same job"
#endif
#if TC_CB_PREPARE_BEFORE_QC && !TC_CB_PREPARE_AHEAD
#error "TC_CB_PREPARE_BEFORE_QC requires TC_CB_PREPARE_AHEAD"
#endif
#if TC_CB_DATA_PREVIEW && !(TC_CORE_B_AVAIL && TC_CB_LEAD_FUSE && TC_CB_PREPARE_BEFORE_QC && TC_JOBS_SLOTS && TC_JOBS_CHAIN)
#error "TC_CB_DATA_PREVIEW requires the availability, fused preparation and chained COPY jobs"
#endif
// TC_CB_PRUNE_LEAN (off; on in the cb lane tags of tests/testnet/cb/build.sh):
// the validator's prune at each decision (actor_settle) moves the kept history entries without their
// `execution` (an auth::State, receipts sized by H, copied by one thread on the lane). Under core B no history entry
// holds a state (coreb::store_node keeps none but its two counts, which are still moved) and nothing reads one
// (section 8.1 lists every reader). The client's prune, prune_from/prune_void and release_off_path are unchanged.
//   TC_BREAK_CB_PRUNE_LEAN (TEST ONLY, broken build): the lean move takes the entry before the one it moves (a remap
//     off by one): the committed node is misplaced, which the run must refuse.
#ifndef TC_CB_PRUNE_LEAN
#define TC_CB_PRUNE_LEAN 0
#endif
#if TC_CB_PRUNE_LEAN && !(TC_CORE_B && TC_STREAM_RING && TC_S5C_ENTRY)
#error "TC_CB_PRUNE_LEAN is core B's (TC_CORE_B, TC_STREAM_RING, TC_S5C_ENTRY)"
#endif
#if defined(TC_BREAK_CB_PRUNE_LEAN) && !TC_CB_PRUNE_LEAN
#error "TC_BREAK_CB_PRUNE_LEAN is a TEST switch of TC_CB_PRUNE_LEAN"
#endif
// TC_S5C_AUDIT_WAIT_KEEP (with the cursor): a window leaf whose stored nodes
// are not all held yet (audit_from_history 0) is kept for the drain. OFF.
#ifndef TC_S5C_AUDIT_WAIT_KEEP
#define TC_S5C_AUDIT_WAIT_KEEP 0
#endif
// TC_S5C_FETCH_ASSEMBLING: a receipt's base is not fetched while a live
// fragment assembly holds that node (fetch_receipt_base). OFF.
#ifndef TC_S5C_FETCH_ASSEMBLING
#define TC_S5C_FETCH_ASSEMBLING 0
#endif
// TC_S5C_REQUEST_SEEN: a REQUEST message whose transport id is that of one whose
// request is already pooled (or spent) is dropped before decode, intake and
// pool_request (actor.cuh seen_has). OFF.
#ifndef TC_S5C_REQUEST_SEEN
#define TC_S5C_REQUEST_SEEN 0
#endif
// TC_S5C_DIAG_FETCH (diagnostic): fetch_history calls by call site
// (actor.cuh TC_FETCH_NOTE), per validator: tc_s5c_fetch_sites.
// TC_S5C_KEEP_UNSENT_WINDOWS: at a change of view a leader keeps a receipt
// window not yet sent once to every follower (actor.cuh synchronize_view),
// where it erased any window sent once to anyone (the client first). OFF.
#ifndef TC_S5C_KEEP_UNSENT_WINDOWS
#define TC_S5C_KEEP_UNSENT_WINDOWS 0
#endif
// TC_S5C_FRAG_ID_CACHE (with fragments): the transport ids of the last four
// nodes' fragment messages (sent or received), by header hash and index, so a
// node sent again queues its fragments without hashing them (peer_transport
// queue's id_known). OFF.
#ifndef TC_S5C_FRAG_ID_CACHE
#define TC_S5C_FRAG_ID_CACHE 0
#endif
// TC_S5C_KEEP_BASE_WINDOWS: a leader keeps its unsent receipt windows across a
// new base of its own term that already holds its whole stream (nothing to
// carry), where it erased them (actor.cuh execution_step). OFF.
// A follower does not carry a tail
// from another term into a term's first receipt (off: as before).
#ifndef TC_VS_TAIL_TERM
#define TC_VS_TAIL_TERM 0
#endif
#ifndef TC_S5C_KEEP_BASE_WINDOWS
#define TC_S5C_KEEP_BASE_WINDOWS 0
#endif
#ifndef TC_S5C_LEAF_RING
// TC_S5C_LEAF_RING (with the stream ring and fragments): each ring slot keeps
// its record leaf, computed once (at decode from a fragment, or at the first
// plan), so a node planned again (a fetch answer) hashes none of its records
// again (command_fragments.cuh frag_plan). OFF by default.
#define TC_S5C_LEAF_RING 0
#endif
#ifndef TC_S5C_DIAG_FETCH
#define TC_S5C_DIAG_FETCH 0
#endif
#if TC_S5C_DIAG_FETCH
namespace tc {
__device__ unsigned long long tc_fetch_notes[8][16];
__device__ inline void fetch_note_count(uint32_t who, uint32_t k) { if (who < 8 && k < 16) atomicAdd(&tc_fetch_notes[who][k], 1ull); }
} // namespace tc
#define TC_FETCH_NOTE(a, k) ::tc::fetch_note_count((a).link.identity, k),
#else
#define TC_FETCH_NOTE(a, k)
#endif
// TC_S5C_DIAG_CHECKS (diagnostic): calls and clock64 cycles of each
// TC_ROUND_SPAN(CHECKING) point (the decision-time kind sig_check), summed over
// validators: 0 pool_request, 1 check_vote, 2 a checkpoint statement, 3
// verify_tentative, 4 verify_window, 5 verify_piece (tc_s5c_check_sites).
#ifndef TC_S5C_DIAG_CHECKS
#define TC_S5C_DIAG_CHECKS 0
#endif
#if TC_S5C_DIAG_CHECKS
namespace tc {
__device__ unsigned long long tc_check_sites[8][2];
struct CheckSite {
  uint32_t k; long long t;
  __device__ explicit CheckSite(uint32_t site) : k(site), t(clock64()) {}
  __device__ ~CheckSite() { atomicAdd(&tc_check_sites[k & 7][0], 1ull); atomicAdd(&tc_check_sites[k & 7][1], (unsigned long long)(clock64() - t)); }
};
} // namespace tc
#define TC_CHECK_SITE(k) ::tc::CheckSite tc_check_site_{k}
#else
#define TC_CHECK_SITE(k)
#endif
#ifndef TC_STREAM_RING_FACTOR
#define TC_STREAM_RING_FACTOR 24
#endif
#ifndef TC_STREAM_CLIENT_RING_FACTOR
#define TC_STREAM_CLIENT_RING_FACTOR 16
#endif
// TC_STREAM_RING_CHECK (test builds): every allocation checks that it writes
// over no held span (EventRing::clobbered; tc_runtime_ring_clobbers; the
// runner fails a run where any is). OFF by default.
#ifndef TC_STREAM_RING_CHECK
#define TC_STREAM_RING_CHECK 0
#endif
#if TC_STREAM_RING && !(TC_S5C_COMMAND && TC_S5C_ENTRY)
#error "TC_STREAM_RING builds on TC_S5C_COMMAND and TC_S5C_ENTRY (count-bounded copies)"
#endif
#if TC_STREAM_RING && TC_MAKER_SLOTS
#error "TC_STREAM_RING is the no-slots path for now (the led ring's section copy is not converted)"
#endif
#if TC_S5C_AUDIT_CURSOR && !TC_S5C_AUDIT_HISTORY
#error "TC_S5C_AUDIT_CURSOR needs TC_S5C_AUDIT_HISTORY"
#endif
#if TC_S5C_AUDIT && TC_FORMAT_B && TC_MAKER_SLOTS
#error "TC_S5C_AUDIT is the no-slots path (slots audit once by audited_once)"
#endif
#if TC_PROPOSAL_FRAGMENTS
// S5b sub-slice B: nodes in fragments (protocol/command_fragments.cuh); the
// window may then pass the 64 KiB message: H up to 4,096 (a compile-time bound).
#if defined(TC_S5C_BOUND) && TC_S5C_BOUND
// S5c: the bound S_MAX = N_MAX up to 16,384 (a bound on a step's time and
// memory, never a target: a node is cut when the pass is over, whatever its size).
// (32,768 since 20 November: auth.cuh node_events' peaks, receipts.cuh RECEIPT_PATH and the admission index's
// 32-bit slots take it)
#if !TC_S5B || TC_HISTORY < 32 || TC_HISTORY > 32768 || (TC_HISTORY & (TC_HISTORY - 1))
#error "TC_S5C_BOUND: TC_S5B with TC_HISTORY a power of two from 32 to 32768"
#endif
#else
#if !TC_S5B || TC_HISTORY < 32 || TC_HISTORY > 4096 || (TC_HISTORY & (TC_HISTORY - 1))
#error "TC_PROPOSAL_FRAGMENTS: TC_S5B with TC_HISTORY a power of two from 32 to 4096"
#endif
#endif
#elif TC_S5B && (TC_HISTORY < 32 || TC_HISTORY > 256 || (TC_HISTORY & (TC_HISTORY - 1)))
#error "TC_HISTORY: a power of two from 32 to 256"
#endif
// Agreed node time (docs/oracle.md): a leader-stamped
// time in each node, bound in its id; slot lapse and max_age by it; the carry rule.
// Off (0) the build preprocesses to exactly the source it had before.
#ifndef TC_NODE_TIME
#define TC_NODE_TIME 0
#endif
#if TC_NODE_TIME && !TC_FORMAT_B
#error "TC_NODE_TIME needs TC_FORMAT_B (the time is bound into the b1t node id)"
#endif
// Collateral (docs/markets.md,
// "Collateral and solvency"): the funded ledger. The account row becomes {net_lots,
// collateral, sent, received} (32 bytes; collateral replaces cash_ticks), a fill
// moves k*q*p of collateral, a taker whose free collateral would go negative is
// refused whole (COLLATERAL_SHORT), deposits and withdrawals are ops 8 and 9.
// OFF by default: with 0 every kernel preprocesses to exactly the source it had
// before. Needs format B (its own leaf labels). The batched walk (TC_S5A_WALK,
// parallel/walk.cuh) does not move collateral yet: refused at compile time.
#ifndef TC_COLLATERAL
#define TC_COLLATERAL 0
#endif
#if TC_COLLATERAL && !TC_FORMAT_B
#error "TC_COLLATERAL needs TC_FORMAT_B (the collateral rows have format B's own labels)"
#endif
// Staked AMBA backs the house maker (docs/markets.md, "Credit"): the
// market's credit line (credit_owner, credit_limit; committed in the market header), the credit import (OP_CREDIT),
// the credit owner's admission rules (CREDIT_OWNER, the worm's carry check, its withdraw bound), the settlement that
// can come up short (short_d, short_r) and the withdrawals after it. OFF by default: with 0 every kernel preprocesses
// to exactly the source it had before.
#ifndef TC_CREDIT
#define TC_CREDIT 0
#endif
#if TC_CREDIT && !(TC_COLLATERAL && TC_SETTLEMENT && TC_FORMAT_B)
#error "TC_CREDIT needs TC_COLLATERAL, TC_SETTLEMENT and TC_FORMAT_B (the funded ledger, its imports, format B's leaves)"
#endif
// Shared USDC uses the funded Format B ledger. Its registry size comes from the bundle.
#ifndef TC_MARKET_TRANSFER
#define TC_MARKET_TRANSFER 0
#endif
#if TC_MARKET_TRANSFER && !(TC_COLLATERAL && TC_FORMAT_B)
#error "TC_MARKET_TRANSFER requires TC_COLLATERAL and TC_FORMAT_B"
#endif
// Oracle cash (docs/oracle.md): users' collateral into the oracle (cash op OP_ORACLE_IN, root-signed)
// and back (import OP_ORACLE_OUT, ring-checked), the market's two totals oracle_in and oracle_out committed in the
// market header after the credit line. The bridge's counters (sent, received) are not touched. OFF by default: with
// 0 every kernel preprocesses to exactly the source it had before.
#ifndef TC_ORACLE_CASH
#define TC_ORACLE_CASH 0
#endif
#if TC_ORACLE_CASH && !(TC_COLLATERAL && TC_SETTLEMENT && TC_FORMAT_B && TC_CREDIT)
#error "TC_ORACLE_CASH needs TC_COLLATERAL, TC_SETTLEMENT, TC_FORMAT_B and TC_CREDIT (the production line's funded ledger; its totals follow the credit line in every layout)"
#endif
// The AMBA/USDC spot market (docs/markets.md): the funded ledger in its spot form. The
// account row becomes SpotBalance {base, quote, base_received, base_sent, quote_received, quote_sent} (48 bytes); a tick
// p costs lo + p * step quote units a lot of LOT base units (the grid: genesis economics, committed in the market
// header with both assets' totals); a fill moves LOT base units a lot against the maker's cost; a buy is admitted when
// q * cost(p) <= free quote, a sell when q * LOT <= free base (else COLLATERAL_SHORT); deposits and withdrawals (ops 8
// and 9) name their asset in side (0 quote, 1 base). No position and no settlement. OFF by default: with 0 every kernel
// preprocesses to exactly the source it had before. The scalar path only (tc::apply_event, the commitment, the
// genesis): the scan's bound, the batched walk, the resting lane and the engine's lanes refuse it at compile time until
// each is ported (design section 4 item 4).
#ifndef TC_SPOT
#define TC_SPOT 0
#endif
#if TC_SPOT && !(TC_COLLATERAL && TC_FORMAT_B)
#error "TC_SPOT needs TC_COLLATERAL and TC_FORMAT_B (the funded ledger's cash ops, CASH requests and resting sums; format B's leaves)"
#endif
#if TC_SPOT && (TC_MAKER_SLOTS || TC_CREDIT || TC_ORACLE_CASH || TC_MARKET_TRANSFER)
#error "TC_SPOT: a spot market has no maker slots, credit line, oracle cash or shared USDC (all on futures rows)"
#endif
// TC_SPOT with TC_SETTLEMENT (core B's line needs the settlement machinery: TC_SETTLE_REPLAY_PAR): compiled, but a spot
// market never closes or settles: every import is refused (settle/chain.cuh, apply_import), the market stays Open.
// TC_SPOT with the engine (TC_ENGINE, TC_INDEX_PAR, the TC_CO_* margin machinery): refused at compile time until ported
// (engine/window.cuh, contested.cuh); the spot build matches on the S5a walk (parallel/walk.cuh) instead.
#if TC_SPOT && (TC_WORM_GUARD || TC_WORM_VM)
#error "TC_SPOT: the worm reads and places on futures rows; not ported to the spot rows"
#endif
// The unified engine (the unified contract, slice U1): one engine of account rows (usdc,
// amba and their bridge counters, 48 bytes) and market sections (futures and spot, listed, settled and retired by
// imports), every section's requirement summed against the one row. tc/unified.cuh takes the place of tc/market.cuh
// and tc/events.cuh, and MarketState and Balance are not defined, so every path not yet ported fails to compile
// instead of running the old ledger. OFF by default: with 0 every kernel preprocesses to exactly the source it had
// before. The scalar path only (the engine's lanes, the commitments, the term machinery: later slices).
#ifndef TC_UNIFIED
#define TC_UNIFIED 0
#endif
#if TC_UNIFIED && !(TC_COLLATERAL && TC_FORMAT_B)
#error "TC_UNIFIED needs TC_COLLATERAL and TC_FORMAT_B (the funded ledger's cash ops, CASH requests and resting sums; format B's leaves)"
#endif
#if TC_UNIFIED && (TC_SPOT || TC_MARKET_TRANSFER || TC_MAKER_SLOTS)
#error "TC_UNIFIED: spot is a section kind of the one engine, and shared USDC and maker slots are not ported (one row an account)"
#endif
// The single-market credit line, oracle cash and worm layers: in the unified engine credit and oracle cash are each
// section's own (contract 4, its imports), and the worm bank is the engine's (TC_UNIFIED_WORM_VM below).
#if TC_UNIFIED && (TC_CREDIT || TC_ORACLE_CASH || TC_WORM_GUARD || TC_WORM_VIEW)
#error "TC_UNIFIED: credit and oracle cash are the sections' (contract 4); the guard and view worm layers are not ported"
#endif
// The unified chain's ingress and imports (contract 14.1 and 14.7): a request names a section, not the chain, so
// ingress takes any nonzero market, and the leader places the unified imports from the ring rows of 14.7. The sink
// (TC_UNIFIED) implies it; the ordering module, which holds no engine, takes it alone (-DTC_UNIFIED_INGRESS=1).
#ifndef TC_UNIFIED_INGRESS
#define TC_UNIFIED_INGRESS TC_UNIFIED
#endif
#if TC_UNIFIED && !TC_UNIFIED_INGRESS
#error "TC_UNIFIED implies TC_UNIFIED_INGRESS"
#endif
// The spot house (the unified contract section 21): the market maker of a spot section with
// an AMBA-backed USDC line (import HOUSE_LINE 40) and a quoting target that follows the Meteora samples (HOUSE_TARGET
// 41); it only makes, inside bounds the target and the last sample set. Off (0, the default): ops 40 and 41 are unknown
// imports and every rule is sections 1-20's. The sink takes it with TC_UNIFIED, the ordering module with
// TC_UNIFIED_INGRESS (its parse_import then knows 40 and 41).
#ifndef TC_UNIFIED_SPOT_HOUSE
#define TC_UNIFIED_SPOT_HOUSE 0
#endif
#if TC_UNIFIED_SPOT_HOUSE && !TC_UNIFIED_INGRESS
#error "TC_UNIFIED_SPOT_HOUSE is a unified chain's (TC_UNIFIED, or TC_UNIFIED_INGRESS in the ordering module)"
#endif
// The Worm VM v2 on a unified spot section (docs/worm.md 6.8, stage 2): one Core B bank
// in the engine, bound to one spot section by its opening, the worm stake held in the owners' rows (requests 15 STAKE
// and 16 UNSTAKE), the mark from the section's committed Meteora sample, the house's bounds on its worm's quotes. The
// engine's worm (tc/unified.cuh, tc/unified_worm.cuh); with TC_WORM_VM too (stage 2b, the guard below) the auth wiring of
// kinds 19-22 onto a unified state, the transcript's leaves, the engine root's binding of the bank and its carry. OFF
// (0, the default): nothing of it is compiled and every build preprocesses as before.
#ifndef TC_UNIFIED_WORM_VM
#define TC_UNIFIED_WORM_VM 0
#endif
#if TC_UNIFIED_WORM_VM && !(TC_UNIFIED_INGRESS && TC_UNIFIED_SPOT_HOUSE)
#error "TC_UNIFIED_WORM_VM is a unified chain's with the spot house (TC_UNIFIED or TC_UNIFIED_INGRESS, TC_UNIFIED_SPOT_HOUSE)"
#endif
// Worm VM v2 on a unified chain (stage 2b): exactly with the engine's worm on a
// spot house section, TC_UNIFIED && TC_UNIFIED_SPOT_HOUSE && TC_UNIFIED_WORM_VM && TC_WORM_VM; kinds 19-22 then reach the
// engine's bank (worm/worm_vm_unified.cuh). Any other unified build with TC_WORM_VM is refused, as before.
#if TC_UNIFIED && TC_WORM_VM && !(TC_UNIFIED_SPOT_HOUSE && defined(TC_UNIFIED_WORM_VM) && TC_UNIFIED_WORM_VM)
#error "TC_UNIFIED with TC_WORM_VM: only the engine's worm (TC_UNIFIED_SPOT_HOUSE and TC_UNIFIED_WORM_VM)"
#endif
// TC_COLLATERAL with TC_S5A_WALK: parallel/walk.cuh moves collateral as do_limit does
// (docs/state-commitments.md; the #error that stood here is removed).
// Chunked levels (market-state/b2) and collateral (market-state/c1) together: market-state/c2,
// c1's header over c1's account leaves and b2's level leaves (docs/state-commitments.md,
// "Price levels, in chunks"; the #error that stood here is removed).
#ifndef TC_RANGES
#define TC_RANGES 0
#endif
#if TC_RANGES && (!TC_COLLATERAL || !TC_FORMAT_B || TC_SPOT)
#error "TC_RANGES requires collateralized Format B futures"
#endif

