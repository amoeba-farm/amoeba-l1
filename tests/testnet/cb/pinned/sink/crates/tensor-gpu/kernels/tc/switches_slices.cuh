// Part of tc.cuh, included only from there (at file scope).
// Build switches and their defaults (directives only): maker slots, settlement, commitment format B and
// slices S2 to S5c.

// Maker slots on the consensus path (docs/worm.md).
// OFF by default: with 0 every kernel preprocesses to exactly the source it had
// before the slot wiring. Build with -DTC_MAKER_SLOTS=1 to turn it on.
#ifndef TC_MAKER_SLOTS
#define TC_MAKER_SLOTS 0
#endif
// Settlement and the oracle imports on the chain (docs/oracle.md).
// OFF by default: with 0 every kernel preprocesses to exactly the source it had
// before. Build with -DTC_SETTLEMENT=1 to turn it on (with or without slots).
#ifndef TC_SETTLEMENT
#define TC_SETTLEMENT 0
#endif
// Commitment format B (slice S1: the
// primitives only, commitment/format_b.cuh). OFF by default: with 0 every kernel
// preprocesses to exactly the source it had before. -DTC_FORMAT_B=1 turns it on.
#ifndef TC_FORMAT_B
#define TC_FORMAT_B 0
#endif
// Slice S4 brought format B to the runtime in two steps: the market and the
// node, then the slot placement points and the settlement rows as leaves at
// their positions. Both build with B.
// Slice S2 of the stream runtime: indexed
// pool admission (protocol/admission_index.cuh) and the leader's lazy tentative
// copy (ranked change 1 of the decision-time work). Scheduling only,
// no committed byte. OFF by default: with 0 every kernel preprocesses to exactly
// the source it had before. -DTC_S2=1 turns both on; -DTC_INDEXED_ADMISSION=1 or
// -DTC_LAZY_TENTATIVE=1 one alone (-DTC_TEST_LAZY_TENTATIVE, the decision-time
// record's name, still selects the second).
#ifndef TC_S2
#define TC_S2 0
#endif
#ifndef TC_INDEXED_ADMISSION
#define TC_INDEXED_ADMISSION TC_S2
#endif
#ifndef TC_LAZY_TENTATIVE
#ifdef TC_TEST_LAZY_TENTATIVE
#define TC_LAZY_TENTATIVE 1
#else
#define TC_LAZY_TENTATIVE TC_S2
#endif
#endif
// Slice S5a, sub-slice 1: no state root
// per order. Under receipts format 5 nothing signed needs one, so the execution
// job no longer hashes each output's state; the kept trees follow every event
// (apply_event_kept marks what it wrote) and the state is hashed where a root is
// read (make_node, once a node). Scheduling only, no committed byte. OFF by
// default: with 0 every kernel preprocesses to exactly the source it had before.
#ifndef TC_S5A
#define TC_S5A 0
#endif
#if TC_S5A && !TC_FORMAT_B
#error "TC_S5A needs TC_FORMAT_B (format-4 receipts sign a state root per order)"
#endif
// S5a sub-slice 2 (same record): ONE working state per window. The execution
// job writes the window's end state once (TentativeJob::Cache::end), not a whole
// State per output; the leader consumes outputs without a state and the stream
// is re-applied only when it is read mid-window (actor.cuh lazy_replay).
// Scheduling only, no committed byte. OFF by default (preprocess-identical).
#ifndef TC_S5A_WINDOW
#define TC_S5A_WINDOW 0
#endif
#if TC_S5A_WINDOW && !(TC_S5A && TC_LAZY_TENTATIVE)
#error "TC_S5A_WINDOW needs TC_S5A and TC_LAZY_TENTATIVE (-DTC_S2=1)"
#endif
// S5a sub-slice 3: the batched walk (parallel/walk.cuh) in place of the
// window's scan, resting and one-at-a-time market passes, in the execution job
// and in the history replay (followers' validate). OFF by default.
#ifndef TC_S5A_WALK
#define TC_S5A_WALK 0
#endif
#if TC_S5A_WALK && !TC_S5A_WINDOW
#error "TC_S5A_WALK needs TC_S5A_WINDOW"
#endif
// S5b sub-slice A: larger windows with
// today's framing. The pool's executed mask becomes a bitset of POOL bits,
// RECEIPT_LEAVES follows the window, and the runtime's H (HISTORY) is
// TC_HISTORY (32 unless set). OFF by default: H = 32, one-word mask.
#ifndef TC_S5B
#define TC_S5B 0
#endif
#ifndef TC_HISTORY
#define TC_HISTORY 32
#endif
#if TC_HISTORY != 32 && !TC_S5B
#error "TC_HISTORY other than 32 needs TC_S5B"
#endif
#ifndef TC_PROPOSAL_FRAGMENTS
#define TC_PROPOSAL_FRAGMENTS 0
#endif
// S5b B: the leader's window check reads the rest of its window once (at its
// first output) and after a pool compaction only, not at every output (a
// pool epoch): the check was O(H) an order, quadratic a decision (measured:
// the leader's execution span 31 -> 105 -> 393 ms for H = 64 -> 128 -> 256).
#ifndef TC_S5B_POOL_EPOCH
#define TC_S5B_POOL_EPOCH TC_PROPOSAL_FRAGMENTS
#endif
// S5b: a window's receipts travel in PIECES (protocol/receipts.cuh,
// verify_piece): each piece is the signed head, up to TC_RECEIPT_PIECE leaves
// aligned to a subtree of the head's tree, and the sibling hashes from that
// subtree up to the root, so that each piece is checked alone. One message a
// window exceeded 64 KiB above about 256 leaves (164 bytes a leaf): the leader
// stopped in ACTOR_ENCODING at H >= 1,024 under load.
#ifndef TC_RECEIPT_PIECES
#define TC_RECEIPT_PIECES (TC_PROPOSAL_FRAGMENTS && TC_FORMAT_B)
#endif
#ifndef TC_RECEIPT_PIECE
#define TC_RECEIPT_PIECE 256
#endif
// S5b: the transport finds its occupied outgoing slots from a bit mask, not
// by reading every slot: send() read all S slots (S > H) several times a
// frame, so its work a frame grew with H (peer_transport.cuh).
#ifndef TC_S5B_SLOT_MASK
#define TC_S5B_SLOT_MASK TC_PROPOSAL_FRAGMENTS
#endif
// S5b item 1 (18 November): the arrival-order audit (protocol/arrival.cuh
// arrival_audit) decides whether a receipt completes a finding from an index
// kept over the run (numbers and slots as bit sets, the run's passes as
// segments, the latest root request and grant per key), O(1) to O(log H) a
// receipt instead of O(H). Whenever the index says a finding may be made,
// or cannot answer, the old loop runs, so findings, counts and the finding's
// positions are the old ones. TC_ARRIVAL_SIDE_BY_SIDE runs the old check on
// every receipt as well and records any disagreement as a finding (kind 16).
#ifndef TC_ARRIVAL_INCREMENTAL
#define TC_ARRIVAL_INCREMENTAL TC_PROPOSAL_FRAGMENTS
#endif
#ifndef TC_ARRIVAL_SIDE_BY_SIDE
#define TC_ARRIVAL_SIDE_BY_SIDE 0
#endif
#if TC_ARRIVAL_SIDE_BY_SIDE && !TC_ARRIVAL_INCREMENTAL
#error "TC_ARRIVAL_SIDE_BY_SIDE compares TC_ARRIVAL_INCREMENTAL with the old check"
#endif
// S5b sub-slice C: work proportional to
// what arrived, not to the window's bound H. OFF by default.
// TC_S5C_COMMAND: a Command (events[H], about 3.6 MB at H = 4,096) is cleared
// and copied up to its count of events only (protocol/replica.cuh): the
// single dispatching lane cleared or copied the whole structure several times
// a turn (drive, stage, the output), O(H) a turn whatever arrived.
// TC_S5C_DIAG: decision-time spans of that work (decision_time.cuh kinds
// CMD_CLEAR, CMD_COPY, HIST_COPY, POOL_SCAN), old or new code.
#ifndef TC_S5C
#define TC_S5C 0
#endif
#ifndef TC_S5C_COMMAND
#define TC_S5C_COMMAND TC_S5C
#endif
#ifndef TC_S5C_DIAG
#define TC_S5C_DIAG 0
#endif
// TC_S5C_RECEIPT_SKIP: auth::apply_with scans the results ring for an exact
// retry only when the request's nonce is used in the state (protocol/auth.cuh):
// the scan was O(H) an event in every apply (history job, execution job).
#ifndef TC_S5C_RECEIPT_SKIP
#define TC_S5C_RECEIPT_SKIP TC_S5C
#endif
// TC_S5C_ENTRY: a history entry moved by a prune is copied up to its event
// count (protocol/history.cuh entry_copy), not with its whole events[H].
#ifndef TC_S5C_ENTRY
#define TC_S5C_ENTRY TC_S5C
#endif
// TC_S5C_BOUND: H (S_MAX = N_MAX) may be set up to 16,384 with fragments
// (receipts.cuh RECEIPT_PATH, auth.cuh node_events PEAKS). A bound, not a target.
#ifndef TC_S5C_BOUND
#define TC_S5C_BOUND TC_S5C
#endif
// TC_S5C_HELD_RESUME: a held receipt window (actor.cuh accept_window,
// rerun_window) is rerun from its first leaf not yet done, without verifying
// it again: the reruns redid every held leaf at every move of the stream.
#ifndef TC_S5C_HELD_RESUME
#define TC_S5C_HELD_RESUME TC_S5C
#endif
// TC_S5C_AUDIT (no slots; protocol/actor.cuh audit_late, audit_drain): a receipt a
// follower compared at its stream that arrives past a gap in the arrival
// audit's run (pieces of a window out of order) is kept by position and held
// against the arrival order when the gap fills, and every position is audited
// once (the slots path's audited_once). Measured before: H = 1,024 audited
// 1,600 of 2,008 positions, H = 4,096 2,017 (some twice). Evidence only: nothing
// accepted, executed or voted for changes. OFF by default, also with TC_S5C.
#ifndef TC_S5C_AUDIT
#define TC_S5C_AUDIT 0
#endif
// TC_S5C_DIAG_RECEIPT (with TC_S5C_DIAG and TC_DECISION_TIME): the receipt
// span split (decision_time.cuh kinds WIN_OWN, RCPT_CHECKS, RCPT_TAIL,
// RCPT_FOLLOW, HIST_SCAN): which part of a follower's receipt work grows with
// H. Diagnostic only. OFF by default.
#ifndef TC_S5C_DIAG_RECEIPT
#define TC_S5C_DIAG_RECEIPT 0
#endif
#if TC_S5C_DIAG_RECEIPT && !TC_S5C_DIAG
#error "TC_S5C_DIAG_RECEIPT needs TC_S5C_DIAG"
#endif
// TC_S5C_AUDIT_HISTORY (with TC_S5C_AUDIT): a kept receipt whose events the
// stream no longer holds when the run reaches it is audited from stored nodes
// (audit_from_history), and the drain is tried again at every audit (measured
// with TC_S5C_AUDIT alone: H = 4,096, 10,000 orders, 9,189 of 10,008 audited).
#ifndef TC_S5C_AUDIT_HISTORY
#define TC_S5C_AUDIT_HISTORY 0
#endif
#if TC_S5C_AUDIT_HISTORY && !TC_S5C_AUDIT
#error "TC_S5C_AUDIT_HISTORY needs TC_S5C_AUDIT"
#endif
// TC_S5C_AUDIT_CURSOR (with TC_S5C_AUDIT_HISTORY): the arrival audit in
// position order per term (protocol/actor.cuh audit_cursor_place). One cursor per
// (signer, term, base), starting after the term's base node: a receipt at the
// cursor is audited (stream or stored nodes) and the cursor moves on; one ahead
// of it is kept; behind it, it was audited or named already. A receipt whose
// position will never be audited (its nodes behind the committed node and gone,
// another chain, another request) is named `gone` and the cursor passes it.
// Measured before (H = 4,096, 10,000 orders): an audit past the run's next
// position started a new run and orphaned kept receipts (9,180 of 10,008).
// Evidence only. OFF by default.
#ifndef TC_S5C_AUDIT_CURSOR
#define TC_S5C_AUDIT_CURSOR 0
#endif
// TC_STREAM_RING (protocol/event_ring.cuh): each stored event written once, in
// a ring of request slots per validator (and one for the client) addressed by
// position; a Command, history entry, led node or catch-up entry holds a span
// of it instead of events[H]. The ring holds TC_STREAM_RING_FACTOR x H slots a
// validator (TC_STREAM_CLIENT_RING_FACTOR x H the client): a storage
// parameter; full, an allocation is refused (never made over held events).
// Measured before: 0.915 MB of device memory per unit of H, most of it the
// events[H] of every stored Command. OFF by default.
#ifndef TC_STREAM_RING
#define TC_STREAM_RING 0
#endif
// TC_S5C_DIAG_VERIFY (diagnostic): where the dispatching lane's signature
// checks go (actor.cuh pool_request: trades with and without a key the lanes
// passed, ed25519 and Falcon checks on the lane and their cycles). OFF by default.
#ifndef TC_S5C_DIAG_VERIFY
#define TC_S5C_DIAG_VERIFY 0
#endif
// TC_S5C_INTAKE_LINEAR: intake_flush finds each request's lane by a cursor
// (the lanes are in intake order) instead of a scan of every lane per request
// (O(intake x lanes) a flush). Same answers. OFF by default.
#ifndef TC_S5C_INTAKE_LINEAR
#define TC_S5C_INTAKE_LINEAR 0
#endif
// TC_S5C_CHAIN_BOUND: audit_from_history's chain of stored proposals is a
// local array of 2B pointers, not H (actor.cuh). Same answers. OFF by default.
#ifndef TC_S5C_CHAIN_BOUND
#define TC_S5C_CHAIN_BOUND 0
#endif
// TC_S5C_ARRIVAL_SUFFIX: arrival_append (protocol/arrival.cuh) updates the
// paths of the held requests a merge touches, a suffix of the log, instead of
// scanning every held request at every merge (O(pool) a pooled request, on
// the dispatching lane). Same paths. OFF by default.
#ifndef TC_S5C_ARRIVAL_SUFFIX
#define TC_S5C_ARRIVAL_SUFFIX 0
#endif
// TC_S5C_HEAD_CACHE: the receipt head keys found valid, the last 64 (one ring),
// not the last one only (receipts.cuh head_known). OFF by default.
#ifndef TC_S5C_HEAD_CACHE
#define TC_S5C_HEAD_CACHE 0
#endif
// TC_S5C_DIAG_SKIPS (diagnostic, with the cursor): leaves arriving behind the
// cursor, by take_receipt exit, unaudited (0..15) or audited (16): tc_s5c_skip_exits.
// S5c (item 3): emit_window's free window slot from the occupied mask (needs TC_S5B_SLOT_MASK).
#ifndef TC_S5C_WINDOW_FREE_MASK
#define TC_S5C_WINDOW_FREE_MASK 0
#endif
#if TC_S5C_WINDOW_FREE_MASK && !TC_S5B_SLOT_MASK
#error "TC_S5C_WINDOW_FREE_MASK needs TC_S5B_SLOT_MASK"
#endif
// S5c (a): with TC_S5C_KEEP_BASE_WINDOWS, windows are kept up to this leader's
// latest proposal past the new base (actor.cuh execution_step).
#ifndef TC_S5C_KEEP_PROPOSED_WINDOWS
#define TC_S5C_KEEP_PROPOSED_WINDOWS 0
#endif
// S5c (item 3): frame and message copies by words (net/packet.cuh wide_copy).
#ifndef TC_S5C_WIDE_COPY
#define TC_S5C_WIDE_COPY 0
#endif
// S5c (item 3): the leader's held end state settled into a.tentative bounded by
// what changed (actor.cuh settle_copy); TC_S5C_SETTLE_CHECK compares it whole.
#ifndef TC_S5C_SETTLE_BOUNDED
#define TC_S5C_SETTLE_BOUNDED 0
#endif
#ifndef TC_S5C_SETTLE_CHECK
#define TC_S5C_SETTLE_CHECK 0
#endif
// S5c diagnostic: transport::send's costs (item 3, tx).
#ifndef TC_S5C_DIAG_TX
#define TC_S5C_DIAG_TX 0
#endif
// S5c diagnostic: emit_window's costs (item 3, the leader's receipt stage).
#ifndef TC_S5C_DIAG_WINDOW
#define TC_S5C_DIAG_WINDOW 0
#endif
#ifndef TC_S5C_DIAG_SKIPS
#define TC_S5C_DIAG_SKIPS 0
#endif
// TC_S5C_DIAG_FATE (diagnostic, with the cursor and TC_S5C_DIAG_SKIPS): per
// validator and position, what became of its receipt, and at the leader of
// the window piece holding it (actor.cuh tc_fate; runtime.cu tc_s5c_fate). OFF.
#ifndef TC_S5C_DIAG_FATE
#define TC_S5C_DIAG_FATE 0
#endif
#if TC_S5C_DIAG_FATE && !TC_S5C_DIAG_SKIPS
#error "TC_S5C_DIAG_FATE needs TC_S5C_DIAG_SKIPS"
#endif
// TC_S5C_COVERAGE (test accounting, 19 November): per validator and position
// (below 2^18), the signers whose receipt it held against the arrival order,
// and the proposer of the committed node holding the position, so the strict
// arrival check counts a position once: led by this validator in the committed
// chain, or audited against its committed leader's receipt (arrival.cuh,
// actor.cuh actor_committed; runtime.cu tc_s5c_coverage). OFF by default.
#ifndef TC_S5C_COVERAGE
#define TC_S5C_COVERAGE 0
#endif
// TC_S5C_LEAF_TERM_ONCE (item 3, 19 November): take_receipt's term check
// (expected_leader: who leads this validator's view, and the term) is computed
// once a window message in accept_window, not once a leaf: nothing a leaf's
// take_receipt does changes the view, the certificates or the stored history
// it reads. TC_S5C_LEAF_TERM_CHECK computes both and counts differences
// (tc_s5c_leaf_term_diff; the runner fails on any). OFF by default.
#ifndef TC_S5C_LEAF_TERM_ONCE
#define TC_S5C_LEAF_TERM_ONCE 0
#endif
#ifndef TC_S5C_LEAF_TERM_CHECK
#define TC_S5C_LEAF_TERM_CHECK 0
#endif
// TC_S5C_AUDIT_TERM_RESET (19 November): when the audit cursor moves to another
// term, the marks of positions from that term's start (held against an
// earlier term's receipts) go, so this term's are held too (actor.cuh
// audit_cursor_place). OFF.
#ifndef TC_S5C_AUDIT_TERM_RESET
#define TC_S5C_AUDIT_TERM_RESET 0
#endif
// TC_S5C_AUDIT_OLD_TERM (19 November): a window leaf of a term this validator
// has left is held against the order from stored nodes, on its own (actor.cuh
// accept_window, audit_from_history). OFF.
#ifndef TC_S5C_AUDIT_OLD_TERM
#define TC_S5C_AUDIT_OLD_TERM 0
#endif
// TC_S5C_RETRY_CURSOR (19 November): the transport's round robin over due
// retransmissions goes on from its own cursor, not from the slot the last fresh
// message was sent from (peer_transport.cuh send). Needs TC_S5B_SLOT_MASK. OFF.
#ifndef TC_S5C_RETRY_CURSOR
#define TC_S5C_RETRY_CURSOR 0
#endif
#if TC_S5C_RETRY_CURSOR && !TC_S5B_SLOT_MASK
#error "TC_S5C_RETRY_CURSOR needs TC_S5B_SLOT_MASK"
#endif
// TC_S5C_LEAF_BASE_ONCE (item 3; with TC_S5C_LEAF_TERM_ONCE): the base proof's
// node's place in the stored history and whether it extends the committed node,
// once a window. TC_S5C_LEAF_TERM_CHECK checks it too. OFF.
#ifndef TC_S5C_LEAF_BASE_ONCE
#define TC_S5C_LEAF_BASE_ONCE 0
#endif
#if TC_S5C_LEAF_BASE_ONCE && !TC_S5C_LEAF_TERM_ONCE
#error "TC_S5C_LEAF_BASE_ONCE needs TC_S5C_LEAF_TERM_ONCE"
#endif
// TC_S5C_WINDOW_ACK (19 November): a follower says which window pieces it holds
// (WINDOW_HELD, unsigned, to the piece's signer); the leader ends that
// follower's copy of the piece then, and a change of view no longer ends a
// follower's copy sent once but not acknowledged (a lost attempt was never
// sent again: the arrival-audit coverage gap). OFF by default.
#ifndef TC_S5C_WINDOW_ACK
#define TC_S5C_WINDOW_ACK 0
#endif
#if TC_S5C_WINDOW_ACK && !TC_RECEIPT_PIECES
#error "TC_S5C_WINDOW_ACK needs receipt pieces"
#endif
// TC_S5C_DIAG_KINDS (diagnostic): accept_message calls and cycles by raw message
// kind per validator (tc_s5c_kind_counts; what msg_other is).
#ifndef TC_S5C_DIAG_KINDS
#define TC_S5C_DIAG_KINDS 0
#endif
// TC_S5C_INTAKE_LANES: every intake request's identity (SHA-256) computed on
// the request-check lanes, side by side, and read by pool_request instead of
// hashing it on the dispatching lane (parallel/request_checks.cuh). Same
// identities. OFF by default.
#ifndef TC_S5C_INTAKE_LANES
#define TC_S5C_INTAKE_LANES 0
#endif
