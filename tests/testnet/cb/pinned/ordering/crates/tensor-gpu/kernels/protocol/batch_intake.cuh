#pragma once
// The batch path, slices S1 and S2 (TC_BATCH_PATH,
// TC_BATCH_POOL; tc.cuh). Included at the end of actor.cuh, only with TC_BATCH_PATH.
//
// S1: a validator takes the requests a turn was handed as one batch (TEST: the load source's backlog,
// runtime.cu TC_TEST_BATCH_FEED; a transport would hand the grid a receive buffer instead). One grid
// job a batch decides, for every request side by side, what the serial pool_request decides one
// request after another, in the same order of checks:
//   - parse: the REQUEST message, the request, its chain, market and account (else refused);
//   - a byte copy of a pooled request: dropped, as held already (the admission index, read only);
//   - spent in the committed state: dropped (auth::spent);
//   - a pooled request of the same (account, session, nonce): refused;
//   - authenticated: every candidate key in pool_request's order (each history node's session, then
//     each pooled grant of the session), the first that verifies; with the session's prepared table
//     a warp verifies (verify_prepared_warp, verify_valid_key's decision for that key);
//   - inside the batch: the earliest request of each (account, session, nonce) among those that
//     passed everything above is kept, every later one is dropped (a byte copy) or refused;
//   - kept requests take pool positions by a prefix sum; past the pool's room they are deferred.
// The batch contains session-signed limits and cancels. Root requests (grants, revocations and
// collateral CASH) use consecutive root nonces and are sent as individual REQUEST frames for
// the scalar GPU intake path. The intake job fences the batch at the first root request it sees.
// In collateral builds the ordered execution job decides whether each authenticated order is funded.
// The job also makes each request's identity and arrival leaf (its receive position, `slot`) and the
// tree over the kept leaves, in arrival order (window_level / window_range: RFC 6962's shape).
//
// The lane, per batch: the arrival range [n, n + k) is the log's size and the kept count; the batch's
// root is appended to the arrival log, which is a log of batches (arrival.cuh, TC_BATCH_PATH); the
// signing of that root (the leader's early promise: a request's tentative receipt is the batch root
// plus its path) is queued on a warp beside the turn (tc_batch_sign, runtime.cu). In S1 the kept
// requests are then copied into the pool one at a time on the lane (their checks are all done).
//
// S2 (TC_BATCH_POOL): the job writes the pool itself (requests, arrival entries, admission index), so
// the lane does nothing per request. A commit's pool compaction (actor_settle) notes what its keep test
// reads (the committed state's root cursors and sessions, the sessions every history node knows, the
// pool's size) and the compaction runs as a grid job at the start of the validator's next drive: keep
// flags side by side, positions by a prefix sum, moves through a scratch copy.
//
// What the grid answers is used as the decision: there is no second check on the lane. The tests
// (TC_TEST_BATCH_COMPARE with TC_TEST_BATCH_ADVERSARY) compare every batch's kept set and every
// compaction's flags with the serial code on the same input; each shortcut has a broken build
// (TC_BREAK_BATCH_SIG, _POOL, _SPENT, _BATCH_DUP, _SETTLE) that they must catch.
#include "../parallel/group.cuh"
#if !TC_INDEXED_ADMISSION
#error "TC_BATCH_PATH reads the admission index (TC_INDEXED_ADMISSION, TC_S2)"
#endif
#if !TC_S5B
#error "TC_BATCH_PATH: the pool's executed mask is S5b's"
#endif
#if TC_MAKER_SLOTS
#error "TC_BATCH_PATH: maker-slot requests need session admission and compaction support"
#endif
#if TC_COLLATERAL && !TC_CORE_B
#error "TC_BATCH_PATH: funded batch replay requires TC_CORE_B"
#endif
#if TC_CB_EXEC_WORKER
#if !TC_CORE_B || !TC_JOBS_SLOTS || !TC_JOBS_BESIDE || !TC_SIGN_JOB
#error "the dedicated execution worker requires Core B and the beside job slots"
#endif
namespace tc::consensus::coreb {
TC_FN bool exec_worker_live();
template<typename A> __device__ bool exec_worker_out(const A& a);
template<typename A> __device__ bool exec_worker_answer(const A& a);
template<typename A> __device__ void exec_queue_worker(A& a);
}
#endif
#if TC_CB_INTAKE_PREVERIFY
#if !TC_CB_EXEC_WORKER
#error "intake preverification requires the dedicated execution worker"
#endif
namespace tc::consensus::coreb {
template<typename A> __device__ bool exec_auth_ready(const A& a);
template<typename A> __device__ const auth::Session* exec_auth_sessions(const A& a, uint32_t& count);
}
#endif

namespace tc::consensus::batch {
// MAX and IDS: actor.cuh (namespace batch, declared before drive uses them).
constexpr uint32_t POOL_MAX = TC_POOL_WINDOWS * MAX;  // the actor's pool (POOL_WINDOWS * H)
constexpr uint32_t TABLE = 4 * MAX;         // the in-batch conflict table: a power of two, > 2x the batch
static_assert((TABLE & (TABLE - 1)) == 0, "a power of two");
constexpr uint32_t WARPS = 4096;            // verify scratch: warps beyond this many wait for the next round
// Receive positions of batch requests: above every ring slot a run reaches (the ring's are its SDK
// completion counts), below format B's no-slot value. A batch request's slot is SLOT_BASE plus the
// batch requests this validator was handed before it. (A transport would number frames and batch
// parts in one sequence; the TEST feed has two sources, so they get two ranges.)
constexpr uint64_t SLOT_BASE = 0x80000000ull;
enum Phase : uint32_t { EMPTY = 0, QUEUED = 1, READY = 2 };
#if TC_JOBS_BESIDE
// TC_JOBS_BESIDE (off): the two heavy jobs of this slot (a
// batch's INTAKE, core B's execution CBEXEC) and the batch-root signing run in a persistent job kernel beside the step
// lease (runtime.cu tc_runtime_jobs, on SMs the lease leaves free; launched once, never per job). A turn queues one and
// goes on; the answer is taken at a later step. The same job code on the same inputs: only where and when it runs moves.
// The hand-over, one writer at a time (as the checkpoint signer's, checkpoint.cuh):
//   lane:       the job's fields, phase QUEUED, `beside` 1; then tc_batch_go 1 by release_word (fence, exchange), at the
//               end of batch::step, after wire_queue wrote its last field;
//   job kernel: claims tc_batch_go 1 -> 0 (compare-and-swap, then a fence: acquire), runs the job, its counters, then
//               release_word: CBEXEC's descriptor X_DONE, then phase READY;
//   lane:       reads phase (and X_DONE) by acquire_word before it reads an answer, and takes it in its own step.
// While a job of this validator is out (beside_mine), what it reads or writes is not touched by the lane: see
// beside_mine's callers (runtime.cu VALIDATOR_JOIN_WAIT, actor.cuh drive) and the record's section 8.
// tc_jobs_live: 1 while the job kernel runs (it sets it first); a job goes beside only then, and `beside` keeps that choice.
constexpr uint32_t RUNNING = 3;  // the batch-root signing slot (tc_batch_sign): claimed by the job kernel
__device__ uint32_t tc_batch_go, tc_jobs_live;
TC_FN uint32_t acquire_word(const uint32_t& w) { const uint32_t x = atomicAdd(const_cast<uint32_t*>(&w), 0u); __threadfence(); return x; }
TC_FN void release_word(uint32_t& w, uint32_t x) { __threadfence(); atomicExch(&w, x); }
TC_FN bool jobs_live() { return acquire_word(tc_jobs_live) != 0; }
#if TC_JOBS_SLOTS && !TC_BATCH_WIRE
#error "TC_JOBS_SLOTS: the S3 store's intake (TC_BATCH_WIRE)"
#endif
#if TC_JOBS_SLOTS
// TC_JOBS_SLOTS (off; needs TC_JOBS_BESIDE; record section 9): two slots and two persistent job kernels
// (runtime.cu tc_runtime_jobs2): INTAKE in its own slot (tc_batch_i, kernel 0, with the batch-root signing), every other
// kind of tc_batch and the result votes in kernel 1. So a leader's compaction, event copy and ORDER root, and a
// follower's COPY and ORDER, no longer queue behind intakes. A job is posted QUEUED by release_word after its last field
// (post), claimed by compare-and-swap QUEUED -> RUNNING, its answer released READY by its kernel after the job's last
// barrier; the job writes only its own outputs, the lane takes them at a later step (as before: batch::step). Two jobs
// of one validator never run together when one writes what the other reads: INTAKE (the pool past the lane's count, the
// admission index; reads the decided state) never beside its SETTLE (the whole pool) or CBEXEC (the decided state).
__device__ uint32_t tc_jobs_live_i;  // kernel 0 runs
#endif
#endif
#if TC_CORE_B && TC_CORE_B_CATCHUP
enum Kind : uint32_t { INTAKE = 1, SETTLE = 2, COPY = 3, VERIFY = 4, ANSWER = 5, LEADCOPY = 6, RCHECK = 7,
                       CBORDER = 8, CBEXEC = 9,     // 8-9: core B (core_b.cuh, core_b_exec.cuh)
                       CBCOPY = 10, CBGATHER = 11, CBANSWER = 12 };  // 10-12: core B's catch-up and windowed answers (core_b_catchup.cuh)
#elif TC_CORE_B
enum Kind : uint32_t { INTAKE = 1, SETTLE = 2, COPY = 3, VERIFY = 4, ANSWER = 5, LEADCOPY = 6, RCHECK = 7,
                       CBORDER = 8, CBEXEC = 9 };  // 8-9: core B (core_b.cuh, core_b_exec.cuh)
#else
enum Kind : uint32_t { INTAKE = 1, SETTLE = 2, COPY = 3, VERIFY = 4, ANSWER = 5, LEADCOPY = 6, RCHECK = 7 };  // 3-7: TC_BATCH_WIRE (batch_wire.cuh)
#endif  // 3-7: TC_BATCH_WIRE (batch_wire.cuh)
// What became of each request of a batch (counted by the job, per validator).
enum Fate : uint32_t {
  F_NONE, F_BAD, F_ROOT, F_DUP_POOL, F_SPENT, F_CONFLICT_POOL, F_CHECK, F_UNAUTH, F_AUTH,
  F_DUP_BATCH, F_CONFLICT_BATCH, F_KEPT, F_DEFERRED, FATES
};
// The batch a validator's turn was handed: `count` REQUEST messages at base + i * stride, each's length
// at `length_offset` from its start. `taken`: how many the job consumed (all, or up to the first root
// request). Written by the feed (runtime.cu) and the lane only.
struct In {
  const uint8_t* base;
  uint64_t stride, first, next_at_offer;
  uint32_t length_offset, count, taken, done;
};
__device__ In tc_batch_in[IDS];
// Per validator identity: counts (host-read, tc_batch_stats).
struct Stats {
  uint64_t batches, offered, taken, kept, admitted, fates[FATES];
  uint64_t lane_queue, lane_finish, lane_calls;   // the lane's cycles queueing and finishing batches
  uint64_t job_cycles, job_stage[6], job_count;   // the job's cycles (rank 0), by stage
  uint64_t slots;                                 // batch requests handed so far (the next SLOT_BASE offset)
  uint64_t signed_roots, sign_refused, sign_skipped;
  uint64_t settles, settle_jobs, settle_fallbacks, settle_dropped, settle_cycles, settle_lane;
  uint64_t compare_batches, compare_mismatch, compare_settle_mismatch, compare_numbers;
  uint64_t adv_badsig, adv_copy, adv_pool_copy, adv_variant, adv_reoffer;
  uint64_t largest, single_frames, serial_batches, prepared_ok, scalar_checks;
  // Stage 1's split (diagnostic): jobs that built pooled grants' tables (1b), tables built, 1b's cycles,
  // stage 2's cycles, the slowest verifying thread's cycles (summed over jobs), requests verified by a grant's table / scalar.
  uint64_t grant_batches, grant_tables, grant_cycles, verify_cycles, verify_max, grant_prepared, grant_scalar;
};
__device__ Stats tc_batch_stats[IDS];
__device__ unsigned long long tc_batch_error;  // first fault seen (diagnostic; the actor is put in error too)
// The root a validator signs a batch under (its early promise): the batch's own tree and the log after
// it (arrival_head: the batches so far and their order count).
constexpr uint32_t ROOT_MESSAGE = 32 + 32 + 4 + 4 + 8 + 8 + 8 + 8 + 32 + 8 + 32;
#define TC_BATCH_ROOT_DOMAIN "amoeba/tensor/batch-root/v1"
struct Signing {
  uint32_t phase, signer, identity, length, ok, pad[3];  // TC_JOBS_BESIDE: pad[0] 1 = signed by the job kernel beside the lease
  const void* committee; const void* key;
  uint64_t view, sequence, first, count;
  uint8_t root[32];
  uint8_t message[(ROOT_MESSAGE + 15) / 16 * 16], signature[64];
  crypto::ed25519::fast::WarpSignScratch scratch;
  crypto::ed25519::VerifyScratch verify;
};
__device__ Signing tc_batch_sign;
// The newest signed roots, per validator (kept for a reader; nothing reads them yet: the client path
// that would hand a request its path and this signature is S3/S4's).
constexpr uint32_t SIGNED_KEPT = 64;
#if TC_CORE_B_AVAIL
// The promise as signed (its message, to send it whole), and the sequence last sent from each entry.
struct Signed { uint64_t sequence, first, count; uint8_t root[32], signature[64], message[ROOT_MESSAGE]; uint32_t live, pad[3]; };
#else
struct Signed { uint64_t sequence, first, count; uint8_t root[32], signature[64]; };
#endif
__device__ Signed tc_batch_signed[IDS][SIGNED_KEPT];
#if TC_CORE_B_AVAIL
#define TC_BATCH_AVAIL_DOMAIN "amoeba/tensor/batch-avail/v1"
// Promises this validator made and could not sign yet (the signing slot busy): signed in order when it is free.
constexpr uint32_t AVAIL_PEND = 64, AVAIL_TALLY = 64;
struct AvailPend { uint64_t sequence, first, count, view; uint8_t root[32], message[ROOT_MESSAGE]; };
__device__ AvailPend tc_avail_pend[IDS][AVAIL_PEND];
__device__ uint32_t tc_avail_pend_head[IDS], tc_avail_pend_tail[IDS];
// The tally a validator keeps: per kept root, the validators whose promise it verified (its own at its intake) and
// their weight. Searched by root; the oldest entry is reused.
struct AvailTally { uint8_t root[32]; uint64_t weight, seq; uint32_t mask, valid, pad[2]; };
__device__ AvailTally tc_avail_tally[IDS][AVAIL_TALLY];
__device__ uint64_t tc_avail_seq[IDS];
// counters a validator: 0 promises made, 1 signed, 2 sent, 3 taken, 4 verified, 5 refused, 6 a proposal cut short by
// a batch without the quorum's promises, 7 pending full (a promise not made: the batch is never proposable by it)
__device__ unsigned long long tc_avail_count[IDS][8];
// Refused promises at a receiver (core_b_result.cuh): [2] count, [3] the last one's signer, [4] its view.
__device__ unsigned long long tc_avail_dbg[IDS][8];
TC_FN AvailTally* avail_find(uint32_t v, const uint8_t root[32]) {
  for (uint32_t i = 0; i < AVAIL_TALLY; ++i) { auto& t = tc_avail_tally[v][i]; if (t.valid && equal(t.root, root, 32)) return &t; }
  return nullptr;
}
TC_FN void avail_add(uint32_t v, uint32_t signer, uint64_t weight, const uint8_t root[32]) {
  AvailTally* t = avail_find(v, root);
  if (!t) {
    t = &tc_avail_tally[v][0];
    for (uint32_t i = 0; i < AVAIL_TALLY; ++i) {
      auto& x = tc_avail_tally[v][i];
      if (!x.valid) { t = &x; break; }
      if (x.seq < t->seq) t = &x;
    }
    *t = {}; copy32(t->root, root); t->valid = 1; t->seq = ++tc_avail_seq[v];
  }
  if (signer < 32 && !((t->mask >> signer) & 1)) { t->mask |= 1u << signer; t->weight += weight;
#ifdef TC_ROUND_TIMING
    ::tc::trace::log(::tc::trace::AVAIL, v, 6, auth::read32(root), signer | (t->weight << 8));
#endif
  }
}
TC_FN uint64_t avail_weight(uint32_t v, const uint8_t root[32]) { const AvailTally* t = avail_find(v, root); return t ? t->weight : 0; }
template<typename A> __device__ void avail_sign_next(A& a);
#endif
#if TC_BATCH_RECEIPTS
#if !TC_S5A_WINDOW || !(defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE)
#error "TC_BATCH_RECEIPTS takes the leaves the window job builds (TC_S5A_WINDOW, TC_LANE_WINDOW_TREE)"
#endif
// S4: one receipt tree and one signature a node. The leader's window
// job writes each executed event's receipt leaf (receipts.cuh receipt_leaf: request, result, arrival number and
// slot) at its stream position; at the proposal one grid job (runtime.cu worker 8) builds the RFC 6962 tree over
// the node's leaves and a warp signs its root (hot key, receipts purpose, its own domain), checked before kept.
constexpr uint32_t RCPT_MAX = MAX;
#if !TC_CB_SLIM_TERM_ORDERING
__device__ uint32_t tc_rcpt_base[IDS];
__device__ uint8_t tc_rcpt_leaves[IDS][RCPT_MAX][32];
#endif
#define TC_NODE_RECEIPTS_DOMAIN "amoeba/tensor/node-receipts/v1"
constexpr uint32_t RCPT_MESSAGE = 32 + 32 + 4 + 4 + 8 + 8 + 8 + 32;
#if !TC_CB_SLIM_TERM_ORDERING
struct Receipts {
  uint32_t phase, identity, signer, count, length, ok, pad[2];
  const void* committee; const void* key;
  uint64_t view, position;
  uint8_t root[32], message[RCPT_MESSAGE], signature[64];
  uint8_t nodes[RCPT_MAX][32];
  crypto::ed25519::fast::WarpSignScratch scratch;
  crypto::ed25519::VerifyScratch verify;
};
__device__ Receipts tc_rcpt;
struct RcptSigned { uint64_t position, count, view, pad; uint8_t root[32], signature[64]; };
constexpr uint32_t RCPT_KEPT = 64;
__device__ RcptSigned tc_rcpt_signed[IDS][RCPT_KEPT];
// per validator: nodes queued, signed and checked, refused, skipped (the job busy or fast signing stopped), leaves signed
__device__ unsigned long long tc_rcpt_counts[IDS][5];
#endif
#endif
#if TC_BATCH_EXEC
#if !TC_BATCH_RECEIPTS
#error "TC_BATCH_EXEC takes windows whole: no receipt an event (TC_BATCH_RECEIPTS)"
#endif
// S5: per leader, where its window job writes the window's events in the stream, the job's verdict (every event
// applied, none an import) and its generation; counts: windows taken whole, events taken so.
__device__ auth::Request* tc_exec_events[IDS];
__device__ uint32_t tc_exec_all[IDS];
__device__ uint64_t tc_exec_gen[IDS];
// tc_exec_counts, tc_exec_leaves, tc_exec_valid, tc_exec_serial: actor.cuh (drive reads them).
#endif
TC_FN void root_message(uint8_t* m, const uint8_t genesis[32], uint32_t market, uint32_t signer, uint64_t sequence, uint64_t first,
                        uint64_t count, uint64_t slot, const uint8_t root[32], uint64_t log_size, const uint8_t log_root[32]) {
  const uint8_t domain[32] = TC_BATCH_ROOT_DOMAIN;
  copy32(m, domain); copy32(m + 32, genesis); auth::write32(m + 64, market); auth::write32(m + 68, signer);
  auth::write64(m + 72, sequence); auth::write64(m + 80, first); auth::write64(m + 88, count); auth::write64(m + 96, slot);
  copy32(m + 104, root); auth::write64(m + 136, log_size); copy32(m + 144, log_root);
}
static_assert(ROOT_MESSAGE == 176, "batch-root message");

#if TC_BATCH_POOL
// What a commit's pool compaction reads, noted at the commit (actor_settle): the committed state's
// root cursors and sessions (auth::spent's inputs), every (account, session) a history node knows, and
// the pool's size then. Positions at or past `count` came later: kept as they are.
template<uint32_t R, uint32_t S, uint32_t B> struct SettleNote {
  uint32_t pending, count, session_count, known_count;
  uint64_t next[R];
  struct Sess { uint32_t account, active; uint64_t id; auth::NonceWindow nonce; } sessions[S];
  struct Known { uint32_t account, pad; uint64_t id; } known[B * S];
#if TC_TEST_BATCH_COMPARE
  uint64_t serial[(POOL_MAX + 63) / 64];  // the serial keep test's answer for each position (TEST)
#endif
};
#endif

} // namespace tc::consensus::batch
#if TC_BATCH_WIRE
#include "batch_wire_store.cuh"
#endif
namespace tc::consensus::batch {
#if TC_CB_SLIM_TERM_ORDERING
// Slim term-ordering Job: core_b_term_* only runs batch::run_verify (wire fields),
// eliminating ~32.2 MiB of unused legacy intake/pool arrays.
struct Job {
  uint32_t phase, kind, identity, count;
  void* owner;
  uint64_t t[8];
#if TC_BATCH_WIRE
  void* wire;
  uint32_t wire_bytes, wire_bad, wire_total, wire_runs;
  uint8_t wire_root[32];
  uint8_t* wire_out;
  uint8_t wire_a[MAX / 2 + 1][32], wire_b[MAX / 2 + 1][32];
  WireRun runs[WIRE_RUNS];
  uint32_t run_start[WIRE_RUNS + 1];
#endif
#if TC_JOBS_BESIDE
  uint32_t beside, beside_pad[3];
#endif
};
#else
struct Job {
  uint32_t phase, kind, identity, count;
  void* owner;
  // INTAKE
  const uint8_t* base;
  uint64_t stride, slot_base, number_base, sequence;
  uint32_t length_offset, first_root, pool_count, room;
  uint32_t kept, admitted, committed, index_current;
  void* index;
  uint64_t view;
  uint8_t root[32];
  uint32_t fate_counts[FATES], pad0[3];
  // SETTLE
  uint32_t settle_count, live, seen_unspent, settle_mismatch, need_serial, serial_pad[3];
  const void* note;
  // stage cycles (rank 0)
  uint64_t t[8];
  // per request of the batch
  auth::Request req[MAX];
  uint64_t hash[MAX], nonce[MAX], session[MAX];
  uint32_t account[MAX], fate[MAX], pos[MAX], order[MAX], slot_of[MAX], auth_ok[MAX];
  uint8_t id[MAX][32], leaf[MAX][32], kept_leaf[MAX][32], nodes[MAX][32];
  unsigned long long keys[TABLE];
  uint32_t first[TABLE];
  uint32_t sums[1024];
  crypto::ed25519::VerifyScratch verify[WARPS];
  // Pooled grants' prepared tables, built in the job when a request's session is known only by a pooled grant
  // (a session's first batch): its trades are then checked the prepared way, not the scalar way.
  static constexpr uint32_t GRANTS = 64;
  uint32_t need_grants, grant_count, grant_pad[2];
  uint32_t grant_pos[GRANTS], grant_ok[GRANTS];
  crypto::ed25519::fast::KeyTable<auth::SESSION_TABLE> grant_table[GRANTS];
  crypto::ed25519::fast::PrepareScratch grant_scratch[GRANTS];
#if TC_BATCH_POOL
  // the compaction: keep flags, new positions, and the moved entries' scratch copies
  uint32_t keep[POOL_MAX], to[POOL_MAX], bit[POOL_MAX];
  auth::Request moved[POOL_MAX];
  uint64_t moved_number[POOL_MAX], moved_slot[POOL_MAX];
  uint8_t moved_id[POOL_MAX][32];
#endif
#if TC_BATCH_WIRE
  // S3 (batch_wire.cuh). INTAKE / VERIFY / ANSWER: the store entry (INTAKE reads its body by its offsets
  // table and writes its kept list, record leaves and root). wire_bytes: the kept requests' record bytes;
  // wire_root: their root (the fragments' tree); wire_bad: a malformed record (VERIFY); wire_out, wire_total:
  // the answer body (ANSWER). COPY: wire_runs runs, run_start their prefix of counts.
  void* wire;
  uint32_t wire_bytes, wire_bad, wire_total, wire_runs;
  uint8_t wire_root[32];
  uint8_t* wire_out;
  uint8_t wire_a[MAX / 2 + 1][32], wire_b[MAX / 2 + 1][32];
  WireRun runs[WIRE_RUNS];
  uint32_t run_start[WIRE_RUNS + 1];
  const auth::Request* wire_src_req; auth::Request* wire_dst_req;  // LEADCOPY: the leader's proposal events
  uint64_t rc_first; uint32_t rc_entry, rc_bad;                     // RCHECK: the node's first position, its history entry
#endif
#if TC_CORE_B
  // Core B (core_b.cuh): CBORDER's events and node; LEADCOPY from the pool (the arrival numbers with it); CBEXEC's input
  // (cb_ptr: the execution queue's entry; the exec job's own fields are core_b_exec.cuh's).
  EventSpan cb_span; uint32_t cb_lead, cb_pad[3]; uint8_t cb_node[32]; void* cb_ptr; uint64_t cb_pad2;
#endif
#if TC_TEST_BATCH_ADVERSARY
  // TEST: the load sessions' keys (tests/runtime_load_client.cuh tc_load_keys' derivation), made once.
  uint32_t keys_made, adv_pad[3];
  uint8_t expanded[8][64], publics[8][32];
  crypto::ed25519::ExpandedScratch adv_scratch[8];
#endif
#if TC_JOBS_BESIDE
  uint32_t beside, beside_pad[3];  // 1: this job runs in the job kernel beside the lease (batch::step sets it)
#endif
#if TC_CB_INTAKE_PREVERIFY
  uint32_t preverify;
#endif
#if TC_JOBS_CHAIN
  // Record section 10: a follower's COPY followed by its node's ORDER root in the same claim (chain_order 1): the node's
  // events (chain_span, chain_count) and id; the root in wire_root, cached by the lane at the COPY's answer.
  uint32_t chain_order, chain_count, chain_pad[2]; uint8_t chain_node[32]; EventSpan chain_span;
#endif
};
#endif
__device__ Job tc_batch;
#if TC_JOBS_SLOTS
__device__ Job tc_batch_i;  // the intake slot (section 9)
#define TC_ISLOT tc_batch_i
#else
#define TC_ISLOT tc_batch
#endif
#if TC_JOBS_BESIDE
// A job's answer, by its body (beside: its kernel releases READY after the job's last barrier instead).
#define TC_JOB_READY(j) do { if (!(j).beside) (j).phase = READY; } while (0)
#else
#define TC_JOB_READY(j) ((j).phase = READY)
#endif
#if TC_JOBS_BESIDE
// The kinds that run beside the lease (the rest stay grid jobs of the lease: SETTLE, COPY, VERIFY, ANSWER, LEADCOPY,
// RCHECK, CBORDER; section 8 says why).
TC_FN bool beside_kind(uint32_t kind) {
#if TC_JOBS_SLOTS
  // Section 9: every kind but RCHECK (its job reads a history entry by the index it had at queue time; the lane may prune
  // or store meanwhile; not used under core B) and the S1/S2 receipts.
  return kind != RCHECK;
#elif TC_CORE_B
  return kind == INTAKE || kind == CBEXEC;
#else
  return kind == INTAKE;
#endif
}
// The slot's job runs beside the lease (queued there: the grid's worker 6 leaves it).
TC_FN bool beside_job(const Job& j) { return j.beside && beside_kind(j.kind); }
// A job of this validator is out beside the lease, or its answer is not taken yet.
#if TC_JOBS_SLOTS
// Section 9: one that writes the pool or the decided state: an intake, a SETTLE or a CBEXEC (the others write ring spans,
// leaf caches, store entries and their own buffers, which the serial pool admission does not touch).
#if TC_CB_EXEC_WORKER
template<typename A> __device__ bool exec_pool_compaction(const A& a);
#endif
template<typename A> __device__ __noinline__ bool beside_mine(const A& a) {
#if TC_CB_EXEC_WORKER
  if (coreb::exec_worker_out(a) || exec_pool_compaction(a)) return true;
#endif
  const auto& I = tc_batch_i; const auto& j = tc_batch;
  if (I.owner == &a && beside_job(I) && acquire_word(I.phase) != EMPTY) return true;
  return j.owner == &a && beside_job(j) && (j.kind == SETTLE || j.kind == CBEXEC) && acquire_word(j.phase) != EMPTY;
}
// Kernel 1's kinds go beside while it runs; INTAKE while kernel 0 runs.
TC_FN uint32_t beside_now(uint32_t kind) {
  return beside_kind(kind) && (kind == INTAKE ? acquire_word(tc_jobs_live_i) != 0 : jobs_live()) ? 1u : 0u;
}
// An answer of this validator's is in, in either slot (TC_JOBS_TAKE_MID: taken between frames).
template<typename A> TC_FN bool answer_in(const A& a) {
#if TC_CB_EXEC_WORKER
  if (coreb::exec_worker_answer(a)) return true;
#endif
  const auto& I = tc_batch_i; const auto& j = tc_batch;
  return (I.owner == &a && I.phase == READY) || (j.owner == &a && j.phase == READY);
}
// QUEUED after the job's last field (release when beside: its kernel claims it by compare-and-swap).
TC_FN void post(Job& j) {
#ifdef TC_ROUND_TIMING
  ::tc::trace::log(::tc::trace::JOB_POSTED, j.identity, j.kind, &j == &tc_batch_i ? 1u : 0u);
#endif
  if (j.beside) release_word(j.phase, QUEUED); else j.phase = QUEUED;
}
#define TC_POST(j) post(j)
#else
template<typename A> __device__ __noinline__ bool beside_mine(const A& a) {
  const auto& j = tc_batch; return j.owner == &a && beside_job(j) && acquire_word(j.phase) != EMPTY;
}
#define TC_POST(j) do {} while (0)
#endif
#else
#define TC_POST(j) do {} while (0)
#endif
#if TC_INTAKE_VERIFY_EACH && !TC_CB_SLIM_TERM_ORDERING
// Stage 2's one-thread form: a verifier scratch a thread (1.9 KB each), for at most VERIFY_THREADS grid threads.
constexpr uint32_t VERIFY_THREADS = 16384;
__device__ crypto::ed25519::VerifyScratch tc_verify_scratch[VERIFY_THREADS];
#endif
#if TC_VERIFY_PROBE
// Diagnostic (TC_VERIFY_PROBE): the last intake batch's stage-2 inputs, so a small kernel launched after
// the run (runtime.cu tc_runtime_verify_probe) verifies the same requests with the same code outside the step kernel.
struct Probe { void* owner; uint32_t k, first_root, batches, pad; uint64_t stage2, slowest; uint32_t fate[MAX]; auth::Request req[MAX]; };
__device__ Probe tc_probe;
#endif
#if TC_BATCH_POOL
// One pending note a validator (actor_settle; drive's batch step applies it).
template<typename A> struct NoteOf { using T = SettleNote<A::ROOTS_, A::SESSIONS_, A::BRANCHES_>; };
#endif
#if TC_TEST_BATCH_ADVERSARY
__device__ const uint8_t (*tc_batch_seeds)[32];  // the demo accounts' seeds (runtime.cu sets it; TEST)
#endif

// ---- shared by the grid job and the lane --------------------------------------------------------
TC_FN uint64_t conflict_key(uint32_t account, uint64_t session, uint64_t nonce) {
  return admit_index::session_key(account, session, nonce) | 1;
}
// auth::spent on the noted committed facts (actor_settle's keep test reads only these).
#if TC_BATCH_POOL
template<typename Note> TC_FN bool spent_noted(const Note& n, const auth::Parsed& p, uint32_t R) {
  if (p.account >= R) return true;
#if TC_WORM_VM
  // v2 parts and leader rows have no nonce; a hot control is its session's (below).
  if (auth::worm_vm_kind(p.kind) && auth::unsigned_kind(p.kind)) return false;
  if (p.kind != auth::TRADE && !(p.kind == auth::WORM_CONTROL && p.body[1] == 0)) return p.nonce < n.next[p.account];
#else
  if (p.kind != auth::TRADE) return p.nonce < n.next[p.account];
#endif
  for (uint32_t i = 0; i < n.session_count; ++i)
    if (n.sessions[i].account == p.account && n.sessions[i].id == p.session)
      return !n.sessions[i].active || auth::window_state(n.sessions[i].nonce, p.nonce) != auth::NONCE_FREE;
  return false;
}
// actor_settle's keep test for pool position i, on the note.
template<typename A, typename Note> TC_FN bool settle_keep(const A& a, const Note& n, uint32_t i, bool& unspent_dropped) {
  auth::Parsed parsed, grant;
  unspent_dropped = false;
  if (!auth::parse(a.requests[i].bytes, a.requests[i].length, parsed)) return false;
#ifdef TC_BREAK_BATCH_SETTLE
  const bool spent = false;  // broken build: spent requests stay pooled
#else
  const bool spent = spent_noted(n, parsed, A::ROOTS_);
#endif
  if (spent) return false;
#if TC_WORM_VM
  bool known = parsed.kind != auth::TRADE && !(parsed.kind == auth::WORM_CONTROL && parsed.body[1] == 0);
#else
  bool known = parsed.kind != auth::TRADE;
#endif
  for (uint32_t k = 0; k < n.known_count && !known; ++k) known = n.known[k].account == parsed.account && n.known[k].id == parsed.session;
  for (uint32_t j = 0; j < n.count && !known; ++j)
    known = auth::parse(a.requests[j].bytes, a.requests[j].length, grant) && grant.kind == auth::GRANT &&
            grant.account == parsed.account && grant.nonce == parsed.session;
  if (!known) unspent_dropped = true;
  return known;
}
#endif

// Block 0 of the grid: exclusive prefix sums of flag(i), i < n, into pos[i]; the total into *total.
template<typename Flag>
__device__ void block_scan(uint32_t n, Flag flag, uint32_t* pos, uint32_t* sums, uint32_t* total) {
  if (blockIdx.x) return;
  const uint32_t T = blockDim.x <= 1024 ? blockDim.x : 1024, t = threadIdx.x;
  const uint32_t c = (n + T - 1) / T, lo = t < T ? (t * c < n ? t * c : n) : n, hi = lo + c < n ? lo + c : n;
  uint32_t s = 0;
  if (t < T) for (uint32_t i = lo; i < hi; ++i) s += flag(i) ? 1u : 0u;
  if (t < T) sums[t] = s;
  __syncthreads();
  for (uint32_t d = 1; d < T; d <<= 1) {
    const uint32_t v = t < T && t >= d ? sums[t - d] : 0;
    __syncthreads();
    if (t < T) sums[t] += v;
    __syncthreads();
  }
  if (t < T) {
    uint32_t run = sums[t] - s;
    for (uint32_t i = lo; i < hi; ++i) { pos[i] = run; run += flag(i) ? 1u : 0u; }
    if (t == T - 1) *total = sums[T - 1];
  }
  __syncthreads();
}
__device__ inline uint64_t clock_now() { return clock64(); }

#if TC_TEST_BATCH_ADVERSARY
// TEST: a copy of request `from` with its trade's price one higher, signed again with its session's key
// (a different request of the same account, session and nonce, validly signed).
template<typename J> __device__ bool adv_variant(J& j, uint32_t from, uint32_t to, uint32_t lane) {
  auth::Parsed p;
  if (!auth::parse(j.req[from].bytes, j.req[from].length, p) || p.kind != auth::TRADE || p.account > 1 || p.session > 3) return false;
  const uint32_t k = p.account * 4 + uint32_t(p.session);
  auto& q = j.req[to]; q = j.req[from];
  auth::write32(q.bytes + auth::HEADER_BYTES + 12, auth::read32(q.bytes + auth::HEADER_BYTES + 12) + 1);
  uint8_t signature[64];
  crypto::ed25519::sign_expanded(j.expanded[k], j.publics[k], q.bytes, p.signed_len, signature, j.adv_scratch[lane]);
  for (uint32_t b = 0; b < 64; ++b) q.bytes[p.signed_len + 2 + b] = signature[b];
  return true;
}
#endif

#if TC_BATCH_WIRE
// S3: the RFC 6962 root (bottom-up, an odd last node promoted: command_fragments.cuh seq_root's shape and
// hashes) over n record leaves, a level a grid pass; a and b hold the levels. Every rank calls it.
template<typename Group>
__device__ void wire_tree(const uint8_t (*leaves)[32], uint32_t n, uint8_t (*a)[32], uint8_t (*b)[32], uint8_t out[32],
                          uint32_t R0, uint32_t G, Group g) {
  if (n <= 1) {
    if (!R0) { if (n) proposal::copy(out, leaves[0], 32); else proposal::empty_root(out); }
    g.sync(); return;
  }
  const uint8_t (*src)[32] = leaves; uint8_t (*dst)[32] = a;
  for (uint32_t s = n; s > 1;) {
    const uint32_t next = (s + 1) >> 1;
    for (uint32_t i = R0; i < next; i += G) {
      if (2 * i + 1 < s) proposal::hash_pair(src[2 * i], src[2 * i + 1], dst[i]);
      else proposal::copy(dst[i], src[2 * i], 32);
    }
    g.sync();
    src = dst; dst = dst == a ? b : a; s = next;
  }
  if (!R0) proposal::copy(out, src[0], 32);
  g.sync();
}
#endif
#if TC_CB_INTAKE_PREVERIFY
// Only the intake worker writes this cache. A completed store entry is immutable
// through its generation. Negative and missing results are never reused.
struct IntakePreverification {
  const Entry* entry;
  uint64_t generation;
  uint8_t passed[MAX], keys[MAX][32];
};
__device__ IntakePreverification tc_intake_preverify;
__device__ unsigned long long tc_intake_preverified_jobs, tc_intake_preverified_orders, tc_intake_preverified_hits;

TC_FN bool intake_preverified(const Entry& e) {
  return tc_intake_preverify.entry == &e && tc_intake_preverify.generation == e.generation;
}
TC_FN bool intake_preverified_key(const Job& j, uint32_t i, const uint8_t key[32]) {
#if TC_TEST_BATCH_ADVERSARY
  (void)j; (void)i; (void)key; return false;  // stage 0 can deliberately mutate these input bytes
#else
  const auto* e = static_cast<const Entry*>(j.wire);
  return e && intake_preverified(*e) && tc_intake_preverify.passed[i] && equal(key, tc_intake_preverify.keys[i], 32);
#endif
}

template<typename A> __device__ __noinline__ void run_intake_preverify(parallel::GridGroup g) {
  auto& j = TC_ISLOT;
  const auto& a = *static_cast<const A*>(j.owner);
  const auto& e = *static_cast<const Entry*>(j.wire);
  uint32_t session_count;
  const auth::Session* sessions = coreb::exec_auth_sessions(a, session_count);
  const uint32_t lane = threadIdx.x & 31, warp = g.rank() / 32, warps = min(g.size() / 32, WARPS);
  if (warp < warps) for (uint32_t i = warp; i < j.count; i += warps) {
    if (!lane) {
      tc_intake_preverify.passed[i] = 0; j.fate[i] = F_BAD;
      const uint32_t lo = BODY_HEAD + 4 * e.count, off = auth::read32(e.body + BODY_HEAD + 4 * i);
      const uint32_t end = i + 1 < e.count ? auth::read32(e.body + BODY_HEAD + 4 * (i + 1)) : e.total;
      if (off >= lo && end >= off && end <= e.total) {
        wire::Reader reader{e.body + off, end - off, 0, true};
        wire::decode(reader, j.req[i]);
        if (reader.end()) j.fate[i] = F_NONE;
      }
    }
    __syncwarp();
    const auto& req = j.req[i]; auth::Parsed parsed;
    if (j.fate[i] != F_NONE || !auth::parse(req.bytes, req.length, parsed) || parsed.kind != auth::TRADE) continue;
    for (uint32_t k = 0; k < session_count; ++k) {
      const auto& session = sessions[k];
      if (session.account != parsed.account || session.id != parsed.session) continue;
      // Ed25519 only: a Falcon session's TRADE (auth.cuh session_falcon) or a signature that is not 64 bytes is not
      // preverified here; ordered admission checks it by its session's scheme.
      if (!auth::session_ed25519(session) || parsed.signature_len != 64) break;
      bool ok = crypto::ed25519::fast::verify_prepared_warp<auth::SESSION_TABLE>(
          session.key, 32, session.table, req.bytes, parsed.signed_len, parsed.signature, parsed.signature_len, j.verify[warp]);
      if (!ok) {
        if (!lane) ok = crypto::ed25519::verify_valid_key(session.key, 32, req.bytes, parsed.signed_len,
                                                         parsed.signature, parsed.signature_len, j.verify[warp]);
        ok = __shfl_sync(0xffffffffu, ok ? 1 : 0, 0) != 0;
      }
      if (ok) {
        if (!lane) { copy32(tc_intake_preverify.keys[i], session.key); tc_intake_preverify.passed[i] = 1; }
        break;
      }
    }
  }
  g.sync();
  if (!g.rank()) {
    tc_intake_preverify.entry = &e; tc_intake_preverify.generation = e.generation;
    ++tc_intake_preverified_jobs; tc_intake_preverified_orders += j.count;
  }
  g.sync();
}
#endif
// ---- the grid job (runtime.cu runs it: worker 6) --------------------------------------------------
template<typename A> __device__ __noinline__ void run_intake(parallel::GridGroup g) {
  auto& j = TC_ISLOT; A& a = *static_cast<A*>(j.owner);
  const auto& r = a.replica; const auto& history = r.history;
  const uint32_t k = j.count, R0 = g.rank(), G = g.size(), market = r.stable.safety.market;
  const admit_index::Index* x = j.index_current ? static_cast<const admit_index::Index*>(j.index) : nullptr;  // S2: made current below
  if (!R0) { j.t[0] = clock_now(); j.need_serial = 0; j.need_grants = 0; j.grant_count = 0; }
  // Stage 0: decode every request of the batch, clear the conflict table.
  for (uint32_t i = R0; i < TABLE; i += G) { j.keys[i] = 0; j.first[i] = UINT32_MAX; }
  for (uint32_t i = R0; i < k; i += G) {
#if TC_BATCH_WIRE
    // S3: request i of a store entry, by its offsets table (batch_wire_store.cuh's body layout).
    if (j.wire) {
      const auto& E = *static_cast<const Entry*>(j.wire);
      const uint32_t lo = BODY_HEAD + 4 * E.count, off = auth::read32(E.body + BODY_HEAD + 4 * i),
                     end = i + 1 < E.count ? auth::read32(E.body + BODY_HEAD + 4 * (i + 1)) : E.total;
      j.fate[i] = F_NONE; j.auth_ok[i] = 0; j.pos[i] = 0;
      if (off < lo || end < off || end > E.total) { j.fate[i] = F_BAD; j.req[i].length = 0; continue; }
      wire::Reader reader{E.body + off, end - off, 0, true};
      wire::decode(reader, j.req[i]);
      if (!reader.end()) j.fate[i] = F_BAD;
      continue;
    }
#endif
    const uint8_t* m = j.base + size_t(i) * j.stride; const uint32_t length = auth::read32(m + j.length_offset);
    wire::Reader reader{m, length, 0, true}; uint32_t kind = 0;
    j.fate[i] = F_NONE; j.auth_ok[i] = 0; j.pos[i] = 0;
    if (!read_header(reader, a.genesis.id, market, kind) || kind != REQUEST) { j.fate[i] = F_BAD; j.req[i].length = 0; continue; }
    wire::decode(reader, j.req[i]);
    if (!reader.end()) j.fate[i] = F_BAD;
  }
  g.sync();
#if TC_TEST_BATCH_ADVERSARY
  // TEST: the input changed on purpose, by batch number (this validator's), at fixed places. Batches of
  // 32 or more only. 1: a flipped signature byte at 5; 2: 9 a copy of 8, 12 a copy of the pool's last;
  // 3: 15 a validly signed variant of 14 (later: refused), 20 a variant of 21 (earlier: it is kept and
  // 21 refused). Every pattern is also what the serial path sees (TC_TEST_BATCH_COMPARE).
  if (!j.keys_made && tc_batch_seeds && R0 < 8) {
    const uint32_t account = R0 / 4, session = R0 % 4; uint8_t seed[32];
    if (!session) for (uint32_t b = 0; b < 32; ++b) seed[b] = tc_batch_seeds[account][b];
    else {
      const uint8_t domain[32] = "amoeba/tensor/load-session/v1"; uint8_t which = uint8_t(session);
      Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, tc_batch_seeds[account], 32); sha_update(&h, &which, 1); sha_final(&h, seed);
    }
    crypto::ed25519::keypair(seed, j.expanded[R0], j.publics[R0], j.adv_scratch[R0]);
  }
  g.sync();
  if (!R0 && tc_batch_seeds) j.keys_made = 1;
  g.sync();
  if (k >= 32 && R0 < 2) {
    auto& st = tc_batch_stats[j.identity & (IDS - 1)]; const uint64_t b = st.batches % 4;
    if (b == 1 && !R0 && j.fate[5] == F_NONE) { j.req[5].bytes[j.req[5].length - 1] ^= 1; ++st.adv_badsig; }
    if (b == 2 && !R0 && j.fate[8] == F_NONE && j.fate[9] == F_NONE) { j.req[9] = j.req[8]; ++st.adv_copy; }
    if (b == 2 && R0 == 1 && j.pool_count && j.fate[12] == F_NONE) { j.req[12] = a.requests[j.pool_count - 1]; ++st.adv_pool_copy; }
    if (b == 3 && j.keys_made && !R0 && j.fate[14] == F_NONE && j.fate[15] == F_NONE && adv_variant(j, 14, 15, 0)) ++st.adv_variant;
    if (b == 3 && j.keys_made && R0 == 1 && j.fate[21] == F_NONE && j.fate[20] == F_NONE && adv_variant(j, 21, 20, 1)) ++st.adv_variant;
  }
  g.sync();
#endif
#if TC_BATCH_POOL && !TC_TEST_BATCH_COMPARE
  // S2: an admission index a compaction left stale is built again here, side by side, from the whole
  // pool (admit_index::ready's work; a lookup's answer does not depend on the order of insertion).
  if (j.index && !j.index_current) {
    auto* xi = static_cast<admit_index::Index*>(j.index);
    for (uint32_t s = R0; s < admit_index::TABLE; s += G) xi->by_bytes[s] = xi->by_session[s] = xi->by_root[s] = 0;
    g.sync();
    for (uint32_t u = R0; u < j.pool_count && u < admit_index::CAP; u += G)
      admit_index::insert_shared(*xi, u, a.requests[u], admit_index::bytes_hash(a.requests[u]));
    g.sync();
    x = xi;
  }
#endif
  // Stage 1: per request, the checks pool_request makes before the signature, in its order.
  const uint32_t committed = j.committed;
  for (uint32_t i = R0; i < k; i += G) {
    if (j.fate[i] != F_NONE) continue;
    const auto& q = j.req[i]; auth::Parsed p;
    if (!auth::parse(q.bytes, q.length, p) || !equal(q.bytes + 32, auth::signing_chain(a.genesis.id), 32) || p.market != market || p.account >= A::ROOTS_) {
      j.fate[i] = F_BAD; continue;
    }
    if (p.kind != auth::TRADE) { j.fate[i] = F_ROOT; atomicMin(&j.first_root, i); continue; }
    j.account[i] = p.account; j.session[i] = p.session; j.nonce[i] = p.nonce;
    const uint64_t h = admit_index::bytes_hash(q); j.hash[i] = h;
    bool copy = false;
#ifndef TC_BREAK_BATCH_POOL
    for (uint32_t u = admit_index::copy_from(x, q, h, 0); u < j.pool_count && !copy; u = admit_index::copy_from(x, q, h, u + 1))
      copy = a.requests[u].length == q.length && equal(a.requests[u].bytes, q.bytes, q.length);
#endif
    if (copy) { j.fate[i] = F_DUP_POOL; continue; }
#ifndef TC_BREAK_BATCH_SPENT
#if TC_CORE_B
    (void)committed;
    if (auth::spent(a.stream_candidate, p)) { j.fate[i] = F_SPENT; continue; }  // core B: the one decided state
#else
    if (committed < A::BRANCHES_ && auth::spent(history.entries[committed].execution, p)) { j.fate[i] = F_SPENT; continue; }
#endif
#endif
    bool conflict = false; auth::Parsed other;
#ifndef TC_BREAK_BATCH_POOL
    for (uint32_t u = admit_index::session_from(x, p.account, p.session, p.nonce, 0); u < j.pool_count && !conflict;
         u = admit_index::session_from(x, p.account, p.session, p.nonce, u + 1))
      conflict = auth::parse(a.requests[u].bytes, a.requests[u].length, other) && other.kind == auth::TRADE &&
                 other.account == p.account && other.session == p.session && other.nonce == p.nonce;
#endif
    if (conflict) { j.fate[i] = F_CONFLICT_POOL; continue; }
    {
      bool known = false;
#if TC_CORE_B
      for (uint32_t n = 0; n < 1 && !known; ++n) {
        const auto& e = a.stream_candidate;  // core B: the decided state (history entries hold none)
#else
      for (uint32_t n = 0; n < history.count && !known; ++n) {
        const auto& e = history.entries[n].execution;
#endif
        for (uint32_t s2 = 0; s2 < e.session_count && !known; ++s2) known = e.sessions[s2].account == p.account && e.sessions[s2].id == p.session;
      }
      if (!known) atomicOr(&j.need_grants, 1u);
    }
    // (need_serial: a batch the serial path decides; set by no rule now. On a test card, 20 November, the first
    // batch of a run was refused whole; the serial path refused it too: its grants were not pooled yet. The TEST
    // feed now offers a batch only after the frames before it were taken in, runtime.cu batch_offer.)
    j.fate[i] = F_CHECK;
  }
  g.sync();
  if (!R0) j.t[1] = clock_now();
  // Stage 1b: a session known only by a pooled grant: every pooled grant's prepared table, one thread a grant.
  if (j.need_grants) {
    for (uint32_t u = R0; u < j.pool_count; u += G) {
      auth::Parsed grant;
      if (!auth::parse(a.requests[u].bytes, a.requests[u].length, grant) || grant.kind != auth::GRANT) continue;
      const uint32_t at = atomicAdd(&j.grant_count, 1u);
      if (at >= Job::GRANTS) continue;
      j.grant_pos[at] = u;
      j.grant_ok[at] = crypto::ed25519::fast::prepare<auth::SESSION_TABLE>(grant.body, j.grant_table[at], j.grant_scratch[at]);
    }
    g.sync();
  }
  if (!R0) { j.t[6] = clock_now(); j.t[7] = 0; }  // diagnostic: 1b's end; t[7] the slowest thread's cycles in stage 2
  g.sync();
#if TC_VERIFY_PROBE
  for (uint32_t i = R0; i < k; i += G) { tc_probe.req[i] = j.req[i]; tc_probe.fate[i] = j.fate[i]; }
  if (!R0) { tc_probe.owner = j.owner; tc_probe.k = k; tc_probe.first_root = j.first_root; ++tc_probe.batches; }
  g.sync();
#endif
#if TC_INTAKE_VERIFY_EACH
  // Stage 2, one thread a request (TC_INTAKE_VERIFY_EACH; found by measurement:
  // the warp form keeps one signature in flight a warp). The same verifier and order of candidate keys as the warp
  // form below: each session of the decided state (core B) or of a history node, then each pooled grant of the
  // session (its stage-1b table, else the scalar verifier). Grid-stride over at most VERIFY_THREADS threads.
  {
    const uint32_t W = G < VERIFY_THREADS ? G : VERIFY_THREADS;
    if (!R0) tc_batch_stats[j.identity & (IDS - 1)].job_stage[5] = W;  // the threads verifying (diagnostic)
    const uint64_t v0 = clock_now();
    if (R0 < W) for (uint32_t i = R0; i < k; i += W) {
      if (j.fate[i] != F_CHECK || i >= j.first_root) continue;
      auto& vs = tc_verify_scratch[R0];
      const auto& q = j.req[i]; auth::Parsed p; auth::parse(q.bytes, q.length, p);
      bool ok = false;
#if TC_CORE_B
      for (uint32_t n = 0; n < 1 && !ok; ++n) {
        const auto& e = a.stream_candidate;
#else
      for (uint32_t n = 0; n < history.count && !ok; ++n) {
        const auto& e = history.entries[n].execution;
#endif
#if TC_INTAKE_VERIFY_CONVERGED
        // TC_INTAKE_VERIFY_CONVERGED (off): the same candidates in the same order, the
        // first that verifies kept, but each thread finds its next matching session first and the verifier is called once a
        // round at one place. With the call inside the session loop, a warp whose requests belong to k different sessions
        // ran the verifier k times one after the other (measured: 17.9 M of a stage's 20.4 M cycles, 8 sessions).
        for (uint32_t s = 0; !ok;) {
          while (s < e.session_count && !(e.sessions[s].account == p.account && e.sessions[s].id == p.session)) ++s;
          if (s >= e.session_count) break;
          {
            const auto& session = e.sessions[s++];
#else
        for (uint32_t s = 0; s < e.session_count && !ok; ++s) {
          const auto& session = e.sessions[s];
          if (session.account == p.account && session.id == p.session) {
#endif
            // Ed25519 only (auth.cuh session_ed25519): a Falcon session's TRADE is not authenticated here (it is
            // not pooled by this job; ordered admission checks it by its session's scheme), nor a non-64 signature.
            if (!auth::session_ed25519(session) || p.signature_len != 64) continue;
#if TC_CB_INTAKE_PREVERIFY
            ok = intake_preverified_key(j, i, session.key);
            if (ok) atomicAdd(&tc_intake_preverified_hits, 1ull);
#endif
            if (!ok) ok = crypto::ed25519::fast::verify_prepared<auth::SESSION_TABLE>(session.key, 32, session.table, q.bytes, p.signed_len,
                                                                                     p.signature, p.signature_len, vs);
            if (ok) atomicAdd((unsigned long long*)&tc_batch_stats[j.identity & (IDS - 1)].prepared_ok, 1ull);
            else {
              atomicAdd((unsigned long long*)&tc_batch_stats[j.identity & (IDS - 1)].scalar_checks, 1ull);
              ok = crypto::ed25519::verify_valid_key(session.key, 32, q.bytes, p.signed_len, p.signature, p.signature_len, vs);
            }
#if TC_CORE_B && TC_BATCH_WIRE
            if (ok && j.wire) copy32(static_cast<Entry*>(j.wire)->vkeys[i], session.key);  // the execution job's note (verified_put)
#endif
          }
        }
      }
      auth::Parsed grant;
      for (uint32_t u = admit_index::root_from(x, p.account, p.session, true, 0); u < j.pool_count && !ok;
           u = admit_index::root_from(x, p.account, p.session, true, u + 1))
        if (auth::parse(a.requests[u].bytes, a.requests[u].length, grant) && grant.kind == auth::GRANT &&
            grant.account == p.account && grant.nonce == p.session) {
          uint32_t t = Job::GRANTS;
          const uint32_t made = j.grant_count < Job::GRANTS ? j.grant_count : Job::GRANTS;
          for (uint32_t k2 = 0; k2 < made && t == Job::GRANTS; ++k2) if (j.grant_pos[k2] == u && j.grant_ok[k2]) t = k2;
          if (t < Job::GRANTS)
            ok = crypto::ed25519::fast::verify_prepared<auth::SESSION_TABLE>(grant.body, 32, j.grant_table[t], q.bytes, p.signed_len,
                                                                              p.signature, p.signature_len, vs);
          if (ok) atomicAdd((unsigned long long*)&tc_batch_stats[j.identity & (IDS - 1)].grant_prepared, 1ull);
          if (!ok) { atomicAdd((unsigned long long*)&tc_batch_stats[j.identity & (IDS - 1)].grant_scalar, 1ull);
                     ok = crypto::ed25519::verify_valid_key(grant.body, 32, q.bytes, p.signed_len, p.signature, p.signature_len, vs); }
#if TC_CORE_B && TC_BATCH_WIRE
          if (ok && j.wire) copy32(static_cast<Entry*>(j.wire)->vkeys[i], grant.body);
#endif
        }
#ifdef TC_BREAK_BATCH_SIG
      ok = true;  // broken build: every signature passes
#endif
      j.auth_ok[i] = ok; j.fate[i] = ok ? F_AUTH : F_UNAUTH;
    }
    if (R0 < W && R0 < k) atomicMax((unsigned long long*)&j.t[7], (unsigned long long)(clock_now() - v0));
  }
#else
  // Stage 2: the signature, a warp a request, every candidate key in pool_request's order.
  {
    const uint32_t warps = G / 32 < WARPS ? G / 32 : WARPS, w0 = R0 / 32, lane = threadIdx.x & 31;
    if (!R0) tc_batch_stats[j.identity & (IDS - 1)].job_stage[5] = warps;  // the grid's warps (diagnostic)
    if (w0 < warps) for (uint32_t i = w0; i < k; i += warps) {
      if (j.fate[i] != F_CHECK || i >= j.first_root) continue;
      const auto& q = j.req[i]; auth::Parsed p; auth::parse(q.bytes, q.length, p);
      bool ok = false;
#if TC_CORE_B
      for (uint32_t n = 0; n < 1 && !ok; ++n) {
        const auto& e = a.stream_candidate;  // core B: the decided state
#else
      for (uint32_t n = 0; n < history.count && !ok; ++n) {
        const auto& e = history.entries[n].execution;
#endif
        for (uint32_t s = 0; s < e.session_count && !ok; ++s) {
          const auto& session = e.sessions[s];
          if (session.account == p.account && session.id == p.session) {
            // Ed25519 only, as above (the same session for every lane of the warp).
            if (!auth::session_ed25519(session) || p.signature_len != 64) continue;
#if TC_CB_INTAKE_PREVERIFY
            ok = __shfl_sync(0xffffffffu, !lane && intake_preverified_key(j, i, session.key) ? 1 : 0, 0) != 0;
            if (ok && !lane) {
              atomicAdd(&tc_intake_preverified_hits, 1ull);
              copy32(static_cast<Entry*>(j.wire)->vkeys[i], session.key);
            }
#endif
            if (!ok) ok = crypto::ed25519::fast::verify_prepared_warp<auth::SESSION_TABLE>(session.key, 32, session.table, q.bytes, p.signed_len,
                                                                                          p.signature, p.signature_len, j.verify[w0]);
            if (!lane) { if (ok) atomicAdd((unsigned long long*)&tc_batch_stats[j.identity & (IDS - 1)].prepared_ok, 1ull);
                         else atomicAdd((unsigned long long*)&tc_batch_stats[j.identity & (IDS - 1)].scalar_checks, 1ull); }
            // A table that is not this key's (verify_prepared_warp refuses it) or a refusal: pool_request's own
            // check of this key decides (verify_valid_key), as the request-check lanes' fallback does.
            if (!ok) {
              bool v = false;
              if (!lane) v = crypto::ed25519::verify_valid_key(session.key, 32, q.bytes, p.signed_len, p.signature, p.signature_len, j.verify[w0]);
              ok = __shfl_sync(0xffffffffu, v ? 1 : 0, 0) != 0;
            }
          }
        }
      }
      auth::Parsed grant;
      for (uint32_t u = admit_index::root_from(x, p.account, p.session, true, 0); u < j.pool_count && !ok;
           u = admit_index::root_from(x, p.account, p.session, true, u + 1))
        if (auth::parse(a.requests[u].bytes, a.requests[u].length, grant) && grant.kind == auth::GRANT &&
            grant.account == p.account && grant.nonce == p.session) {
          // Its table, if stage 1b built one (verify_prepared_warp: verify_valid_key's decision for that key).
          uint32_t t = Job::GRANTS;
          const uint32_t made = j.grant_count < Job::GRANTS ? j.grant_count : Job::GRANTS;
          for (uint32_t k2 = 0; k2 < made && t == Job::GRANTS; ++k2) if (j.grant_pos[k2] == u && j.grant_ok[k2]) t = k2;
          if (t < Job::GRANTS)
            ok = crypto::ed25519::fast::verify_prepared_warp<auth::SESSION_TABLE>(grant.body, 32, j.grant_table[t], q.bytes, p.signed_len,
                                                                                   p.signature, p.signature_len, j.verify[w0]);
          if (!ok) {
            bool v = false;
            if (!lane) v = crypto::ed25519::verify_valid_key(grant.body, 32, q.bytes, p.signed_len, p.signature, p.signature_len, j.verify[w0]);
            ok = __shfl_sync(0xffffffffu, v ? 1 : 0, 0) != 0;
          }
        }
#ifdef TC_BREAK_BATCH_SIG
      ok = true;  // broken build: every signature passes
#endif
      if (!lane) { j.auth_ok[i] = ok; j.fate[i] = ok ? F_AUTH : F_UNAUTH; }
    }
  }
#endif
  g.sync();
  if (!R0) j.t[2] = clock_now();
#if TC_VERIFY_PROBE
  if (!R0) { tc_probe.stage2 = j.t[2] - j.t[6]; tc_probe.slowest = j.t[7]; }
#endif
  // Stage 3: inside the batch, the earliest of each (account, session, nonce) that passed.
  for (uint32_t i = R0; i < k; i += G) {
    if (!j.auth_ok[i] || i >= j.first_root) continue;
    const unsigned long long key = conflict_key(j.account[i], j.session[i], j.nonce[i]);
    uint32_t s = uint32_t(admit_index::mix(key)) & (TABLE - 1);
    for (;;) {
      const unsigned long long was = atomicCAS(&j.keys[s], 0ull, key);
      if (was == 0ull || was == key) break;
      s = (s + 1) & (TABLE - 1);
    }
    j.slot_of[i] = s; atomicMin(&j.first[s], i);
  }
  g.sync();
  for (uint32_t i = R0; i < k; i += G) {
    if (!j.auth_ok[i] || i >= j.first_root) continue;
    uint32_t f = j.first[j.slot_of[i]];
    if (f != i && !(j.account[f] == j.account[i] && j.session[f] == j.session[i] && j.nonce[f] == j.nonce[i])) {
      // two different keys under one 64-bit key: the exact rule by a scan
      f = i;
      for (uint32_t u = 0; u < i; ++u)
        if (j.auth_ok[u] && j.account[u] == j.account[i] && j.session[u] == j.session[i] && j.nonce[u] == j.nonce[i]) { f = u; break; }
    }
#ifdef TC_BREAK_BATCH_DUP
    f = i;  // broken build: no request of the batch is held against an earlier one
#endif
    if (f == i) j.fate[i] = F_KEPT;
    else j.fate[i] = (j.req[f].length == j.req[i].length && equal(j.req[f].bytes, j.req[i].bytes, j.req[i].length)) ? F_DUP_BATCH : F_CONFLICT_BATCH;
  }
  g.sync();
  if (!R0) j.t[3] = clock_now();
  // Stage 4: positions by a prefix sum (block 0); the room decides which are deferred.
  const uint32_t taken = j.first_root < k ? j.first_root : k;
  block_scan(taken, [&](uint32_t i) { return j.fate[i] == F_KEPT; }, j.pos, j.sums, &j.kept);
  g.sync();
  const uint32_t admitted = j.kept < j.room ? j.kept : j.room;
  for (uint32_t i = R0; i < taken; i += G) {
    if (j.fate[i] != F_KEPT) continue;
    if (j.pos[i] >= j.room) { j.fate[i] = F_DEFERRED; continue; }
    const uint32_t p = j.pos[i]; j.order[p] = i;
    const uint64_t slot = j.slot_base + i;
    if (!request_identity(j.req[i], j.id[i])) atomicOr(&tc_batch_error, 1ull);
    arrival_leaf(slot, j.id[i], j.kept_leaf[p]);
#if TC_BATCH_WIRE
    // S3: the store entry's kept list, each kept request's record leaf (the proposal's), their bytes.
    if (j.wire) {
      auto& E = *static_cast<Entry*>(j.wire);
      E.kept[p] = i; E.orig[p] = i; proposal::body_leaf(E.body + auth::read32(E.body + BODY_HEAD + 4 * i), E.leaves[p]);
      atomicAdd(&j.wire_bytes, 4 + j.req[i].length);
    }
#endif
#if TC_BATCH_POOL && !TC_TEST_BATCH_COMPARE
    // S2: into the pool, its arrival entry and the admission index (positions pool_count + p); not when the
    // serial path decides this batch (need_serial).
    if (!j.need_serial) {
      const uint32_t at = j.pool_count + p;
      a.requests[at] = j.req[i];
      auto& held = a.arrivals.held[at];
      held.number = j.number_base + p; held.slot = slot; copy32(held.request, j.id[i]); held.level = 0; held.pad = 0;
    }
#endif
  }
  for (uint32_t f = R0; f < FATES; f += G) j.fate_counts[f] = 0;
  g.sync();
  for (uint32_t i = R0; i < k; i += G) if (i < taken) atomicAdd(&j.fate_counts[j.fate[i]], 1u);
#if TC_BATCH_POOL && !TC_TEST_BATCH_COMPARE
  // The admission index takes the new positions (made current above).
  if (j.index && !j.need_serial) {
    auto* xi = static_cast<admit_index::Index*>(j.index);
    for (uint32_t u = j.pool_count + R0; u < j.pool_count + admitted && u < admit_index::CAP; u += G)
      admit_index::insert_shared(*xi, u, a.requests[u], j.hash[j.order[u - j.pool_count]]);
  }
#endif
  g.sync();
  if (!R0) j.t[4] = clock_now();
  // Stage 5: the tree over the kept leaves, in arrival order.
  for (uint32_t level = 1; (admitted >> level) != 0; ++level) { window_level(j.kept_leaf, j.nodes, admitted, level, R0, G); g.sync(); }
#if TC_BATCH_WIRE
  // S3: the root a proposal names this batch by (over the kept requests' record leaves; the same in every
  // validator whose job kept the same requests, unlike the arrival root above, which binds receive slots).
  if (j.wire) wire_tree(static_cast<Entry*>(j.wire)->leaves, admitted, j.wire_a, j.wire_b, j.wire_root, R0, G, g);
#endif
  if (!R0) {
    if (admitted) window_range(j.kept_leaf, j.nodes, admitted, 0, admitted, j.root); else merkle::empty_hash(j.root);
#if TC_JOBS_BESIDE
    j.admitted = admitted; j.t[5] = clock_now(); TC_JOB_READY(j);  // beside: the job kernel publishes READY
#else
    j.admitted = admitted; j.t[5] = clock_now(); j.phase = READY;
#endif
  }
  g.sync();
}

#if TC_BATCH_POOL
template<typename A> __device__ __noinline__ void run_settle(parallel::GridGroup g) {
  auto& j = tc_batch; A& a = *static_cast<A*>(j.owner);
  using Note = typename NoteOf<A>::T;
  const Note& n = *static_cast<const Note*>(j.note);
  const uint32_t count = j.count, R0 = g.rank(), G = g.size();
  if (!R0) { j.t[0] = clock_now(); j.seen_unspent = 0; j.settle_mismatch = 0; }
  g.sync();
  // Keep flags: the noted keep test below the noted size, everything after it kept.
  for (uint32_t i = R0; i < count; i += G) {
    bool unspent = false;
    const bool keep = i < n.count ? settle_keep(a, n, i, unspent) : true;
    j.keep[i] = keep; j.bit[i] = pool_executed(a, i) ? 1u : 0u;
    if (unspent) atomicOr(&j.seen_unspent, 1u);
#if TC_TEST_BATCH_COMPARE
    if (i < n.count && keep != (((n.serial[i / 64] >> (i % 64)) & 1) != 0)) atomicAdd(&j.settle_mismatch, 1u);
#endif
  }
  g.sync();
  block_scan(count, [&](uint32_t i) { return j.keep[i] != 0; }, j.to, j.sums, &j.live);
  g.sync();
  // Moves through the scratch copy (a destination may be another's source).
  for (uint32_t i = R0; i < count; i += G) {
    if (!j.keep[i] || j.to[i] == i) continue;
    const uint32_t d = j.to[i];
    j.moved[d] = a.requests[i]; j.moved_number[d] = a.arrivals.held[i].number; j.moved_slot[d] = a.arrivals.held[i].slot;
    copy32(j.moved_id[d], a.arrivals.held[i].request);
  }
  g.sync();
  for (uint32_t i = R0; i < count; i += G) {
    if (!j.keep[i] || j.to[i] == i) continue;
    const uint32_t d = j.to[i];
    a.requests[d] = j.moved[d];
    auto& held = a.arrivals.held[d];
    held.number = j.moved_number[d]; held.slot = j.moved_slot[d]; copy32(held.request, j.moved_id[d]); held.level = 0; held.pad = 0;
  }
  for (uint32_t w = R0; w < (count + 63) / 64; w += G) a.executed_mask[w] = 0;  // its bits were read into j.bit
  g.sync();
  // The executed mask: the kept positions' bits at their new places (the words below the old count rebuilt).
  for (uint32_t i = R0; i < count; i += G)
    if (j.keep[i] && j.bit[i]) atomicOr(reinterpret_cast<unsigned long long*>(&a.executed_mask[j.to[i] / 64]), 1ull << (j.to[i] % 64));
  g.sync();
  if (!R0) { j.t[1] = clock_now(); TC_JOB_READY(j); }
  g.sync();
}
#endif
#if TC_BATCH_WIRE
template<typename A> __device__ __noinline__ void run_copy(parallel::GridGroup g);
template<typename A> __device__ __noinline__ void run_verify(parallel::GridGroup g);
template<typename A> __device__ __noinline__ void run_answer(parallel::GridGroup g);
template<typename A> __device__ __noinline__ void run_leadcopy(parallel::GridGroup g);
#if TC_BATCH_RECEIPTS
template<typename A> __device__ __noinline__ void run_rcheck(parallel::GridGroup g);
#endif
#endif
#if TC_CORE_B
} namespace tc::consensus::coreb {
template<typename A> __device__ __noinline__ void run_order(parallel::GridGroup g);
template<typename A> __device__ __noinline__ void run_exec(parallel::GridGroup g);
#if TC_CORE_B_CATCHUP
template<typename A> __device__ __noinline__ void run_gather(parallel::GridGroup g);
#endif
} namespace tc::consensus::batch {
#endif
template<typename A> __device__ __noinline__ void run(parallel::GridGroup g) {
#if TC_JOBS_SLOTS
  if (tc_batch.phase != QUEUED && tc_batch.phase != RUNNING) return;  // RUNNING: claimed by kernel 1
#else
  if (tc_batch.phase != QUEUED) return;
#endif
#if TC_BATCH_WIRE
  if (tc_batch.kind == COPY) { run_copy<A>(g); return; }
  if (tc_batch.kind == VERIFY) { run_verify<A>(g); return; }
  if (tc_batch.kind == ANSWER) { run_answer<A>(g); return; }
  if (tc_batch.kind == LEADCOPY) { run_leadcopy<A>(g); return; }
#if TC_BATCH_RECEIPTS
  if (tc_batch.kind == RCHECK) { run_rcheck<A>(g); return; }
#endif
#endif
#if TC_BATCH_POOL
  if (tc_batch.kind == SETTLE) { run_settle<A>(g); return; }
#endif
#if TC_CORE_B
  if (tc_batch.kind == CBORDER) { coreb::run_order<A>(g); return; }
  if (tc_batch.kind == CBEXEC) { coreb::run_exec<A>(g); return; }
#endif
#if TC_CORE_B_CATCHUP
  if (tc_batch.kind == CBCOPY) { run_copy<A>(g); return; }           // a fetched body into its span (S3's COPY job)
  if (tc_batch.kind == CBGATHER) { coreb::run_gather<A>(g); return; }  // a decided node's events into a body
  if (tc_batch.kind == CBANSWER) { run_answer<A>(g); return; }          // a held kept set into a body (a want, windowed)
#endif
  run_intake<A>(g);
}

// ---- the lane --------------------------------------------------------------------------------------
TC_FN Stats& stats_of(uint32_t identity) { return tc_batch_stats[identity & (IDS - 1)]; }
#if TC_BATCH_POOL
constexpr uint32_t NOTE_BYTES = 16384;
__device__ __align__(16) uint8_t tc_batch_notes[IDS][NOTE_BYTES];
template<typename A> __device__ typename NoteOf<A>::T& note_of(const A& a) {
  static_assert(sizeof(typename NoteOf<A>::T) <= NOTE_BYTES, "a settle note fits its slot");
  return *reinterpret_cast<typename NoteOf<A>::T*>(tc_batch_notes[a.link.identity & (IDS - 1)]);
}
#if TC_CB_EXEC_WORKER
template<typename A> __device__ bool exec_pool_compaction(const A& a) {
  return note_of(a).pending && coreb::exec_worker_live();
}
#endif
// The compaction's end, on the lane (both ways: after the grid job, and the lane's own fallback).
template<typename A> __device__ void settle_end(A& a, uint32_t live, bool seen_unspent) {
  auto& st = stats_of(a.link.identity);
  if (live != a.request_count) {
    st.settle_dropped += a.request_count - live; a.pruned_requests += a.request_count - live;
    a.request_count = live; a.request_scan = 0; a.pass_progress = a.window_ready = 0;
#if TC_S5B_POOL_EPOCH
    ++a.pool_epoch;
#endif
  }
#if TC_S5C_REQUEST_SEEN
  if (seen_unspent) seen_clear(a);
#else
  (void)seen_unspent;
#endif
  admit_index::removed(a);
  note_of(a).pending = 0;
}
// The lane's own compaction from a note (a second commit before the next drive): the noted keep test, in order.
template<typename A> __device__ __noinline__ void settle_lane(A& a) {
  auto& n = note_of(a); auto& st = stats_of(a.link.identity);
  const uint64_t t0 = clock64();
  uint32_t live = 0; bool seen = false;
  for (uint32_t i = 0; i < a.request_count; ++i) {
    bool unspent = false;
    const bool keep = i < n.count ? settle_keep(a, n, i, unspent) : true;
    seen |= unspent;
    if (!keep) continue;
    if (live != i) { a.requests[live] = a.requests[i]; a.arrivals.held[live] = a.arrivals.held[i]; pool_move(a, i, live); }
    ++live;
  }
  pool_trim(a, live, a.request_count);
  settle_end(a, live, seen);
  st.settle_lane += clock64() - t0;
}
// actor_settle (S2): what its keep test reads, noted; the compaction itself runs at the next drive.
template<typename A, typename State, typename Hist>
__device__ __noinline__ void settle_note(A& a, const State& state, const Hist& history) {
  auto& n = note_of(a); auto& st = stats_of(a.link.identity);
  if (n.pending) { settle_lane(a); ++st.settle_fallbacks; }
  n.count = a.request_count;
  for (uint32_t i = 0; i < A::ROOTS_; ++i) n.next[i] = state.roots[i].next;
  n.session_count = state.session_count < A::SESSIONS_ ? state.session_count : A::SESSIONS_;
  for (uint32_t i = 0; i < n.session_count; ++i) {
    const auto& s = state.sessions[i];
    n.sessions[i].account = s.account; n.sessions[i].active = s.active; n.sessions[i].id = s.id; n.sessions[i].nonce = s.nonce;
  }
  n.known_count = 0;
#if TC_CORE_B
  // Core B: history entries hold no state; the sessions known are the decided state's (the note's own `state`).
  (void)history;
  for (uint32_t e = 0; e < 1; ++e) {
    const auto& x = state;
#else
  for (uint32_t e = 0; e < history.count; ++e) {
    const auto& x = history.entries[e].execution;
#endif
    for (uint32_t s = 0; s < x.session_count && n.known_count < A::BRANCHES_ * A::SESSIONS_; ++s) {
      n.known[n.known_count].account = x.sessions[s].account; n.known[n.known_count].id = x.sessions[s].id; ++n.known_count;
    }
  }
  n.pending = 1; ++st.settles;
}
#endif
// A kept request into the pool, its checks done (S1: the lane, one a request).
template<typename A>
__device__ void pool_insert(A& a, const auth::Request& request, uint64_t number, uint64_t slot, const uint8_t id[32], uint64_t hash,
                            admit_index::Index* x) {
  auto& held = a.arrivals.held[a.request_count];
  held.number = number; held.slot = slot; copy32(held.request, id); held.level = 0; held.pad = 0;
  admit_index::added(a, x, request, hash);
  a.requests[a.request_count++] = request;
}
template<typename A> __device__ __noinline__ void intake_queue(A& a, In& in) {
  auto& j = TC_ISLOT; auto& st = stats_of(a.link.identity); const auto& r = a.replica;
  const uint64_t t0 = clock64();
  j.kind = INTAKE; j.owner = &a; j.identity = a.link.identity; j.count = in.count < MAX ? in.count : MAX;
  j.base = in.base; j.stride = in.stride; j.length_offset = in.length_offset;
  j.slot_base = SLOT_BASE + st.slots; j.number_base = a.arrivals.tree.size; j.sequence = st.batches; j.first_root = j.count;
  j.pool_count = a.request_count; j.room = a.POOL - a.request_count; j.kept = j.admitted = 0;
  j.committed = find(r.history, r.stable.safety.committed); j.view = r.stable.safety.view;
#if TC_BATCH_POOL && !TC_TEST_BATCH_COMPARE
  // S2: the job makes the index current itself (on the grid) when a compaction left it stale.
  admit_index::Index* x = admit_index::slot(a);
  j.index = x; j.index_current = x && a.term_pad && x->stamp == a.term_pad;
#else
  admit_index::Index* x = admit_index::ready(a);  // S1: current on the lane (rebuilt here after a compaction)
  j.index = x; j.index_current = x != nullptr;
#endif
#if TC_JOBS_SLOTS
  j.beside = beside_now(INTAKE);  // the caller posts it after its own fields (wire_queue: the store entry)
#else
  j.phase = QUEUED;
#endif
  st.lane_queue += clock64() - t0;
}
template<typename A> __device__ __noinline__ void intake_finish(A& a, In& in) {
  auto& j = TC_ISLOT; auto& st = stats_of(a.link.identity); auto& r = a.replica;
  const uint64_t t0 = clock64();
  j.phase = EMPTY;
  const uint32_t taken = j.first_root < j.count ? j.first_root : j.count, admitted = j.admitted;
  in.taken = taken; in.done = 1;
  ++st.batches; st.offered += j.count; st.taken += taken; st.kept += j.kept; st.admitted += admitted; st.slots += taken;
  for (uint32_t f = 0; f < FATES; ++f) st.fates[f] += j.fate_counts[f];
  const uint32_t refused = j.fate_counts[F_BAD] + j.fate_counts[F_CONFLICT_POOL] + j.fate_counts[F_UNAUTH] +
                           j.fate_counts[F_CONFLICT_BATCH] + j.fate_counts[F_DEFERRED];
  // The serial path decides (pool_request, request by request, on the same input) when the job found a session
  // no history node knows yet, and always in the TEST compare build, which compares its answer with the job's.
  bool serial = j.need_serial != 0;
#if TC_TEST_BATCH_COMPARE
  serial = true;
#endif
  if (serial) {
    if (j.need_serial) ++st.serial_batches;
    for (uint32_t i = 0; i < taken && !a.error; ++i) {
      const uint32_t before = a.request_count;
#if TC_S5C_INTAKE_LANES && defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
      const bool ok = pool_request(a, j.req[i], j.slot_base + i, nullptr, nullptr, nullptr);
#elif TC_S5C_INTAKE_LANES
      const bool ok = pool_request(a, j.req[i], j.slot_base + i, nullptr, nullptr);
#else
      const bool ok = pool_request(a, j.req[i], j.slot_base + i, nullptr);
#endif
      if (ok) ++a.accepted_messages; else { ++a.rejected_messages; ++a.source_rejections[A::N_]; }
      const bool pooled = a.request_count > before, kept = j.fate[i] == F_KEPT;
      if (pooled != kept) ++st.compare_mismatch;
      if (pooled && kept && a.arrivals.held[before].number != j.number_base + j.pos[i]) ++st.compare_numbers;
    }
    ++st.compare_batches;
    st.lane_finish += clock64() - t0; ++st.lane_calls;
    return;
  }
  (void)r;
  a.accepted_messages += taken - refused; a.rejected_messages += refused; a.source_rejections[A::N_] += refused;
#if TC_BATCH_POOL
  // The job made the admission index current (built again if a compaction left it stale) and added the new positions.
  if (j.index) { auto* x = static_cast<admit_index::Index*>(j.index); x->stamp = a.term_pad = admit_index::next_stamp(); }
#endif
  a.admission_refusals += j.fate_counts[F_CONFLICT_POOL] + j.fate_counts[F_CONFLICT_BATCH];
  a.resource_deferrals += j.fate_counts[F_DEFERRED];
  if (admitted) {
    if (a.arrivals.tree.size != j.number_base || a.request_count != j.pool_count) { a.error = ACTOR_STATE; atomicOr(&tc_batch_error, 2ull); return; }
    uint8_t leaf[32]; batch_leaf(j.number_base, admitted, j.slot_base, j.root, leaf);
    if (!arrival_batch_append(a.arrivals, leaf, admitted)) { a.error = ACTOR_STATE; atomicOr(&tc_batch_error, 4ull); return; }
#if TC_BATCH_POOL
    a.request_count += admitted;
#else
    auto* x = static_cast<admit_index::Index*>(j.index);
    for (uint32_t p = 0; p < admitted; ++p) {
      const uint32_t i = j.order[p];
      pool_insert(a, j.req[i], j.number_base + p, j.slot_base + i, j.id[i], j.hash[i], x);
    }
#endif
    // One signature of the batch's root and the log after it (the early promise), on a warp beside the turn.
    auto& s = tc_batch_sign;
#if TC_CORE_B_AVAIL
    // Availability (TC_CORE_B_AVAIL): the promise names the kept root proposals use (the wire tree's), under its own
    // domain; counted here at once for this validator itself, signed in order (queued when the slot is busy), sent.
    if (j.wire && !fast_held(a)) {
      const uint32_t v = a.link.identity & (IDS - 1);
      uint64_t size = 0; uint8_t head[32];
      arrival_head(a.arrivals, a.genesis.id, r.stable.safety.market, a.link.identity, size, head);
      if (tc_avail_pend_tail[v] - tc_avail_pend_head[v] >= AVAIL_PEND) ++tc_avail_count[v][7];
      else {
        auto& p = tc_avail_pend[v][tc_avail_pend_tail[v] % AVAIL_PEND];
        root_message(p.message, a.genesis.id, r.stable.safety.market, a.link.identity, j.sequence, j.number_base, admitted, j.slot_base,
                     j.wire_root, a.arrivals.batches.size, head);
        const uint8_t avail_domain[32] = TC_BATCH_AVAIL_DOMAIN; copy32(p.message, avail_domain);
        p.sequence = j.sequence; p.first = j.number_base; p.count = admitted; p.view = r.stable.safety.view; copy32(p.root, j.wire_root);
        ++tc_avail_pend_tail[v]; ++tc_avail_count[v][0];
#ifdef TC_ROUND_TIMING
        ::tc::trace::log(::tc::trace::AVAIL, a.link.identity, 0, auth::read32(j.wire_root), j.sequence);
#endif
        avail_add(v, a.link.identity, a.committee.weights[a.link.identity], j.wire_root);
#if TC_AVAIL_PROMPT
        avail_sign_next(a);  // to the signing slot now when it is free (else at the next turn start, receive or drive)
#endif
      }
    }
    if (true) {}  // the batch-root/v1 signature: replaced by the availability promise (signed by avail_sign_next)
#else
    if (fast_held(a) || s.phase != EMPTY) ++st.sign_skipped;
#endif
    else {
      uint64_t size = 0; uint8_t head[32];
      arrival_head(a.arrivals, a.genesis.id, r.stable.safety.market, a.link.identity, size, head);
      root_message(s.message, a.genesis.id, r.stable.safety.market, a.link.identity, j.sequence, j.number_base, admitted, j.slot_base,
                   j.root, a.arrivals.batches.size, head);
      s.signer = a.link.identity; s.identity = a.link.identity; s.length = ROOT_MESSAGE; s.committee = &a.committee; s.key = &a.hot;
      s.view = r.stable.safety.view; s.sequence = j.sequence; s.first = j.number_base; s.count = admitted; copy32(s.root, j.root);
#if TC_JOBS_BESIDE
      s.pad[0] = jobs_live() ? 1u : 0u;  // the job kernel signs it beside the lease
      if (s.pad[0]) release_word(s.phase, QUEUED); else s.phase = QUEUED;
#else
      s.phase = QUEUED;
#endif
    }
  }
  st.lane_finish += clock64() - t0; ++st.lane_calls;
}
#if TC_CORE_B_AVAIL
// The next promise this validator made, into the signing slot when it is free (drive, every turn): in order.
template<typename A> __device__ void avail_sign_next(A& a) {
  const uint32_t v = a.link.identity & (IDS - 1); auto& s = tc_batch_sign;
  if (a.link.identity >= IDS || tc_avail_pend_head[v] == tc_avail_pend_tail[v] || s.phase != EMPTY || fast_held(a)) return;
  const auto& p = tc_avail_pend[v][tc_avail_pend_head[v]++ % AVAIL_PEND];
  for (uint32_t i = 0; i < ROOT_MESSAGE; ++i) s.message[i] = p.message[i];
  s.signer = a.link.identity; s.identity = a.link.identity; s.length = ROOT_MESSAGE; s.committee = &a.committee; s.key = &a.hot;
  s.view = p.view; s.sequence = p.sequence; s.first = p.first; s.count = p.count; copy32(s.root, p.root);
#ifdef TC_ROUND_TIMING
  ::tc::trace::log(::tc::trace::AVAIL, a.link.identity, 1, auth::read32(p.root), p.sequence);
#endif
#if TC_JOBS_BESIDE
  s.pad[0] = jobs_live() ? 1u : 0u;
  if (s.pad[0]) release_word(s.phase, QUEUED); else s.phase = QUEUED;
#else
  s.phase = QUEUED;
#endif
}
#endif
#if TC_BATCH_POOL
template<typename A> __device__ __noinline__ void settle_queue(A& a) {
  auto& j = tc_batch; auto& st = stats_of(a.link.identity);
  const uint64_t t0 = clock64();
  j.kind = SETTLE; j.owner = &a; j.identity = a.link.identity; j.count = a.request_count; j.note = &note_of(a); j.live = 0;
#if TC_JOBS_SLOTS
  j.beside = beside_now(SETTLE); post(j); ++st.settle_jobs;
#else
  j.phase = QUEUED; ++st.settle_jobs;
#endif
  st.lane_queue += clock64() - t0;
}
template<typename A> __device__ __noinline__ void settle_finish(A& a) {
  auto& j = tc_batch; auto& st = stats_of(a.link.identity);
  const uint64_t t0 = clock64();
  j.phase = EMPTY;
  if (j.count != a.request_count) { a.error = ACTOR_STATE; atomicOr(&tc_batch_error, 8ull); return; }  // nothing pools between
  // (No pool_trim: the job cleared every mask word below the old count and set only the kept bits; a trim here was
  // one lane step a dropped request, measured as INTAKE_BATCH growing with the batch.)
#if TC_TEST_BATCH_COMPARE
  st.compare_settle_mismatch += j.settle_mismatch;
#endif
  settle_end(a, j.live, j.seen_unspent != 0);
  st.lane_finish += clock64() - t0;
}
#endif
} // namespace tc::consensus::batch
#if TC_BATCH_WIRE
#include "batch_wire.cuh"
#endif
namespace tc::consensus::batch {
#if TC_JOBS_SLOTS
template<typename A> __device__ void wire_finish_intake(A& a);
template<typename A> __device__ __noinline__ bool wire_queue_slots(A& a, bool g, bool exec_ok, bool i, bool preverify);
// Section 9: drive's batch step with two slots, every job beside the lease. Answers first (this validator's, in either
// slot; another validator's are left for their owners), then one job into each free slot. An intake waits while this
// validator's SETTLE or CBEXEC is out or wanted, and those wait for its intake; nothing else excludes.
template<typename A> __device__ __noinline__ bool step(A& a) {
  auto& j = tc_batch; auto& I = tc_batch_i;
  if (a.link.identity >= IDS) return true;
#if TC_CORE_B
  coreb::seed(a);
  coreb::exec_take(a);  // a finished execution's answer (frees the slot)
#endif
  if (I.owner == &a && acquire_word(I.phase) == READY) {
#ifdef TC_ROUND_TIMING
    ::tc::trace::log(::tc::trace::JOB_TAKEN, I.identity, I.kind, 1);
#endif
    wire_finish_intake(a); if (a.error) return true;
  }
  const uint32_t ph = acquire_word(j.phase);
  if (ph == READY && j.owner == &a) {
#ifdef TC_ROUND_TIMING
    ::tc::trace::log(::tc::trace::JOB_TAKEN, j.identity, j.kind, 0);
#endif
    if (j.kind == SETTLE) settle_finish(a); else wire_finish(a);
    if (a.error) return true;
  } else if (ph == READY && !beside_job(j)) { wire_abandon(); j.phase = EMPTY; }  // another validator's grid job's answer, as before
  else if (ph == QUEUED && !beside_job(j) && j.owner == &a) return false;      // its own grid job (RCHECK): drive again after it
  const bool intake_out = I.owner == &a && acquire_word(I.phase) != EMPTY;
#if TC_CB_EXEC_WORKER
  // Execution owns D, and its lane takes the compaction note before pool writers start again.
  if (!intake_out && !note_of(a).pending &&
      (j.owner != &a || j.kind != SETTLE || acquire_word(j.phase) == EMPTY)) coreb::exec_queue_worker(a);
  const bool exec_out = coreb::exec_worker_out(a);
#else
  constexpr bool exec_out = false;
#endif
  bool waits = false;
  if (acquire_word(j.phase) == EMPTY) {
    if (note_of(a).pending) { if (!intake_out && !exec_out) { settle_queue(a); waits = !j.beside; } }
    else waits = !wire_queue_slots(a, true, !intake_out, false) && !beside_job(j);
  }
  const uint32_t g = acquire_word(j.phase);
  const bool conflict = note_of(a).pending ||
#if TC_CORE_B
                        coreb::exec_wanted(a) ||
#endif
                        exec_out || (g != EMPTY && j.owner == &a && (j.kind == SETTLE || j.kind == CBEXEC));
#if defined(TC_ROUND_TIMING) && TC_BATCH_WIRE
  {  // Why a whole batch is not posted for intake now (round trace only)
    bool whole = false;
    for (uint32_t k = 0; k < WIRE_SLOTS && !whole; ++k) whole = tc_wire[a.link.identity][k].state == W_DONE && tc_wire[a.link.identity][k].kind != BODY_KEPT;
    TC_WHY(a.link.identity, 2, (note_of(a).pending ? 1u : 0u) |
#if TC_CORE_B
           (coreb::exec_wanted(a) ? 2u : 0u) |
#endif
           ((exec_out || (g != EMPTY && j.owner == &a && (j.kind == SETTLE || j.kind == CBEXEC))) ? 4u : 0u) |
           (acquire_word(I.phase) != EMPTY ? 8u : 0u) | (whole ? 16u : 0u));
  }
#endif
  if (acquire_word(I.phase) == EMPTY) {
    if (!conflict) wire_queue_slots(a, false, false, true);
#if TC_CB_INTAKE_PREVERIFY && !TC_TEST_BATCH_ADVERSARY
    else if (exec_out && coreb::exec_auth_ready(a)) wire_queue_slots(a, false, false, true, true);
#endif
  }
  return !waits;
}
// This validator's own answers beside the lease, taken (VALIDATOR_JOIN_WAIT). Nothing is queued here.
template<typename A> __device__ __noinline__ void beside_take(A& a) {
  auto& j = tc_batch; auto& I = tc_batch_i;
  if (a.error) return;
  if (I.owner == &a && beside_job(I) && acquire_word(I.phase) == READY) wire_finish_intake(a);
#if TC_CORE_B
  if (!a.error) coreb::exec_take(a);
#endif
  if (!a.error && j.owner == &a && beside_job(j) && acquire_word(j.phase) == READY && j.kind == SETTLE) settle_finish(a);
}
#else
// drive's batch step: false while a grid job it queued for this validator runs (drive is called again).
template<typename A> __device__ __noinline__ bool step(A& a) {
  auto& j = tc_batch;
  if (a.link.identity >= IDS) return true;
#if TC_CORE_B
  coreb::seed(a);      // the decided state, before any intake reads it
  coreb::exec_take(a); // a finished execution's answer (kept in its own descriptor if another validator's step cleared the slot)
#endif
#if TC_JOBS_BESIDE
  // A job beside the lease: this validator's turn goes on while it runs (its owner's), or the slot is busy (another's);
  // another validator's answer is left for its owner, not undone.
  const uint32_t ph = acquire_word(j.phase);
  if (ph == QUEUED && beside_job(j)) return true;
  if (ph == READY && beside_job(j) && j.owner != &a) return true;
#endif
  if (j.phase == QUEUED) { if (j.owner == &a) return false; a.error = ACTOR_STATE; atomicOr(&tc_batch_error, 16ull); return true; }
  if (j.phase == READY) {
    if (j.owner != &a) {  // another validator's answers, left unread (it queues again)
#if TC_BATCH_WIRE
      if (j.kind != SETTLE) wire_abandon();
#endif
      j.phase = EMPTY;
    }
#if TC_BATCH_POOL
    else if (j.kind == SETTLE) settle_finish(a);
#endif
#if TC_BATCH_WIRE
    else wire_finish(a);  // S3: every intake is a store entry's; copies, checks and answers
#else
    else intake_finish(a, tc_batch_in[a.link.identity]);
#endif
    if (a.error) return true;
  }
#if TC_BATCH_POOL
  if (note_of(a).pending) { settle_queue(a); return false; }
#endif
#if TC_JOBS_BESIDE
  // What was queued (wire_queue / intake_queue wrote its last field) goes beside the lease when its kind runs there.
#if TC_BATCH_WIRE
  const bool none = wire_queue(a);
#else
  auto& in = tc_batch_in[a.link.identity]; bool none = true;
  if (in.count && !in.done) { intake_queue(a, in); none = false; }
#endif
  if (!none && j.owner == &a && j.phase == QUEUED) {
    j.beside = beside_kind(j.kind) && jobs_live() ? 1u : 0u;
    if (j.beside) { release_word(tc_batch_go, 1u); return true; }
  }
  return none;
#else
#if TC_BATCH_WIRE
  return wire_queue(a);
#else
  auto& in = tc_batch_in[a.link.identity];
  if (in.count && !in.done) { intake_queue(a, in); return false; }
  return true;
#endif
#endif
}
#if TC_JOBS_BESIDE
// This validator's own job beside the lease, taken if its answer is in (VALIDATOR_JOIN_WAIT: a frame that touches what the
// job reads or writes waits for it). Only the answer: nothing is queued here.
template<typename A> __device__ __noinline__ void beside_take(A& a) {
  auto& j = tc_batch;
  if (a.error || j.owner != &a || !beside_job(j) || acquire_word(j.phase) != READY) return;
#if TC_CORE_B
  if (j.kind == CBEXEC) { coreb::exec_take(a); return; }  // the answer, and the slot freed (exec_finish)
#endif
#if TC_BATCH_WIRE
  wire_finish(a);
#else
  intake_finish(a, tc_batch_in[a.link.identity]);
#endif
}
#endif
#endif  // TC_JOBS_SLOTS
#if TC_BATCH_RECEIPTS
// S4, at the leader's proposal: one tree and one signature over the node's `count` leaves (positions 0..count-1 of
// its stream). O(1) on the lane; nothing waits for it (the grid runs it before the next dispatch call).
template<typename A> __device__ __noinline__ void receipts_queue(A& a, uint64_t position, uint32_t count, uint64_t view) {
  const uint32_t v = a.link.identity & (IDS - 1); auto& j = tc_rcpt;
  ++tc_rcpt_counts[v][0];
  if (!count || count > RCPT_MAX || j.phase != EMPTY || fast_held(a)) { ++tc_rcpt_counts[v][3]; return; }
  j.identity = v; j.signer = a.link.identity; j.count = count; j.committee = &a.committee; j.key = &a.hot;
  j.view = view; j.position = position;
  const uint8_t domain[32] = TC_NODE_RECEIPTS_DOMAIN; uint8_t* m = j.message;
  copy32(m, domain); copy32(m + 32, a.genesis.id); auth::write32(m + 64, a.replica.stable.safety.market); auth::write32(m + 68, a.link.identity);
  auth::write64(m + 72, view); auth::write64(m + 80, position); auth::write64(m + 88, count);  // the root at 96, by the job
  j.length = RCPT_MESSAGE; j.phase = QUEUED;
}
#endif
// The pool emptied (actor_init): nothing noted is pending, no answer of the job is used.
template<typename A> __device__ void cleared(A& a) {
  if (a.link.identity >= IDS) return;
#if TC_BATCH_POOL
  note_of(a).pending = 0;
#endif
#if TC_CORE_B
  coreb::lane_cleared(a);
#endif
#if TC_BATCH_WIRE
  wire_cleared(a);  // S3: the arrival log starts again, so the store's arrival numbers mean nothing now
#endif
  if (tc_batch.owner == &a && tc_batch.phase == READY) tc_batch.phase = EMPTY;
#if TC_JOBS_SLOTS
  if (tc_batch_i.owner == &a && tc_batch_i.phase == READY) tc_batch_i.phase = EMPTY;
#endif
}
} // namespace tc::consensus::batch
