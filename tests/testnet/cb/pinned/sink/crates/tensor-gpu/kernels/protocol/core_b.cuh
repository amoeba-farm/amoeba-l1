#pragma once
#if TC_CB_AVAIL_OLDEST && (!TC_CORE_B || !TC_CORE_B_CHAIN || !TC_CORE_B_AVAIL)
#error "TC_CB_AVAIL_OLDEST needs chained Core B with signed availability"
#endif
#if TC_CB_AVAIL_REPLAY && !TC_CB_AVAIL_OLDEST
#error "TC_CB_AVAIL_REPLAY needs the oldest availability guard"
#endif
// Core B (TC_CORE_B, off by default; docs/consensus.md): ordering apart from data, execution after the
// decision, result votes. This header FIXES THE INTERFACES the prototype's pieces build against (section 11 of
// the note); bodies live in the files named beside each declaration. Included at the end of batch_wire.cuh
// (namespace tc::consensus::batch is open there: Entry, tc_wire, tc_batch, WIRE_IDS, wstats).
//
// Requires: TC_BATCH_WIRE (store, fetch by root), TC_BATCH_EXEC, TC_FORMAT_B, TC_STREAM_RING, TC_S5C_LEAF_RING,
// TC_SETTLE_REPLAY_PAR (the grid execution walk), TC_SIGN_JOB.
#if TC_CORE_B
namespace tc::consensus::coreb {

// ---- 1. Domains ---------------------------------------------------------------------------------------------
#define TC_COREB_RESULT_DOMAIN "amoeba/tensor/core-b/result/v1"  // result digest and result vote (hot key, receipts purpose)

// ---- 2. The result of one decided node (what the execution job makes) --------------------------------------
// position: the node's order position (parent position + events ordered, refused events included).
// executed: the decided state's market.executed after it (applied events only).
// digest = SHA-256(DOMAIN(32) || genesis(32) || market u32 || position u64 || node id(32) || state root(32) ||
//                  receipt root(32)) -- node.state of a proposal that carries this result.
struct alignas(16) Result {
  uint64_t position, executed;
  uint32_t applied, refused, valid, pad;
  uint8_t node[32], state_root[32], receipt_root[32], digest[32];
};
static_assert(sizeof(Result) % 16 == 0, "16-byte copies");
// The digest of a result (lane; out may not alias). core_b.cuh below.
TC_FN void result_digest(const uint8_t genesis[32], uint32_t market, const Result& r, uint8_t out[32]);

// ---- 3. The decided-state execution job (owner: protocol/core_b_exec.cuh) -----------------------------------
// One grid job a decided node, kind batch::CBEXEC, run by runtime.cu worker 6 (batch::run). Input: the decided
// node (its id, parent position, its events in the stream ring: the batches' kept requests in the decided order,
// copied there from the store by COPY / LEADCOPY before the node was stored) and the validator's ONE decided
// state D (Actor::stream_candidate under TC_CORE_B). Output: D advanced past the node, and Result.
// A refused event (auth::apply_with not APPLIED; it writes nothing) is taken out and the node re-run from D without
// it: the outcome of applying events one at a time. Nothing else reads or writes D.
struct alignas(16) ExecIn {
  Node node;                    // the decided node
  EventSpan events;             // its events (held: the execution queue's span set keeps the ring from passing them)
  uint32_t count, pad[3];
};
struct alignas(16) ExecOut {
  Result result;
  uint32_t status, refused_first, pad[2];  // status: 0 done, 1 corrupt state / capacity (the validator stops: a.error)
};
// Lane side (core_b_exec.cuh):
template<typename A> __device__ bool exec_queue(A& a);       // queue the next decided node's job; false: none / busy
#if TC_JOBS_SLOTS
template<typename A> __device__ bool exec_wanted(const A& a);  // a decided node waits for its execution (record section 9)
#endif
template<typename A> __device__ void exec_finish(A& a);      // the job's answer: D, results ring, result vote, pool note
// Given by core_b.cuh (P1) for exec_finish / the dispatcher: pop the queue's head (lets its span go, clears
// exec_busy); exec_busy is set by exec_queue when it queues, cleared by exec_pop or exec_abandon.
template<typename A> __device__ void exec_pop(A& a);
TC_FN void exec_abandon(uint32_t v);
// Grid side (core_b_exec.cuh): every rank calls it.
template<typename A> __device__ __noinline__ void run_exec(parallel::GridGroup g);

// ---- 4. The per-validator lane state (core_b.cuh) -----------------------------------------------------------
constexpr uint32_t RESULTS = 128, EXEC_QUEUE = 32, ORDER_CACHE = 8;
struct alignas(16) Lane {
  // Execution: the queue of decided nodes not executed yet (oldest first), what was executed.
  ExecIn queue[EXEC_QUEUE];
  uint32_t q_head, q_tail, q_live, exec_busy;  // q_live: spans held (the ring's span set reads queue[0..EXEC_QUEUE))
  uint64_t queued_position, executed_position;
  Result results[RESULTS];                     // newest RESULTS, by sequence
  uint32_t results_next, seeded, pad[2];
#if TC_CB_CHAIN_SPEC_EXEC
  EventSpan spec_span;
  uint32_t spec_pinned, spec_registered;
  uint64_t spec_revision, spec_attempt_revision, spec_started, spec_saved, spec_promoted;
  uint8_t spec_attempt[32];
#endif
#if TC_CORE_B_CHAIN && TC_CB_CERTIFIED_ANCHOR
  Result genesis_result, certified_result;
#endif
  // The order roots this validator computed (ORDER job), by node id.
  struct Order { uint8_t node[32], root[32]; uint32_t valid, pad[3]; } order[ORDER_CACHE];
  uint32_t order_next, order_busy, pad2[2];
  // One proposal message held for the vote check (order root not computed yet, or the carried result not
  // computed here yet): taken again by drive (refeed). Its events' span is held while it waits.
  EventSpan hold_span; uint32_t hold_len, hold_source, hold_ready, hold_live; uint64_t hold_view, hold_pad;
  uint8_t hold[65536];
  // (P1, appended) what the hold waits on: the executed and committed positions when it was held.
  uint64_t hold_exec, hold_committed;
  // (P1, appended) the leader's proposal in the making: its events' span (LEADCOPY), their order root (ORDER).
  EventSpan lead_span; uint64_t lead_view; uint32_t lead_count, lead_state, lead_pad[2]; uint8_t lead_root[32];
  // (P1, appended) the leader's timeline of its own nodes: position, its oldest batch's arrival (last frame, ns), state.
  uint64_t tl_pos[16], tl_arr[16]; uint32_t tl_state[16], tl_next, tl_pad[3];
};
__device__ Lane tc_cb[batch::WIRE_IDS];
#if TC_CB_AVAIL_OLDEST
// A bounded history of the oldest unready range. Root and signer mask make a
// missing pledge distinguishable from a range that already reached quorum.
constexpr uint32_t AVAIL_OLDEST_KEEP = 8;
struct alignas(16) AvailOldest {
  uint64_t first, end, first_view, last_view, since_ns, ready_ns, weight, quorum, mask, peak_weight;
  uint8_t root[32];
};
__device__ AvailOldest tc_avail_oldest[batch::WIRE_IDS][AVAIL_OLDEST_KEEP];
__device__ uint64_t tc_avail_oldest_next[batch::WIRE_IDS];
#endif
// Counters (host-read: tc_coreb_read in runtime.cu), per validator.
struct Stats {
  uint64_t proposals, proposed_orders, order_jobs, order_ns, order_mismatch;
  uint64_t gate_held, gate_refeeds, result_ok, result_wait, result_refused, stored, stored_fetched;
  uint64_t exec_jobs, exec_orders, exec_refused, exec_reruns, exec_ns, exec_errors;
  uint64_t rvotes_sent, rvotes_taken, rvotes_bad, rcerts, rcert_ns_sum, arrival_backwards;
  uint64_t decided_ns_sum, executed_ns_sum, certified_ns_sum, timeline_n, pad[2];
};
__device__ Stats tc_cb_stats[batch::WIRE_IDS];

// ---- 5. The proposal body (owner: actor.cuh drive under TC_CORE_B; core_b.cuh) ------------------------------
// A proposal is the existing header + parts (S3): each whole batch as a reference part (kind 66: root, batch id,
// the leader's first arrival number, count), other requests (grants) as records parts. The node fields carry:
//   node.history = order root: RFC 6962 (merkle-node/v2) over body_leaf(u32 length || request) of every event, in
//                  order (a node of one whole batch: that batch's kept root). Independent of how parts are cut.
//   node.state   = result digest of the newest node the leader executed on this chain (section 2).
// Leader: proposes pool positions [0, n), n = min(pool, H), in pool (= arrival) order, once its decided nodes
// are executed and the pool compacted; the events go into the ring by LEADCOPY from the pool, the order root by
// the ORDER job; no execution.
enum Propose : uint32_t { P_NONE, P_QUEUED, P_READY, P_REFUSED };
template<typename A, typename C> __device__ uint32_t propose(A& a, C& command, uint64_t view);  // core_b.cuh
// The ORDER job (kind batch::CBORDER, worker 6): the order root over `count` events of `span`, leaves from the
// ring's leaf cache where held (intake/COPY put them there), else hashed; root into Lane::order.
template<typename A> __device__ __noinline__ void run_order(parallel::GridGroup g);

// ---- 6. The vote check (owner: core_b.cuh; called from accept_message and replica.cuh evaluate) -------------
// accept_message, STORE_PREFIX, before staging:
enum Gate : uint32_t { G_PASS, G_HELD, G_REFUSED };
template<typename A, typename C>
__device__ uint32_t follow_gate(A& a, const C& command, uint32_t source, const uint8_t* bytes, uint32_t length);
// drive: a held message ready to be taken again.
template<typename A> __device__ bool refeed(A& a, uint32_t& source, const uint8_t*& bytes, uint32_t& length);
// evaluate (STORE_PREFIX / LEADER_PROPOSAL) in place of re-execution: true iff the order root this validator
// computed for node.id equals node.history AND (node.state is the digest of a result this validator computed and
// keeps, OR node.view < the validator's view, so no vote can follow). Then store_node stores it without a state.
TC_FN bool vote_check(uint32_t validator, const Node& node, uint64_t view);
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
__device__ HistoryResult store_node(History<R,S,H,B>& tree, const auth::Genesis<R>& genesis, const Node& node,
                                    const auth::Request* events, uint32_t count, uint32_t validator, uint64_t view);
// actor_settle, before prune: the newly committed nodes (oldest first) into the execution queue.
template<typename A> __device__ void enqueue_committed(A& a);

// ---- 7. The result vote and certificate (owner: protocol/core_b_result.cuh + runtime.cu worker 9) -----------
// Message (176 bytes, signed with the hot key under HOT_RECEIPTS; hot_permits admits the domain):
//   DOMAIN(32) || genesis(32) || market u32 || signer u32 || position u64 || node id(32) || state root(32) ||
//   receipt root(32)
// Wire: COMMAND_MESSAGE, payload u32 RVOTE_KIND (68), then position u64, node id, state root, receipt root,
// signature(64); to every validator and the client.
constexpr uint32_t RVOTE_KIND = 68, RVOTE_MESSAGE = 32 + 32 + 4 + 4 + 8 + 32 + 32 + 32, RCERT_KEPT = 128;
static_assert(RVOTE_MESSAGE == 176, "result vote message");
TC_FN void rvote_message(uint8_t* m, const uint8_t genesis[32], uint32_t market, uint32_t signer, const Result& r);
// Signing: one warp beside the turn (as S4's receipts_run), queued at exec_finish; sent once signed.
template<typename A> __device__ void rvote_queue(A& a, const Result& r);
template<typename A> __device__ void rvote_send(A& a);                    // drive: a signed vote not sent yet
// Receiving (accept_message, kind 68): verified (hot key at the result's view = the decided view), counted.
template<typename A> __device__ bool rvote_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
// The certificate: quorum weight of matching votes on (position, node, state root, receipt root).
struct alignas(16) Certificate {
  uint64_t position, weight, first_ns, done_ns;
  uint32_t signers, done, pad[2];
  uint8_t node[32], state_root[32], receipt_root[32];
  uint8_t signatures[4][64];  // N = 4 in the runtime (the prototype's committee)
};
__device__ Certificate tc_cb_certs[batch::WIRE_IDS + 1][RCERT_KEPT];  // per receiver: validators and the client (index batch::WIRE_IDS)
// The kept certificate of `position` at receiver v, or null. Entries are found by their position, not placed at
// position % RCERT_KEPT: node positions of the TEST load are all 8 + 1,024 k (batches of 1,024 after the 8-order
// record), so that index put every node in one entry and a node's certificate was overwritten by the next node's first
// vote (cb-catchup note 4.4).
TC_FN Certificate* cert_find(uint32_t v, uint64_t position) {
  for (uint32_t i = 0; i < RCERT_KEPT; ++i) { auto& k = tc_cb_certs[v][i]; if (k.signers && k.position == position) return &k; }
  return nullptr;
}
#if TC_RVOTE_DEEP
TC_FN Certificate* cert_at(uint32_t v, uint64_t position) { return cert_find(v, position); }
#endif

// ---- 8. The per-batch arrival entry (exists: batch_intake.cuh root_message / tc_batch_signed, S1) ------------
// "batch root R (count, first number N, first slot) arrived here", 176 bytes, domain batch-root/v1, hot key.
// Prototype: signed on the card and logged (tc_batch_signed); not sent to the gateway or to followers.

#if defined(TC_TEST_COREB_BAD_RESULT)
__device__ uint32_t tc_cb_bad_made;
__device__ uint8_t tc_cb_bad_node[32];  // the node id of the wrong-result proposal (its leader stores it unchecked)
#endif
// ==== P1 bodies (lane side) ====================================================================================
TC_FN Lane& lane_of(uint32_t v) { return tc_cb[v & (batch::WIRE_IDS - 1)]; }
TC_FN Stats& stats_of(uint32_t v) { return tc_cb_stats[v & (batch::WIRE_IDS - 1)]; }
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
TC_FN void lead_order_finished(uint32_t v, uint64_t elapsed) {
  auto& stats = stats_of(v);
  ++stats.order_jobs; stats.order_ns += elapsed;
}
#endif
TC_FN uint64_t now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#if TC_CB_AVAIL_OLDEST
TC_FN void observe_oldest_availability(uint32_t v, const batch::Entry& entry, uint64_t first, uint64_t view,
                                        uint64_t weight, uint64_t quorum, uint32_t mask) {
  auto& next = tc_avail_oldest_next[v];
  auto& notes = tc_avail_oldest[v];
  auto* note = next ? &notes[(next - 1) % AVAIL_OLDEST_KEEP] : nullptr;
  const bool current = note && !note->ready_ns && auth::equal(note->root, entry.root, 32);
  if (weight >= quorum) {
    if (current) {
      note->last_view = view; note->weight = weight; note->mask = mask; note->quorum = quorum;
      if (note->peak_weight < weight) note->peak_weight = weight;
      note->ready_ns = now_ns();
    }
    return;
  }
  if (!current) {
    note = &notes[next++ % AVAIL_OLDEST_KEEP];
    *note = {};
    note->first = first; note->end = entry.number_base + entry.admitted;
    note->first_view = view; note->since_ns = now_ns();
    copy32(note->root, entry.root);
  }
  note->last_view = view; note->weight = weight; note->mask = mask; note->quorum = quorum;
  if (note->peak_weight < weight) note->peak_weight = weight;
}
#endif
#if TC_CB_BATCH_LATENCY
#include "core_b_latency.cuh"
#endif
TC_FN void result_digest(const uint8_t genesis[32], uint32_t market, const Result& r, uint8_t out[32]) {
  const uint8_t domain[32] = TC_COREB_RESULT_DOMAIN;
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32);
  hash_u32(h, market); hash_u64(h, r.position);
  sha_update(&h, r.node, 32); sha_update(&h, r.state_root, 32); sha_update(&h, r.receipt_root, 32); sha_final(&h, out);
}
TC_FN const Result* result_find(const Lane& L, const uint8_t digest[32]) {
#if TC_CORE_B_CHAIN && TC_CB_CERTIFIED_ANCHOR
  if (L.genesis_result.valid && equal(L.genesis_result.digest, digest, 32)) return &L.genesis_result;
  if (L.certified_result.valid && equal(L.certified_result.digest, digest, 32)) return &L.certified_result;
#endif
  for (uint32_t i = 0; i < RESULTS; ++i) if (L.results[i].valid && equal(L.results[i].digest, digest, 32)) return &L.results[i];
  return nullptr;
}
TC_FN const Result* result_newest(const Lane& L) {
  if (!L.results_next) return nullptr;
  const Result& r = L.results[(L.results_next - 1) % RESULTS];
  return r.valid ? &r : nullptr;
}
// A result into the ring (exec_finish; the genesis result at seed).
TC_FN void result_put(Lane& L, const Result& r) { L.results[L.results_next++ % RESULTS] = r; }
#if TC_CORE_B_CHAIN
// Chained (docs/consensus.md): the nodes this leader proposed, with the newest arrival number each
// named (its pool is in arrival order and each node takes a prefix of what remains), so the next proposal can start
// past every one still in flight on its chain, or decided and its requests not yet compacted out of the pool (the
// decided mark, set at enqueue_committed). Sized above what can be in flight plus decided-not-compacted (EXEC_QUEUE).
// Device globals (no layout changes).
constexpr uint32_t CBC_OWN = 64;
struct CbcOwn { uint8_t node[32]; uint64_t lo[CBC_RUNS], hi[CBC_RUNS]; uint32_t nr, valid, decided, pad; };
// The leader's next node's arrival ranges (its runs: hotstuff.cuh tc_cbc_runs), for its own-node entry.
__device__ uint32_t tc_cbc_lead_nr[batch::WIRE_IDS];
__device__ uint64_t tc_cbc_lead_lo[batch::WIRE_IDS][CBC_RUNS], tc_cbc_lead_hi[batch::WIRE_IDS][CBC_RUNS];
__device__ CbcOwn tc_cbc_own[batch::WIRE_IDS][CBC_OWN];
__device__ uint32_t tc_cbc_own_next[batch::WIRE_IDS], tc_cbc_hold_result[batch::WIRE_IDS];
#if TC_CB_PREPARE_AHEAD
__device__ uint8_t tc_cbc_payload_parent[batch::WIRE_IDS][32];
__device__ uint64_t tc_cbc_payload_last[batch::WIRE_IDS][CBC_RUNS];
#endif
// The pool's compaction: the executed position it has removed the requests of (propose sees it when no compaction is
// pending or running), and the newest position of another leader's decided node with events (its requests leave the
// pool only by compaction: until then this leader proposes empty nodes).
__device__ uint64_t tc_cbc_compacted[batch::WIRE_IDS], tc_cbc_foreign_pos[batch::WIRE_IDS];
#if TC_CB_FOREIGN_RANGES
constexpr uint32_t CBC_FOREIGN = 64;
struct CbcForeign { CbcOwn ranges; uint64_t position; };
__device__ CbcForeign tc_cbc_foreign[batch::WIRE_IDS][CBC_FOREIGN];
__device__ uint32_t tc_cbc_foreign_next[batch::WIRE_IDS];
TC_FN CbcForeign* foreign_find(uint32_t v, const uint8_t node[32]) {
  for (auto& entry : tc_cbc_foreign[v])
    if (entry.ranges.valid && equal(entry.ranges.node, node, 32)) return &entry;
  return nullptr;
}
template<typename A> TC_FN uint32_t arrival_lower_bound(const A& a, uint32_t lo, uint64_t number) {
  uint32_t hi = a.request_count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (a.arrivals.held[mid].number < number) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
// All original local arrivals must still be present. Since the admission
// numbers are strictly increasing, matching both endpoints at this distance
// proves every original request is present, with no intervening readmission.
template<typename A> TC_FN bool foreign_in_pool(const A& a, const CbcOwn& ranges) {
  for (uint32_t r = 0; r < ranges.nr; ++r) {
    const uint32_t lo = arrival_lower_bound(a, 0, ranges.lo[r]);
    const uint64_t delta = ranges.hi[r] - ranges.lo[r];
    if (lo == a.request_count || delta >= a.request_count - lo ||
        a.arrivals.held[lo].number != ranges.lo[r] ||
        a.arrivals.held[lo + delta].number != ranges.hi[r]) return false;
  }
  return true;
}
#endif
TC_FN CbcOwn* own_find(uint32_t v, const uint8_t node[32]) {
  for (uint32_t i = 0; i < CBC_OWN; ++i) { auto& o = tc_cbc_own[v][i]; if (o.valid && equal(o.node, node, 32)) return &o; }
  return nullptr;
}
// A compaction (SETTLE) of this validator queued or running: it rewrites the pool.
template<typename A> TC_FN bool settle_out(const A& a) {
  const auto& j = batch::tc_batch;
  return j.owner == &a && j.kind == batch::SETTLE && j.phase != batch::EMPTY;
}
#endif
TC_FN const uint8_t* order_find(const Lane& L, const uint8_t node[32]) {
  for (uint32_t i = 0; i < ORDER_CACHE; ++i) if (L.order[i].valid && equal(L.order[i].node, node, 32)) return L.order[i].root;
  return nullptr;
}
TC_FN void order_put(Lane& L, const uint8_t node[32], const uint8_t root[32]) {
  auto& o = L.order[L.order_next++ % ORDER_CACHE]; copy32(o.node, node); copy32(o.root, root); o.valid = 1;
}
TC_FN bool result_diverged(uint32_t v);  // core_b_result.cuh (P3): a result vote disagreed with this validator's own
TC_FN bool vote_check(uint32_t validator, const Node& node, uint64_t view) {
  const Lane& L = lane_of(validator);
  if (node.view >= view && result_diverged(validator)) return false;  // results diverged: no new votes (stopped)
  const uint8_t* root = order_find(L, node.id);
  if (!root || !equal(root, node.history, 32)) return false;
  return node.view < view || result_find(L, node.state) != nullptr;
}
// Stored without a state (in place of admit's re-execution): the history checks, then the order root and the
// result digest this validator computed itself (vote_check).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
__device__ HistoryResult store_node(History<R,S,H,B>& tree, const auth::Genesis<R>& genesis, const Node& node,
                                    const auth::Request* events, uint32_t count, uint32_t validator, uint64_t view) {
  uint32_t parent = B; auto status = check_history(tree, genesis, node, count, parent);
  if (status != STORED) return status;
#if defined(TC_TEST_COREB_BAD_RESULT)
  // TEST ONLY: the Byzantine leader stores its own wrong-result proposal (it checks nothing of its own); followers must not.
  const bool own_bad = validator == 0 && equal(node.id, tc_cb_bad_node, 32);
  if (!own_bad && !vote_check(validator, node, view)) { ++stats_of(validator).result_refused; return INVALID_HISTORY; }
#else
  if (!vote_check(validator, node, view)) { ++stats_of(validator).result_refused; return INVALID_HISTORY; }
#endif
  auto& e = tree.entries[tree.count];
  if (!events_store(e.events, events, count)) return HISTORY_FULL;
  e.execution.session_count = 0; e.execution.receipt_count = 0;  // no state on this path: nothing reads one here
  e.event_count = count; e.node = node; e.first = 0; ++tree.count;
  ++stats_of(validator).stored;
  return STORED;
}
// The decided state D and the genesis result, once (the genesis entry still in the tree).
template<typename A> __device__ void seed(A& a) {
  auto& L = lane_of(a.link.identity);
  if (L.seeded) return;
  const auto& tree = a.replica.history;
  const uint32_t g = find(tree, tree.genesis.id);
  if (g >= A::BRANCHES_) return;
  a.stream_candidate = tree.entries[g].execution;
  Result r{}; r.position = tree.genesis.position; r.executed = tree.entries[g].execution.market.executed;
  copy32(r.node, tree.genesis.id); copy32(r.state_root, tree.genesis.state); proposal::empty_root(r.receipt_root);
  result_digest(a.genesis.id, tree.genesis.market, r, r.digest); r.valid = 1;
#if TC_CORE_B_CHAIN && TC_CB_CERTIFIED_ANCHOR
  L.genesis_result = L.certified_result = r;
#endif
  L.results_next = 0; for (uint32_t i = 0; i < RESULTS; ++i) L.results[i].valid = 0;
  result_put(L, r);
  L.q_head = L.q_tail = L.exec_busy = 0; L.queued_position = L.executed_position = r.position;
  L.seeded = 1;
}
// actor_init (batch::cleared): nothing seeded, held, queued or cached.
template<typename A> __device__ void lane_cleared(A& a) {
  auto& L = lane_of(a.link.identity);
#if TC_CB_DATA_PREVIEW
  if (a.link.identity < batch::WIRE_IDS) batch::tc_data_preview[a.link.identity] = {};
#endif
  L.seeded = 0; L.q_head = L.q_tail = L.q_live = L.exec_busy = 0; L.results_next = 0; L.order_next = L.order_busy = 0;
#if TC_CB_CHAIN_SPEC_EXEC
  L.spec_pinned = 0; ++L.spec_revision;
  L.spec_started = L.spec_saved = L.spec_promoted = 0;
#endif
#if TC_CORE_B_CHAIN && TC_CB_CERTIFIED_ANCHOR
  L.genesis_result.valid = L.certified_result.valid = 0;
#endif
  for (uint32_t i = 0; i < ORDER_CACHE; ++i) L.order[i].valid = 0;
  for (uint32_t i = 0; i < EXEC_QUEUE; ++i) { L.queue[i].events.count = 0; L.queue[i].events.at = nullptr; }
  L.hold_len = L.hold_ready = L.hold_live = 0; L.lead_state = 0; L.tl_next = 0;
  for (uint32_t t = 0; t < 16; ++t) L.tl_state[t] = 0;
#if TC_CORE_B_CHAIN
  { const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
    for (uint32_t i = 0; i < CBC_OWN; ++i) tc_cbc_own[v][i].valid = 0;
    tc_cbc_own_next[v] = tc_cbc_hold_result[v] = 0; tc_cbc_nruns[v] = tc_cbc_lead_nr[v] = 0; tc_cbc_learned[v & 7] = 0;
    tc_cbc_compacted[v] = tc_cbc_foreign_pos[v] = 0;
#if TC_CB_FOREIGN_RANGES
    tc_cbc_foreign_next[v] = 0;
    for (auto& entry : tc_cbc_foreign[v]) entry.ranges.valid = 0;
#endif
  }
#endif
}
template<typename A> __device__ uint64_t committed_position(const A& a) {
  const auto& r = a.replica; const uint32_t c = find(r.history, r.stable.safety.committed);
  return c < A::BRANCHES_ ? r.history.entries[c].node.position : 0;
}
// actor_settle, before prune: every newly committed node, oldest first, into the execution queue.
template<typename A> __device__ void enqueue_committed(A& a) {
  seed(a);
  auto& L = lane_of(a.link.identity); const auto& tree = a.replica.history;
  uint32_t path[A::BRANCHES_], n = 0;
  uint32_t at = find(tree, a.replica.stable.safety.committed);
  while (at < A::BRANCHES_ && n < A::BRANCHES_ && tree.entries[at].node.position > L.queued_position) {
    path[n++] = at;
    if (!tree.entries[at].node.view) break;
    at = find(tree, tree.entries[at].node.parent);
  }
  for (uint32_t k = n; k-- > 0;) {
    const auto& e = tree.entries[path[k]];
    if (L.q_tail - L.q_head >= EXEC_QUEUE) { ++stats_of(a.link.identity).exec_errors; a.error = ACTOR_STATE; return; }
#if TC_CORE_B_CHAIN
    // Chained: this validator's own node is marked decided (its requests stay excluded until compacted out); another
    // leader's with events raises the position below which the pool must be compacted before this one proposes.
    { const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
      if (CbcOwn* o = own_find(v, e.node.id)) o->decided = 1;
#if TC_CB_FOREIGN_RANGES
      else if (CbcForeign* f = foreign_find(v, e.node.id)) {
        f->ranges.decided = 1;
        f->position = e.node.position;
      }
#endif
      else if (e.event_count && e.node.position > tc_cbc_foreign_pos[v]) tc_cbc_foreign_pos[v] = e.node.position; }
    // An empty node (it finishes a three-chain) changes nothing: no execution, no result, no result vote.
    if (!e.event_count) continue;
#endif
    auto& q = L.queue[L.q_tail % EXEC_QUEUE];
    q.node = e.node; events_share(q.events, e.events); q.count = e.event_count; ++L.q_tail;
    L.queued_position = e.node.position;
#if TC_CB_BATCH_LATENCY
    latency_mark(a.link.identity, e.node.position, e.node.id, LAT_DECIDED, now_ns());
#endif
    for (uint32_t t = 0; t < 16; ++t) if (L.tl_state[t] == 1 && L.tl_pos[t] == e.node.position) {
      const uint64_t ns = now_ns(); stats_of(a.link.identity).decided_ns_sum += ns > L.tl_arr[t] ? ns - L.tl_arr[t] : 0; L.tl_state[t] = 2; }
  }
  L.q_live = L.q_tail - L.q_head;
}
// ---- the held proposal ----------------------------------------------------------------------------------------
template<typename A, typename C> __device__ void hold(A& a, const C& command, uint32_t source, const uint8_t* bytes,
                                                      uint32_t length, bool ready) {
  auto& L = lane_of(a.link.identity);
  if (length > sizeof(L.hold)) return;
  for (uint32_t i = 0; i < length; ++i) L.hold[i] = bytes[i];
  L.hold_len = length; L.hold_source = source; L.hold_ready = ready ? 1 : 0; L.hold_view = command.node.view;
  L.hold_span = command.events; L.hold_live = 1;
  L.hold_exec = L.executed_position; L.hold_committed = committed_position(a);
  ++stats_of(a.link.identity).gate_held;
}
template<typename A> __device__ bool refeed(A& a, uint32_t& source, const uint8_t*& bytes, uint32_t& length) {
  auto& L = lane_of(a.link.identity);
  if (!L.hold_len || L.order_busy) return false;
#if TC_CORE_B_CHAIN
  // Chained: a certificate or decision to learn goes first (drive stages it further down; a refeed returns from
  // drive, and a proposal held again at every refeed kept a lagging validator from ever learning: TEST wrong-result
  // run, validator 0 at 1,032 for good).
  if (a.learned_prepare.count && a.learned_prepare.statement.view > tc_cbc_learned[a.link.identity & 7]) return false;
  if (a.learned_commit.count && a.decision_prepare.count &&
      a.decision_prepare.statement.view == a.learned_commit.statement.view + CBC_DEPTH &&
      a.learned_commit.statement.view > a.replica.stable.safety.decided.statement.view) return false;
#endif
  if (!L.hold_ready && L.hold_exec == L.executed_position && L.hold_committed == committed_position(a)) return false;
  source = L.hold_source; bytes = L.hold; length = L.hold_len; L.hold_len = 0; L.hold_ready = 0; L.hold_live = 0;
  ++stats_of(a.link.identity).gate_refeeds;
  return true;
}
// ---- the ORDER job ----------------------------------------------------------------------------------------------
template<typename A> __device__ bool order_queue(A& a, const EventSpan& span, uint32_t count, const uint8_t* node, bool lead) {
  auto& j = batch::tc_batch; auto& L = lane_of(a.link.identity);
  if (j.phase != batch::EMPTY || count > batch::MAX || (count && !span.live())) return false;
  j.cb_span = span; j.count = count; j.cb_lead = lead ? 1 : 0;
  if (node) copy32(j.cb_node, node); else for (auto& b : j.cb_node) b = 0;
#if TC_JOBS_SLOTS
  j.kind = batch::CBORDER; j.owner = &a; j.identity = a.link.identity; j.wire = nullptr; j.beside = batch::beside_now(batch::CBORDER); batch::post(j);
#else
  j.kind = batch::CBORDER; j.owner = &a; j.identity = a.link.identity; j.wire = nullptr; j.phase = batch::QUEUED;
#endif
  L.order_busy = 1; ++stats_of(a.link.identity).order_jobs;
  return true;
}
template<typename A> __device__ __noinline__ void run_order(parallel::GridGroup g) {
  auto& j = batch::tc_batch; const uint32_t R0 = g.rank(), G = g.size(), n = j.count;
  if (!R0) j.t[0] = batch::clock_now();
  for (uint32_t i = R0; i < n; i += G) {
    if (const uint8_t* kept = leaf_get(j.cb_span, i)) proposal::copy(j.kept_leaf[i], kept, 32);
    else { request_leaf(j.cb_span.at[i], j.id[i], j.kept_leaf[i]); leaf_put(j.cb_span, i, j.kept_leaf[i]); }
  }
  g.sync();
  batch::wire_tree(j.kept_leaf, n, j.wire_a, j.wire_b, j.wire_root, R0, G, g);
#if TC_JOBS_BESIDE
  if (!R0) { j.t[1] = batch::clock_now(); if (!j.beside) j.phase = batch::READY; }  // beside: its kernel releases READY
#else
  if (!R0) { j.t[1] = batch::clock_now(); j.phase = batch::READY; }
#endif
  g.sync();
}
template<typename A> __device__ void order_finish(A& a) {
  auto& j = batch::tc_batch; auto& L = lane_of(a.link.identity); auto& st = stats_of(a.link.identity);
  j.phase = batch::EMPTY; L.order_busy = 0; st.order_ns += j.t[1] - j.t[0];
  if (j.cb_lead) { if (L.lead_state == 1) { copy32(L.lead_root, j.wire_root); L.lead_state = 2; } }
  else { order_put(L, j.cb_node, j.wire_root); if (L.hold_len) L.hold_ready = 1; }
}
TC_FN void order_abandon(uint32_t v) {
  auto& L = lane_of(v); L.order_busy = 0;
  if (L.lead_state == 1) L.lead_state = 0;
  if (L.hold_len) L.hold_ready = 1;
}
// ---- the vote check at accept_message -----------------------------------------------------------------------------
template<typename A, typename C>
__device__ uint32_t follow_gate(A& a, const C& command, uint32_t source, const uint8_t* bytes, uint32_t length) {
  seed(a);
  auto& L = lane_of(a.link.identity); auto& st = stats_of(a.link.identity);
  const Node& node = command.node; const auto& r = a.replica; const uint64_t view = r.stable.safety.view;
#if TC_CORE_B_CHAIN
  // Chained (note 5.1): the proposal's justify is learned first (drive stages it): it may decide the node whose
  // result this proposal carries. Kept when above what is learned, after its check.
  if (command.proof.count && command.proof.statement.view > tc_cbc_learned[a.link.identity & 7]) (void)cbc_accept(a, command, 0);
#endif
#ifdef TC_ROUND_TIMING
  ::tc::trace::log(::tc::trace::GATE, a.link.identity, 99, 0, node.view);  // entry (sub 99); held/pass below as before
#endif
  const uint8_t* root = order_find(L, node.id);
  if (!root) {
    const bool queued = !L.order_busy && order_queue(a, command.events, command.count, node.id, false);
    hold(a, command, source, bytes, length, !queued && !L.order_busy);
    return G_HELD;
  }
  if (!equal(root, node.history, 32)) { ++st.order_mismatch; return G_REFUSED; }
#if TC_CORE_B_CHAIN
  if (node.view < view) {  // history: no vote can follow (a proposal held for its result is let go here: counted)
    if (tc_cbc_hold_result[a.link.identity & (batch::WIRE_IDS - 1)]) {
      tc_cbc_hold_result[a.link.identity & (batch::WIRE_IDS - 1)] = 0; atomicAdd(&tc_cbc_count[a.link.identity & 7][5], 1ull); }
    return G_PASS;
  }
  if (result_find(L, node.state)) { ++st.result_ok; tc_cbc_hold_result[a.link.identity & (batch::WIRE_IDS - 1)] = 0; return G_PASS; }
  // Chained (note 5.1): never refused early: held while its view lasts, taken again after each execution and decision
  // here; let go (counted, never voted for) when the view ends.
  ++st.result_wait; tc_cbc_hold_result[a.link.identity & (batch::WIRE_IDS - 1)] = 1;
  hold(a, command, source, bytes, length, false); return G_HELD;
#else
  if (node.view < view) return G_PASS;  // history: no vote can follow
  if (result_find(L, node.state)) { ++st.result_ok; return G_PASS; }
#endif
  const uint32_t p = find(r.history, node.parent);
  const uint64_t parent_position = p < A::BRANCHES_ ? r.history.entries[p].node.position : UINT64_MAX;
  if (L.q_head != L.q_tail || L.exec_busy || committed_position(a) < parent_position) {
    ++st.result_wait; hold(a, command, source, bytes, length, false); return G_HELD;
  }
  ++st.result_refused;  // a result this validator has computed none like: never voted for
  return G_REFUSED;
}
#if TC_CORE_B_CHAIN && TC_CB_TEST_QUANTUM
__device__ uint32_t tc_order_quantum;
#endif
// ---- the leader's proposal ------------------------------------------------------------------------------------------
// Pool positions [0, n), n = min(pool, H): their events into the ring (LEADCOPY, the arrival numbers with them),
// their order root (ORDER), then the node. Only once every decided node is executed (the pool compacted after it).
#if defined(TC_ROUND_TIMING) && TC_CORE_B_CHAIN
__device__ uint64_t tc_cbc_pw_last[8];  // (view << 8) | code: logged once a view per outcome change
#define TC_CBC_PW(code) do { const uint64_t k_ = (view << 8) | (code); if (tc_cbc_pw_last[a.link.identity & 7] != k_) { \
  tc_cbc_pw_last[a.link.identity & 7] = k_; ::tc::trace::log(::tc::trace::PROPOSE, a.link.identity, (code), 0, view); } } while (0)
#else
#define TC_CBC_PW(code) do {} while (0)
#endif
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD
template<typename A> TC_FN void lead_retire(A& a, uint64_t view) {
  auto& L = lane_of(a.link.identity);
  auto& W = batch::tc_wire_lane[a.link.identity & (batch::WIRE_IDS - 1)];
  if (W.lc_state == 2 && W.lc_view < view) W.lc_state = 0;
  if (L.lead_state == 2 && L.lead_view < view) L.lead_state = 0;
}
#endif
template<typename A, typename C> __device__ uint32_t propose(A& a, C& command, uint64_t view, const Node& parent,
                                                            bool prepare_only) {
  seed(a);
  const uint32_t v = a.link.identity; auto& L = lane_of(v); auto& W = batch::tc_wire_lane[v];
#if TC_CORE_B_CHAIN
  constexpr uint32_t capacity = sizeof(a.tentative_events) / sizeof(a.tentative_events[0]);
#if TC_CB_TEST_QUANTUM
  const uint32_t H_ = tc_order_quantum && tc_order_quantum < capacity ? tc_order_quantum : capacity;
#else
  const uint32_t H_ = capacity;
#endif
  // Chained (note 2.6): no wait for execution or compaction. The proposal starts past what this leader's own nodes on
  // the chain (parent back to its newest executed node) named, by arrival number; another leader's node with events
  // still unexecuted there makes it an empty node (exclusion by batch root not built: counted). Empty nodes only
  // while events above the committed node remain (B5), so the last ones get their three-chain.
  // Waits only while a compaction (SETTLE) of its own is queued or running: it rewrites the pool. Not for execution,
  // a pending compaction, or other jobs beside the lease (an intake appends past the lane's count; CBEXEC writes the
  // decided state, which this does not read). Checked by the model's exclusion rule (tests/cb_chain_model.py, S8, L1).
  if (settle_out(a)) { TC_CBC_PW(1); return P_NONE; }
  const uint32_t v8 = v & (batch::WIRE_IDS - 1);
  if (!batch::note_of(a).pending) tc_cbc_compacted[v8] = L.executed_position;
  bool foreign = tc_cbc_foreign_pos[v8] > tc_cbc_compacted[v8];
  // The own nodes whose arrival ranges are excluded: on the undecided chain (parent back to committed), or decided.
#if TC_CB_FOREIGN_RANGES
  uint8_t qual[CBC_OWN + CBC_FOREIGN];
#else
  uint8_t qual[CBC_OWN];
#endif
  uint32_t nq = 0;
  { const auto& tree = a.replica.history; uint32_t at = find(tree, parent.id);
    const uint8_t* committed = a.replica.stable.safety.committed;
    for (uint32_t k = 0; at < A::BRANCHES_ && k < A::BRANCHES_; ++k) {
      const auto& e = tree.entries[at];
      if (!e.node.view || equal(e.node.id, committed, 32)) break;
      if (e.event_count) {
        if (const CbcOwn* o = own_find(v8, e.node.id)) { if (!o->decided) qual[nq++] = uint8_t(o - tc_cbc_own[v8]); }
#if TC_CB_FOREIGN_RANGES
        else if (const CbcForeign* f = foreign_find(v8, e.node.id)) {
          if (!f->ranges.decided) {
            if (foreign_in_pool(a, f->ranges)) qual[nq++] = uint8_t(CBC_OWN + (f - tc_cbc_foreign[v8]));
            else foreign = true;
          }
        }
#endif
        else foreign = true;
      }
      at = find(tree, e.node.parent);
    }
    for (uint32_t i = 0; i < CBC_OWN && nq < sizeof(qual); ++i)
      if (tc_cbc_own[v8][i].valid && tc_cbc_own[v8][i].decided) qual[nq++] = uint8_t(i);
#if TC_CB_FOREIGN_RANGES
    for (uint32_t i = 0; i < CBC_FOREIGN; ++i) {
      const auto& f = tc_cbc_foreign[v8][i];
      if (!f.ranges.valid || !f.ranges.decided || f.position <= tc_cbc_compacted[v8]) continue;
      if (!foreign_in_pool(a, f.ranges)) { foreign = true; break; }
      qual[nq++] = uint8_t(CBC_OWN + i);
    }
#endif
  }
  // A copy made (or being made) for this view whose runs still start where they did keeps them: batches arriving
  // meanwhile go to the next node, not into a new copy and order root (each a grid job behind the others).
  bool keep = (L.lead_state && L.lead_view == view) || (!L.lead_state && W.lc_state && W.lc_view == view);
#if TC_CB_PREPARE_AHEAD
  keep = keep && equal(tc_cbc_payload_parent[v8], parent.id, 32);
#endif
#if TC_CB_FOREIGN_RANGES
  keep = keep && !foreign;
#endif
  for (uint32_t r = 0; keep && r < tc_cbc_nruns[v8]; ++r) {
    const auto& R = tc_cbc_runs[v8][r];
    keep = R.src + R.count <= a.request_count && a.arrivals.held[R.src].number == R.lo;
#if TC_CB_PREPARE_AHEAD
    keep = keep && a.arrivals.held[R.src + R.count - 1].number == tc_cbc_payload_last[v8][r];
#endif
  }
  if (!keep && W.lc_state == 1) { TC_CBC_PW(2); return P_NONE; }  // a copy of other runs still in flight: it reads tc_cbc_runs
  uint32_t n = 0;
  if (keep) { for (uint32_t r = 0; r < tc_cbc_nruns[v8]; ++r) n += tc_cbc_runs[v8][r].count; }
  else if (!foreign) {
    // In pool order, up to H in at most CBC_RUNS runs of pool positions: passing over the arrival ranges of the
    // nodes above and checking signed availability. The oldest guard stops at
    // an unavailable batch because a younger range can expire its session nonces.
    uint32_t i = 0, nr = 0;
    while (i < a.request_count && n < H_) {
      const uint64_t num = a.arrivals.held[i].number;
      uint64_t ex_hi = 0; bool ex = false;
#if TC_CB_FOREIGN_RANGES
      uint64_t next_excluded = UINT64_MAX;
#endif
      for (uint32_t q = 0; q < nq && !ex; ++q) {
#if TC_CB_FOREIGN_RANGES
        const auto& o = qual[q] < CBC_OWN ? tc_cbc_own[v8][qual[q]] : tc_cbc_foreign[v8][qual[q] - CBC_OWN].ranges;
#else
        const auto& o = tc_cbc_own[v8][qual[q]];
#endif
        for (uint32_t r = 0; r < o.nr; ++r) {
          if (num >= o.lo[r] && num <= o.hi[r]) { ex = true; ex_hi = o.hi[r]; break; }
#if TC_CB_FOREIGN_RANGES
          if (num < o.lo[r] && o.lo[r] < next_excluded) next_excluded = o.lo[r];
#endif
        }
      }
      if (ex) {
#if TC_CB_FOREIGN_RANGES
        i = arrival_lower_bound(a, i + 1, ex_hi + 1);
#else
        while (i < a.request_count && a.arrivals.held[i].number <= ex_hi) ++i;
#endif
        continue;
      }
      uint64_t end = num + 1; bool held_back = false;
      for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
        const auto& E = batch::tc_wire[v8][k];
        if (E.state == batch::W_HELD && E.kind == batch::BODY_CLIENT && num >= E.number_base && num < E.number_base + E.admitted) {
          end = E.number_base + E.admitted;
#if TC_CORE_B_AVAIL
          const auto* tally = batch::avail_find(v8, E.root);
          const uint64_t weight = tally ? tally->weight : 0;
#if TC_CB_AVAIL_OLDEST
          observe_oldest_availability(v8, E, num, view, weight, a.committee.quorum, tally ? tally->mask : 0);
#endif
          if (weight < a.committee.quorum) { ++batch::tc_avail_count[v8][6]; held_back = true;
#ifdef TC_ROUND_TIMING
            ::tc::trace::log(::tc::trace::AVAIL, v, 7, auth::read32(E.root), weight);
#endif
          }
#endif
          break;
        }
      }
#if TC_CB_AVAIL_OLDEST
      if (held_back) break;
#else
      if (held_back) {
#if TC_CB_FOREIGN_RANGES
        i = arrival_lower_bound(a, i + 1, end);
#else
        while (i < a.request_count && a.arrivals.held[i].number < end) ++i;
#endif
        continue;
      }
#endif
      const uint32_t start = i;
#if TC_CB_FOREIGN_RANGES
      if (next_excluded < end) end = next_excluded;
      i = arrival_lower_bound(a, i + 1, end);
      if (i - start > H_ - n) i = start + H_ - n;
#else
      while (i < a.request_count && a.arrivals.held[i].number < end && n + (i - start) < H_) ++i;
#endif
      if (nr && tc_cbc_runs[v8][nr - 1].src + tc_cbc_runs[v8][nr - 1].count == start) tc_cbc_runs[v8][nr - 1].count += i - start;
      else if (nr < CBC_RUNS) { tc_cbc_runs[v8][nr].src = start; tc_cbc_runs[v8][nr].count = i - start; tc_cbc_runs[v8][nr].lo = num; ++nr; }
      else { i = start; break; }
      n += i - start;
    }
    tc_cbc_nruns[v8] = nr;
  } else tc_cbc_nruns[v8] = 0;
  if (foreign && a.request_count) atomicAdd(&tc_cbc_count[v & 7][7], 1ull);
  if (prepare_only && !n) return P_NONE;
  if (!n && !events_above(a.replica.history, a.replica.stable.safety, parent.id)) { TC_CBC_PW(3); return P_NONE; }
  if (!keep) { L.lead_state = 0; W.lc_state = 0; }
  if (L.lead_state && (L.lead_view != view || L.lead_count != n || (n && !L.lead_span.live()))) L.lead_state = 0;
  if (!L.lead_state && !n) {  // an empty node: nothing to copy; its order root is the empty tree's (as the ORDER job's)
    L.lead_span = command.events; L.lead_view = view; L.lead_count = 0; tc_cbc_nruns[v8] = 0;
    proposal::empty_root(L.lead_root); L.lead_state = 2;
  }
  if (!L.lead_state) {  // the events, copied on the grid
    if (W.lc_state == 2 && W.lc_view == view && W.lc_count == n && W.lc_span.live() && keep) {
      W.lc_state = 0; L.lead_span = W.lc_span; L.lead_view = view; L.lead_count = n; L.lead_state = 1;
#if TC_CB_LEAD_FUSE
      if (n <= batch::MAX) { copy32(L.lead_root, W.lc_root); L.lead_state = 2; }
#endif
    } else {
      if (batch::tc_batch.phase != batch::EMPTY) { TC_CBC_PW(4); return P_NONE; }
      if (!events_fresh(command.events, n)) { TC_CBC_PW(10); return P_REFUSED; }
#if TC_CB_PREPARE_AHEAD
      copy32(tc_cbc_payload_parent[v8], parent.id);
      for (uint32_t r = 0; r < tc_cbc_nruns[v8]; ++r) {
        const auto& run = tc_cbc_runs[v8][r];
        tc_cbc_payload_last[v8][r] = a.arrivals.held[run.src + run.count - 1].number;
      }
#endif
      W.lc_span = command.events; W.lc_view = view; W.lc_count = n; W.lc_state = 1;
      auto& j = batch::tc_batch;
      j.wire_src_req = a.requests; j.wire_dst_req = W.lc_span.at; j.count = n; j.cb_lead = 1; j.cb_span = W.lc_span;  // runs: tc_cbc_runs
#else
  if (L.q_head != L.q_tail || L.exec_busy) { TC_WHY(v, 1, 1); return P_NONE; }
#if TC_JOBS_SLOTS
  // Section 9: the pool is the compaction's while this validator's SETTLE is out (its answer not taken).
  { const auto& j = batch::tc_batch; if (j.owner == &a && j.kind == batch::SETTLE && batch::acquire_word(j.phase) != batch::EMPTY) { TC_WHY(v, 1, 2); return P_NONE; } }
#endif
  const uint32_t H_ = sizeof(a.tentative_events) / sizeof(a.tentative_events[0]);
#if TC_CORE_B_AVAIL
  // Unchained with availability promises (chained note section 15): every decided node is executed and its requests
  // compacted away, so the pool holds only unproposed requests; taken in pool order up to H in at most CBC_RUNS runs,
  // passing over a batch for which this validator does not hold promises of quorum weight (its own counted at its
  // intake), as the chained propose does. A request outside a batch (a grant) needs none. LEADCOPY gathers the runs.
  const uint32_t v8 = v & (batch::WIRE_IDS - 1);
  CbcRun runs[CBC_RUNS]; uint32_t nr = 0, n = 0;
  for (uint32_t i = 0; i < a.request_count && n < H_;) {
    const uint64_t num = a.arrivals.held[i].number;
    uint64_t end = num + 1; bool held_back = false;
    for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
      const auto& E = batch::tc_wire[v8][k];
      if (E.state == batch::W_HELD && E.kind == batch::BODY_CLIENT && num >= E.number_base && num < E.number_base + E.admitted) {
        end = E.number_base + E.admitted;
        if (batch::avail_weight(v8, E.root) < a.committee.quorum) { ++batch::tc_avail_count[v8][6]; held_back = true;
#ifdef TC_ROUND_TIMING
          ::tc::trace::log(::tc::trace::AVAIL, v, 7, auth::read32(E.root), batch::avail_weight(v8, E.root));
#endif
        }
        break;
      }
    }
    if (held_back) { while (i < a.request_count && a.arrivals.held[i].number < end) ++i; continue; }
    const uint32_t start = i;
    while (i < a.request_count && a.arrivals.held[i].number < end && n + (i - start) < H_) ++i;
    if (nr && runs[nr - 1].src + runs[nr - 1].count == start) runs[nr - 1].count += i - start;
    else if (nr < CBC_RUNS) { runs[nr].src = start; runs[nr].count = i - start; runs[nr].lo = num; ++nr; }
    else break;
    n += i - start;
  }
  { bool same = nr == tc_cbc_nruns[v8];
    for (uint32_t r = 0; same && r < nr; ++r) same = runs[r].src == tc_cbc_runs[v8][r].src && runs[r].count == tc_cbc_runs[v8][r].count && runs[r].lo == tc_cbc_runs[v8][r].lo;
    if (!same) {  // other runs than the copy made or in flight: a copy in flight reads tc_cbc_runs, so wait for it
      if (W.lc_state == 1) return P_NONE;
      L.lead_state = 0; W.lc_state = 0;
      for (uint32_t r = 0; r < nr; ++r) tc_cbc_runs[v8][r] = runs[r];
      tc_cbc_nruns[v8] = nr;
    } }
#else
  const uint32_t n = a.request_count < H_ ? a.request_count : H_;
#endif
  if (!n) { TC_WHY(v, 1, 3); return P_NONE; }
  if (L.lead_state && (L.lead_view != view || L.lead_count != n || !L.lead_span.live())) L.lead_state = 0;
  if (!L.lead_state) {  // the events, copied on the grid
    if (W.lc_state == 2 && W.lc_view == view && W.lc_count == n && W.lc_span.live()) {
      W.lc_state = 0; L.lead_span = W.lc_span; L.lead_view = view; L.lead_count = n; L.lead_state = 1;
    } else {
      if (batch::tc_batch.phase != batch::EMPTY) { TC_WHY(v, 1, 4); return P_NONE; }
      if (!events_fresh(command.events, n)) { TC_WHY(v, 1, 5); return P_REFUSED; }
      W.lc_span = command.events; W.lc_view = view; W.lc_count = n; W.lc_state = 1;
      auto& j = batch::tc_batch;
      j.wire_src_req = a.requests; j.wire_dst_req = W.lc_span.at; j.count = n; j.cb_lead = 1; j.cb_span = W.lc_span;
#endif
      batch::wire_job(a, batch::LEADCOPY); j.wire = nullptr; TC_POST(j);
      TC_CBC_PW(prepare_only ? 28 : 7); TC_WHY(v, 1, 8); return P_QUEUED;
    }
  }
  if (L.lead_state == 1) {  // the order root
    if (L.order_busy || !order_queue(a, L.lead_span, n, nullptr, true)) { TC_CBC_PW(5); TC_WHY(v, 1, 6); return P_NONE; }
    TC_CBC_PW(8); TC_WHY(v, 1, 9); return P_QUEUED;
  }
  if (prepare_only) return P_NONE;
#if TC_CORE_B_CHAIN && TC_CB_CERTIFIED_ANCHOR
  // Extend the order chain using an already certified execution result. The next payload
  // does not wait for a newer result to be produced, and voters still check their own result.
  const Result* carried = L.certified_result.valid ? &L.certified_result : nullptr;
#else
  const Result* carried = result_newest(L);
#endif
  if (!carried) { TC_CBC_PW(6); TC_WHY(v, 1, 7); return P_NONE; }
  command.count = n; command.events = L.lead_span;
  Node& x = command.node; x = {};
  x.market = parent.market; x.view = view; x.position = parent.position + n; copy32(x.parent, parent.id);
  copy32(x.history, L.lead_root); copy32(x.state, carried->digest);
#if defined(TC_TEST_COREB_BAD_RESULT)
  // TEST ONLY (core B's first vote check): validator 0's k-th proposal carries a result nobody computed: no votes.
  if (v == 0 && ++tc_cb_bad_made == uint32_t(TC_TEST_COREB_BAD_RESULT)) { x.state[0] ^= 1; ++stats_of(v).pad[0]; }  // pad[0]: bad results sent
#endif
#if TC_NODE_TIME
  x.time = parent.time;
#endif
  node_id(a.genesis.id, x, x.id);
#if defined(TC_TEST_COREB_BAD_RESULT)
  if (v == 0 && tc_cb_bad_made == uint32_t(TC_TEST_COREB_BAD_RESULT) && stats_of(v).pad[1] == 0) { copy32(tc_cb_bad_node, x.id); stats_of(v).pad[1] = 1; }
#endif
  TC_WHY(v, 1, 10);
  L.lead_state = 0;
  auto& st = stats_of(v); ++st.proposals; st.proposed_orders += n;
#if TC_CORE_B_CHAIN
  if (!n) atomicAdd(&tc_cbc_count[v & 7][6], 1ull);  // an empty node proposed
  { const uint32_t v8 = v & (batch::WIRE_IDS - 1);  // the runs' arrival ranges, for this node's own-node entry (lead_note)
    tc_cbc_lead_nr[v8] = tc_cbc_nruns[v8];
    for (uint32_t r = 0; r < tc_cbc_nruns[v8]; ++r) {
      const auto& R = tc_cbc_runs[v8][r];
      tc_cbc_lead_lo[v8][r] = a.arrivals.held[R.src].number; tc_cbc_lead_hi[v8][r] = a.arrivals.held[R.src + R.count - 1].number;
    } }
  if (n) { // the timeline: this node's oldest batch's arrival here (its last frame), by the batches' arrival numbers
    const uint32_t v8 = v & (batch::WIRE_IDS - 1);
    const uint64_t lo = tc_cbc_lead_lo[v8][0], hi = tc_cbc_lead_hi[v8][tc_cbc_lead_nr[v8] - 1]; uint64_t oldest = 0;
#else
  { // the timeline: this node's oldest batch's arrival here (its last frame), by the batches' arrival numbers
#if TC_CORE_B_AVAIL
    const uint32_t v8 = v & (batch::WIRE_IDS - 1); const uint32_t nr = tc_cbc_nruns[v8];
    const uint64_t lo = a.arrivals.held[tc_cbc_runs[v8][0].src].number,
                   hi = a.arrivals.held[tc_cbc_runs[v8][nr - 1].src + tc_cbc_runs[v8][nr - 1].count - 1].number; uint64_t oldest = 0;
#else
    const uint64_t lo = a.arrivals.held[0].number, hi = a.arrivals.held[n - 1].number; uint64_t oldest = 0;
#endif
#endif
    for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
      const auto& E = batch::tc_wire[v][k];
      if (E.state == batch::W_HELD && E.kind == batch::BODY_CLIENT && E.pad2 && E.number_base >= lo && E.number_base <= hi &&
          (!oldest || E.pad2 < oldest)) oldest = E.pad2;
    }
    const uint32_t t = L.tl_next++ % 16; L.tl_pos[t] = x.position; L.tl_arr[t] = oldest; L.tl_state[t] = oldest ? 1 : 0;
  }
#if defined(TC_ROUND_TIMING) && TC_CORE_B_CHAIN
  ::tc::trace::log(::tc::trace::PROPOSE, v, 9, n, view);
#endif
  return P_READY;
}
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD && TC_CB_PREPARE_BEFORE_QC
template<typename A, typename C> __device__ void prepare_during_vote(A& a, C& command, uint64_t view, const Node& parent) {
  const auto& L = lane_of(a.link.identity);
  const auto& W = batch::tc_wire_lane[a.link.identity & (batch::WIRE_IDS - 1)];
#if TC_CB_DATA_PREVIEW
  // A future direct child's already-hashed payload has no voting authority.
  const auto v = a.link.identity & (batch::WIRE_IDS - 1);
  if (equal(tc_cbc_payload_parent[v], parent.id, 32)) {
    if (W.lc_state == 2 && W.lc_view == view)
      batch::preview_send(a, view, parent, W.lc_count, W.lc_root);
    else if (L.lead_state == 2 && L.lead_view == view)
      batch::preview_send(a, view, parent, L.lead_count, L.lead_root);
  }
#endif
  if ((L.lead_state && L.lead_view == view) || (W.lc_state && W.lc_view == view) ||
      batch::tc_batch.phase != batch::EMPTY || !a.request_count) return;
  propose(a, command, view, parent, true);
}
#endif
// The execution queue's head is done (exec_finish calls it): its span let go, the next one up.
template<typename A> __device__ void exec_pop(A& a) {
  auto& L = lane_of(a.link.identity);
  if (L.q_head == L.q_tail) return;
  auto& q = L.queue[L.q_head % EXEC_QUEUE]; q.events.count = 0; q.events.at = nullptr; q.count = 0;
  ++L.q_head; L.q_live = L.q_tail - L.q_head; L.exec_busy = 0;
}
// A CBEXEC job another validator's turn found unread: nothing to undo (its answer stays in the execution job's own
// descriptor until its owner's exec_take reads it; core_b_exec.cuh).
TC_FN void exec_abandon(uint32_t v) { (void)v; }
// Every step of the owner: a finished execution's answer taken (exec_finish), and its result vote queued (P3).
template<typename A> __device__ void exec_take(A& a) {
  auto& L = lane_of(a.link.identity);
  const uint32_t before = L.results_next;
  exec_finish(a);
  if (L.results_next != before) {
    const Result& r = L.results[(L.results_next - 1) % RESULTS];
#if TC_CB_BATCH_LATENCY
    latency_mark(a.link.identity, r.position, r.node, LAT_EXECUTED, now_ns());
#endif
    for (uint32_t t = 0; t < 16; ++t) if (L.tl_state[t] == 2 && L.tl_pos[t] == r.position) {
      const uint64_t ns = now_ns(); stats_of(a.link.identity).executed_ns_sum += ns > L.tl_arr[t] ? ns - L.tl_arr[t] : 0; L.tl_state[t] = 3; }
    rvote_queue(a, r);
    if (L.hold_len) L.hold_ready = 1;  // a proposal waiting for this result
  }
}
// actor_ring_init: the ring keeps the queued nodes' events and the held proposal's (a consumed entry has count 0).
template<typename A> __device__ void ring_sets(A& a) {
  auto& L = lane_of(a.link.identity);
  ring_add_set(a.ring, &L.queue[0].events, sizeof(ExecIn), EXEC_QUEUE, nullptr);
  ring_add_set(a.ring, &L.hold_span, 0, 1, &L.hold_live);
#if TC_CB_CHAIN_SPEC_EXEC
  const uint32_t sets = a.ring.set_count;
  ring_add_set(a.ring, &L.spec_span, 0, 1, &L.spec_pinned);
  L.spec_registered = a.ring.set_count != sets;
#endif
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD
  auto& W = batch::tc_wire_lane[a.link.identity & (batch::WIRE_IDS - 1)];
  ring_add_set(a.ring, &W.lc_span, 0, 1, &W.lc_state);
  ring_add_set(a.ring, &L.lead_span, 0, 1, &L.lead_state);
#endif
}
// drive, once the node's id is final (a sunset or key grant may change it): its order root, for evaluate.
template<typename A, typename C> __device__ void lead_note(A& a, const C& command) {
  order_put(lane_of(a.link.identity), command.node.id, command.node.history);
#if TC_CORE_B_CHAIN
  // Chained: this leader's node and the newest arrival number it names (its next proposal starts past it).
  if (command.count) {
    const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
    auto& o = tc_cbc_own[v][tc_cbc_own_next[v]++ % CBC_OWN];
    copy32(o.node, command.node.id); o.valid = 1; o.decided = 0;
    o.nr = tc_cbc_lead_nr[v]; for (uint32_t r = 0; r < o.nr; ++r) { o.lo[r] = tc_cbc_lead_lo[v][r]; o.hi[r] = tc_cbc_lead_hi[v][r]; }
  }
#endif
}
#if TC_CORE_B_CHAIN
// S7 (TEST counter, must stay 0): a vote staged for a node whose carried result this validator has not computed.
template<typename A> __device__ void chain_vote_note(A& a, const Node& node) {
  if (!result_find(lane_of(a.link.identity), node.state)) atomicAdd(&tc_cbc_count[a.link.identity & 7][2], 1ull);
}
#endif
// drive: a node of this leader's timeline whose result certificate formed here (tc_cb_certs: P3's, its quorum time).
template<typename A> __device__ void timeline_tick(A& a) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1); auto& L = lane_of(v);
  for (uint32_t t = 0; t < 16; ++t) {
    if (L.tl_state[t] != 3) continue;
    const Certificate* c = cert_find(v, L.tl_pos[t]);
    if (!c || !c->done) continue;
    const auto& k = *c;
    auto& st = stats_of(v); st.certified_ns_sum += k.done_ns > L.tl_arr[t] ? k.done_ns - L.tl_arr[t] : 0; ++st.timeline_n; L.tl_state[t] = 0;
  }
}
// The node's journal head without a records plan (no per-order pass): the header fields from the node.
template<uint32_t N, uint32_t H> TC_FN bool head_plan(const Command<N,H>& c, FragScratch<H>& s) {
  auto& h = s.h; const Node& x = c.node;
  h.market = x.market; h.sunset = x.sunset; h.count = c.count; h.total = 0; h.fragments = 0;
  h.view = x.view; h.position = x.position; h.first = x.position + 1 - c.count;
  proposal::copy(h.parent, x.parent, 32); proposal::copy(h.events, x.history, 32); proposal::copy(h.state, x.state, 32);
  proposal::copy(h.id, x.id, 32); proposal::copy(h.root, x.history, 32);
  for (auto& b : h.slots) b = 0;
  s.f = 0;
  proposal::encode_header(h, s.header); proposal::header_hash(s.header, s.hash);
  return true;
}
}  // namespace tc::consensus::coreb
// P2 and P3 (their own files, included by runtime.cu after the parallel headers they use); stubs if absent.
#if __has_include("core_b_exec.cuh")
#else
namespace tc::consensus::coreb {
template<typename A> __device__ bool exec_queue(A&) { return false; }
template<typename A> __device__ void exec_finish(A& a) { batch::tc_batch.phase = batch::EMPTY; (void)a; }
template<typename A> __device__ __noinline__ void run_exec(parallel::GridGroup g) {
  if (!g.rank()) batch::tc_batch.phase = batch::READY; g.sync();
}
}
#endif
#if __has_include("core_b_result.cuh")
#else
namespace tc::consensus::coreb {
template<typename A> __device__ void rvote_queue(A&, const Result&) {}
template<typename A> __device__ void rvote_send(A&) {}
template<typename A> __device__ bool rvote_take(A&, uint32_t, const uint8_t*, uint32_t) { return false; }
TC_FN bool result_diverged(uint32_t) { return false; }
}
#endif
#endif
