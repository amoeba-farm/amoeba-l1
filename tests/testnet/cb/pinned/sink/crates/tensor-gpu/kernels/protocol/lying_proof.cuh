// The lying-leader proof wired into the runtime
// (who detects, when, what then; plan D2, D12).
//
// Behind TC_LYING_PROOF (off by default; requires TC_FORMAT_B). Nothing here
// changes a committed byte, a vote or a message: it reads what a client or a
// follower already holds when a node is committed and records evidence.
//
// - The client (holder 8): when its committed node moves, every node newly
//   committed is walked (client_committed already walks them to mark results
//   final). For each early receipt it keeps whose position the node covers, its
//   leaf is compared with the leaf at that position in the client's own replay
//   of the node (the entry's kept results). Equal: nothing. Different and the
//   receipt's view is the node's: the device rule lying_leader() is run on the
//   receipt, the node, the certified leaf and its path under the node's event
//   root; true: a proof is recorded (the receipt, the node header, the leaf and
//   path, the headers from the node up to the decided node, and the decision's
//   certificate). Different across views: "superseded" (D2: the arrival audit's
//   job), never a lie.
// - A follower (holder = its identity): a receipt it refuses at the stream
//   (take_receipt exit 8) is kept (up to PROOF_PENDING); when its committed node
//   moves, the same walk over its own stored nodes, with its decided certificate.
// - Two receipts of one leader for one market, view and position with different
//   leaves (the client, when a newer receipt for a request it holds arrives):
//   receipt_pair_proof(); recorded as a pair proof.
//
// Evidence is device memory (globals, no Actor or ClientState field changes),
// read by runtime.cu tc_runtime_lying_proofs and exported by the runner
// (--lying-proof-out), checked by tests/format_b_lying_proof.py with
// format_b_model.check_lying_leader. No penalty is designed here.
//
// Every helper is out of line; scratch lives in these globals, never on the
// stack (the CUDA 12.8/12.9 hazard).
#pragma once
#if TC_LYING_PROOF
#if !TC_FORMAT_B
#error "TC_LYING_PROOF requires TC_FORMAT_B"
#endif

namespace tc::consensus {
constexpr uint32_t PROOF_HOLDERS = 9;       // validators 0..7, the client 8
constexpr uint32_t PROOF_CLIENT = 8;
constexpr uint32_t PROOF_SLOTS = 128;       // proofs kept per holder (32 overflowed at 202 orders, lm16x)
constexpr uint32_t PROOF_BYTES = 4096;      // one serialized proof
constexpr uint32_t PROOF_CHAIN = 8;         // headers from the node up to the decided one
constexpr uint32_t PROOF_PENDING = 64;      // refused receipts a follower keeps
constexpr uint32_t PROOF_POSITIONS = 4096;  // verdicts by position modulo this
// Counters per holder: 0 lies proven, 1 superseded (cross-view difference),
// 2 pairs proven, 3 compared equal, 4 differs but not exported (no certificate,
// chain too long, store full, leaves not kept, or the device rule refused),
// 5 refused receipts kept (followers), 6 kept store full, 7 leaves after a
// refusal noted (followers, limit 3), 8 cross-view reported as a lie (mutant only),
// 9 proven but not recorded: the holder's store is full.
constexpr uint32_t PROOF_COUNTS = 12;
enum ProofVerdict : uint32_t { VERDICT_KEPT = 1, VERDICT_EQUAL = 2, VERDICT_LIE = 3, VERDICT_SUPERSEDED = 4,
                               VERDICT_UNPROVEN = 5 };
enum ProofKind : uint32_t { PROOF_LIE = 1, PROOF_PAIR = 2 };
#if TC_NODE_TIME
// Agreed node time: node ids are b1t (node_time.cuh node_id_t, they bind the node's time),
// so every node a proof carries ends with its u64 time and the record says so by its
// magic (tests/format_b_lying_proof.py MAGIC_T; docs/state-commitments.md).
constexpr uint32_t PROOF_MAGIC = 0x3154594cu; // "LYT1"
#else
constexpr uint32_t PROOF_MAGIC = 0x3150594cu; // "LYP1"
#endif
__device__ uint8_t tc_proof_store[PROOF_HOLDERS][PROOF_SLOTS][PROOF_BYTES];
__device__ uint32_t tc_proof_lengths[PROOF_HOLDERS][PROOF_SLOTS];
__device__ uint32_t tc_proof_count[PROOF_HOLDERS];
__device__ unsigned long long tc_proof_counts[PROOF_HOLDERS][PROOF_COUNTS];
__device__ unsigned long long tc_proof_verdict[PROOF_HOLDERS][PROOF_POSITIONS];
__device__ TentativeReceipt tc_proof_pending[8][PROOF_PENDING];
__device__ uint32_t tc_proof_pending_count[8];
__device__ uint8_t tc_proof_leaves[PROOF_HOLDERS][RECEIPT_LEAVES][32];
__device__ uint8_t tc_proof_path[PROOF_HOLDERS][RECEIPT_PATH][32];
__device__ merkle::b::Scratch tc_proof_scratch[PROOF_HOLDERS];

static __device__ __noinline__ void proof_count(uint32_t holder, uint32_t k) {
  if (holder < PROOF_HOLDERS && k < PROOF_COUNTS) ++tc_proof_counts[holder][k];
}
static __device__ __noinline__ uint32_t proof_verdict(uint32_t holder, uint64_t position) {
  if (holder >= PROOF_HOLDERS) return 0;
  const auto x = tc_proof_verdict[holder][position % PROOF_POSITIONS];
  return (x >> 8) == position ? uint32_t(x & 0xff) : 0;
}
static __device__ __noinline__ void proof_set_verdict(uint32_t holder, uint64_t position, uint32_t verdict) {
  if (holder < PROOF_HOLDERS) tc_proof_verdict[holder][position % PROOF_POSITIONS] = (unsigned long long)(position << 8 | verdict);
}
// The runtime mutant bits of this file (receipts.cuh tc_receipt_mutant; TEST ONLY,
// a build with TC_RECEIPT_COUNTERS): 32 the client never compares, 64 it compares
// the receipt with its own leaf, 128 a cross-view difference is recorded as a lie
// (without the device rule), 256 a proof is exported without its certificate.
static __device__ __noinline__ uint32_t proof_mutant() {
#if defined(TC_RECEIPT_COUNTERS)
  return tc_receipt_mutant;
#else
  return 0;
#endif
}
static __device__ __noinline__ void proof_node(wire::Writer& w, const Node& n) {
  w.u32(n.market); w.u32(n.sunset); w.u64(n.view); w.u64(n.position);
  w.bytes(n.parent, 32); w.bytes(n.history, 32); w.bytes(n.state, 32); w.bytes(n.id, 32);
#if TC_MAKER_SLOTS
  w.u32(1); w.bytes(n.slots, 32);
#else
  w.u32(0);
#endif
#if TC_NODE_TIME
  w.u64(n.time);  // the b1t id binds it (record magic LYT1)
#endif
}
template<uint32_t N>
static __device__ __noinline__ void proof_certificate(wire::Writer& w, const Certificate<N>* qc, bool drop) {
  if (!qc) { w.u32(0); return; }
  const auto& s = qc->statement;
  w.u32(s.market); w.u32(s.phase); w.u64(s.view); w.bytes(s.node, 32); w.bytes(s.justify, 32);
  const uint32_t count = drop ? 0 : (qc->count <= N ? qc->count : 0);
  w.u32(count);
  for (uint32_t i = 0; i < count; ++i) {
    const auto& g = qc->signatures[i];
    const uint32_t length = g.length <= sizeof(g.bytes) ? g.length : 0;
    w.u32(g.signer); w.u32(length); w.bytes(g.bytes, length);
  }
}
// One proof, serialized (the layout tests/format_b_lying_proof.py parses):
// u32 magic, kind, holder, 0; u32 length + encode_tentative(first receipt);
// a lie: the node, u64 parent position, the node's leaf, u32 path count + path,
// u32 chain count + the headers (the decided node first), the certificate;
// a pair: u32 length + encode_tentative(second receipt).
template<uint32_t N>
static __device__ __noinline__ bool proof_record(uint32_t holder, uint32_t kind, const TentativeReceipt& r,
                                                 const TentativeReceipt* second, const Node* node, uint64_t parent_position,
                                                 const uint8_t* leaf, uint32_t path_count, const Node* chain,
                                                 uint32_t chain_count, const Certificate<N>* qc) {
  if (holder >= PROOF_HOLDERS || tc_proof_count[holder] >= PROOF_SLOTS) return false;
  const uint32_t slot = tc_proof_count[holder];
  wire::Writer w{tc_proof_store[holder][slot], PROOF_BYTES, 0, true};
  w.u32(PROOF_MAGIC); w.u32(kind); w.u32(holder); w.u32(0);
  const uint32_t at = w.used; w.u32(0); encode_tentative(w, r);
  if (w.ok) auth::write32(w.data + at, w.used - at - 4);
  if (kind == PROOF_LIE) {
    proof_node(w, *node); w.u64(parent_position); w.bytes(leaf, 32);
    w.u32(path_count); for (uint32_t i = 0; i < path_count && i < RECEIPT_PATH; ++i) w.bytes(tc_proof_path[holder][i], 32);
    w.u32(chain_count); for (uint32_t i = 0; i < chain_count; ++i) proof_node(w, chain[i]);
    proof_certificate<N>(w, qc, (proof_mutant() & 256) != 0);
  } else {
    const uint32_t at2 = w.used; w.u32(0); encode_tentative(w, *second);
    if (w.ok) auth::write32(w.data + at2, w.used - at2 - 4);
  }
  if (!w.ok) return false;
  tc_proof_lengths[holder][slot] = w.used; tc_proof_count[holder] = slot + 1;
  return true;
}
// Headers walked so far (the decided node first), per holder.
__device__ Node tc_proof_chain[PROOF_HOLDERS][PROOF_CHAIN];

// The walk: every node from `committed` back to `previous` (exclusive), in the
// holder's own history; for each receipt in `receipts` whose position a node
// covers and that has no verdict yet, compare and record. `qc`: the certificate
// on `committed` (null: none held; differences are then counted unexported).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ void proof_walk(uint32_t holder, const Committee<N>& committee, uint32_t market,
                                               const History<R,S,H,B>& history, const uint8_t* committed,
                                               const uint8_t* previous, const Certificate<N>* qc,
                                               const TentativeReceipt* receipts, uint32_t count,
                                               ReceiptScratch& scratch, CryptoScratch& crypto) {
  if (holder >= PROOF_HOLDERS || !count) return;
  if (qc && (!qc->count || !equal(qc->statement.node, committed, 32))) qc = nullptr;
  const uint32_t mutant = proof_mutant();
  auto at = find(history, committed);
  for (uint32_t step = 0; at < B && step < B && !equal(history.entries[at].node.id, previous, 32); ++step) {
    const auto& e = history.entries[at];
    const auto parent = find(history, e.node.parent);
    if (step < PROOF_CHAIN) tc_proof_chain[holder][step] = e.node;
    if (parent < B) {
      const uint64_t pp = history.entries[parent].node.position, last = e.node.position;
      const uint64_t n = last > pp ? last - pp : 0;
      bool leaves = n && n <= RECEIPT_LEAVES;
      for (uint64_t i = 0; leaves && i < n; ++i) {
        const auto* kept = auth::receipt_at(e.execution, pp + 1 + i);
        if (!kept) leaves = false; else copy32(tc_proof_leaves[holder][i], kept->result.history);
      }
      for (uint32_t k = 0; k < count; ++k) {
        const auto& r = receipts[k];
        const uint64_t p = r.result.position;
        if (p <= pp || p > last || r.market != market) continue;
        const uint32_t had = proof_verdict(holder, p);
        if (had > VERDICT_KEPT) continue;  // one verdict a position
        const bool client = holder == PROOF_CLIENT;
        if (client && (mutant & 32)) continue;  // TEST: the client never compares
        if (!leaves) { proof_count(holder, 4); proof_set_verdict(holder, p, VERDICT_UNPROVEN); continue; }
        const uint8_t* certified = tc_proof_leaves[holder][p - pp - 1];
        if (client && (mutant & 64)) certified = r.result.history;  // TEST: compared with its own leaf
        if (equal(certified, r.result.history, 32)) { proof_count(holder, 3); proof_set_verdict(holder, p, VERDICT_EQUAL); continue; }
        uint32_t path_count = 0;
        const bool path = receipt_path(tc_proof_leaves[holder], uint32_t(n), uint32_t(p - pp - 1), tc_proof_path[holder], path_count);
        if (r.view != e.node.view && !(client && (mutant & 128))) {
          proof_count(holder, 1); proof_set_verdict(holder, p, VERDICT_SUPERSEDED); continue;
        }
        bool proven = path && qc && step <= PROOF_CHAIN;
        if (proven && r.view == e.node.view)
          proven = lying_leader(committee, market, r, e.node, pp, certified, tc_proof_path[holder], path_count,
                                scratch, crypto, tc_proof_scratch[holder]);
        if (proven && tc_proof_count[holder] >= PROOF_SLOTS) { proof_count(holder, 9); proven = false; }
        if (proven) proven = proof_record<N>(holder, PROOF_LIE, r, nullptr, &e.node, pp, certified, path_count,
                                             tc_proof_chain[holder], step, qc);
        if (proven) { proof_count(holder, r.view == e.node.view ? 0 : 8); proof_set_verdict(holder, p, VERDICT_LIE); }
        else { proof_count(holder, 4); proof_set_verdict(holder, p, VERDICT_UNPROVEN); }
      }
    }
    at = find(history, e.node.parent);
  }
}
// The client: a newer receipt `y` for a request whose receipt `x` it holds. Two
// receipts of one leader for one market, view and position with different
// leaves are a proof on their own (D12).
template<uint32_t N>
static __device__ __noinline__ void proof_pair(const Committee<N>& committee, uint32_t market, const TentativeReceipt& x,
                                               const TentativeReceipt& y, ReceiptScratch& scratch, CryptoScratch& crypto) {
  if (x.view != y.view || x.result.position != y.result.position || equal(x.result.history, y.result.history, 32)) return;
  if (!receipt_pair_proof(committee, market, x, y, scratch, crypto)) return;
  if (proof_record<N>(PROOF_CLIENT, PROOF_PAIR, x, &y, nullptr, 0, nullptr, 0, nullptr, 0, nullptr)) proof_count(PROOF_CLIENT, 2);
  else proof_count(PROOF_CLIENT, 4);
}
// The client kept a receipt for position p (the runner's ground truth of what it held).
static __device__ __noinline__ void proof_kept(uint32_t holder, uint64_t p) {
  if (!proof_verdict(holder, p)) proof_set_verdict(holder, p, VERDICT_KEPT);
}
// A follower refused receipt `r` at the stream (take_receipt exit 8): kept
// until its position is committed (once a position), with its path recomputed
// from the window's leaves (a window's receipts travel without paths).
static __device__ __noinline__ void proof_refused(uint32_t holder, const TentativeReceipt& r, const uint8_t (*leaves)[32]) {
  if (holder >= 8) return;
  auto& count = tc_proof_pending_count[holder];
  for (uint32_t k = 0; k < count; ++k)
    if (tc_proof_pending[holder][k].result.position == r.result.position && tc_proof_pending[holder][k].view == r.view) return;
  if (count >= PROOF_PENDING) { proof_count(holder, 6); return; }
  auto& x = tc_proof_pending[holder][count];
  x = r;
  if (!receipt_path(leaves, uint32_t(r.leaves), uint32_t(r.index), x.path, x.path_count)) return;
  ++count; proof_count(holder, 5); proof_kept(holder, r.result.position);
}
} // namespace tc::consensus
#endif
