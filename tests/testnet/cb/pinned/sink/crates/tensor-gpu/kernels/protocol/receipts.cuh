#pragma once
#include "arrival.cuh"
#include "hot_key.cuh"
#include "../runtime/round_trace.cuh"

#if TC_NODISK
#if !TC_FORMAT_B
#error "TC_NODISK needs TC_FORMAT_B: a receipt's key is the one in force at the view it signs (section 18)"
#endif
// The view a receipt or head is checked at (docs/keys-and-identity.md).
#define TC_ND_VIEW(x) , (x)
#define TC_ND_VIEW_PARAM , uint64_t view
#else
#define TC_ND_VIEW(x)
#define TC_ND_VIEW_PARAM
#endif
namespace tc::consensus {
// This domain is deliberately separate from every voting/certificate domain.
// A leader-signed execution receipt is TENTATIVE. It promises neither durability
// nor agreement and cannot be supplied to verify_certificate as a vote.
//
// Format 4 (spec 4.2): format 3 signed per
// leader TERM instead of per view. The head names the term, its leader and
// the term's base (the node the term began from, the parent of its first
// node), so a receipt stays the leader's evidence across the views of its
// term, and one of an older term is not taken in a newer one.
// Format 3 (docs/receipts.md): ONE signature for a window of
// receipts, by the leader's hot key (hot_key.cuh), not by its Falcon root. The
// leader signs a head over the window: the market, the term, itself, the base
// node, how many leaves and the Merkle root over them, and its arrival log's
// size and root and the root it signed before (arrival.cuh), once a window.
// A leaf is what a format 2 receipt held for one request: the request's
// identity, its result (which carries its position), the state after it, and
// its place in the leader's arrival log and receive ring. Each sender gets the
// head, the signature, its own leaf and the leaf's path. A window of one order
// is the same format with one leaf and no path.
//
// The fields below are one receipt as it travels: the head, the signature,
// one leaf, and that leaf's index and path. In `arrival`, number and slot are
// the leaf's; size, root and after are the head's.
#if TC_S5B
// S5b: a window is at most H events (TC_HISTORY, a power of two); at least 64 as before.
constexpr uint32_t RECEIPT_LEAVES = TC_HISTORY > 64 ? TC_HISTORY : 64;
#if TC_PROPOSAL_FRAGMENTS && TC_S5C_BOUND
// S5c: up to 16,384 leaves (one hash per doubling).
#if TC_HISTORY > 16384
// H 32,768: one more hash.
constexpr uint32_t RECEIPT_PATH = RECEIPT_LEAVES == 64 ? 6 : RECEIPT_LEAVES == 128 ? 7 : RECEIPT_LEAVES == 256 ? 8 :
                                  RECEIPT_LEAVES == 512 ? 9 : RECEIPT_LEAVES == 1024 ? 10 : RECEIPT_LEAVES == 2048 ? 11 :
                                  RECEIPT_LEAVES == 4096 ? 12 : RECEIPT_LEAVES == 8192 ? 13 : RECEIPT_LEAVES == 16384 ? 14 : 15;
static_assert(RECEIPT_LEAVES <= 32768 && (1u << RECEIPT_PATH) == RECEIPT_LEAVES, "RECEIPT_PATH covers the leaves");
#else
constexpr uint32_t RECEIPT_PATH = RECEIPT_LEAVES == 64 ? 6 : RECEIPT_LEAVES == 128 ? 7 : RECEIPT_LEAVES == 256 ? 8 :
                                  RECEIPT_LEAVES == 512 ? 9 : RECEIPT_LEAVES == 1024 ? 10 : RECEIPT_LEAVES == 2048 ? 11 :
                                  RECEIPT_LEAVES == 4096 ? 12 : RECEIPT_LEAVES == 8192 ? 13 : 14;
static_assert(RECEIPT_LEAVES <= 16384 && (1u << RECEIPT_PATH) == RECEIPT_LEAVES, "RECEIPT_PATH covers the leaves");
#endif
#elif TC_PROPOSAL_FRAGMENTS
// S5b B: up to 4,096 leaves (one hash per doubling).
constexpr uint32_t RECEIPT_PATH = RECEIPT_LEAVES == 64 ? 6 : RECEIPT_LEAVES == 128 ? 7 : RECEIPT_LEAVES == 256 ? 8 :
                                  RECEIPT_LEAVES == 512 ? 9 : RECEIPT_LEAVES == 1024 ? 10 : RECEIPT_LEAVES == 2048 ? 11 : 12;
static_assert(RECEIPT_LEAVES <= 4096 && (1u << RECEIPT_PATH) == RECEIPT_LEAVES, "RECEIPT_PATH covers the leaves");
#else
constexpr uint32_t RECEIPT_PATH = RECEIPT_LEAVES == 64 ? 6 : RECEIPT_LEAVES == 128 ? 7 : 8;
static_assert(RECEIPT_LEAVES <= 256, "RECEIPT_PATH covers up to 256 leaves");
#endif
#else
constexpr uint32_t RECEIPT_LEAVES = 64; // a window is at most a pool's storage (actor.cuh: H <= 64)
#if defined(TC_RECEIPT_COUNTERS)
// TEST/DIAGNOSTIC ONLY: what
// each validator's follower rules did with the leader's receipts, as plain
// counters in device memory (not Actor fields: no module needs a rebuild).
// Per validator (link.identity < 8), RECEIPT_COUNTS words:
//  0 receipts the follower rules were run on (take_receipt calls: attempts,
//    a held window's leaf counts again when it is run again)
//  1 confirmed at the stream: its own kept result at the position (own
//    execution or the proposal's replay) has the same request and leaf
//  2 refused at the stream: it differs (exit 8)
//  3 confirmed by its own execution (finish_tentative, confirms_leaf)
//  4 refused by its own execution
//  5 execution pending (the grid's job), 6 deferred for want of room (H)
//  7 finish_tentative entered in the job's in-place form (S5a "2a", follow_take)
//  8 + e: take_receipt's exit e (held_pad, 0..15)
// tc_receipt_mutant (TEST ONLY, 0 in every honest run; set by the runner):
//  bit 0 the leader lies: a receipt with fills signs a leaf other than its
//        event's (the node it certifies keeps the true one)
//  bit 1 the follower confirms at the stream without comparing
//  bit 2 the follower compares the leaf kept for the position before (stale)
//  bit 3 the arrival audit forgets the placement point (format B with slots)
constexpr uint32_t RECEIPT_COUNTS = 24;
__device__ unsigned long long tc_receipt_counts[8][RECEIPT_COUNTS];
__device__ uint32_t tc_receipt_finish[8];
__device__ uint32_t tc_receipt_mutant;
#if TC_LYING_PROOF
//  bit 4 the leader lies consistently on a trade without fills: its outcome
//        head (rested + 1) and the leaf made again from it, so the receipt is
//        whole and a client's own check (receipt_fields_bound) passes
//        (protocol/lying_proof.cuh; its bits 5 to 8 are there).
// Positions a mutant leader lied on (position << 8 | 1, by position modulo
// 4096): the runner's ground truth for the client's verdicts.
__device__ unsigned long long tc_receipt_lied[4096];
#endif
#endif
constexpr uint32_t RECEIPT_PATH = 6;    // one hash per doubling of the leaves, for up to 64 of them
#endif
#if TC_S5B && defined(TC_RECEIPT_COUNTERS)
// Merged tree (docs/state-commitments.md): the TEST/DIAGNOSTIC counters and
// mutant bits above sit in the !TC_S5B branch, so a build with S5b
// and the counters (the everything-on build) had none. The same declarations for
// S5b; their meaning is documented above.
constexpr uint32_t RECEIPT_COUNTS = 24;
__device__ unsigned long long tc_receipt_counts[8][RECEIPT_COUNTS];
__device__ uint32_t tc_receipt_finish[8];
__device__ uint32_t tc_receipt_mutant;
#if TC_LYING_PROOF
__device__ unsigned long long tc_receipt_lied[4096];
#endif
#endif
struct TentativeReceipt {
  uint32_t market, signer;
  uint64_t term;
  uint8_t base[32];
  uint64_t leaves;
  uint8_t tree[32];
#if TC_FORMAT_B
  // Format 5 (plan I5, D1): the step head signs the view the leader signed in
  // and the step's first position; a leaf's position is first + index. `term`
  // and `base` still travel (the follower's routing: take_receipt) but are not
  // signed; `state` is neither signed nor sent (no per-order state root).
  uint64_t view, first;
#endif
  uint8_t request[32], state[32];
  auth::Result result;
  Arrival arrival;
  uint64_t index;
  uint32_t path_count, pad;
  uint8_t path[RECEIPT_PATH][32];
  uint8_t signature[64];
  // Device layout only, never encoded, signed or read: it keeps the size a
  // multiple of 16 (see Arrival::layout).
  uint64_t layout;
};
static_assert(sizeof(TentativeReceipt) % 16 == 0, "a receipt's size must stay a multiple of 16 (Arrival::layout)");
TC_FN void encode_result(wire::Writer& w, const auth::Result& result) {
  w.u64(result.position); w.u32(result.kind); w.u32(result.control);
  const auto& o = result.trade;
  w.u64(o.position); w.u32(o.status); w.u32(o.reason); w.u32(o.fills);
  w.u32(o.filled); w.u32(o.rested); w.u64(o.notional); w.bytes(o.digest,32);
  w.bytes(result.history,32);
}
TC_FN void decode_result(wire::Reader& r, auth::Result& result) {
  result = {}; result.position = r.u64(); result.kind = r.u32(); result.control = r.u32();
  auto& o = result.trade;
  o.position = r.u64(); auto status = r.u32(), reason = r.u32();
  if (status > UINT8_MAX || reason > UINT8_MAX) r.ok = false;
  o.status = uint8_t(status); o.reason = uint8_t(reason);
  o.fills = r.u32(); o.filled = r.u32(); o.rested = r.u32(); o.notional = r.u64(); r.bytes(o.digest,32);
  r.bytes(result.history,32);
}
// What the head signs, after the domain and the genesis. (Signed and hashed
// encodings only; the wire has its own, below, which carries every field.)
#if TC_FORMAT_B
// Format 5: merkle::b::step_head's bytes after the domain and the genesis
// (market, leader, view, first, count, step tree, log size, log root, root
// signed before; tests/format_b_model.py step_head).
TC_FN void encode_head(wire::Writer& w, const TentativeReceipt& receipt) {
#if defined(TC_BREAK_B_RECEIPT_VIEW_UNBOUND)
  w.u32(receipt.market); w.u32(receipt.signer); w.u64(0); w.u64(receipt.first);
#elif defined(TC_BREAK_B_RECEIPT_FIRST_UNBOUND)
  w.u32(receipt.market); w.u32(receipt.signer); w.u64(receipt.view); w.u64(0);
#else
  w.u32(receipt.market); w.u32(receipt.signer); w.u64(receipt.view); w.u64(receipt.first);
#endif
  w.u64(receipt.leaves); w.bytes(receipt.tree,32);
  w.u64(receipt.arrival.size); w.bytes(receipt.arrival.root,32); w.bytes(receipt.arrival.after,32);
}
#else
TC_FN void encode_head(wire::Writer& w, const TentativeReceipt& receipt) {
  w.u32(receipt.market); w.u32(receipt.signer); w.u64(receipt.term); w.bytes(receipt.base,32);
  w.u64(receipt.leaves); w.bytes(receipt.tree,32);
  w.u64(receipt.arrival.size); w.bytes(receipt.arrival.root,32); w.bytes(receipt.arrival.after,32);
}
#endif
// What the leaf hash covers, after its domain.
#if !TC_FORMAT_B
TC_FN void encode_leaf(wire::Writer& w, const TentativeReceipt& receipt) {
  w.bytes(receipt.request,32); w.bytes(receipt.state,32); encode_result(w,receipt.result);
  w.u64(receipt.arrival.number); w.u64(receipt.arrival.slot);
}
#endif
TC_FN void encode_tentative(wire::Writer& w, const TentativeReceipt& receipt) {
  if (receipt.path_count > RECEIPT_PATH) { w.ok = false; return; }
  w.u32(receipt.market); w.u32(receipt.signer); w.u64(receipt.term); w.bytes(receipt.base,32);
  w.u64(receipt.leaves); w.bytes(receipt.tree,32);
  w.u64(receipt.arrival.size); w.bytes(receipt.arrival.root,32); w.bytes(receipt.arrival.after,32);
  w.bytes(receipt.signature,64);
#if TC_FORMAT_B
  w.u64(receipt.view); w.u64(receipt.first);
  w.bytes(receipt.request,32); encode_result(w,receipt.result);
#else
  w.bytes(receipt.request,32); w.bytes(receipt.state,32); encode_result(w,receipt.result);
#endif
  w.u64(receipt.arrival.number); w.u64(receipt.arrival.slot);
  w.u64(receipt.index); w.u32(receipt.path_count);
  for (unsigned i = 0; i < receipt.path_count; ++i) w.bytes(receipt.path[i],32);
}
TC_FN void decode_tentative(wire::Reader& r, TentativeReceipt& receipt) {
  receipt = {}; receipt.market = r.u32(); receipt.signer = r.u32(); receipt.term = r.u64(); r.bytes(receipt.base,32);
  receipt.leaves = r.u64(); r.bytes(receipt.tree,32);
  receipt.arrival.size = r.u64(); r.bytes(receipt.arrival.root,32); r.bytes(receipt.arrival.after,32);
  r.bytes(receipt.signature,64);
#if TC_FORMAT_B
  receipt.view = r.u64(); receipt.first = r.u64();
  r.bytes(receipt.request,32); decode_result(r,receipt.result);
#else
  r.bytes(receipt.request,32); r.bytes(receipt.state,32); decode_result(r,receipt.result);
#endif
  receipt.arrival.number = r.u64(); receipt.arrival.slot = r.u64();
  receipt.index = r.u64(); receipt.path_count = r.u32();
  if (receipt.path_count > RECEIPT_PATH) { r.ok = false; return; }
  for (unsigned i = 0; i < receipt.path_count; ++i) r.bytes(receipt.path[i],32);
}
struct ReceiptScratch {
  uint8_t message[512];
  HotScratch hot;
};
static_assert(sizeof(ReceiptScratch) % 16 == 0, "receipt scratch: keep a multiple of 16 (Arrival::layout)");
TC_FN bool same_result(const auth::Result& a,const auth::Result& b,ReceiptScratch& scratch) {
  wire::Writer first{scratch.message,256,0,true}, second{scratch.message+256,256,0,true};
  encode_result(first,a); encode_result(second,b);
  return first.ok && second.ok && first.used==second.used && equal(first.data,second.data,first.used);
}
#if TC_SETTLEMENT
// The last kind of a signed request; an import's (settle::IMPORT_KIND) follows it.
#if TC_MAKER_SLOTS
constexpr uint32_t LAST_REQUEST_KIND = auth::SLOT_DISABLE;
#else
constexpr uint32_t LAST_REQUEST_KIND = auth::TRADE;
#endif
// An import's id (settle/chain.cuh), as apply_import names it: over the header and
// the row. Out of line: no scratch buffer in an inline helper (the compiler hazard).
static __device__ __noinline__ bool import_identity(const auth::Request& request,uint8_t* id) {
#if TC_LIST_STREAM
  // A list row (settle/chain.cuh LIST_BYTES): over the header and its 96-byte body.
  if (request.length!=settle::IMPORT_BYTES && request.length!=settle::LIST_BYTES) return false;
  Sha256 h; sha_init(&h); slots::domain_hash(h,"amoeba/tensor/request/v1");
  slots::sha_bytes(&h,request.bytes,request.length==settle::LIST_BYTES ? 104+96 : 104+64); slots::sha_done(&h,id);
#else
  if (request.length!=settle::IMPORT_BYTES) return false;
  Sha256 h; sha_init(&h); slots::domain_hash(h,"amoeba/tensor/request/v1");
  slots::sha_bytes(&h,request.bytes,104+64); slots::sha_done(&h,id);
#endif
  return true;
}
#endif
TC_FN bool request_identity(const auth::Request& request,uint8_t id[32]) {
  auth::Parsed parsed;
#if TC_SETTLEMENT
  if (settle::is_import(request.bytes,request.length)) return import_identity(request,id);
#endif
#if TC_WORM_GUARD
  if (worm::is_worm(request.bytes,request.length)) {  // as the sink's apply_worm names it (worm_auth.cuh)
    worm::Parsed w; if (!worm::parse(request.bytes,request.length,w)) return false;
    parsed.signed_len = w.signed_len;                  // the one hash below (a second copy cost intake time)
  } else
#endif
  if (!auth::parse(request.bytes,request.length,parsed)) return false;
  const uint8_t domain[32] = "amoeba/tensor/request/v1";
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,request.bytes,parsed.signed_len); sha_final(&h,id);
  return true;
}
// ---- A window on the wire (docs/receipts.md) ----
// One message a window: the head and its signature, the base proof (written by
// the caller), the number of leaves, whether each leaf is followed by its
// request, then every leaf of the head in order. What is signed and hashed is
// format 4's, unchanged; only the transport of a window changes.
TC_FN void encode_window_head(wire::Writer& w, const TentativeReceipt& receipt) {
  w.u32(receipt.market); w.u32(receipt.signer); w.u64(receipt.term); w.bytes(receipt.base,32);
  w.u64(receipt.leaves); w.bytes(receipt.tree,32);
  w.u64(receipt.arrival.size); w.bytes(receipt.arrival.root,32); w.bytes(receipt.arrival.after,32);
  w.bytes(receipt.signature,64);
#if TC_FORMAT_B
  w.u64(receipt.view); w.u64(receipt.first);
#endif
}
TC_FN void decode_window_head(wire::Reader& r, TentativeReceipt& receipt) {
  receipt = {}; receipt.market = r.u32(); receipt.signer = r.u32(); receipt.term = r.u64(); r.bytes(receipt.base,32);
  receipt.leaves = r.u64(); r.bytes(receipt.tree,32);
  receipt.arrival.size = r.u64(); r.bytes(receipt.arrival.root,32); r.bytes(receipt.arrival.after,32);
  r.bytes(receipt.signature,64);
#if TC_FORMAT_B
  receipt.view = r.u64(); receipt.first = r.u64();
#endif
}
TC_FN void encode_window_leaf(wire::Writer& w, const TentativeReceipt& receipt) {
#if TC_FORMAT_B
  w.bytes(receipt.request,32); encode_result(w,receipt.result);
#else
  w.bytes(receipt.request,32); w.bytes(receipt.state,32); encode_result(w,receipt.result);
#endif
  w.u64(receipt.arrival.number); w.u64(receipt.arrival.slot);
}
// A leaf into a receipt that already holds the window's head.
TC_FN void decode_window_leaf(wire::Reader& r, TentativeReceipt& receipt, uint64_t index) {
#if TC_FORMAT_B
  r.bytes(receipt.request,32); decode_result(r,receipt.result);
#else
  r.bytes(receipt.request,32); r.bytes(receipt.state,32); decode_result(r,receipt.result);
#endif
  receipt.arrival.number = r.u64(); receipt.arrival.slot = r.u64();
  receipt.index = index; receipt.path_count = 0;
}
#if TC_FORMAT_B
// Format 5 (plan I5): the receipt leaf is merkle::b::receipt_leaf(event leaf,
// arrival number, ring slot). The event leaf binds the request hash, the fills
// and the outcome head (with the position); the result carries it twice
// (trade.digest, D9, and history), and both must be it. Where the receipt holds
// everything the leaf is made of (an event with no fills: a control event, or
// a trade that did not fill), the leaf is made again from the request and the
// head, so a receipt cannot show another outcome than the one signed. A trade
// with fills: the receipt carries the leaf, not the fills (not kept past the
// matcher before S5a's step); its outcome fields are bound only through it.
static __device__ __noinline__ bool receipt_fields_bound(const TentativeReceipt& receipt, ReceiptScratch& scratch) {
  if (!equal(receipt.result.trade.digest, receipt.result.history, 32)) return false;
#if !defined(TC_BREAK_B_RECEIPT_LEAF_UNMATCHED)
  if (!receipt.result.trade.fills) {
    if (!merkle::b::event_leaf(receipt.request, nullptr, 0, &receipt.result.trade, merkle::b::RUNTIME_LEAF, scratch.message) ||
        !equal(scratch.message, receipt.result.history, 32)) return false;
  }
#endif
  return receipt.result.trade.position == receipt.result.position;
}
static __device__ __noinline__ bool receipt_leaf(const TentativeReceipt& receipt, ReceiptScratch& scratch, uint8_t out[32]) {
#if defined(TC_BREAK_B_RECEIPT_FILLS_UNBOUND)
  // Broken build: the leaf over the request and the outcome head, not the event leaf (no fills).
  Sha256 h; sha_init(&h); sha_update(&h, merkle::b::RECEIPT_LEAF_DOMAIN, 32); sha_update(&h, receipt.request, 32);
  merkle::b::outcome_head(&receipt.result.trade, scratch.message); sha_update(&h, scratch.message, 32);
  merkle::b::put_le(scratch.message, receipt.arrival.number, 8); merkle::b::put_le(scratch.message + 8, uint32_t(receipt.arrival.slot), 4);
  sha_update(&h, scratch.message, 12); sha_final(&h, out);
#elif defined(TC_BREAK_B_RECEIPT_ARRIVAL_UNBOUND)
  merkle::b::receipt_leaf(receipt.result.history, 0, 0, out);
#else
  merkle::b::receipt_leaf(receipt.result.history, receipt.arrival.number, uint32_t(receipt.arrival.slot), out);
#endif
  (void)scratch; return receipt.arrival.slot <= UINT32_MAX;
}
#else
// A leaf's hash. Leaves have their own domain, so a leaf is never a node.
static __device__ __noinline__ bool receipt_leaf(const TentativeReceipt& receipt, ReceiptScratch& scratch, uint8_t out[32]) {
  wire::Writer w{scratch.message,sizeof(scratch.message),0,true};
  const uint8_t domain[32] = "amoeba/tensor/receipt-leaf/v1";
  w.bytes(domain,32); encode_leaf(w,receipt);
  if (!w.ok) return false;
  Sha256 h; sha_init(&h); sha_update(&h,w.data,w.used); sha_final(&h,out);
  return true;
}
#endif
// The tree over leaves [first, first+count): RFC 6962's shape and the
// commitment's node rule (commitment format 2), as the transcript is.
static __device__ __noinline__ void receipt_subtree(const uint8_t (*leaves)[32], uint32_t first, uint32_t count, uint8_t out[32]) {
#if TC_S5B
  // S5b: one peak per bit of the count; 7 peaks hold at most 127 leaves, so a
  // window of 128 lost its last leaf here (measured, rt5b128g: reason 9 for every leaf).
#ifdef TC_BREAK_S5B_PEAKS
  merkle::Accumulator<7> t; merkle::transcript_init(t);
#else
  merkle::Accumulator<RECEIPT_PATH + 1> t; merkle::transcript_init(t);
#endif
#else
  merkle::Accumulator<7> t; merkle::transcript_init(t);
#endif
  for (uint32_t i = 0; i < count; ++i) merkle::transcript_append(t, leaves[first+i]);
  merkle::transcript_tree(t, out);
}
// The audit path of leaf `index` among `count` (RFC 6962 section 2.1.1), from
// the leaf up, as merkle::inclusion_tree walks it.
static __device__ __noinline__ bool receipt_path(const uint8_t (*leaves)[32], uint32_t count, uint32_t index,
                                                 uint8_t path[RECEIPT_PATH][32], uint32_t& path_count) {
  if (!count || count > RECEIPT_LEAVES || index >= count) return false;
  uint8_t stack[RECEIPT_PATH][32]; uint32_t depth = 0, first = 0, n = count, m = index;
  while (n > 1) {
    uint32_t k = 1; while (k * 2 < n) k *= 2;   // the largest power of two below n
    if (depth == RECEIPT_PATH) return false;
    if (m < k) { receipt_subtree(leaves, first + k, n - k, stack[depth++]); n = k; }
    else { receipt_subtree(leaves, first, k, stack[depth++]); first += k; m -= k; n -= k; }
  }
  path_count = depth;
  for (uint32_t i = 0; i < depth; ++i) copy32(path[i], stack[depth-1-i]);
  return true;
}
TC_FN uint32_t tentative_signed_bytes(ReceiptScratch& scratch, const uint8_t genesis[32], const TentativeReceipt& receipt) {
  wire::Writer w{scratch.message,sizeof(scratch.message),0,true};
  const uint8_t domain[32] = TC_HOT_RECEIPT_DOMAIN;
  w.bytes(domain,32); w.bytes(genesis,32); encode_head(w,receipt);
  return w.ok ? w.used : 0;
}
// Anyone's check of one receipt: its leaf is under the head's tree, and the
// head is signed by the hot key that the leader of the receipt's term
// (term_leader, the fixed rotating order) was granted for receipts.
// `crypto` is unused since format 3 (no Falcon here); kept for the callers.
#if TC_COLLATERAL
// The kinds a receipt can carry: the signed requests, the settlement layer's
// import, and the collateral layer's cash request (auth::CASH).
TC_FN bool receipt_kind_known(uint32_t kind) {
#if TC_MAKER_SLOTS
  if (kind >= auth::GRANT && kind <= auth::SLOT_DISABLE) return true;
#else
  if (kind >= auth::GRANT && kind <= auth::TRADE) return true;
#endif
#if TC_SETTLEMENT
  if (kind == settle::IMPORT_KIND) return true;
#endif
  // A deposit the validators observed (protocol/bridge_chain.cuh, kind 12; docs/bridge.md).
#if TC_MARKET_TRANSFER
  if (kind == 13u) return true;
#endif
#if TC_SPOT || TC_UNIFIED
  if (kind == 23u) return true;   // a spot market's observed AMBA (bridge_chain.cuh, kind 12's form); the unified rows'
#endif
  if (kind == 12u) return true;
  // A grant naming its scheme (auth_wire.cuh GRANT_KEYED; docs/keys-and-identity.md).
  if (kind == auth::GRANT_KEYED) return true;
  // Root pairs (docs/keys-and-identity.md): a piece of a backup signature, a root change, an OPEN of a pair.
  if (kind == auth::SLH_PART || kind == auth::ROOT_CHANGE || kind == auth::OPEN_PAIR) return true;
#if TC_WORM_GUARD
  if (kind == worm::WORM_KIND || kind == worm::PLACE_KIND) return true;
#endif
#if TC_WORM_VM
  // Worm VM v2 (auth_wire.cuh 19-22): parts, registrations, controls and the leader's TICK rows (with their
  // placements' positions).
  if (auth::worm_vm_kind(kind)) return true;
  // WORM_FUND (23): bridged AMBA into an owner's worm-stake funds (docs/worm.md).
  if (kind == auth::WORM_FUND) return true;
#endif
  return kind == auth::CASH;
}
#endif
// `checked` (optional, 32 bytes the caller keeps): the key of the last head
// whose signature this caller found valid (docs/receipts.md).
// A window's receipts share one head and one signature, so a follower checked
// the same signature 32 times. The key binds the exact signed bytes, the
// signature and the signer's granted key, so a head found valid once is valid
// again; the leaf and its path are checked every time.
#if TC_S5C_HEAD_CACHE
// S5c: the head keys found valid, the last HEAD_KEYS of them (one ring for the
// runtime: a key binds the signer's granted key, its purposes, the exact signed
// bytes and the signature, so a head valid for one validator is valid for
// all). The one-key `checked` cache missed whenever pieces of different
// windows or single receipts interleaved (r63: 5.0 M cycles a piece, about one
// hot-key verification each). Hits and misses: tc_head_cache_counts.
constexpr uint32_t HEAD_KEYS = 64;
__device__ uint8_t tc_head_keys[HEAD_KEYS][32];
__device__ uint32_t tc_head_next;
__device__ unsigned long long tc_head_cache_counts[2];
static __device__ __noinline__ bool head_known(const uint8_t* checked, const uint8_t key[32]) {
  if (equal(key, checked, 32)) { atomicAdd(&tc_head_cache_counts[0], 1ull); return true; }
  for (uint32_t i = 0; i < HEAD_KEYS; ++i) if (equal(key, tc_head_keys[i], 32)) { atomicAdd(&tc_head_cache_counts[0], 1ull); return true; }
  atomicAdd(&tc_head_cache_counts[1], 1ull); return false;
}
static __device__ __noinline__ void head_remember(uint8_t* checked, const uint8_t key[32]) {
  copy32(checked, key); copy32(tc_head_keys[tc_head_next % HEAD_KEYS], key); tc_head_next = (tc_head_next + 1) % HEAD_KEYS;
}
#endif
template<uint32_t N>
static __device__ __noinline__ void receipt_head_key(const Committee<N>& committee, uint32_t signer, const uint8_t* signed_bytes,
                                                     uint32_t length, const uint8_t signature[64], uint8_t out[32] TC_ND_VIEW_PARAM) {
  const uint8_t domain[32] = "amoeba/tensor/checked-head/v1";
#if TC_NODISK
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, hot_key_at(committee, signer, view), 32);
#else
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, committee.hot[signer], 32);
#endif
  uint8_t purposes[8]; auth::write64(purposes, committee.hot_purposes[signer]); sha_update(&h, purposes, 8);
  sha_update(&h, signed_bytes, length); sha_update(&h, signature, 64); sha_final(&h, out);
}
template<uint32_t N>
static __device__ __noinline__ bool verify_tentative(const Committee<N>& committee, uint32_t market,
                                                    const TentativeReceipt& receipt, ReceiptScratch& scratch,
                                                    CryptoScratch& crypto, uint8_t* checked = nullptr) { TC_ROUND_SPAN(CHECKING);
#if TC_S5C_DIAG_CHECKS
  TC_CHECK_SITE(3);
#endif

  (void)crypto;
  if (receipt.market != market || receipt.signer != term_leader<N>(receipt.term) ||
      !receipt.leaves || receipt.leaves > RECEIPT_LEAVES || receipt.index >= receipt.leaves ||
      receipt.path_count > RECEIPT_PATH ||
#if TC_COLLATERAL
      // Collateral: a cash request's receipt (kind auth::CASH) is one too.
      !receipt.result.position || !receipt_kind_known(receipt.result.kind) ||
#elif TC_SETTLEMENT
      // An import's receipt (kind settle::IMPORT_KIND) is a receipt like any other.
      !receipt.result.position || receipt.result.kind < auth::GRANT ||
      (receipt.result.kind > LAST_REQUEST_KIND &&
       receipt.result.kind != settle::IMPORT_KIND && receipt.result.kind != auth::GRANT_KEYED &&
       receipt.result.kind != auth::SLH_PART && receipt.result.kind != auth::ROOT_CHANGE &&
       receipt.result.kind != auth::OPEN_PAIR) ||
#elif TC_MAKER_SLOTS
      !receipt.result.position || receipt.result.kind < auth::GRANT || receipt.result.kind > auth::SLOT_DISABLE ||
#else
      !receipt.result.position || receipt.result.kind < auth::GRANT || receipt.result.kind > auth::TRADE ||
#endif
      receipt.arrival.number >= receipt.arrival.size) return false;
#if TC_FORMAT_B
  // Format 5: the leaf's position is the step's first plus its index, and the
  // receipt's fields are the leaf's.
  if (receipt.first > UINT64_MAX - receipt.index || receipt.result.position != receipt.first + receipt.index ||
      !receipt_fields_bound(receipt, scratch)) return false;
#endif
  uint8_t leaf[32], tree[32];
  if (!receipt_leaf(receipt,scratch,leaf) ||
      !merkle::inclusion_tree(leaf,receipt.index,receipt.leaves,receipt.path,receipt.path_count,tree) ||
      !equal(tree,receipt.tree,32)) return false;
  auto length = tentative_signed_bytes(scratch,committee.genesis,receipt);
  if (!length) return false;
  uint8_t key[32];
  if (checked) {
    receipt_head_key(committee,receipt.signer,scratch.message,length,receipt.signature,key TC_ND_VIEW(receipt.view));
#if TC_S5C_HEAD_CACHE
    if (head_known(checked,key)) return true;
#else
    if (equal(key,checked,32)) return true;
#endif
  }
  if (!hot_verify(committee,receipt.signer,HOT_RECEIPTS,scratch.message,length,receipt.signature,scratch.hot TC_ND_VIEW(receipt.view))) return false;
#if TC_S5C_HEAD_CACHE
  if (checked) head_remember(checked,key);
#else
  if (checked) copy32(checked,key);
#endif
  return true;
}
#if TC_S5B && TC_FORMAT_B && !TC_SETTLEMENT && !TC_MAKER_SLOTS
// S5b diagnostic: which of verify_tentative's checks a receipt fails (0: none).
// 1 market/signer, 2 leaves/index, 3 path_count, 4 position/kind, 5 arrival
// number >= size, 6 first/index, 7 fields bound, 8 leaf, 9 path/tree,
// 10 signed bytes, 11 signature.
template<uint32_t N>
static __device__ __noinline__ uint32_t s5b_receipt_reason(const Committee<N>& committee, uint32_t market,
                                                          const TentativeReceipt& receipt, ReceiptScratch& scratch) {
  if (receipt.market != market || receipt.signer != term_leader<N>(receipt.term)) return 1;
  if (!receipt.leaves || receipt.leaves > RECEIPT_LEAVES || receipt.index >= receipt.leaves) return 2;
  if (receipt.path_count > RECEIPT_PATH) return 3;
  if (!receipt.result.position || receipt.result.kind < auth::GRANT || receipt.result.kind > auth::TRADE) return 4; // the build without slots or settlement
  if (receipt.arrival.number >= receipt.arrival.size) return 5;
  if (receipt.first > UINT64_MAX - receipt.index || receipt.result.position != receipt.first + receipt.index) return 6;
  if (!receipt_fields_bound(receipt, scratch)) return 7;
  uint8_t leaf[32], tree[32];
  if (!receipt_leaf(receipt,scratch,leaf)) return 8;
  if (!merkle::inclusion_tree(leaf,receipt.index,receipt.leaves,receipt.path,receipt.path_count,tree) || !equal(tree,receipt.tree,32)) return 9;
  auto length = tentative_signed_bytes(scratch,committee.genesis,receipt);
  if (!length) return 10;
  if (!hot_verify(committee,receipt.signer,HOT_RECEIPTS,scratch.message,length,receipt.signature,scratch.hot TC_ND_VIEW(receipt.view))) return 11;
  return 0;
}
#endif
// A window's head, checked once for all its leaves: its fields, the tree over
// `leaves` (the hashes of every leaf of the window, in order) equal to the
// head's, and the head's signature (`checked` as in verify_tentative).
template<uint32_t N>
static __device__ __noinline__ bool verify_window(const Committee<N>& committee, uint32_t market, const TentativeReceipt& head,
                                                 const uint8_t (*leaves)[32], uint32_t count, ReceiptScratch& scratch,
                                                 uint8_t* checked) { TC_ROUND_SPAN(CHECKING);
#if TC_S5C_DIAG_CHECKS
  TC_CHECK_SITE(4);
#endif

  if (head.market != market || head.signer != term_leader<N>(head.term) || !count || head.leaves != count ||
      count > RECEIPT_LEAVES) return false;
  uint8_t tree[32]; receipt_subtree(leaves,0,count,tree);
  if (!equal(tree,head.tree,32)) return false;
  auto length = tentative_signed_bytes(scratch,committee.genesis,head);
  if (!length) return false;
  uint8_t key[32];
  if (checked) {
    receipt_head_key(committee,head.signer,scratch.message,length,head.signature,key TC_ND_VIEW(head.view));
#if TC_S5C_HEAD_CACHE
    if (head_known(checked,key)) return true;
#else
    if (equal(key,checked,32)) return true;
#endif
  }
  if (!hot_verify(committee,head.signer,HOT_RECEIPTS,scratch.message,length,head.signature,scratch.hot TC_ND_VIEW(head.view))) return false;
#if TC_S5C_HEAD_CACHE
  if (checked) head_remember(checked,key);
#else
  if (checked) copy32(checked,key);
#endif
  return true;
}
#if TC_RECEIPT_PIECES
// ---- A window in pieces (S5b; rulebook tests/format_b_model.py, piece_*) ----
// Piece j of a window of L leaves holds leaves [jP, min((j+1)P, L)), P =
// RECEIPT_PIECE (a power of two). In the RFC 6962 shape every such range is a
// node of the head's tree, and the tree over the pieces' roots (as leaves) is
// the head's tree; so a piece carries its first leaf index, the sibling hashes
// from its root up (the top of its first leaf's path), then its leaves. On the
// wire, after the count and the requests flag: u32 first, u32 path count, the
// path, the leaves. A whole window of at most P leaves is one piece with no path.
constexpr uint32_t RECEIPT_PIECE = TC_RECEIPT_PIECE;
static_assert(RECEIPT_PIECE && !(RECEIPT_PIECE & (RECEIPT_PIECE - 1)), "a piece is a power of two of leaves");
struct WindowPiece { uint32_t first, path_count; uint8_t path[RECEIPT_PATH][32]; };
// Levels of a window's tree inside a piece of `count` leaves (the length of
// its first leaf's path within the piece).
TC_FN uint32_t piece_levels(uint32_t count) { uint32_t d = 0; while (d < 31 && (1u << d) < count) ++d; return d; }
TC_FN void encode_window_piece(wire::Writer& w, uint32_t first, uint32_t path_count, const uint8_t (*path)[32]) {
  w.u32(first); w.u32(path_count);
  for (uint32_t i = 0; i < path_count; ++i) w.bytes(path[i], 32);
}
TC_FN void decode_window_piece(wire::Reader& r, WindowPiece& p) {
  p.first = r.u32(); p.path_count = r.u32();
  if (p.path_count > RECEIPT_PATH) { r.ok = false; p.path_count = 0; return; }
  for (uint32_t i = 0; i < p.path_count; ++i) r.bytes(p.path[i], 32);
}
// The piece fields read past (diagnostic readers that do not check them).
TC_FN uint32_t skip_window_piece(wire::Reader& r) {
  const uint32_t first = r.u32(), count = r.u32();
  if (!r.ok || count > RECEIPT_PATH || r.size - r.used < count * 32) r.ok = false; else r.used += count * 32;
  return first;
}
// A piece's place in its window: aligned, inside it, and exactly as long as
// the rule makes it (the last one holds the rest).
TC_FN bool piece_shape(uint64_t leaves, uint32_t first, uint32_t count) {
  if (!leaves || leaves > RECEIPT_LEAVES || first % RECEIPT_PIECE || first >= leaves) return false;
  const uint64_t rest = leaves - first;
  return count == (rest < RECEIPT_PIECE ? rest : RECEIPT_PIECE);
}
// verify_window for one piece: `leaves` are the hashes of the piece's leaves;
// their subtree, with the piece's path at piece index first / P among the
// window's pieces, must be the head's tree; then the head's signature (once).
template<uint32_t N>
static __device__ __noinline__ bool verify_piece(const Committee<N>& committee, uint32_t market, const TentativeReceipt& head,
                                                const uint8_t (*leaves)[32], uint32_t count, const WindowPiece& piece,
                                                ReceiptScratch& scratch, uint8_t* checked) { TC_ROUND_SPAN(CHECKING);
#if TC_S5C_DIAG_CHECKS
  TC_CHECK_SITE(5);
#endif

  if (head.market != market || head.signer != term_leader<N>(head.term) || !piece_shape(head.leaves, piece.first, count) ||
      piece.path_count > RECEIPT_PATH) return false;
  uint8_t root[32], tree[32]; receipt_subtree(leaves, 0, count, root);
  const uint64_t pieces = (head.leaves + RECEIPT_PIECE - 1) / RECEIPT_PIECE;
#ifdef TC_BREAK_PIECE_POSITION
  // Broken build: a piece is checked at the place after its own.
  const uint64_t at = (piece.first / RECEIPT_PIECE + 1) % pieces;
#else
  const uint64_t at = piece.first / RECEIPT_PIECE;
#endif
#ifdef TC_BREAK_PIECE_SIBLING
  // Broken build (with the leader's altered sibling, actor.cuh emit_window):
  // the path is not checked against the head's tree.
  (void)at; (void)tree;
#else
  if (!merkle::inclusion_tree(root, at, pieces, piece.path, piece.path_count, tree) || !equal(tree, head.tree, 32)) return false;
#endif
  auto length = tentative_signed_bytes(scratch, committee.genesis, head);
  if (!length) return false;
  uint8_t key[32];
  if (checked) {
    receipt_head_key(committee, head.signer, scratch.message, length, head.signature, key TC_ND_VIEW(head.view));
#if TC_S5C_HEAD_CACHE
    if (head_known(checked,key)) return true;
#else
    if (equal(key, checked, 32)) return true;
#endif
  }
  if (!hot_verify(committee, head.signer, HOT_RECEIPTS, scratch.message, length, head.signature, scratch.hot TC_ND_VIEW(head.view))) return false;
#if TC_S5C_HEAD_CACHE
  if (checked) head_remember(checked,key);
#else
  if (checked) copy32(checked, key);
#endif
  return true;
}
#endif
// A leaf's own checks once its window is verified (verify_tentative's, but
// for the path): a result that can be a receipt's, and an arrival number
// inside the signed log.
#if TC_FORMAT_B
// Format 5: also the leaf's position (the head's first plus its index) and
// its fields bound to its leaf (receipt_fields_bound).
static __device__ __noinline__ bool window_leaf_bound(const TentativeReceipt& r, ReceiptScratch& scratch) {
  return r.first <= UINT64_MAX - r.index && r.result.position == r.first + r.index && receipt_fields_bound(r, scratch);
}
#endif
TC_FN bool window_leaf_valid(const TentativeReceipt& r) {
#if TC_COLLATERAL
  return r.result.position && receipt_kind_known(r.result.kind) && r.arrival.number < r.arrival.size;
#elif TC_SETTLEMENT
  return r.result.position && r.result.kind >= auth::GRANT &&
         (r.result.kind <= LAST_REQUEST_KIND || r.result.kind == settle::IMPORT_KIND || r.result.kind == auth::GRANT_KEYED ||
          r.result.kind == auth::SLH_PART || r.result.kind == auth::ROOT_CHANGE || r.result.kind == auth::OPEN_PAIR) &&
         r.arrival.number < r.arrival.size;
#elif TC_MAKER_SLOTS
  return r.result.position && r.result.kind >= auth::GRANT && r.result.kind <= auth::SLOT_DISABLE && r.arrival.number < r.arrival.size;
#else
  return r.result.position && r.result.kind >= auth::GRANT && r.result.kind <= auth::TRADE && r.arrival.number < r.arrival.size;
#endif
}
// The leaf of the event the state `execution` ends with: its request, result
// and state root, and where the request arrived (number and slot of `arrival`).
template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ bool tentative_leaf(const auth::Genesis<R>& genesis, const auth::State<R,S,H>& execution,
                                                   const Arrival& arrival, TentativeReceipt& receipt,
                                                   const uint8_t* known_root = nullptr) {
  auto kept = auth::receipt_at(execution, execution.market.executed);
  if (!kept) return false;
  receipt.market = execution.market.market;
  receipt.arrival.number = arrival.number; receipt.arrival.slot = arrival.slot;
  receipt.result = kept->result; copy32(receipt.request,kept->request);
#if TC_FORMAT_B
  // Format 5: no state root in a receipt (the leaf is the event's).
  (void)genesis; (void)known_root;
#if defined(TC_RECEIPT_COUNTERS)
  // TEST ONLY (mutant bit 0): a lying leader. Leaf and digest stay equal, so
  // the receipt is well formed and verifies; only the comparison with an
  // honest execution can tell.
  if ((tc_receipt_mutant & 1) && receipt.result.trade.fills) {
    receipt.result.history[0] ^= 1; receipt.result.trade.digest[0] ^= 1;
#if TC_LYING_PROOF
    tc_receipt_lied[receipt.result.position % 4096] = receipt.result.position << 8 | 1;
#endif
  }
#if TC_LYING_PROOF
  if ((tc_receipt_mutant & 16) && receipt.result.kind == auth::TRADE && !receipt.result.trade.fills) {
    receipt.result.trade.rested += 1;
    if (!merkle::b::event_leaf(receipt.request, nullptr, 0, &receipt.result.trade, merkle::b::RUNTIME_LEAF,
                               receipt.result.trade.digest)) return false;
    copy32(receipt.result.history, receipt.result.trade.digest);
    tc_receipt_lied[receipt.result.position % 4096] = receipt.result.position << 8 | 1;
  }
#endif
#endif
  return true;
#else
  // known_root: this exact state's root, already computed where it was produced.
  if (known_root) copy32(receipt.state,known_root);
  else if (!auth::commitment(execution,genesis,receipt.state)) return false;
  return true;
#endif
}
// The head of a window of `count` leaves, signed once with the leader's hot
// key. `receipts[i]` hold the leaves (tentative_leaf); `leaves` gets their
// hashes. Then each receipt takes the head, the signature and its own path
// (window_receipt), which a window may do on parallel lanes.
template<uint32_t N>
static __device__ __noinline__ bool sign_window(const uint8_t genesis_id[32], const Committee<N>& committee,
                                                uint64_t term, const uint8_t base[32], uint32_t signer,
                                                const HotKey& key, const Arrival& head,
                                                TentativeReceipt* receipts, uint32_t count,
#if TC_FORMAT_B
                                                uint8_t (*leaves)[32], ReceiptScratch& scratch, uint64_t view = 0) {
#else
                                                uint8_t (*leaves)[32], ReceiptScratch& scratch) {
#endif
  if (!count || count > RECEIPT_LEAVES || signer != term_leader<N>(term)) return false;
  for (uint32_t i = 0; i < count; ++i) if (!receipt_leaf(receipts[i],scratch,leaves[i])) return false;
  auto& first = receipts[0];
#if TC_FORMAT_B
  // Format 5: the step's leaves are consecutive positions from the first.
  for (uint32_t i = 0; i < count; ++i) if (receipts[i].result.position != receipts[0].result.position + i) return false;
  first.view = view; first.first = receipts[0].result.position;
#endif
  first.term = term; first.signer = signer; copy32(first.base,base); first.leaves = count;
  receipt_subtree(leaves,0,count,first.tree);
  first.arrival.size = head.size; copy32(first.arrival.root,head.root); copy32(first.arrival.after,head.after);
  first.arrival.layout = 0;
  auto length = tentative_signed_bytes(scratch,genesis_id,first);
  return length && hot_sign(committee,signer,key,HOT_RECEIPTS,scratch.message,length,first.signature,scratch.hot TC_ND_VIEW(first.view));
}
// Receipt `index` of a signed window: the head and signature of receipts[0],
// its own leaf, its path. Checked as any receipt is before it is sent.
template<uint32_t N>
static __device__ __noinline__ bool window_receipt(const Committee<N>& committee, TentativeReceipt* receipts,
                                                   uint32_t count, uint32_t index, const uint8_t (*leaves)[32],
                                                   ReceiptScratch& scratch, CryptoScratch& crypto) {
  if (index >= count) return false;
  const auto& first = receipts[0]; auto& r = receipts[index];
  if (index) {
    r.term = first.term; r.signer = first.signer; copy32(r.base,first.base); r.leaves = first.leaves;
    copy32(r.tree,first.tree); r.arrival.size = first.arrival.size; copy32(r.arrival.root,first.arrival.root);
    copy32(r.arrival.after,first.arrival.after); r.arrival.layout = 0;
#if TC_FORMAT_B
    r.view = first.view; r.first = first.first;
#endif
    for (unsigned i = 0; i < 64; ++i) r.signature[i] = first.signature[i];
  }
  r.index = index;
  return receipt_path(leaves,count,index,r.path,r.path_count) && verify_tentative(committee,r.market,r,scratch,crypto);
}
#if defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE
#if !TC_FORMAT_B
#error "TC_LANE_WINDOW_TREE is written for format B"
#endif
// A window's tree built ONCE (the perfect aligned blocks, level by
// level, side by side on the grid), and every root and path read from it. The same RFC 6962
// shape and node rule as receipt_subtree / receipt_path (the transcript accumulator), so the
// same bytes: a perfect aligned block of 2^j leaves is the pairwise tree of its leaves; any
// other range [a, a + len) is H(block(a, k), range(a + k, len - k)), k the largest power of
// two below len. Level 0 is `leaves` (n hashes); level j >= 1 (n >> j blocks) at
// `nodes[level_at(n, j) + i]`, level_at(n, 1) = 0.
TC_FN uint32_t window_level_at(uint32_t n, uint32_t j) { uint32_t o = 0; for (uint32_t l = 1; l < j; ++l) o += n >> l; return o; }
TC_FN const uint8_t* window_block(const uint8_t (*leaves)[32], const uint8_t (*nodes)[32], uint32_t n, uint32_t a, uint32_t j) {
  return j ? nodes[window_level_at(n, j) + (a >> j)] : leaves[a];
}
// One level of blocks: block i of level j (j >= 1) from its two halves; rank r of `ranks` takes i = r, r + ranks, ...
TC_FN void window_level(const uint8_t (*leaves)[32], uint8_t (*nodes)[32], uint32_t n, uint32_t j, uint32_t r, uint32_t ranks) {
  const uint32_t width = n >> j;
  for (uint32_t i = r; i < width; i += ranks)
    merkle::node_hash(window_block(leaves, nodes, n, 2 * i << (j - 1), j - 1), window_block(leaves, nodes, n, (2 * i + 1) << (j - 1), j - 1),
                      nodes[window_level_at(n, j) + i]);
}
// The tree over [a, a + len) (len >= 1, a aligned as the RFC splits leave it), from the built levels.
static __device__ __noinline__ void window_range(const uint8_t (*leaves)[32], const uint8_t (*nodes)[32], uint32_t n,
                                                 uint32_t a, uint32_t len, uint8_t out[32]) {
  // The blocks the range splits into, largest first; folded from the right (transcript_tree's order).
  uint32_t at[32], lv[32], m = 0;
  while (len) {
    uint32_t j = 0; while ((2u << j) <= len && (2u << j) != 0) ++j;  // 2^j: the largest power of two <= len
    if ((1u << j) == len) { at[m] = a; lv[m++] = j; break; }
    uint32_t k = 1u << j; if (k == len) k >>= 1;
    at[m] = a; lv[m++] = j; a += k; len -= k;
  }
  merkle::copy32(out, window_block(leaves, nodes, n, at[m - 1], lv[m - 1]));
  for (uint32_t i = m - 1; i-- > 0;) merkle::node_hash(window_block(leaves, nodes, n, at[i], lv[i]), out, out);
}
// receipt_path from the built levels.
static __device__ __noinline__ bool window_path(const uint8_t (*leaves)[32], const uint8_t (*nodes)[32], uint32_t count, uint32_t index,
                                                uint8_t path[RECEIPT_PATH][32], uint32_t& path_count) {
  if (!count || count > RECEIPT_LEAVES || index >= count) return false;
  uint8_t stack[RECEIPT_PATH][32]; uint32_t depth = 0, first = 0, n = count, m = index;
  while (n > 1) {
    uint32_t k = 1; while (k * 2 < n) k *= 2;
    if (depth == RECEIPT_PATH) return false;
    if (m < k) { window_range(leaves, nodes, count, first + k, n - k, stack[depth++]); n = k; }
    else { window_range(leaves, nodes, count, first, k, stack[depth++]); first += k; m -= k; n -= k; }
  }
  path_count = depth;
  for (uint32_t i = 0; i < depth; ++i) copy32(path[i], stack[depth-1-i]);
  return true;
}
// sign_window with the leaves already hashed and the levels built: the same checks, head and signature.
template<uint32_t N>
static __device__ __noinline__ bool sign_window_built(const uint8_t genesis_id[32], const Committee<N>& committee,
                                                      uint64_t term, const uint8_t base[32], uint32_t signer,
                                                      const HotKey& key, const Arrival& head, TentativeReceipt* receipts, uint32_t count,
                                                      const uint8_t (*leaves)[32], const uint8_t (*nodes)[32], bool leaves_ok,
                                                      ReceiptScratch& scratch, uint64_t view) {
  if (!count || count > RECEIPT_LEAVES || signer != term_leader<N>(term)) return false;
  if (!leaves_ok) return false;
  auto& first = receipts[0];
  for (uint32_t i = 0; i < count; ++i) if (receipts[i].result.position != receipts[0].result.position + i) return false;
  first.view = view; first.first = receipts[0].result.position;
  first.term = term; first.signer = signer; copy32(first.base,base); first.leaves = count;
  window_range(leaves, nodes, count, 0, count, first.tree);
  first.arrival.size = head.size; copy32(first.arrival.root,head.root); copy32(first.arrival.after,head.after);
  first.arrival.layout = 0;
  auto length = tentative_signed_bytes(scratch,genesis_id,first);
  return length && hot_sign(committee,signer,key,HOT_RECEIPTS,scratch.message,length,first.signature,scratch.hot TC_ND_VIEW(first.view));
}
// window_receipt with its path read from the built levels.
template<uint32_t N>
static __device__ __noinline__ bool window_receipt_built(const Committee<N>& committee, TentativeReceipt* receipts,
                                                         uint32_t count, uint32_t index, const uint8_t (*leaves)[32], const uint8_t (*nodes)[32],
                                                         ReceiptScratch& scratch, CryptoScratch& crypto) {
  if (index >= count) return false;
  const auto& first = receipts[0]; auto& r = receipts[index];
  if (index) {
    r.term = first.term; r.signer = first.signer; copy32(r.base,first.base); r.leaves = first.leaves;
    copy32(r.tree,first.tree); r.arrival.size = first.arrival.size; copy32(r.arrival.root,first.arrival.root);
    copy32(r.arrival.after,first.arrival.after); r.arrival.layout = 0;
    r.view = first.view; r.first = first.first;
    for (unsigned i = 0; i < 64; ++i) r.signature[i] = first.signature[i];
  }
  r.index = index;
  return window_path(leaves,nodes,count,index,r.path,r.path_count) && verify_tentative(committee,r.market,r,scratch,crypto);
}
#endif
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
#if !(defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE) || !TC_RECEIPT_PIECES
#error "TC_LANE_WINDOW_LEAVES needs TC_LANE_WINDOW_TREE and receipt pieces"
#endif
#if defined(TC_BREAK_B_RECEIPT_LEAF_UNMATCHED) || defined(TC_BREAK_B_RECEIPT_FILLS_UNBOUND) || defined(TC_BREAK_B_RECEIPT_ARRIVAL_UNBOUND) || defined(TC_BREAK_PIECE_POSITION) || defined(TC_BREAK_PIECE_SIBLING) || TC_S5C_DIAG_FATE || TC_S5C_DIAG_SKIPS || TC_S5C_DIAG_CHECKS || TC_LYING_PROOF
#error "TC_LANE_WINDOW_LEAVES mirrors the plain leaf checks only"
#endif
// A follower's received window piece, its leaves decoded, checked and
// hashed side by side on the grid (the check job, queued from the receive path as the signature
// precheck is) and the piece's subtree built there; accept_window takes them when they are of
// exactly the message it reads (same bytes, size, place, count), and every leaf passed; else it
// does the lane's loop as before. One record a runtime: keyed by the actor.
constexpr uint32_t WINDOW_LEAF_BYTES = 32 + 116 + 16;  // encode_window_leaf, format B
struct WindowPre {
  const void* owner; const uint8_t* bytes; uint32_t size, base, count, at, failed, ready;
  uint64_t first, arrival_size;
  uint8_t root[32]; uint8_t leaves[RECEIPT_PIECE][32]; uint8_t nodes[RECEIPT_PIECE][32];
};
__device__ WindowPre tc_window_pre;
__device__ unsigned long long tc_window_pre_counts[4];  // queued, taken, fallen back, refused (diagnostic)
// Leaf i of the piece: decode_window_leaf into a receipt holding the head's first and log size,
// then accept_window's checks (window_leaf_valid, window_leaf_bound, receipt_leaf), its hash out.
static __device__ __noinline__ bool window_leaf_pre(const WindowPre& w, uint32_t i, uint8_t out[32]) {
  wire::Reader r{w.bytes, w.base + (i + 1) * WINDOW_LEAF_BYTES, w.base + i * WINDOW_LEAF_BYTES, true};
  TentativeReceipt x = {}; x.first = w.first; x.arrival.size = w.arrival_size;
  decode_window_leaf(r, x, w.at + i);
  if (!r.ok || r.used != w.base + (i + 1) * WINDOW_LEAF_BYTES || !window_leaf_valid(x)) return false;
  if (!(x.first <= UINT64_MAX - x.index && x.result.position == x.first + x.index)) return false;
  if (!equal(x.result.trade.digest, x.result.history, 32)) return false;
  uint8_t m[32];
  if (!x.result.trade.fills && (!merkle::b::event_leaf(x.request, nullptr, 0, &x.result.trade, merkle::b::RUNTIME_LEAF, m) ||
                                !equal(m, x.result.history, 32))) return false;
  if (x.result.trade.position != x.result.position) return false;
  merkle::b::receipt_leaf(x.result.history, x.arrival.number, uint32_t(x.arrival.slot), out);
  return x.arrival.slot <= UINT32_MAX;
}
// verify_piece with the piece's subtree already built (`root`): the same checks otherwise.
template<uint32_t N>
static __device__ __noinline__ bool verify_piece_root(const Committee<N>& committee, uint32_t market, const TentativeReceipt& head,
                                                     const uint8_t root[32], uint32_t count, const WindowPiece& piece,
                                                     ReceiptScratch& scratch, uint8_t* checked) { TC_ROUND_SPAN(CHECKING);
  if (head.market != market || head.signer != term_leader<N>(head.term) || !piece_shape(head.leaves, piece.first, count) ||
      piece.path_count > RECEIPT_PATH) return false;
  uint8_t tree[32];
  const uint64_t pieces = (head.leaves + RECEIPT_PIECE - 1) / RECEIPT_PIECE;
  const uint64_t at = piece.first / RECEIPT_PIECE;
  if (!merkle::inclusion_tree(root, at, pieces, piece.path, piece.path_count, tree) || !equal(tree, head.tree, 32)) return false;
  auto length = tentative_signed_bytes(scratch, committee.genesis, head);
  if (!length) return false;
  uint8_t key[32];
  if (checked) {
    receipt_head_key(committee, head.signer, scratch.message, length, head.signature, key TC_ND_VIEW(head.view));
#if TC_S5C_HEAD_CACHE
    if (head_known(checked,key)) return true;
#else
    if (equal(key, checked, 32)) return true;
#endif
  }
  if (!hot_verify(committee, head.signer, HOT_RECEIPTS, scratch.message, length, head.signature, scratch.hot TC_ND_VIEW(head.view))) return false;
#if TC_S5C_HEAD_CACHE
  if (checked) head_remember(checked,key);
#else
  if (checked) copy32(checked, key);
#endif
  return true;
}
#endif
#if TC_WINDOW_SIGN_WARP
// sign_window up to its signature: the head's fields and
// its signed bytes in scratch.message; the length, 0 for none. The signature is then made by a warp
// (fast::sign_expanded_warp, sign_expanded's bytes) and checked by a warp before any receipt leaves.
template<uint32_t N>
static __device__ __noinline__ uint32_t sign_window_prepare(const uint8_t genesis_id[32], uint64_t term, const uint8_t base[32],
                                                           uint32_t signer, const Arrival& head, TentativeReceipt* receipts,
                                                           uint32_t count,
#if TC_FORMAT_B
                                                           uint8_t (*leaves)[32], ReceiptScratch& scratch, uint64_t view = 0) {
#else
                                                           uint8_t (*leaves)[32], ReceiptScratch& scratch) {
#endif
  if (!count || count > RECEIPT_LEAVES || signer != term_leader<N>(term)) return 0;
  for (uint32_t i = 0; i < count; ++i) if (!receipt_leaf(receipts[i],scratch,leaves[i])) return 0;
  auto& first = receipts[0];
#if TC_FORMAT_B
  for (uint32_t i = 0; i < count; ++i) if (receipts[i].result.position != receipts[0].result.position + i) return 0;
  first.view = view; first.first = receipts[0].result.position;
#endif
  first.term = term; first.signer = signer; copy32(first.base,base); first.leaves = count;
  receipt_subtree(leaves,0,count,first.tree);
  first.arrival.size = head.size; copy32(first.arrival.root,head.root); copy32(first.arrival.after,head.after);
  first.arrival.layout = 0;
  return tentative_signed_bytes(scratch,genesis_id,first);
}
#endif
#if TC_WINDOW_HEAD_WARP
// window_receipt with the head's signature already checked, before release, by a warp
// (tentative_job.cuh): `checked` is that head's key
// (receipt_head_key), so verify_tentative checks this receipt's every other field, its leaf and
// its path to the head's tree, and takes the signature as checked only for exactly that head.
template<uint32_t N>
static __device__ __noinline__ bool window_receipt_checked(const Committee<N>& committee, TentativeReceipt* receipts,
                                                           uint32_t count, uint32_t index, const uint8_t (*leaves)[32],
                                                           ReceiptScratch& scratch, CryptoScratch& crypto, uint8_t* checked) {
  if (index >= count) return false;
  const auto& first = receipts[0]; auto& r = receipts[index];
  if (index) {
    r.term = first.term; r.signer = first.signer; copy32(r.base,first.base); r.leaves = first.leaves;
    copy32(r.tree,first.tree); r.arrival.size = first.arrival.size; copy32(r.arrival.root,first.arrival.root);
    copy32(r.arrival.after,first.arrival.after); r.arrival.layout = 0;
#if TC_FORMAT_B
    r.view = first.view; r.first = first.first;
#endif
    for (unsigned i = 0; i < 64; ++i) r.signature[i] = first.signature[i];
  }
  r.index = index;
  return receipt_path(leaves,count,index,r.path,r.path_count) && verify_tentative(committee,r.market,r,scratch,crypto,checked);
}
#endif
#if defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE && (TC_WINDOW_HEAD_WARP || TC_WINDOW_SIGN_WARP)
// The merge of the lane and latency work: the latency work's warp signing
// and warp check of the leader's window head, on the window-tree path. sign_window_built up to its
// signature (the head over the built tree, its signed bytes in scratch.message; the length, 0 for
// none), and window_receipt_built with the head key the warp checked.
template<uint32_t N>
static __device__ __noinline__ uint32_t sign_window_built_prepare(const uint8_t genesis_id[32], uint64_t term, const uint8_t base[32],
                                                                 uint32_t signer, const Arrival& head, TentativeReceipt* receipts, uint32_t count,
                                                                 const uint8_t (*leaves)[32], const uint8_t (*nodes)[32], bool leaves_ok,
                                                                 ReceiptScratch& scratch, uint64_t view) {
  if (!count || count > RECEIPT_LEAVES || signer != term_leader<N>(term)) return 0;
  if (!leaves_ok) return 0;
  auto& first = receipts[0];
  for (uint32_t i = 0; i < count; ++i) if (receipts[i].result.position != receipts[0].result.position + i) return 0;
  first.view = view; first.first = receipts[0].result.position;
  first.term = term; first.signer = signer; copy32(first.base,base); first.leaves = count;
  window_range(leaves, nodes, count, 0, count, first.tree);
  first.arrival.size = head.size; copy32(first.arrival.root,head.root); copy32(first.arrival.after,head.after);
  first.arrival.layout = 0;
  return tentative_signed_bytes(scratch,genesis_id,first);
}
template<uint32_t N>
static __device__ __noinline__ bool window_receipt_built_checked(const Committee<N>& committee, TentativeReceipt* receipts,
                                                                 uint32_t count, uint32_t index, const uint8_t (*leaves)[32],
                                                                 const uint8_t (*nodes)[32], ReceiptScratch& scratch,
                                                                 CryptoScratch& crypto, uint8_t* checked) {
  if (index >= count) return false;
  const auto& first = receipts[0]; auto& r = receipts[index];
  if (index) {
    r.term = first.term; r.signer = first.signer; copy32(r.base,first.base); r.leaves = first.leaves;
    copy32(r.tree,first.tree); r.arrival.size = first.arrival.size; copy32(r.arrival.root,first.arrival.root);
    copy32(r.arrival.after,first.arrival.after); r.arrival.layout = 0;
    r.view = first.view; r.first = first.first;
    for (unsigned i = 0; i < 64; ++i) r.signature[i] = first.signature[i];
  }
  r.index = index;
  return window_path(leaves,nodes,count,index,r.path,r.path_count) && verify_tentative(committee,r.market,r,scratch,crypto,checked);
}
#endif
// A window of one: the event `execution` ends with, signed alone.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t N>
static __device__ __noinline__ bool sign_tentative(const auth::Genesis<R>& genesis, const Committee<N>& committee,
                                                  const auth::State<R,S,H>& execution, uint64_t term,
                                                  const uint8_t base[32], uint32_t signer, const HotKey& key,
                                                  const Arrival& arrival,
                                                  TentativeReceipt& receipt, ReceiptScratch& scratch, CryptoScratch& crypto,
#if TC_FORMAT_B
                                                  const uint8_t* known_root = nullptr, uint64_t view = 0) { TC_ROUND_SPAN(SIGNING);
#else
                                                  const uint8_t* known_root = nullptr) { TC_ROUND_SPAN(SIGNING);
#endif
  receipt = {};
  uint8_t leaf[1][32];
  return tentative_leaf(genesis,execution,arrival,receipt,known_root) &&
#if TC_FORMAT_B
         sign_window(genesis.id,committee,term,base,signer,key,arrival,&receipt,1,leaf,scratch,view) &&
#else
         sign_window(genesis.id,committee,term,base,signer,key,arrival,&receipt,1,leaf,scratch) &&
#endif
         window_receipt(committee,&receipt,1,0,leaf,scratch,crypto);
}
#if TC_FORMAT_B
// ---- Format 5: what a receipt proves (plan I5, D2, D12; tests/format_b_model.py) ----
// A follower's confirmation of the leader's stream (actor.cuh finish_tentative):
// its own execution of the same request at the same position gave the event
// leaf the leader signed (the leaf binds the outcome and the fills). No state
// root is compared: a receipt has none.
static __device__ __noinline__ bool confirms_leaf(const auth::Result& own, const uint8_t* own_request,
                                                  const TentativeReceipt& r, ReceiptScratch& scratch) {
#if defined(TC_BREAK_B_FOLLOWER_LEAF_UNCHECKED)
  (void)own; (void)own_request; (void)r; (void)scratch; return true;
#else
  return own.position == r.result.position && equal(own_request, r.request, 32) &&
         equal(own.history, r.result.history, 32) && same_result(own, r.result, scratch);
#endif
}
// Two receipts one leader signed for the same market, view and position with
// different event leaves: a proof on their own (D12: the key includes the view).
template<uint32_t N>
static __device__ __noinline__ bool receipt_pair_proof(const Committee<N>& committee, uint32_t market,
                                                      const TentativeReceipt& x, const TentativeReceipt& y,
                                                      ReceiptScratch& scratch, CryptoScratch& crypto) {
  if (!verify_tentative(committee, market, x, scratch, crypto) || !verify_tentative(committee, market, y, scratch, crypto))
    return false;
  if (x.signer != y.signer || x.market != y.market || x.view != y.view) return false;
#if defined(TC_BREAK_B_PAIR_BY_INDEX)
  if (x.first != y.first || x.index != y.index) return false;
#endif
  return x.result.position == y.result.position && !equal(x.result.history, y.result.history, 32);
}
// The lying-leader proof (D2): a verified receipt for (market, view, p, L) and a
// node of the same market and view whose range (parent_position, node.position]
// covers p, with `node_leaf` at p and its path under the node's event root,
// and node_leaf != L. That the node is certified is the caller's check (the
// certificate format is unchanged by format B).
template<uint32_t N>
static __device__ __noinline__ bool lying_leader(const Committee<N>& committee, uint32_t market, const TentativeReceipt& r,
                                                const Node& node, uint64_t parent_position, const uint8_t* node_leaf,
                                                const uint8_t (*path)[32], uint32_t path_count,
                                                ReceiptScratch& scratch, CryptoScratch& crypto, merkle::b::Scratch& s) {
  if (!verify_tentative(committee, market, r, scratch, crypto) || node.market != market || node.view != r.view) return false;
  const uint64_t p = r.result.position;
  if (node.position <= parent_position || p <= parent_position || p > node.position) return false;
  const uint64_t first = parent_position + 1, count = node.position - parent_position;
  if (!merkle::inclusion_tree(node_leaf, p - first, count, path, path_count, s.tree)) return false;
  merkle::b::node_events_root(committee.genesis, market, first, count, s.tree, s.events);
  if (!equal(s.events, node.history, 32)) return false;
#if defined(TC_BREAK_B_LIE_EQUAL)
  return true;
#else
  return !equal(node_leaf, r.result.history, 32);
#endif
}
#endif
// NOT_HELD_RESULT: the committed history has passed the position and the
// result there is older than the results a state keeps, so it cannot be told
// here whether it is this receipt's (committed) or another (invalidated). It
// is not reported as invalidated: an old committed result is simply no
// longer held (review of 11 November). The transcript answers it.
enum ReceiptStatus : uint32_t { UNKNOWN_RESULT, TENTATIVE_RESULT, FINAL_RESULT, INVALIDATED_TENTATIVE, NOT_HELD_RESULT };
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN ReceiptStatus receipt_status(const auth::State<R,S,H>& committed, const TentativeReceipt& receipt,
                                    auth::Result& final_result) {
  for (unsigned i = 0; i < committed.receipt_count; ++i) {
    const auto& old = committed.receipts[i];
    if (equal(old.request,receipt.request,32)) { final_result = old.result; return FINAL_RESULT; }
  }
  if (committed.market.executed < receipt.result.position) return TENTATIVE_RESULT;
  // The committed prefix passed the claimed position. Invalidated only when
  // the result committed at that position is held and is another request's:
  // the committed history went another way there. The request itself may be
  // retransmitted and execute later; invalidating a tentative outcome does
  // not silently reject or consume that request.
  if (auth::receipt_at(committed, receipt.result.position)) return INVALIDATED_TENTATIVE;
  // Only the recent results are kept: an older one is found in the
  // transcript, not here.
  return NOT_HELD_RESULT;
}
} // namespace tc::consensus
