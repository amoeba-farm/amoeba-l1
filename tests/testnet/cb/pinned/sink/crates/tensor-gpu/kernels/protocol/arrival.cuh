#pragma once
#include "messages.cuh"

namespace tc::consensus {
#if TC_S5C_COVERAGE
// Test accounting (tc.cuh TC_S5C_COVERAGE): who audits (set by the actor before
// it audits; one dispatching lane), the signers each validator audited at a
// position, the committed proposer of a position plus one (0: not known).
#if TC_CB_SLIM_LIVE_SINK
constexpr uint32_t COV_POSITIONS = 1u;
#else
constexpr uint32_t COV_POSITIONS = 1u << 18;
#endif
__device__ uint32_t tc_cov_who;
__device__ uint8_t tc_cov_audit[4][COV_POSITIONS], tc_cov_lead[COV_POSITIONS];
#endif
// The order in which requests reach a market's leader, made checkable.
// Design, limits and test record: docs/receipts.md.
//
// A validator keeps, for each market, a log of the requests it took into its
// pool, in the order it took them. Entry k records where the request's packet
// sat in that validator's receive ring (its slot) and which request it was.
// The log is an append-only Merkle tree (the transcript's shape and node rule).
//
// Nothing here is signed on its own. A leader already signs one tentative
// receipt for each event it executes; that signature now also covers the
// executed request's own entry and the head of the whole log. One signature
// therefore acknowledges every request the leader holds, executed or not, and
// a short path shows any one of them under that head.
//
// This is evidence only. No vote, certificate, proposal or state depends on
// it, and nothing here refuses, delays or penalizes anything.
struct Arrival {
  // The executed request: it was the number-th request this validator took in
  // (from zero), and its packet was the slot-th frame its receive ring for this
  // market took (the SDK's completion count, transport::Endpoint::ready_sequence).
  uint64_t number, slot;
  // The log when this was signed: how many requests, and their root.
  uint64_t size;
  uint8_t root[32];
  // The root in the receipt this validator signed before this one; zero when
  // there is none since it started. A receipt that names its predecessor's
  // root says both speak of one log, so their numbers may be compared. A log
  // does not survive a restart: the first receipt after one names no root.
  uint8_t after[32];
  // Device layout only: never encoded, signed or read. It makes this structure
  // 96 bytes, so that a receipt grew by a multiple of 16 and nothing that
  // follows a receipt in a larger structure moved by 8. This compiler copies a
  // large structure with 16-byte vector moves when the destination is aligned
  // to 16, without asking the same of the source; a source that is aligned to
  // 8 only then faults on the device (CUDA error 716). The stream suite found
  // it: docs/building.md.
  uint64_t layout;
};
static_assert(sizeof(Arrival) == 96, "see Arrival::layout");
constexpr uint32_t ARRIVAL_BYTES = 8+8+8+32+32; // what is encoded and signed
TC_FN void encode_arrival(wire::Writer& w, const Arrival& a) {
  w.u64(a.number); w.u64(a.slot); w.u64(a.size); w.bytes(a.root,32); w.bytes(a.after,32);
}
TC_FN void decode_arrival(wire::Reader& r, Arrival& a) {
  a.number = r.u64(); a.slot = r.u64(); a.size = r.u64(); r.bytes(a.root,32); r.bytes(a.after,32);
}
// The hashing here is kept out of line, one copy of each for a kernel: SHA-256
// itself is inlined wherever it is written, and these are called from many places.
static __device__ __noinline__ void arrival_digest(const uint8_t* bytes, uint32_t length, uint8_t out[32]) {
  Sha256 h; sha_init(&h); sha_update(&h, bytes, length); sha_final(&h, out);
}
static __device__ __noinline__ void arrival_node(const uint8_t* left, const uint8_t* right, uint8_t* out) {
  merkle::node_hash(left, right, out);
}
TC_FN void arrival_leaf(uint64_t slot, const uint8_t request[32], uint8_t out[32]) {
  uint8_t bytes[72] = "amoeba/tensor/arrival-leaf/v1";
  auth::write64(bytes+32, slot); copy32(bytes+40, request);
  arrival_digest(bytes, sizeof(bytes), out);
}
// The root binds whose log it is and how long, as the transcript root does, so
// a path cannot be replayed under another validator, market, chain or size.
TC_FN void arrival_root(const uint8_t tree[32], uint64_t size, const uint8_t genesis[32],
                        uint32_t market, uint32_t signer, uint8_t out[32]) {
  uint8_t bytes[112] = "amoeba/tensor/arrival-log/v1";
  copy32(bytes+32, genesis); auth::write32(bytes+64, market); auth::write32(bytes+68, signer);
  auth::write64(bytes+72, size); copy32(bytes+80, tree);
  arrival_digest(bytes, sizeof(bytes), out);
}

// ---- The validator's side ------------------------------------------------------
// One held request: its entry, and the siblings inside the complete subtree
// that contains it so far. The subtree grows as later requests arrive; `level`
// is its height and the number of siblings kept.
constexpr uint32_t ARRIVAL_PATH = merkle::PEAKS;
struct ArrivalHeld {
  uint64_t number, slot;
  uint8_t request[32];
  uint32_t level, pad;
  uint8_t path[ARRIVAL_PATH][32];
};
// H is the pool's storage, not a limit on the log: the tree keeps one subtree
// root per bit of its size and nothing else, and `held` follows the pool.
#if TC_BATCH_PATH
// The batch path (TC_BATCH_PATH): the log is a log of batches. `tree`
// keeps only its size, the requests taken in (the next arrival number); `batches` is the append-only tree
// over one leaf a batch: its first arrival number, its count, its first receive position and the root of
// the tree over its requests' arrival leaves (arrival_leaf, in arrival order). A request's proof is its
// path in its batch and its batch's path in the log. A request taken in alone (the serial path, an
// import) is a batch of one. 2,064 bytes more, a multiple of 16 (Arrival::layout's hazard).
template<uint32_t H> struct ArrivalLog {
  merkle::Transcript tree;
  ArrivalHeld held[H];
  merkle::Transcript batches;
  uint64_t batches_pad;
};
template<uint32_t H> TC_FN void arrival_init(ArrivalLog<H>& log) { merkle::transcript_init(log.tree); merkle::transcript_init(log.batches); }
TC_FN void batch_leaf(uint64_t first, uint64_t count, uint64_t slot, const uint8_t root[32], uint8_t out[32]) {
  uint8_t bytes[88] = "amoeba/tensor/arrival-batch/v1";
  auth::write64(bytes + 32, first); auth::write64(bytes + 40, count); auth::write64(bytes + 48, slot); copy32(bytes + 56, root);
  arrival_digest(bytes, sizeof(bytes), out);
}
// A batch's leaf appended; `count` arrival numbers taken.
template<uint32_t H> static __device__ __noinline__ bool arrival_batch_append(ArrivalLog<H>& log, const uint8_t leaf[32], uint64_t count) {
  if (log.tree.size > UINT64_MAX - count || !merkle::transcript_append(log.batches, leaf)) return false;
  log.tree.size += count;
  return true;
}
#else
template<uint32_t H> struct ArrivalLog {
  merkle::Transcript tree;
  ArrivalHeld held[H];
};
template<uint32_t H> TC_FN void arrival_init(ArrivalLog<H>& log) { merkle::transcript_init(log.tree); }
#endif
// Take a request in as entry tree.size and as held[count]. Every request still
// held whose subtree merges on the way gains the other half as a sibling.
template<uint32_t H>
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
// Follower: `leaf_pre` the leaf arrival_leaf(slot, request) makes, made on the check job's lanes.
static __device__ __noinline__ bool arrival_append(ArrivalLog<H>& log, uint32_t count, uint64_t slot, const uint8_t request[32],
                                                   const uint8_t* leaf_pre = nullptr) {
#else
static __device__ __noinline__ bool arrival_append(ArrivalLog<H>& log, uint32_t count, uint64_t slot, const uint8_t request[32]) {
#endif
  auto& t = log.tree;
  if (count >= H || t.size == UINT64_MAX) return false;
  auto& added = log.held[count];
  added.number = t.size; added.slot = slot; added.level = 0; added.pad = 0; copy32(added.request, request);
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
  uint8_t carry[32]; if (leaf_pre) copy32(carry, leaf_pre); else arrival_leaf(slot, request, carry);
#else
  uint8_t carry[32]; arrival_leaf(slot, request, carry);
#endif
#if TC_BATCH_PATH
  // A batch of one (the tree of one leaf is the leaf).
  uint8_t leaf[32]; batch_leaf(t.size, 1, slot, carry, leaf);
  return arrival_batch_append(log, leaf, 1);
#endif
  uint32_t i = 0;
  for (uint64_t n = t.size; n & 1; n >>= 1, ++i) {
    // The carry covers the last 2^i entries, this one included; peaks[i] covers
    // the 2^i before them. A held request at this level is under one of the two.
    const uint64_t first = t.size + 1 - (uint64_t(1) << i);
#if TC_S5C_ARRIVAL_SUFFIX
    // S5c: the held requests at level i are exactly those numbered from the
    // pair's start (first - 2^i) on: older ones sit under larger peaks (level >
    // i). held[] is in number order (appended in order; compaction keeps it),
    // so they are a suffix: scanned from the end, O(2^(i+1)) here and O(log n)
    // an append on average, where the scan of every held request was O(pool)
    // an append (the dispatching lane's pool_request grew with the pool).
    const uint64_t pair = first - (uint64_t(1) << i);
    for (uint32_t w = count + 1; w-- > 0;) {
      auto& held = log.held[w];
      if (held.number < pair) break;
      if (held.level == i) copy32(held.path[held.level++], held.number >= first ? t.peaks[i] : carry);
    }
#else
    for (uint32_t w = 0; w <= count; ++w) {
      auto& held = log.held[w];
      if (held.level == i) copy32(held.path[held.level++], held.number >= first ? t.peaks[i] : carry);
    }
#endif
    arrival_node(t.peaks[i], carry, carry);
    for (unsigned j = 0; j < 32; ++j) t.peaks[i][j] = 0;
  }
  copy32(t.peaks[i], carry); ++t.size;
  return true;
}
template<uint32_t H>
static __device__ __noinline__ void arrival_head(const ArrivalLog<H>& log, const uint8_t genesis[32], uint32_t market, uint32_t signer,
                        uint64_t& size, uint8_t root[32]) {
#if TC_BATCH_PATH
  // The log of batches: its tree, bound to the requests taken (size) and the batches (its own size).
  {
    uint8_t tree[32]; merkle::transcript_tree(log.batches, tree);
    uint8_t bytes[120] = "amoeba/tensor/arrival-batches/v1";
    copy32(bytes + 32, genesis); auth::write32(bytes + 64, market); auth::write32(bytes + 68, signer);
    auth::write64(bytes + 72, log.tree.size); auth::write64(bytes + 80, log.batches.size); copy32(bytes + 88, tree);
    size = log.tree.size; arrival_digest(bytes, sizeof(bytes), root);
    return;
  }
#endif
  // The tree over the kept subtree roots, as merkle::transcript_tree folds it.
  const auto& t = log.tree; uint8_t tree[32]; bool started = false;
  for (uint32_t i = 0; i < merkle::PEAKS; ++i) {
    if (!((t.size >> i) & 1)) continue;
    if (started) arrival_node(t.peaks[i], tree, tree);
    else { copy32(tree, t.peaks[i]); started = true; }
  }
  if (!started) merkle::empty_hash(tree);
  size = t.size; arrival_root(tree, size, genesis, market, signer, root);
}
// What a validator states about the pooled request at `index` when it signs
// that request's receipt now: its entry, the log as it stands, and the root it
// signed last. `actor` is the validator's actor (or a fixture's stand-in).
template<typename ActorType>
TC_FN void arrival_statement(const ActorType& actor, uint32_t index, Arrival& out) {
  out.number = actor.arrivals.held[index].number; out.slot = actor.arrivals.held[index].slot;
  arrival_head(actor.arrivals, actor.genesis.id, actor.replica.stable.safety.market, actor.link.identity, out.size, out.root);
  copy32(out.after, actor.arrival_signed); out.layout = 0;
}

// ---- The proof -------------------------------------------------------------------
// That `request` is entry `number`, at ring slot `slot`, of a log of `size`
// entries. With a tentative receipt whose signed head has that size and the
// root this path leads to, it is the leader's acknowledgement of the request.
struct ArrivalProof {
  uint64_t number, slot, size;
  uint8_t request[32];
  uint32_t count, pad;
  uint8_t path[ARRIVAL_PATH][32];
};
TC_FN void encode_proof(wire::Writer& w, const ArrivalProof& p) {
  if (p.count > ARRIVAL_PATH) { w.ok = false; return; }
  w.u64(p.number); w.u64(p.slot); w.u64(p.size); w.bytes(p.request,32); w.u32(p.count);
  for (unsigned i = 0; i < p.count; ++i) w.bytes(p.path[i],32);
}
TC_FN void decode_proof(wire::Reader& r, ArrivalProof& p) {
  p = {}; p.number = r.u64(); p.slot = r.u64(); p.size = r.u64(); r.bytes(p.request,32); p.count = r.u32();
  if (p.count > ARRIVAL_PATH) { r.ok = false; return; }
  for (unsigned i = 0; i < p.count; ++i) r.bytes(p.path[i],32);
}
// The audit path of a held request in the log as it stands (RFC 6962): the
// siblings inside its subtree, then the smaller subtrees to its right folded
// into one node, then each larger subtree to its left.
template<uint32_t H>
static __device__ __noinline__ bool arrival_prove(const ArrivalLog<H>& log, uint32_t index, ArrivalProof& p) {
  const auto& t = log.tree; p = {};
  if (index >= H) return false;
  const auto& held = log.held[index];
  if (held.number >= t.size || held.level >= merkle::PEAKS || !((t.size >> held.level) & 1)) return false;
  p.number = held.number; p.slot = held.slot; p.size = t.size; copy32(p.request, held.request);
  for (uint32_t i = 0; i < held.level; ++i) copy32(p.path[p.count++], held.path[i]);
  uint8_t right[32]; bool smaller = false;
  for (uint32_t i = 0; i < held.level; ++i) {
    if (!((t.size >> i) & 1)) continue;
    if (smaller) arrival_node(t.peaks[i], right, right);
    else { copy32(right, t.peaks[i]); smaller = true; }
  }
  if (smaller) copy32(p.path[p.count++], right);
  for (uint32_t i = held.level + 1; i < merkle::PEAKS; ++i)
    if ((t.size >> i) & 1) copy32(p.path[p.count++], t.peaks[i]);
  return true;
}
// Anyone's check of a proof against a head some receipt signed. `signer` and
// `market` are that receipt's; `head` is its Arrival.
static __device__ __noinline__ bool arrival_verify(const ArrivalProof& p, const uint8_t genesis[32], uint32_t market, uint32_t signer,
                          const Arrival& head) {
  if (p.count > ARRIVAL_PATH || p.size != head.size) return false;
  uint8_t leaf[32], tree[32], root[32];
  arrival_leaf(p.slot, p.request, leaf);
  if (!merkle::inclusion_tree(leaf, p.number, p.size, p.path, p.count, tree)) return false;
  arrival_root(tree, p.size, genesis, market, signer, root);
  return equal(root, head.root, 32);
}

// ---- The check ---------------------------------------------------------------------
// A run is one leader's unbroken stream in one term (receipt format 4; it was
// one view): receipts at consecutive positions on the term's base, each naming
// the root of the one before. A handoff ends a run: the next term has another
// signer and base, and order across it is not compared (spec 4.2). Within a run
// the leader's numbers speak of one log and can be held against each other.
// Across a restart, a new base or a new leader nothing is comparable, and
// nothing is concluded.
//
// The rule checked is the one the leader's pass follows (actor.cuh,
// advance_execution): it goes through the requests it holds in arrival order
// and may pass over one only if that request could not run at that moment.
// So between two consecutive results, every held request whose number lies
// between theirs was unable to run on the state just before the second; when
// the second has the lower number the pass went back to the start, and the same
// holds for every number below it.
enum ArrivalFinding : uint32_t {
  ARRIVAL_SHRANK = 1,     // a later receipt of the run signs a shorter log
  ARRIVAL_REUSED = 2,     // one number given to two requests
  ARRIVAL_SLOT_ORDER = 4, // numbers and ring slots disagree about which came first
  ARRIVAL_OVERTAKEN = 8   // a request that could run was passed over for a later arrival
};
struct ArrivalStep { uint64_t position, number, slot; };
#if TC_SETTLEMENT
// The slot of an import's arrival entry (actor.cuh pool_import): no receive-ring slot.
#if TC_FORMAT_B
// Format 5 receipts carry the slot as a u32 (receipts.cuh: a slot above UINT32_MAX is
// refused, so UINT64_MAX made the leader's import receipt fail to sign: ACTOR_SIGNING,
// found when this work met node time's format B, 17 November).
constexpr uint64_t ARRIVAL_NO_SLOT = UINT32_MAX;
#else
constexpr uint64_t ARRIVAL_NO_SLOT = UINT64_MAX;
#endif
#endif
#if TC_ARRIVAL_INCREMENTAL
// The order check's index over the current run (S5b item 1, tc.cuh
// TC_ARRIVAL_INCREMENTAL). While no finding has been made in the run (`fast`):
// every step's number is a bit in `numbers` (relative to `anchor`), every step
// with a ring slot a bit in `slotted` and its slot in `slot_of`; the run's
// passes are segments (a segment starts at step 0 or where the number falls),
// `segment_end` the last number of each, `stack` the segments that are the
// largest end from them onwards; `roots` and `grants` the latest position in
// the run of a root request per account and of a grant per (account, nonce).
// Tables are tagged with the run (`runs`) and never cleared within one.
template<uint32_t H> struct ArrivalIndex {
  static constexpr uint32_t W = 4 * H, WORDS = W / 64, SUMMARY = 2 * ((WORDS + 127) / 128), TABLE = 2 * H;
  struct Entry { uint64_t run, nonce; uint32_t account, pad; uint64_t position; };
  uint64_t anchor, last_unparsed;
  uint32_t fast, pad, segments, stack_size;
  uint64_t fallbacks, uses;
  uint64_t numbers[WORDS], number_summary[SUMMARY], slotted[WORDS], slotted_summary[SUMMARY];
  uint64_t slot_of[W];
  uint64_t segment_end[H];
  uint32_t segment_of[H], stack[H];
  Entry roots[TABLE], grants[TABLE];
};
template<uint32_t H> TC_FN void index_init(ArrivalIndex<H>& x) {
  x.anchor = x.last_unparsed = 0; x.fast = x.pad = x.segments = x.stack_size = 0; x.fallbacks = x.uses = 0;
  for (auto& w : x.numbers) w = 0; for (auto& w : x.slotted) w = 0;
  for (auto& w : x.number_summary) w = 0; for (auto& w : x.slotted_summary) w = 0;
  for (auto& e : x.roots) e = {}; for (auto& e : x.grants) e = {};
  // Tags start at run 1 (audit.runs counts from 0): a cleared entry's run 0 is no run's.
}
static __device__ inline void index_set(uint64_t* bits, uint64_t* summary, uint32_t i) {
  bits[i >> 6] |= 1ull << (i & 63); summary[i >> 12] |= 1ull << ((i >> 6) & 63);
}
static __device__ inline void index_clear(uint64_t* bits, uint64_t* summary, uint32_t i) {
  bits[i >> 6] &= ~(1ull << (i & 63)); if (!bits[i >> 6]) summary[i >> 12] &= ~(1ull << ((i >> 6) & 63));
}
// The largest set bit below i, or -1.
static __device__ inline int64_t index_below(const uint64_t* bits, const uint64_t* summary, uint32_t words, uint32_t i) {
  uint32_t w = i >> 6; uint64_t m = bits[w] & ((1ull << (i & 63)) - 1);
  if (m) return int64_t(w << 6) + 63 - __clzll(m);
  int64_t s = int64_t(w >> 6); uint64_t sm = summary[s] & ((1ull << (w & 63)) - 1);
  for (;;) {
    if (sm) { const uint32_t v = uint32_t(s << 6) + 63 - __clzll(sm); return int64_t(v << 6) + 63 - __clzll(bits[v]); }
    if (--s < 0) return -1;
    sm = summary[s];
  }
}
// The smallest set bit above i, or -1.
static __device__ inline int64_t index_above(const uint64_t* bits, const uint64_t* summary, uint32_t words, uint32_t i) {
  uint32_t w = i >> 6; const uint32_t b = i & 63; uint64_t m = b == 63 ? 0 : bits[w] & (~0ull << (b + 1));
  if (m) return int64_t(w << 6) + __ffsll(m) - 1;
  uint32_t s = w >> 6; const uint32_t bw = w & 63; uint64_t sm = bw == 63 ? 0 : summary[s] & (~0ull << (bw + 1));
  const uint32_t summaries = (words + 63) / 64;
  for (;;) {
    if (sm) { const uint32_t v = (s << 6) + __ffsll(sm) - 1; return int64_t(v << 6) + __ffsll(bits[v]) - 1; }
    if (++s >= summaries) return -1;
    sm = summary[s];
  }
}
template<uint32_t H> static __device__ inline uint32_t index_hash(uint32_t account, uint64_t nonce) {
  uint64_t h = (uint64_t(account) + 1) * 0x9e3779b97f4a7c15ull ^ nonce * 0xc2b2ae3d27d4eb4full;
  h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
  return uint32_t(h) & (ArrivalIndex<H>::TABLE - 1);
}
// The latest position of the key in this run, or 0.
template<uint32_t H> static __device__ inline uint64_t index_find(const typename ArrivalIndex<H>::Entry* table, uint64_t run,
                                                                  uint32_t account, uint64_t nonce) {
  for (uint32_t i = index_hash<H>(account, nonce), n = 0; n < ArrivalIndex<H>::TABLE; ++n, i = (i + 1) & (ArrivalIndex<H>::TABLE - 1)) {
    const auto& e = table[i];
    if (e.run != run) return 0;
    if (e.account == account && e.nonce == nonce) return e.position;
  }
  return 0;
}
template<uint32_t H> static __device__ inline void index_put(typename ArrivalIndex<H>::Entry* table, uint64_t run,
                                                             uint32_t account, uint64_t nonce, uint64_t position) {
  for (uint32_t i = index_hash<H>(account, nonce), n = 0; n < ArrivalIndex<H>::TABLE; ++n, i = (i + 1) & (ArrivalIndex<H>::TABLE - 1)) {
    auto& e = table[i];
    if (e.run != run) { e.run = run; e.account = account; e.nonce = nonce; e.position = position; return; }
    if (e.account == account && e.nonce == nonce) { e.position = position; return; }
  }
}
#endif
template<uint32_t H> struct ArrivalAudit {
  uint64_t term, size;
  uint8_t base[32], root[32];
  // from_start: the run's first step is the leader's first on this base, so
  // its pass began at the start of what it held.
  uint32_t signer, count, from_start, kinds;
  ArrivalStep steps[H];
  // Totals since this checker started, and the last finding: its kind and the
  // positions of the two receipts that make it.
  uint64_t audited, findings, runs;
  uint64_t finding_first, finding_second;
#if TC_ARRIVAL_INCREMENTAL
  ArrivalIndex<H> index;
#endif
};
template<uint32_t H> TC_FN void audit_init(ArrivalAudit<H>& audit) {
  audit.term = audit.size = 0; audit.signer = audit.count = audit.from_start = audit.kinds = 0;
  audit.audited = audit.findings = audit.runs = audit.finding_first = audit.finding_second = 0;
  for (unsigned i = 0; i < 32; ++i) audit.base[i] = audit.root[i] = 0;
#if TC_ARRIVAL_INCREMENTAL
  index_init(audit.index);
#endif
}
// Whether a request with this number was gone past by the pass that led to the
// run's step `index`: true when the leader, by its own numbers, went by it to
// execute that step's request.
template<uint32_t H>
TC_FN bool arrival_passed(const ArrivalAudit<H>& audit, uint32_t index, uint64_t number) {
  if (index >= audit.count || number >= audit.steps[index].number) return false;
  if (!index) return audit.from_start != 0;
  const auto before = audit.steps[index-1].number;
  return before > audit.steps[index].number || number > before;
}
// The last position before `events[count-1]` that it needed: for a root
// request (grant, revocation) the previous root request of its account, for a
// trade the grant of its session. A request that took a position could have
// taken any position after that one and up to its own. A grant no longer
// waits for a session slot (since 12 November one with none free runs, to
// NO_FREE_SLOT), so a revocation it does not follow on its own nonces is not
// something it needed.
// events[i] is the event at position `base + 1 + i`; all of them took positions.
TC_FN uint64_t arrival_needed(const auth::Request* events, uint32_t count, uint64_t base) {
  auth::Parsed mine, other;
  if (!count || !auth::parse(events[count-1].bytes, events[count-1].length, mine)) return base + count;
  for (uint32_t i = count - 1; i-- > 0;) {
    if (!auth::parse(events[i].bytes, events[i].length, other)) return base + 1 + i;
#if TC_MAKER_SLOTS
    const bool root = !auth::session_kind(mine.kind), other_root = !auth::session_kind(other.kind);
#else
    const bool root = mine.kind != auth::TRADE, other_root = other.kind != auth::TRADE;
#endif
    if (root && other_root && other.account == mine.account) return base + 1 + i;
    // A trade needs only its session's grant: since 12 November a session's
    // nonces are a window (auth::NonceWindow) and do not order its own trades,
    // so one that overtakes an earlier trade of its session is held against
    // it like any other (docs/keys-and-identity.md).
    if (!root && other.account == mine.account &&
        other.kind == auth::GRANT && other.nonce == mine.session) return base + 1 + i;
  }
  return base;
}
#if TC_ARRIVAL_INCREMENTAL
// Whether a request of this kind is one of its root's (the same test as
// arrival_needed's).
constexpr uint32_t ARRIVAL_DEFER = 0x80000000u; // arrival_audit's `quick`: assemble the events, call again
TC_FN bool arrival_root_kind(uint32_t kind) {
#if TC_MAKER_SLOTS
  return !auth::session_kind(kind);
#else
  return kind != auth::TRADE;
#endif
}
// One accepted receipt, in stream order. `events` are the stream's events
// since position `base`, ending with this receipt's; `first` says the
// receipt's position is the first after its term's base.
// Returns the kinds of finding this receipt completes, zero for none.
// The same check as the loop below (kept verbatim and run whenever a finding
// may be made); the index answers "none" in O(1)..O(log H) otherwise:
// - reused: the number's bit; slot order: the slots of the next lower and next
//   higher numbers in the run (no finding so far means numbers and slots agree
//   on every pair, so those two decide);
// - overtaken: the steps after `needed` are a suffix k.. of the run (positions
//   are consecutive); the numbers the pass went by at steps k.. are, but for
//   the steps' own numbers (each of which is a reuse), the interval from the
//   number before step k (none if k starts a segment that the pass began at
//   the start) to the end of k's segment, and below the end of every later
//   segment;
// - needed: the latest root request of the account (root kinds) or grant of the
//   session (others), or unreadable event, among the run's positions, and the
//   base: the old scan's answer wherever it decides which steps follow it.
template<uint32_t H>
static __device__ __noinline__ uint32_t arrival_audit(ArrivalAudit<H>& audit, uint32_t signer, uint64_t term,
    const uint8_t receipt_base[32], uint64_t position, const Arrival& arrival,
    const auth::Request* events, uint32_t count, uint64_t base, bool first,
    const auth::Request* last = nullptr, bool quick = false) {
  // `quick` (a caller that has not assembled `events`, only `last`, the
  // receipt's own event): nothing changes and ARRIVAL_DEFER is returned when
  // the old loop would have to run; the caller then assembles the events and
  // calls again without it.
  auto& x = audit.index; using Index = ArrivalIndex<H>;
  if (!last && count) last = &events[count-1];
  const bool continues = audit.count && audit.count < H && audit.signer == signer && audit.term == term &&
      equal(audit.base, receipt_base, 32) && audit.steps[audit.count-1].position + 1 == position &&
      equal(audit.root, arrival.after, 32);
  if (!continues) {
    // The index forgets the run: its bits by the run's own steps (every bit set
    // is a step's number in range of the run's anchor; clearing one never set
    // changes nothing).
    for (uint32_t i = 0; i < audit.count; ++i) {
      const auto number = audit.steps[i].number;
      if (number >= x.anchor && number - x.anchor < Index::W) {
        index_clear(x.numbers, x.number_summary, uint32_t(number - x.anchor));
        index_clear(x.slotted, x.slotted_summary, uint32_t(number - x.anchor));
      }
    }
    x.fast = 1; x.segments = x.stack_size = 0; x.last_unparsed = 0;
    audit.count = 0; audit.term = term; audit.signer = signer; audit.size = 0;
    copy32(audit.base, receipt_base); audit.from_start = first; ++audit.runs;
  }
  const uint64_t n = arrival.number;
  auth::Parsed mine;
  const bool readable = count && last && auth::parse(last->bytes, last->length, mine);
  // The index answers only for this receipt's own event at its position.
  if (x.fast && (!count || base + count != position)) x.fast = 0;
  if (x.fast && audit.count && (n < x.anchor || n - x.anchor >= Index::W)) x.fast = 0; // outside the run's range
  bool may = true; uint32_t k_fast = 0;
  if (x.fast) {
    ++x.uses;
    if (!audit.count) x.anchor = n >= Index::W / 2 ? n - Index::W / 2 : 0;
    const uint32_t at = uint32_t(n - x.anchor);
    may = arrival.size < audit.size;
    if (!may && audit.count) {
      if (x.numbers[at >> 6] >> (at & 63) & 1) may = true;
#if TC_SETTLEMENT
      else if (arrival.slot != ARRIVAL_NO_SLOT) {
#else
      else {
#endif
        const auto below = index_below(x.slotted, x.slotted_summary, Index::WORDS, at);
        const auto above = index_above(x.slotted, x.slotted_summary, Index::WORDS, at);
        if ((below >= 0 && x.slot_of[below] >= arrival.slot) || (above >= 0 && x.slot_of[above] < arrival.slot)) may = true;
      }
    }
    if (audit.count) {
      // needed: as arrival_needed decides which steps lie after it.
      uint64_t needed = position;
      if (readable) {
        needed = arrival_root_kind(mine.kind) ? index_find<H>(x.roots, audit.runs, mine.account, 0)
                                              : index_find<H>(x.grants, audit.runs, mine.account, mine.session);
        if (x.last_unparsed > needed) needed = x.last_unparsed;
        if (base > needed) needed = base;
      }
      const uint64_t first_position = audit.steps[0].position;
      k_fast = needed < first_position ? 0 : needed - first_position + 1 >= audit.count ? audit.count : uint32_t(needed - first_position + 1);
#ifdef TC_BREAK_ARRIVAL_INC_MISS
      k_fast = audit.count; // broken build: the overtaken test never looks
#endif
      if (!may && k_fast < audit.count) {
        const uint32_t segment = x.segment_of[k_fast];
        const bool starts = !k_fast || x.segment_of[k_fast-1] != segment;
        // The pass at step k came from: the number before it, or (a segment's
        // start) the start of what it held, save step 0 of a run joined later.
        const bool from_bottom = starts && (k_fast || audit.from_start);
        const uint64_t low = starts ? audit.steps[0].number : audit.steps[k_fast-1].number;
        if ((from_bottom || low < n) && n < x.segment_end[segment]) may = true;
        // The largest end of the later segments: the first on the stack after it.
        uint32_t lo = 0, hi = x.stack_size;
        while (lo < hi) { const uint32_t mid = (lo + hi) / 2; if (x.stack[mid] <= segment) lo = mid + 1; else hi = mid; }
#ifndef TC_BREAK_ARRIVAL_INC_LATER
        if (lo < x.stack_size && n < x.segment_end[x.stack[lo]]) may = true;
#endif
      }
    }
  } else ++x.fallbacks;
  // A run's first step has nothing to be held against (the loop is empty).
  if (quick && may) { if (audit.count) return ARRIVAL_DEFER; may = false; }
  uint32_t found = 0; uint64_t other = 0;
#if TC_ARRIVAL_SIDE_BY_SIDE
  const bool compare = x.fast;
  if (true) {
#else
  if (may) {
#endif
  if (arrival.size < audit.size) { found |= ARRIVAL_SHRANK; other = audit.steps[audit.count-1].position; }
  const auto needed = arrival_needed(events, count, base);
  for (uint32_t i = 0; i < audit.count; ++i) {
    const auto& step = audit.steps[i];
    if (step.number == arrival.number) { found |= ARRIVAL_REUSED; other = step.position; }
#if TC_SETTLEMENT
    // An import (slot ARRIVAL_NO_SLOT) came from the leader's checked-value ring, not
    // its receive ring: it has no ring slot to order against (numbers still do).
    else if (step.slot != ARRIVAL_NO_SLOT && arrival.slot != ARRIVAL_NO_SLOT &&
             (step.number < arrival.number) != (step.slot < arrival.slot)) { found |= ARRIVAL_SLOT_ORDER; other = step.position; }
#else
    else if ((step.number < arrival.number) != (step.slot < arrival.slot)) { found |= ARRIVAL_SLOT_ORDER; other = step.position; }
#endif
    else if (arrival_passed(audit, i, arrival.number) && step.position > needed) { found |= ARRIVAL_OVERTAKEN; other = step.position; }
  }
#if TC_ARRIVAL_SIDE_BY_SIDE
  // The index's answers against the old check's: "none" exactly when it finds
  // none, and the same first step after `needed`.
  if (compare && audit.count) {
    uint32_t k_old = 0; while (k_old < audit.count && audit.steps[k_old].position <= needed) ++k_old;
    if ((may != (found != 0)) || k_old != k_fast) found |= 16;
  } else if (compare && may != (found != 0)) found |= 16;
#endif
  }
#if TC_S5C_COVERAGE
  if (tc_cov_who < 4 && position < COV_POSITIONS && signer < 8) tc_cov_audit[tc_cov_who][position] |= uint8_t(1u << signer);
#endif
  audit.steps[audit.count++] = {position, arrival.number, arrival.slot};
  if (arrival.size > audit.size) audit.size = arrival.size;
  copy32(audit.root, arrival.root); ++audit.audited;
#ifdef TC_BREAK_ARRIVAL_INC_TWICE
  if (position % 4 == 0) ++audit.audited; // broken build: a position counted twice
#endif
#ifdef TC_BREAK_ARRIVAL_INC_NEVER
  if (position % 4 == 1) --audit.audited; // broken build: a position never counted
#endif
  if (found) { ++audit.findings; audit.kinds |= found; audit.finding_first = other; audit.finding_second = position; }
  // The index takes the step, while the run has no finding.
  if (found) x.fast = 0;
  if (x.fast) {
    const uint32_t i = audit.count - 1, at = uint32_t(n - x.anchor);
    index_set(x.numbers, x.number_summary, at); x.slot_of[at] = arrival.slot;
#if TC_SETTLEMENT
    if (arrival.slot != ARRIVAL_NO_SLOT)
#endif
    index_set(x.slotted, x.slotted_summary, at);
    if (!i || audit.steps[i-1].number > n) x.segment_end[x.segments++] = n;
    else x.segment_end[x.segments-1] = n;
    const uint32_t segment = x.segments - 1; x.segment_of[i] = segment;
    while (x.stack_size && (x.stack[x.stack_size-1] == segment || x.segment_end[x.stack[x.stack_size-1]] <= n)) --x.stack_size;
    x.stack[x.stack_size++] = segment;
    if (!readable) x.last_unparsed = position;
    else {
      if (arrival_root_kind(mine.kind)) index_put<H>(x.roots, audit.runs, mine.account, 0, position);
      if (mine.kind == auth::GRANT) index_put<H>(x.grants, audit.runs, mine.account, mine.nonce, position);
    }
  }
  return found;
}
#else
// One accepted receipt, in stream order. `events` are the stream's events
// since position `base`, ending with this receipt's; `first` says the
// receipt's position is the first after its term's base.
// Returns the kinds of finding this receipt completes, zero for none.
template<uint32_t H>
static __device__ __noinline__ uint32_t arrival_audit(ArrivalAudit<H>& audit, uint32_t signer, uint64_t term,
    const uint8_t receipt_base[32], uint64_t position, const Arrival& arrival,
    const auth::Request* events, uint32_t count, uint64_t base, bool first) {
  const bool continues = audit.count && audit.count < H && audit.term == term && audit.signer == signer &&
      equal(audit.base, receipt_base, 32) && audit.steps[audit.count-1].position + 1 == position &&
      equal(audit.root, arrival.after, 32);
  if (!continues) {
    audit.count = 0; audit.term = term; audit.signer = signer; audit.size = 0;
    copy32(audit.base, receipt_base); audit.from_start = first; ++audit.runs;
  }
  uint32_t found = 0; uint64_t other = 0;
  if (arrival.size < audit.size) { found |= ARRIVAL_SHRANK; other = audit.steps[audit.count-1].position; }
  const auto needed = arrival_needed(events, count, base);
  for (uint32_t i = 0; i < audit.count; ++i) {
    const auto& step = audit.steps[i];
    if (step.number == arrival.number) { found |= ARRIVAL_REUSED; other = step.position; }
#if TC_SETTLEMENT
    // An import (slot ARRIVAL_NO_SLOT) came from the leader's checked-value ring, not
    // its receive ring: it has no ring slot to order against (numbers still do).
    else if (step.slot != ARRIVAL_NO_SLOT && arrival.slot != ARRIVAL_NO_SLOT &&
             (step.number < arrival.number) != (step.slot < arrival.slot)) { found |= ARRIVAL_SLOT_ORDER; other = step.position; }
#else
    else if ((step.number < arrival.number) != (step.slot < arrival.slot)) { found |= ARRIVAL_SLOT_ORDER; other = step.position; }
#endif
    else if (step.position > needed && arrival_passed(audit, i, arrival.number)) { found |= ARRIVAL_OVERTAKEN; other = step.position; }
  }
#if TC_S5C_COVERAGE
  if (tc_cov_who < 4 && position < COV_POSITIONS && signer < 8) tc_cov_audit[tc_cov_who][position] |= uint8_t(1u << signer);
#endif
  audit.steps[audit.count++] = {position, arrival.number, arrival.slot};
  if (arrival.size > audit.size) audit.size = arrival.size;
  copy32(audit.root, arrival.root); ++audit.audited;
  if (found) { ++audit.findings; audit.kinds |= found; audit.finding_first = other; audit.finding_second = position; }
  return found;
}
#endif
} // namespace tc::consensus
