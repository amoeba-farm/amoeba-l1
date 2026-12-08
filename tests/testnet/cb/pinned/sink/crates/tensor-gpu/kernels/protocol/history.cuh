#pragma once
#include "certificates.cuh"
#if TC_NODE_TIME
#include "node_time.cuh"
#endif
#include "event_ring.cuh"

namespace tc::consensus {
// struct Node: committee.cuh.
#if TC_NODISK
// A node that admits a fresh fast key (docs/keys-and-identity.md): its id, as the
// format makes it, hashed again with the grant's fields, so the id binds them. Only when key_epoch is set:
// every other node's id is the one it always had.
TC_FN void key_bind(const Node& node, uint8_t out[32]) {
  if (!node.key_epoch) return;
  const uint8_t domain[32] = "amoeba/tensor/key-node/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, out, 32);
  hash_u32(h, node.key_validator); hash_u32(h, node.key_epoch); hash_u64(h, node.key_purposes); sha_update(&h, node.key_pub, 32);
  sha_final(&h, out);
}
#define TC_ND_KEY_BIND(node, out) key_bind(node, out);
#else
#define TC_ND_KEY_BIND(node, out)
#endif
#if TC_FORMAT_B
#if TC_NODE_TIME
// Format B with agreed time: the b1t id (node_time.cuh node_id_t), b1's fields and
// the node's time after its position.
TC_FN void node_id(const uint8_t genesis[32], const Node& node, uint8_t out[32]) {
#if TC_MAKER_SLOTS
  node_id_t(genesis, node.market, node.view, node.position, node.time, node.parent, node.history, node.state,
            node.sunset, node.slots, out);
#else
  node_id_t(genesis, node.market, node.view, node.position, node.time, node.parent, node.history, node.state,
            node.sunset, nullptr, out);
#endif
  TC_ND_KEY_BIND(node, out)
}
#else
// Format B (plan I4): the b1 domain, and `history` is the node's event root
// (node_events: its first position, its count, the tree over its own leaves).
// The node id is the only chain. commitment/format_b.cuh node_id's bytes.
TC_FN void node_id(const uint8_t genesis[32], const Node& node, uint8_t out[32]) {
#if TC_MAKER_SLOTS
  merkle::b::node_id(genesis, node.market, node.view, node.position, node.parent, node.history, node.state,
                     node.sunset, node.slots, out);
#elif defined(TC_BREAK_B_ID_HISTORY_UNBOUND)
  // Broken build: the id does not bind the event root (one state root, any history).
  merkle::b::node_id(genesis, node.market, node.view, node.position, node.parent, node.parent, node.state,
                     node.sunset, nullptr, out);
#else
  merkle::b::node_id(genesis, node.market, node.view, node.position, node.parent, node.history, node.state,
                     node.sunset, nullptr, out);
#endif
  TC_ND_KEY_BIND(node, out)
}
#endif
#else
TC_FN void node_id(const uint8_t genesis[32], const Node& node, uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/prefix/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32);
  hash_u32(h, node.market); hash_u64(h, node.view); hash_u64(h, node.position);
  sha_update(&h, node.parent, 32); sha_update(&h, node.history, 32); sha_update(&h, node.state, 32);
  // Hashed only when set, so every id of a node that is not a sunset's is the
  // one it always had (fixtures::NODE, the runtime's node ids).
  if (node.sunset) { const uint8_t mark[32] = "amoeba/tensor/sunset-node/v1"; sha_update(&h, mark, 32); hash_u32(h, node.sunset); }
#if TC_MAKER_SLOTS
  // With slots on every node binds its slot section (spec 2 section 4.3).
  slots::domain_hash(h, "amoeba/tensor/slot-node/v1"); slots::sha_bytes(&h, node.slots, 32);
#endif
  sha_final(&h, out);
  TC_ND_KEY_BIND(node, out)
}
#endif
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B> struct History {
  struct Entry {
    Node node;
    auth::State<R,S,H> execution;
    uint32_t event_count;
#if TC_STREAM_RING
    EventSpan events;        // Edge only, in the owner's stream ring (event_ring.cuh).
#else
    auth::Request events[H]; // Edge only; ancestors retain their own events.
#endif
    // 1: the first node of a regime a fallback began (spec 2.11 step 3, the
    // fallback review's finding 5), set by the replica that stored its
    // proposal with a quorum of restart reports naming its parent F. Its term
    // is anchored at F (node_term). 16 bytes, so the entry grows by 16.
    uint32_t first, first_pad[3];
  } entries[B];
  uint32_t count;
  // The genesis node, kept apart from the entries: its unsigned view-zero
  // certificate must stay checkable after its state has been pruned.
  Node genesis;
};
#if TC_S5C_ENTRY
// S5c: `out = in` for a history entry, its events up to `in.event_count` only
// (an entry's events[H] is 3.6 MB at H = 4,096; nothing reads past the count).
template<typename Entry>
static __device__ __noinline__ void entry_copy(Entry& out, const Entry& in) {
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG
  TC_DT_SPAN(HIST_COPY);
#endif
  out.node = in.node; out.execution = in.execution; out.event_count = in.event_count;
#if TC_STREAM_RING
  out.events = in.events; // shared: written once
  if (in.events.ring) ++in.events.ring->shared;
  out.first = in.first; for (int i = 0; i < 3; ++i) out.first_pad[i] = in.first_pad[i];
  return;
#endif
  const uint32_t count = in.event_count < sizeof(in.events) / sizeof(in.events[0]) ? in.event_count : sizeof(in.events) / sizeof(in.events[0]);
#pragma unroll 1
  for (uint32_t i = 0; i < count; ++i) out.events[i] = in.events[i];
  out.first = in.first; for (int i = 0; i < 3; ++i) out.first_pad[i] = in.first_pad[i];
}
#endif
#if TC_CB_PRUNE_LEAN
// Core B (tc.cuh TC_CB_PRUNE_LEAN): entry_copy without `execution`, of which only the two counts coreb::store_node
// writes are moved. Used by the validator's prune at a decision only.
template<typename Entry>
static __device__ __noinline__ void entry_move_lean(Entry& out, const Entry& in) {
  out.node = in.node; out.event_count = in.event_count;
  out.execution.session_count = in.execution.session_count; out.execution.receipt_count = in.execution.receipt_count;
  out.events = in.events; // shared: written once
  if (in.events.ring) ++in.events.ring->shared;
  out.first = in.first; for (int i = 0; i < 3; ++i) out.first_pad[i] = in.first_pad[i];
}
#endif
// The committee reads each node's scheme from this tree (node_scheme, spec
// 2.12): node i at chain + i * chain_stride. Bound by the holder whenever it
// syncs its committee (sync_committee).
template<uint32_t N, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN void bind_chain(Committee<N>& c, const History<R,S,H,B>& tree) {
  c.chain = reinterpret_cast<const uint8_t*>(&tree.entries[0].node); c.chain_count = &tree.count;
  c.chain_stride = sizeof(typename History<R,S,H,B>::Entry);
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN uint32_t find(const History<R,S,H,B>& tree, const uint8_t id[32]) {
  if (tree.count > B) return B;
  for (unsigned i = 0; i < tree.count; ++i) if (equal(tree.entries[i].node.id, id, 32)) return i;
  return B;
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN bool extends(const History<R,S,H,B>& tree, const uint8_t descendant[32], const uint8_t ancestor[32]) {
  auto at = find(tree, descendant);
  for (unsigned i = 0; i < tree.count && at < B; ++i) {
    const auto& node = tree.entries[at].node;
    if (equal(node.id, ancestor, 32)) return true;
    if (!node.view) return false;
    at = find(tree, node.parent);
  }
  return false;
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
static __device__ __noinline__ bool init_history(History<R,S,H,B>& tree, const auth::Genesis<R>& genesis, uint32_t market) {
  static_assert(B > 1, "genesis plus at least one pending prefix");
  tree.count = 0;
  auto& e = tree.entries[0]; e.node = {}; e.event_count = 0; e.first = 0;
  auth::init(e.execution, genesis, market); e.node.market = market;
#if TC_FORMAT_B
  // The genesis node holds no events: its event root is the empty tree at 1.
  if (!auth::node_events(e.execution, genesis, 0, e.node.history)) return false;
  if (!auth::commitment_kept(e.execution, genesis, e.node.state)) return false;
  node_id(genesis.id, e.node, e.node.id); tree.count = 1; tree.genesis = e.node;
  auth::set_version(e.execution, e.node.id, 0);
  return true;
#else
  copy32(e.node.history, e.execution.history);
  if (!auth::commitment_kept(e.execution, genesis, e.node.state)) return false;
  node_id(genesis.id, e.node, e.node.id); tree.count = 1; tree.genesis = e.node;
  return true;
#endif
}
// Keep the committed node and everything that descends from it; drop the rest.
// A safe proposal can only extend the committed node, so nothing dropped could
// be voted for again. Entries stay in admission order, parents before children,
// which puts the committed node first. Storage is allocation, not a market
// limit: with this, a market's history no longer fills as it grows.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
#if TC_CB_PRUNE_LEAN
// lean: the entries moved without their state (actor_settle under core B; tc.cuh TC_CB_PRUNE_LEAN).
static __device__ __noinline__ uint32_t prune(History<R,S,H,B>& tree, const uint8_t committed[32], bool lean = false) {
#else
static __device__ __noinline__ uint32_t prune(History<R,S,H,B>& tree, const uint8_t committed[32]) {
#endif
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG
  TC_DT_SPAN(HIST_COPY);
#endif
  static_assert(B <= 64, "one bit per entry");
  if (tree.count > B || find(tree, committed) == B) return 0;
  uint64_t keep = 0;
  for (unsigned i = 0; i < tree.count; ++i)
    if (extends(tree, tree.entries[i].node.id, committed)) keep |= uint64_t(1) << i;
  uint32_t kept = 0;
  for (unsigned i = 0; i < tree.count; ++i) {
    if (!((keep >> i) & 1)) continue;
#if TC_CB_PRUNE_LEAN && defined(TC_BREAK_CB_PRUNE_LEAN)
    if (kept != i && lean) entry_move_lean(tree.entries[kept], tree.entries[i - 1]); else  // TEST ONLY: off by one
#elif TC_CB_PRUNE_LEAN
    if (kept != i && lean) entry_move_lean(tree.entries[kept], tree.entries[i]); else
#endif
#if TC_S5C_ENTRY
    if (kept != i) entry_copy(tree.entries[kept], tree.entries[i]);
#else
    if (kept != i) tree.entries[kept] = tree.entries[i];
#endif
    ++kept;
  }
  uint32_t dropped = tree.count - kept; tree.count = kept;
  return dropped;
}
// Retention for the fallback (spec 7 C1, decided 11 November: "F's state:
// kept back to Pm"). Keeps the committed node and everything that descends
// from it, as prune() does, and also the nodes on the committed chain from
// `keep_from` (the node Pm names) up to the committed node, whose states a
// fallback may need: F lies between Pm and Cm. Nothing else: a side branch
// between them is dropped. With keep_from the committed node this is prune().
// The allocation is unchanged (B entries); what changes is that the entries
// in use follow the checkpoint lag. A keep_from the tree does not hold, or
// that is not an ancestor of the committed node, keeps nothing extra.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
static __device__ __noinline__ uint32_t prune_from(History<R,S,H,B>& tree, const uint8_t committed[32],
                                                   const uint8_t keep_from[32]) {
  static_assert(B <= 64, "one bit per entry");
  if (tree.count > B || find(tree, committed) == B) return 0;
  const bool back = find(tree, keep_from) < B && extends(tree, committed, keep_from);
  uint64_t keep = 0;
  for (unsigned i = 0; i < tree.count; ++i) {
    const uint8_t* id = tree.entries[i].node.id;
    if (extends(tree, id, committed) || (back && extends(tree, committed, id) && extends(tree, id, keep_from)))
      keep |= uint64_t(1) << i;
  }
  uint32_t kept = 0;
  for (unsigned i = 0; i < tree.count; ++i) {
    if (!((keep >> i) & 1)) continue;
#if TC_S5C_ENTRY
    if (kept != i) entry_copy(tree.entries[kept], tree.entries[i]);
#else
    if (kept != i) tree.entries[kept] = tree.entries[i];
#endif
    ++kept;
  }
  uint32_t dropped = tree.count - kept; tree.count = kept;
  return dropped;
}
// After a FALLBACK to F (spec 2.11 step 3): everything past F is void on
// every branch. Keep F and its ancestors back to `keep_from` only; every
// descendant of F held here belongs to the regime that ended.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
static __device__ __noinline__ uint32_t prune_void(History<R,S,H,B>& tree, const uint8_t fallback[32],
                                                   const uint8_t keep_from[32]) {
  static_assert(B <= 64, "one bit per entry");
  if (tree.count > B || find(tree, fallback) == B) return 0;
  const bool back = find(tree, keep_from) < B && extends(tree, fallback, keep_from);
  uint64_t keep = 0;
  for (unsigned i = 0; i < tree.count; ++i) {
    const uint8_t* id = tree.entries[i].node.id;
    if (equal(id, fallback, 32) || (back && extends(tree, fallback, id) && extends(tree, id, keep_from)))
      keep |= uint64_t(1) << i;
  }
  uint32_t kept = 0;
  for (unsigned i = 0; i < tree.count; ++i) {
    if (!((keep >> i) & 1)) continue;
#if TC_S5C_ENTRY
    if (kept != i) entry_copy(tree.entries[kept], tree.entries[i]);
#else
    if (kept != i) tree.entries[kept] = tree.entries[i];
#endif
    ++kept;
  }
  uint32_t dropped = tree.count - kept; tree.count = kept;
  return dropped;
}
// A full tree, and a node to be stored whose parent is on the committed
// node's branch: keep the chain from the committed node to that parent, let go
// of every other entry. Used only for a catch-up node (CATCH_UP_NODE), which a
// validator journals only on the path to a node a certificate it verified
// covers: every entry let go of conflicts with that certified chain (a fork
// of a voided view, or off the committed branch), so the commit that follows
// would prune it anyway (prune). Storage only; nothing else reads which.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
static __device__ __noinline__ uint32_t release_off_path(History<R,S,H,B>& tree, const uint8_t parent[32], const uint8_t committed[32]) {
  static_assert(B <= 64, "one bit per entry");
  if (tree.count != B || !extends(tree, parent, committed)) return 0;
  uint64_t keep = 0; auto at = find(tree, parent);
  for (unsigned i = 0; i < B && at < B; ++i) {
    keep |= uint64_t(1) << at;
    if (equal(tree.entries[at].node.id, committed, 32)) break;
    at = find(tree, tree.entries[at].node.parent);
  }
  uint32_t kept = 0;
  for (unsigned i = 0; i < tree.count; ++i) {
    if (!((keep >> i) & 1)) continue;
#if TC_S5C_ENTRY
    if (kept != i) entry_copy(tree.entries[kept], tree.entries[i]);
#else
    if (kept != i) tree.entries[kept] = tree.entries[i];
#endif
    ++kept;
  }
  uint32_t dropped = tree.count - kept; tree.count = kept;
  return dropped;
}
enum HistoryResult : uint32_t { STORED, ALREADY_STORED, MISSING_PARENT, HISTORY_FULL, INVALID_HISTORY, HISTORY_PENDING };
#if TC_SETTLEMENT
// A node carrying an import row this validator's checked-value ring does not hold
// yet: nothing stored, no vote; admitted once the host posts the row (Q2). Not a refusal.
constexpr HistoryResult IMPORT_WAITING = HistoryResult(HISTORY_PENDING + 1);
#endif
// Shared scalar preflight: STORED means replay is needed, not that any state
// has been admitted. Existing nodes and malformed/unavailable edges need no
// collective job. Preserve the reference rejection precedence exactly.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B>
TC_FN HistoryResult check_history(const History<R,S,H,B>& tree,const auth::Genesis<R>& genesis,
    const Node& node,uint32_t count,uint32_t& parent) {
  parent=B;
  if (!tree.count || tree.count > B) return INVALID_HISTORY;
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // Format B with slots (plan I15, D3): the node's placement point takes the
  // position before its first request, so it spans count + 1 positions.
  if (count + 1 > H) return HISTORY_FULL;
  const uint64_t span = uint64_t(count) + 1;
#else
  if (count > H) return HISTORY_FULL;
#endif
  uint8_t id[32]; node_id(genesis.id, node, id);
  if (!equal(id, node.id, 32) || node.market != tree.genesis.market || !node.view || node.sunset > 1) return INVALID_HISTORY;
  if (find(tree, node.id) < B) return ALREADY_STORED;
  parent = find(tree, node.parent);
  if (parent == B) return MISSING_PARENT;
  const auto& p = tree.entries[parent].node;
#if TC_NODE_TIME && !defined(TC_BREAK_NT_MONOTONIC_UNCHECKED)
  // Rule 1 (node time): never below the parent's, on every path (no clock is read here).
  if (node.time < p.time) return INVALID_HISTORY;
#endif
#if TC_NODE_TIME && defined(TC_BREAK_NT_REPLAY_CLOCK)
  // Broken build: every path (replay included) consults this validator's clock.
  if (node.time + TC_TIME_TOLERANCE_MS + TC_TIME_TRANSIT_MS < tc_nt_local_clock_ms) return INVALID_HISTORY;
#endif
#if TC_FORMAT_B && TC_MAKER_SLOTS
  if (node.view <= p.view || p.position > UINT64_MAX-span || node.position != p.position+span) return INVALID_HISTORY;
#else
  if (node.view <= p.view || p.position > UINT64_MAX-count || node.position != p.position+count) return INVALID_HISTORY;
#endif
  if (tree.count == B) return HISTORY_FULL;
  return STORED;
}
// Only this path admits a proposed node: authenticated execution from an
// available parent, followed by comparison of actual history AND state. A peer
// never supplies a trusted "verified" bit or directly shares another's state.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
#if TC_MAKER_SLOTS
static __device__ __noinline__ HistoryResult admit(History<R,S,H,B>& tree, const auth::Genesis<R>& genesis,
                                                  const Node& node, const auth::Request* events, uint32_t count,
                                                  auth::Scratch& scratch,
                                                  const uint8_t* section = auth::EMPTY_SECTION, uint32_t section_len = 2) {
#else
static __device__ __noinline__ HistoryResult admit(History<R,S,H,B>& tree, const auth::Genesis<R>& genesis,
                                                  const Node& node, const auth::Request* events, uint32_t count,
                                                  auth::Scratch& scratch) {
#endif
  uint32_t parent=B;auto status=check_history(tree,genesis,node,count,parent);
  if(status!=STORED)return status;
  uint8_t id[32];
  auto& e = tree.entries[tree.count];
  e.execution = tree.entries[parent].execution;
#if TC_NODE_TIME
  e.execution.node_time = node.time;  // the node's time for its placement point and slot requests
#endif
#if TC_MAKER_SLOTS
  // The section the node names, applied from the parent's final state first.
  // Length 0 (a zero-filled command's) is the empty section.
  if (!section_len) { section = auth::EMPTY_SECTION; section_len = 2; }
  slots::section_hash(section, section_len, id);
  if (!equal(id, node.slots, 32) || !auth::apply_section(e.execution, section, section_len, scratch)) return INVALID_HISTORY;
#endif
  auth::Result result;
  for (unsigned i = 0; i < count; ++i) {
#if TC_SETTLEMENT
    // An import ends its node (settlement spec section 5, maker slots Q3).
    if (i + 1 < count && settle::is_import(events[i].bytes, events[i].length)) return INVALID_HISTORY;
#endif
    auto admitted = auth::apply(e.execution, genesis, events[i].bytes, events[i].length, result, scratch);
#if TC_SETTLEMENT
    if (admitted == auth::IMPORT_WAITING) return IMPORT_WAITING;
#endif
    if (admitted == auth::CAPACITY_UNAVAILABLE) return HISTORY_FULL;
    if (admitted != auth::APPLIED) return INVALID_HISTORY;
  }
  // The entry began as a copy of its parent, trees included, and each event
  // told the trees what it wrote: only that is hashed again.
#if TC_FORMAT_B
  if (!auth::commitment_kept(e.execution, genesis, id) || !equal(id, node.state, 32)) return INVALID_HISTORY;
  // Format B: the node's event root from the leaves its events just produced.
  if (!auth::node_events(e.execution, genesis, tree.entries[parent].node.position, id) ||
      !equal(id, node.history, 32)) return INVALID_HISTORY;
#if TC_STREAM_RING
  if (!events_store(e.events, events, count)) return HISTORY_FULL; // the ring is full: refused
#else
  for (unsigned i = 0; i < count; ++i) e.events[i] = events[i];
#endif
  e.event_count = count; e.node = node; e.first = 0; ++tree.count;
  auth::set_version(e.execution, node.id, 0); // a state based on this node
  return STORED;
#else
  if (!auth::commitment_kept(e.execution, genesis, id) || !equal(id, node.state, 32) ||
      !equal(e.execution.history, node.history, 32)) return INVALID_HISTORY;
#if TC_STREAM_RING
  if (!events_store(e.events, events, count)) return HISTORY_FULL; // the ring is full: refused
#else
  for (unsigned i = 0; i < count; ++i) e.events[i] = events[i];
#endif
  e.event_count = count; e.node = node; e.first = 0; ++tree.count;
  return STORED;
#endif
}
#if TC_FORMAT_B
// Format B (plan I12): whether a tentative stream based on node `base` (its id
// and position), holding every leaf since, continues certified node `x`, whose
// parent is at `parent_position`. Either x is the base, or x's parent is the
// base and the leaves the stream holds at x's positions give x's event root.
// With the base as x's parent the leaves before x's range are the base's own
// state's, so equal leaves in the range mean the stream passed through x's
// final state. A node further from the base is not carried (the stream starts
// again from it; nothing is lost but the tail's execution).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool continues(const auth::State<R,S,H>& stream, const auth::Genesis<R>& genesis,
                                              const uint8_t* base, uint64_t base_position, const Node& x,
                                              uint64_t parent_position) {
  if (x.position < base_position || x.position > stream.market.executed) return false;
  if (x.position == base_position) return equal(x.id, base, 32);
#ifndef TC_BREAK_TAIL_CARRY_ANY_FORK
  if (!equal(x.parent, base, 32) || parent_position != base_position) return false;
#endif
  uint8_t root[32];
  return parent_position <= x.position && auth::node_events(stream, genesis, parent_position, root, x.position) &&
         equal(root, x.history, 32);
}
#if TC_MAKER_SLOTS
// Format B with slots (plan I12, I15): a tail run past x carries only across the
// leader's cut, the placement point it applied at x's end: the stream's leaf at
// x.position + 1 is a placement point and is `cut_leaf` (the leaf the cut made
// with the next node's section, which the tail's node will name). With nothing
// run past x the section is applied when the stream starts (slot_stream_start).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool continues_cut(const auth::State<R,S,H>& stream, const auth::Genesis<R>& genesis,
                                                  const uint8_t* base, uint64_t base_position, const Node& x,
                                                  uint64_t parent_position, const uint8_t* cut_leaf) {
  if (!continues(stream, genesis, base, base_position, x, parent_position)) return false;
  if (x.position == stream.market.executed) return true;
#ifdef TC_BREAK_S4B_CUT_UNCHECKED
  (void)cut_leaf; return true;  // Broken build (s4b mutations): any tail past x is carried.
#else
  const auth::Receipt* point = auth::receipt_at(stream, x.position + 1);
  return cut_leaf && point && point->result.kind == auth::PLACEMENT_KIND && equal(point->result.history, cut_leaf, 32);
#endif
}
#endif
#endif
// Admission policy: scalar callers keep the original GPU implementation. A
// collective runtime may return HISTORY_PENDING and resume with a bound result;
// that value is GPU scheduling state, never a wire/protocol outcome.
struct ScalarHistoryAdmission {
  template<uint32_t R,uint32_t S,uint32_t H,uint32_t B>
  TC_FN HistoryResult operator()(History<R,S,H,B>& tree,const auth::Genesis<R>& genesis,
#if TC_MAKER_SLOTS
      const Node& node,const auth::Request* events,uint32_t count,auth::Scratch& scratch,
      const uint8_t* section = auth::EMPTY_SECTION, uint32_t section_len = 2) const {
    return admit(tree,genesis,node,events,count,scratch,section,section_len);
  }
#else
      const Node& node,const auth::Request* events,uint32_t count,auth::Scratch& scratch) const {
    return admit(tree,genesis,node,events,count,scratch);
  }
#endif
};
// A leader snapshots whichever contiguous tentative prefix is currently ready.
// Count zero is permitted for completing a carried prefix in a later view.
// Neither a minimum event batch nor a new customer action is required.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool make_node(const auth::State<R,S,H>& execution, const auth::Genesis<R>& genesis,
#if TC_MAKER_SLOTS
                     const Node& parent, uint64_t view, Node& node, const uint8_t* known_root = nullptr,
                     const uint8_t* section_hash = nullptr) {
#else
                     const Node& parent, uint64_t view, Node& node, const uint8_t* known_root = nullptr) {
#endif
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(PROPOSE);
#endif
  if (view <= parent.view || execution.market.market != parent.market || execution.market.executed < parent.position) return false;
#if TC_FORMAT_B
  node = {}; node.market = parent.market; node.view = view; node.position = execution.market.executed;
  copy32(node.parent, parent.id);
#if TC_NODE_TIME
  node.time = execution.node_time;  // the leader's stamp at its cut (State::node_time)
#endif
  // Format B: the event root of this node's own leaves (parent.position + 1 ..).
  if (!auth::node_events(execution, genesis, parent.position, node.history)) return false;
#else
  node = {}; node.market = parent.market; node.view = view; node.position = execution.market.executed;
  copy32(node.parent, parent.id); copy32(node.history, execution.history);
#endif
#if TC_MAKER_SLOTS
  // `execution` already carries the section applied at the node's start.
  if (section_hash) copy32(node.slots, section_hash); else slots::section_hash(auth::EMPTY_SECTION, 2, node.slots);
#endif
  // known_root: this exact state's root, already computed where it was produced.
  // Every validator that votes replays the events and hashes the result itself.
  if (known_root) copy32(node.state, known_root);
  else if (!auth::commitment(execution, genesis, node.state)) return false;
  node_id(genesis.id, node, node.id); return true;
}
#if TC_MAKER_SLOTS
// One node executed again from its parent's final state `s` by a validator that
// keeps the node outside its tree (the pin, actor.cuh pin_note): its recorded
// slot section first (length 0 reads as the empty section; its hash must be
// node.slots), then its events, then the node's transcript root and state root
// must be the node's. With slots on the transcript alone would not show a
// placement point that was skipped, so the state root is checked too. False:
// `s` is not usable.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool replay_node(auth::State<R,S,H>& s, const auth::Genesis<R>& genesis, const Node& node,
                                                const auth::Request* events, uint32_t count, const uint8_t* section,
                                                uint32_t section_len, auth::Scratch& scratch, auth::Result& result, uint8_t* root) {
  if (!section_len) { section = auth::EMPTY_SECTION; section_len = 2; }
#if TC_FORMAT_B
  const uint64_t base = s.market.executed;  // the parent's position: the node's events follow it
#endif
#if TC_NODE_TIME
  s.node_time = node.time;
#endif
  slots::section_hash(section, section_len, root);
  if (!equal(root, node.slots, 32) || !auth::apply_section(s, section, section_len, scratch)) return false;
  for (unsigned k = 0; k < count; ++k) {
#if TC_SETTLEMENT
    // An import ends its node, as admit has it.
    if (k + 1 < count && settle::is_import(events[k].bytes, events[k].length)) return false;
#endif
    if (auth::apply(s, genesis, events[k].bytes, events[k].length, result, scratch) != auth::APPLIED) return false;
  }
#if TC_FORMAT_B
  // Format B: the node's event root (its placement point first) from the leaves just made.
  return auth::node_events(s, genesis, base, root) && equal(root, node.history, 32) &&
         auth::commitment_kept(s, genesis, root) && equal(root, node.state, 32);
#else
  return equal(s.history, node.history, 32) && auth::commitment_kept(s, genesis, root) && equal(root, node.state, 32);
#endif
}
#endif
} // namespace tc::consensus
