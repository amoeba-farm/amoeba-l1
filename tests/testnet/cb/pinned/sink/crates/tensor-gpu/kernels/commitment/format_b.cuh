// Commitment format B (decided 16 November 2026): no running
// market digest; each event has a leaf; each node commits to a tree over its own
// events, binding the first position and the count; the node id is the only
// chain. The leader's early receipt signs a step's receipt leaves.
// The rulebook is
// tests/format_b_model.py, whose vectors tests/format_b.cu checks these against.
//
// Behind TC_FORMAT_B (off by default; commitment/tree.cuh includes this file only
// when it is on). Nothing on the chain's path calls these yet (slice S1).
//
// Every function that hashes is out of line and stages its integers in the
// caller's output buffer, never in a local array (the CUDA 12.8/12.9 hazard with
// inline helpers holding scratch while a caller's local array is live).
#pragma once
#include "../crypto/ed25519.cuh"

namespace tc::merkle::b {
TC_CONST char LEAF_DOMAIN[32] = "amoeba/tensor/event-leaf/b1";
// The batched fixture's leaf domain (tests/batched_node.cu FORMAT_LEAF_DOMAIN).
TC_CONST char FIXTURE_LEAF_DOMAIN[32] = "amoeba/tensor/event-leaf/x";
TC_CONST char PLACEMENT_DOMAIN[32] = "amoeba/tensor/placement-leaf/b1";
TC_CONST char NODE_EVENTS_DOMAIN[32] = "amoeba/tensor/node-events/b1";
TC_CONST char NODE_ID_DOMAIN[32] = "amoeba/tensor/prefix/b1";
TC_CONST char SUNSET_DOMAIN[32] = "amoeba/tensor/sunset-node/v1";
TC_CONST char SLOT_NODE_DOMAIN[32] = "amoeba/tensor/slot-node/v1";
TC_CONST char RECEIPT_LEAF_DOMAIN[32] = "amoeba/tensor/receipt-leaf/b1";
TC_CONST char EARLY_RECEIPT_DOMAIN[32] = "amoeba/tensor/early-receipt/b1";

constexpr uint32_t STEP_HEAD_BYTES = 32 + 32 + 4 + 4 + 8 + 8 + 8 + 32 + 8 + 32 + 32; // 200
enum LeafForm : uint32_t { RUNTIME_LEAF = 0, FIXTURE_LEAF = 1 };

static __device__ __noinline__ void put_le(uint8_t* out, uint64_t value, uint32_t bytes) {
  for (uint32_t i = 0; i < bytes; ++i) out[i] = uint8_t(value >> (8 * i));
}
static __device__ __noinline__ uint64_t get_le(const uint8_t* in, uint32_t bytes) {
  uint64_t value = 0;
  for (uint32_t i = 0; i < bytes; ++i) value |= uint64_t(in[i]) << (8 * i);
  return value;
}
// tc::Outcome's first 32 bytes, field by field (the padding written as zero, so
// a stale pad in memory cannot change a leaf).
static __device__ __noinline__ void outcome_head(const Outcome* o, uint8_t* out) {
  put_le(out, o->position, 8); out[8] = o->status; out[9] = o->reason; out[10] = 0; out[11] = 0;
  put_le(out + 12, o->fills, 4); put_le(out + 16, o->filled, 4); put_le(out + 20, o->rested, 4);
  put_le(out + 24, o->notional, 8);
}

// leaf = H(D || request hash || fills (24 B each, in order) || outcome head).
// False (and `out` untouched beyond scratch use) when the outcome's fill count is
// not the number of fills given: the leaf binds both.
static __device__ __noinline__ bool event_leaf(const uint8_t* request_hash, const FillRecord* fills, uint32_t count,
                                               const Outcome* o, uint32_t form, uint8_t* out) {
  if (o->fills != count) return false;
  Sha256 h; sha_init(&h);
  sha_update(&h, form == FIXTURE_LEAF ? FIXTURE_LEAF_DOMAIN : LEAF_DOMAIN, 32);
  sha_update(&h, request_hash, 32);
  for (uint32_t j = 0; j < count; ++j) {
    put_le(out, fills[j].maker_position, 8); put_le(out + 8, fills[j].maker_account, 4);
    put_le(out + 12, fills[j].price, 4); put_le(out + 16, fills[j].qty, 4); put_le(out + 20, 0, 4);
    sha_update(&h, out, 24);
  }
  outcome_head(o, out);
  sha_update(&h, out, 32);
  sha_final(&h, out);
  return true;
}
// The fixture's form: the request hash is SHA-256 of the 64-byte order row.
static __device__ __noinline__ bool fixture_leaf(const TxVector* tx, const FillRecord* fills, uint32_t count,
                                                 const Outcome* o, uint8_t* request_scratch, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, tx, 64); sha_final(&h, request_scratch);
  return event_leaf(request_scratch, fills, count, o, FIXTURE_LEAF, out);
}
// A placement point (or slot record) at its own stream position (plan I15).
static __device__ __noinline__ void placement_leaf(const uint8_t* record_hash, const Outcome* o, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, PLACEMENT_DOMAIN, 32); sha_update(&h, record_hash, 32);
  outcome_head(o, out); sha_update(&h, out, 32); sha_final(&h, out);
}

// node_events = H(D || genesis || market u32 || first u64 || count u64 || tree). `tree` must not be `out`.
static __device__ __noinline__ void node_events_root(const uint8_t* genesis, uint32_t market, uint64_t first,
                                                     uint64_t count, const uint8_t* tree, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, NODE_EVENTS_DOMAIN, 32); sha_update(&h, genesis, 32);
  put_le(out, market, 4); put_le(out + 4, first, 8); put_le(out + 12, count, 8); sha_update(&h, out, 20);
  sha_update(&h, tree, 32); sha_final(&h, out);
}
// protocol/history.cuh node_id's fields with the b1 domain; `events` is the node's
// event root. slots may be null (maker slots off). No input may be `out`.
static __device__ __noinline__ void node_id(const uint8_t* genesis, uint32_t market, uint64_t view, uint64_t position,
                                            const uint8_t* parent, const uint8_t* events, const uint8_t* state,
                                            uint32_t sunset, const uint8_t* slots, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, NODE_ID_DOMAIN, 32); sha_update(&h, genesis, 32);
  put_le(out, market, 4); put_le(out + 4, view, 8); put_le(out + 12, position, 8); sha_update(&h, out, 20);
  sha_update(&h, parent, 32); sha_update(&h, events, 32); sha_update(&h, state, 32);
  if (sunset) { sha_update(&h, SUNSET_DOMAIN, 32); put_le(out, sunset, 4); sha_update(&h, out, 4); }
  if (slots) { sha_update(&h, SLOT_NODE_DOMAIN, 32); sha_update(&h, slots, 32); }
  sha_final(&h, out);
}

// The step tree's leaf: the event leaf and the arrival fields the ordering audit reads.
static __device__ __noinline__ void receipt_leaf(const uint8_t* leaf, uint64_t arrival, uint32_t ring_slot,
                                                 uint8_t* out) {
  sha_fixed_words<11>(RECEIPT_LEAF_DOMAIN, [&](unsigned i) {
    if (i < 8) return sha_load_be(leaf + 4 * i);
    return sha_bswap32(i == 8 ? uint32_t(arrival) : i == 9 ? uint32_t(arrival >> 32) : ring_slot);
  }, out);
}
// The bytes the leader signs once a step (STEP_HEAD_BYTES).
struct StepHead {
  uint32_t market, leader;
  uint64_t view, first, count, log_size;
  uint8_t genesis[32], step_tree[32], log_root[32], signed_before[32];
};
static __device__ __noinline__ void step_head(const StepHead& s, uint8_t* out) {
  for (int i = 0; i < 32; ++i) out[i] = uint8_t(EARLY_RECEIPT_DOMAIN[i]);
  for (int i = 0; i < 32; ++i) out[32 + i] = s.genesis[i];
  put_le(out + 64, s.market, 4); put_le(out + 68, s.leader, 4); put_le(out + 72, s.view, 8);
  put_le(out + 80, s.first, 8); put_le(out + 88, s.count, 8);
  for (int i = 0; i < 32; ++i) out[96 + i] = s.step_tree[i];
  put_le(out + 128, s.log_size, 8);
  for (int i = 0; i < 32; ++i) { out[136 + i] = s.log_root[i]; out[168 + i] = s.signed_before[i]; }
}
static __device__ __noinline__ bool parse_step_head(const uint8_t* in, StepHead& s) {
  for (int i = 0; i < 32; ++i) if (in[i] != uint8_t(EARLY_RECEIPT_DOMAIN[i])) return false;
  for (int i = 0; i < 32; ++i) s.genesis[i] = in[32 + i];
  s.market = uint32_t(get_le(in + 64, 4)); s.leader = uint32_t(get_le(in + 68, 4)); s.view = get_le(in + 72, 8);
  s.first = get_le(in + 80, 8); s.count = get_le(in + 88, 8);
  for (int i = 0; i < 32; ++i) s.step_tree[i] = in[96 + i];
  s.log_size = get_le(in + 128, 8);
  for (int i = 0; i < 32; ++i) { s.log_root[i] = in[136 + i]; s.signed_before[i] = in[168 + i]; }
  return true;
}

// One order's early receipt, as a client holds it.
struct Receipt {
  uint8_t head[STEP_HEAD_BYTES], signature[64], request_hash[32];
  uint64_t arrival;
  uint32_t ring_slot, index, path_count, fill_count;
  Outcome outcome;
  uint8_t path[64][32];
};
struct Scratch {
  StepHead head;
  uint8_t leaf[32], receipt_leaf[32], tree[32], events[32];
  crypto::ed25519::VerifyScratch ed;
};
// A client's check (tests/format_b_model.py verify_receipt). On success `leaf` holds
// the event leaf the leader stated at position head.first + index.
static __device__ __noinline__ bool verify_receipt(const Receipt& r, const FillRecord* fills, const uint8_t* leader_key,
                                                   const uint8_t* genesis, Scratch& s, uint8_t* leaf) {
  if (!parse_step_head(r.head, s.head) || !equal32(s.head.genesis, genesis)) return false;
  if (!s.head.count || r.index >= s.head.count || r.outcome.position != s.head.first + r.index) return false;
  if (r.path_count > 64 || !event_leaf(r.request_hash, fills, r.fill_count, &r.outcome, RUNTIME_LEAF, leaf)) return false;
  receipt_leaf(leaf, r.arrival, r.ring_slot, s.receipt_leaf);
  if (!inclusion_tree(s.receipt_leaf, r.index, s.head.count, r.path, r.path_count, s.tree) ||
      !equal32(s.tree, s.head.step_tree)) return false;
  return crypto::ed25519::verify(leader_key, 32, r.head, STEP_HEAD_BYTES, r.signature, 64, s.ed);
}
// The node half of the lying-leader proof: `node_leaf` at position p of a node
// (market, first, count, events) with its path, and the leader's stated leaf
// differs. Whether the node is certified, and of the receipt's market and view, is
// checked by the caller with the consensus rules (the certificate format is
// unchanged by format B).
static __device__ __noinline__ bool node_contradicts(const uint8_t* stated_leaf, uint64_t p, const uint8_t* genesis,
                                                     uint32_t market, uint64_t first, uint64_t count,
                                                     const uint8_t* events, const uint8_t* node_leaf,
                                                     const uint8_t (*path)[32], uint32_t path_count, Scratch& s) {
  if (!count || p < first || p - first >= count) return false;
  if (!inclusion_tree(node_leaf, p - first, count, path, path_count, s.tree)) return false;
  node_events_root(genesis, market, first, count, s.tree, s.events);
  return equal32(s.events, events) && !equal32(node_leaf, stated_leaf);
}
} // namespace tc::merkle::b
