#pragma once
// The batch path, slice S3 (TC_BATCH_WIRE): the batch store's types,
// included by batch_intake.cuh before its job (the job reads and writes store entries). The lane's side
// is batch_wire.cuh.
//
// A batch message (one sender, one id) is stored as it arrives, frame by frame, straight into an entry's
// body: no transport assembly slot, no message hash on the lane (each request is authenticated by the
// job; what the proposal names is the root the job makes). Body layout (little-endian u32s):
//   [0] kind: BODY_CLIENT (a client's or gateway's batch, taken by the intake job) or BODY_KEPT (a
//       validator's kept set, sent to a peer that asked for it by its root; checked by the verify job)
//   [4] count; [8 + 4i] the byte offset of request i from the body's start; a kept set (BODY_KEPT) then has
//       [8 + 4 count + 4i] each request's index in the batch the answering validator took it from; then the requests, each as
//       wire::encode writes an auth::Request (u32 length, bytes), in the sender's order.
// Storage parameters (not protocol bounds): TC_BATCH_WIRE_BYTES the largest batch message (1 MiB:
// 4,332 trades of 234 bytes, so batch::MAX, 4,096 at H 4,096, binds first); TC_BATCH_WIRE_SLOTS
// entries a validator (the oldest unpinned entry is reused).
#if TC_BATCH_WIRE
namespace tc::consensus::batch {
#ifndef TC_BATCH_WIRE_BYTES
#define TC_BATCH_WIRE_BYTES 1048576
#endif
// Entries a validator: by default four for every 1,024 of H (at least 16). Measured on four cards (section 12): 16
// entries at H 16,384 held exactly the load's 16,384 orders ahead in batches of 1,024, so every resend evicted a held
// batch (3,059 evictions at one follower), half the orders went as records and followers fetched kept sets.
#ifdef TC_BATCH_WIRE_SLOTS
constexpr uint32_t WIRE_SLOTS_ = TC_BATCH_WIRE_SLOTS;
#elif TC_CORE_B_CHAIN
// Chained decisions: about three undecided nodes, the decided ones not yet executed
// and the one being built each hold up to H / 1,024 batches, beside the load's 8,192 ahead: twelve for every 1,024
// of H (at least 48). Measured on the rig with sixteen: a follower's held batches were evicted by resends (held_evicted
// 11, no_entry 9) and it stayed behind for good (no catch-up on this path).
constexpr uint32_t WIRE_SLOTS_ = 12 * MAX / 1024 > 48 ? 12 * MAX / 1024 : 48;
#else
constexpr uint32_t WIRE_SLOTS_ = 4 * MAX / 1024 > 16 ? 4 * MAX / 1024 : 16;
#endif
constexpr uint32_t WIRE_BYTES = TC_BATCH_WIRE_BYTES, WIRE_IDS = 4;
constexpr uint32_t WIRE_FRAME = transport::FRAGMENT_BYTES;
constexpr uint32_t BODY_CLIENT = 1, BODY_KEPT = 2, BODY_HEAD = 8;
#if TC_CBC_LARGE_BODY
#if !TC_CORE_B_CATCHUP
#error "large archived bodies require Core B catch-up"
#endif
constexpr uint32_t WIRE_SLOTS = WIRE_SLOTS_ + 1;  // last entry reserved for a large catch-up body
constexpr uint32_t CBC_BODY_BYTES = BODY_HEAD + MAX * (12 + auth::MAX_REQUEST_BYTES);
constexpr uint32_t WIRE_BODY_CAPACITY = CBC_BODY_BYTES > WIRE_BYTES ? CBC_BODY_BYTES : WIRE_BYTES;
#if TC_CBC_LARGE_BODY_SPARSE
__device__ uint8_t* tc_wire_cbc_body[WIRE_IDS];
#else
__device__ uint8_t tc_wire_cbc_body[WIRE_IDS][WIRE_BODY_CAPACITY];
#endif
#else
#if TC_CBC_LARGE_BODY_SPARSE
#error "sparse catch-up buffers require oversized catch-up bodies"
#endif
constexpr uint32_t WIRE_SLOTS = WIRE_SLOTS_;
constexpr uint32_t WIRE_BODY_CAPACITY = WIRE_BYTES;
#endif
constexpr uint32_t WIRE_FRAMES = (WIRE_BODY_CAPACITY + WIRE_FRAME - 1) / WIRE_FRAME, WIRE_WORDS = (WIRE_FRAMES + 63) / 64;
// The runs one COPY job fills (the reference parts of one node): a storage size.
constexpr uint32_t WIRE_RUNS = 64;
enum WireState : uint32_t {
  W_FREE,   // nothing
  W_PART,   // frames arriving
  W_DONE,   // every frame held; its job not run yet
  W_JOB,    // its intake or verify job queued
  W_HELD,   // usable: `root` names its `admitted` kept requests (kept[p]: their indexes in the body)
  W_EMPTY,  // its job kept nothing (or the verify failed): never named
};
struct alignas(16) Entry {
  uint32_t state, kind, source, total, received, count, admitted, kept_bytes, deferred, pins, pad[2];
  // done_order: when its last frame came (its job runs in this order); slot_base: the receive position
  // of its request 0 (one sequence with single frames, wire_slot); number_base: the arrival number of
  // its first kept request (intake); touched: the last frame's time, for reuse; generation: bumped
  // every reuse (a plan or a copy naming an older use finds it gone).
  uint64_t done_order, slot_base, number_base, touched, generation, pad2;
  uint8_t id[32], root[32];
  uint64_t present[WIRE_WORDS];
  uint32_t kept[MAX];
  uint32_t orig[MAX];       // the leader's (the first sender's) index of each kept request in its batch: its receive slot offset
  uint8_t leaves[MAX][32];  // body_leaf of each kept request (the proposal's record leaf)
#if TC_CORE_B && !TC_CB_SLIM_TERM_ORDERING
  uint8_t vkeys[MAX][32];   // core B: the session key this validator's intake verified request i (body index) with
#endif
#if TC_CBC_LARGE_BODY
  uint8_t* catchup_body;
#endif
  uint8_t body[WIRE_BYTES];
  TC_FN uint8_t* data() {
#if TC_CBC_LARGE_BODY
    if (catchup_body) return catchup_body;
#endif
    return body;
  }
  TC_FN const uint8_t* data() const {
#if TC_CBC_LARGE_BODY
    if (catchup_body) return catchup_body;
#endif
    return body;
  }
};
#if TC_CB_SLIM_TERM_ORDERING
// Multi-GPU term ordering hosts exactly one validator per process (tc_term_funded_identity
// enforces hosted_mask = 1 << who), eliminating 3 unused Entry[WIRE_SLOTS] arrays (-111 MiB/card).
struct WireStore {
  Entry slots[WIRE_SLOTS];
  TC_FN Entry* operator[](uint32_t) { return slots; }
  TC_FN const Entry* operator[](uint32_t) const { return slots; }
};
__device__ WireStore tc_wire;
#else
__device__ Entry tc_wire[WIRE_IDS][WIRE_SLOTS];
#endif
// One reference part's events, to be copied from a store entry into a node's events (the COPY job).
struct WireRun { auth::Request* dst; const Entry* entry; uint32_t from, count, slot, first; uint64_t generation; EventSpan span;
                 uint64_t lnum, lslot; };  // the leader's first arrival number and its batch's first receive slot (S4's leaves)
} // namespace tc::consensus::batch
#endif
