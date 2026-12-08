#pragma once
#include "history_job.cuh"
#if TC_S5C_INTAKE_LANES
#include "../protocol/receipts.cuh" // request_identity
#endif

namespace tc::parallel {
// Pool intake on the grid's lanes.
//
// A validator checks every request it is sent before pooling it: a trade's
// Ed25519 signature against its session's key. Until 11 November it did so on
// its dispatching lane, one request after another, with ref10's scalar
// verifier (about 5 ms each on the RTX 2070, a quarter of all turn time under
// load). Here the requests a turn took in are checked side by side: one warp a
// request, with the session's prepared table (fast::verify_prepared_warp, the
// table built at the grant), or, for a key named by a grant still in the pool
// (no table yet), one lane with the scalar verifier itself.
//
// What is accepted does not change, and it is the actor that decides it
// (consensus::intake_flush). The lanes only answer "this key passed for this
// request". A request is pooled by the same pool_request as before, in the
// order it arrived; where its first candidate key is the one a lane passed
// for exactly that request, the scalar check of that key is skipped, and
// everything else (another candidate, a lane that failed, a request with no
// lane) is checked as before, on the dispatching lane. So a bad signature is
// refused before pooling, by the scalar check, whatever the lanes said; the
// lanes can only save work. verify_prepared_warp decides as verify_valid_key
// does for the table prepare(key) built, and refuses a table of another key
// (crypto/ed25519_fast.cuh).
//
// Ownership: the authority (the turn's owner) writes `lanes` and `count` while
// the checks are EMPTY and reads `ok` once they are READY; while QUEUED, lane w
// is checked by one warp, whose lane 0 alone writes lanes[w].ok, and only the
// group's rank 0 moves the phase, between two barriers. Messages, keys and
// tables are the owner's and are not written while QUEUED (its turn waits).
template<uint32_t H> struct RequestChecks {
  struct Lane {
    // The key checked, and the session's prepared table (null: a grant's key,
    // checked by the scalar verifier).
    const auth::SessionTable* table;
    const uint8_t* message;
    const uint8_t* signature;
    uint32_t message_len, signature_len;
    // Which request of the owner's intake this is, and the answer.
    uint32_t index, ok;
    uint8_t key[32];
    uint64_t pad;
  };
  static_assert(sizeof(Lane) % 16 == 0, "a lane is a multiple of 16 bytes");
  // VerifyScratch is 1,880 bytes: padded so that each lane's starts where the
  // last one's did modulo 16.
  struct Scratch { crypto::ed25519::VerifyScratch verify; uint64_t pad; };
  static_assert(sizeof(Scratch) % 16 == 0, "lane scratch: a multiple of 16");
  // The job phases by name, for the actor (protocol/actor.cuh), which is
  // compiled before this namespace exists.
  static constexpr uint32_t EMPTY = JOB_EMPTY, QUEUED = JOB_QUEUED, READY = JOB_READY;
  uint32_t phase, count, error, pad;
  const void* owner;
  uint64_t owner_pad;
  // Counts, diagnostic only: launches, lanes, lanes that passed, lanes with a
  // prepared table, and lanes whose request was checked again on the
  // dispatching lane (its lane did not pass).
  uint64_t jobs, lanes_checked, lanes_passed, prepared;
  uint64_t fallback, pad2;
  Lane lanes[H];
  Scratch scratch[H];
#if TC_S5C_INTAKE_LANES
  // S5c: every intake request's identity (request_identity, a SHA-256 of its
  // signed fields), one thread a request, side by side; pool_request reads it
  // instead of hashing on the dispatching lane. The owner sets the intake
  // (its first request and the stride between them) while EMPTY.
  const uint8_t* intake_base;
  uint32_t intake_stride, intake_count;
  uint32_t ids_ok[H];
  uint8_t ids[H][32];
#endif
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
#if !TC_S5C_INTAKE_LANES
#error "TC_LANE_INTAKE_LEAF extends TC_S5C_INTAKE_LANES"
#endif
  // Follower: each intake request's arrival leaf too (arrival_leaf of its ring
  // slot and identity); the slot read at `intake_seq_offset` from the request in its intake entry.
  uint32_t intake_seq_offset, leaf_pad[3];
  uint8_t leaves[H][32];
#endif
  TC_FN void reset() {
#if TC_S5C_INTAKE_LANES
    intake_base = nullptr; intake_stride = intake_count = 0;
#endif
    phase = JOB_EMPTY; count = error = 0; owner = nullptr;
    jobs = lanes_checked = lanes_passed = prepared = fallback = 0;
  }
  // A warp's place among the group's warps.
  TC_FN static unsigned warp_rank(const GridGroup&) { return (threadIdx.x / 32) * gridDim.x + blockIdx.x; }
  TC_FN static unsigned warp_rank(const BlockGroup&) { return threadIdx.x / 32; }
  // Every thread of the group calls this; blockDim.x is a multiple of 32
  // (tc_runtime_step refuses any other), so every warp is whole.
  template<typename Group>
  __device__ __noinline__ void run(Group group) {
    if (phase != JOB_QUEUED) return;
    const unsigned warps = group.size() / 32, lane = threadIdx.x & 31;
    for (unsigned w = warp_rank(group); w < count; w += warps) {
      auto& l = lanes[w]; auto& s = scratch[w].verify; bool ok = false;
      if (l.table) ok = crypto::ed25519::fast::verify_prepared_warp<auth::SESSION_TABLE>(l.key, 32, *l.table, l.message,
                          l.message_len, l.signature, l.signature_len, s);
      else if (!lane) ok = crypto::ed25519::verify_valid_key(l.key, 32, l.message, l.message_len, l.signature, l.signature_len, s);
      if (!lane) { l.ok = ok; group.worked(); }
#if TC_VERIFY_ONCE
      if (!lane && ok) { uint8_t d[32]; vonce_digest(l.key, 32, l.message, l.message_len, l.signature, l.signature_len, d); vonce_remember(d); }
#endif
    }
#if TC_S5C_INTAKE_LANES
    for (unsigned i = group.rank(); i < intake_count; i += group.size()) {
      const auto& r = *reinterpret_cast<const auth::Request*>(intake_base + size_t(i) * intake_stride);
      ids_ok[i] = consensus::request_identity(r, ids[i]) ? 1u : 0u;
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
      if (ids_ok[i]) consensus::arrival_leaf(*reinterpret_cast<const uint64_t*>(intake_base + size_t(i) * intake_stride + intake_seq_offset), ids[i], leaves[i]);
#endif
#ifdef TC_BREAK_S5C_INTAKE_LANES
      ids[i][0] ^= 1; // broken build: every precomputed identity is wrong
#endif
    }
#endif
    group.sync();
    if (!group.rank()) {
      ++jobs; lanes_checked += count;
      for (unsigned w = 0; w < count; ++w) { lanes_passed += lanes[w].ok != 0; prepared += lanes[w].table != nullptr; }
      phase = JOB_READY;
    }
    group.sync();
  }
};
static_assert(sizeof(RequestChecks<32>) % 16 == 0, "the request checks grow a job by a multiple of 16 bytes");
} // namespace tc::parallel
