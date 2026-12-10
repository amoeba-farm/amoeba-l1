#pragma once
#if TC_CB_CHECK_BEFORE_MATCH && (!TC_CB_VERIFY_FIRST_ON_REPLAY || !TC_ADMIT_REPLAY || TC_CB_EXEC_LEGACY)
#error "check-before-match requires canonical verified admission"
#endif
#if TC_CB_INGRESS_AUTH
#include <cuda/atomic>
#include "../../../../../core_b_ingress_auth.cuh"
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
#include "../../../../../core_b_ack_lookahead_descriptor.cuh"
#if !TC_CB_ADAPTIVE_OPENING_VERIFY || !TC_CB_EXEC_OVERLAP_AUTH_ROOT || !TC_CB_TERM_DURABLE_EXEC_SPILL
#error "ACK lookahead requires adaptive opening verification, auth/root overlap and durable spill"
#endif
#endif

#if TC_CB_EXEC_OVERLAP_AUTH_ROOT && TC_CB_EXEC_OVERLAP_AUTH_MATCH && TC_CB_EXEC_OPENING_MAP && \
    TC_CB_TEST_STATE_BANK && TC_CB_NONCE_PREFIX && TC_ADMIT_REPLAY && !TC_MAKER_SLOTS && \
    !TC_CB_EXEC_AHEAD_AUTH && !TC_CB_INTAKE_PREVERIFY
#define TC_CB_DEFER_GRANT_PROOF 1
#else
#define TC_CB_DEFER_GRANT_PROOF 0
#endif
#if TC_ED25519_JOINT_COMB
#include "../crypto/ed25519_joint_rows.cuh"
#endif
// Core B, piece P2: the decided-state execution job (TC_CORE_B; docs/consensus.md).
// Bodies of exec_queue, exec_finish and run_exec as core_b.cuh section 3 declares them. Included after core_b.cuh.
//
// One grid job a decided node. Input: the node, its events (a span of the stream ring, held by the execution
// queue's span set), their count; the validator's ONE decided state D (Actor::stream_candidate). The job:
//   1. the settle-replay walk (parallel::settle_walk: preverify, admission, engine, records, kept trees) from D
//      into the process's replay work area (one parallel::ReplayWork<R,S,H,H> a process: tc_cb_replay);
//   2. a refused event (its admission not APPLIED: apply_with refuses before it writes anything) is taken out
//      and the node walked again from D without it: the outcome of applying the events one at a time;
//   3. the book check on the grid (book::check, as validate does under TC_BOOK_ROOT_GRID), the state root
//      (auth::commitment_kept), the receipt root: S4's receipt tree (receipts.cuh window_level / window_range,
//      runtime.cu receipts_run's shape) over the receipt leaves merkle::b::receipt_leaf(event leaf, arrival
//      number, ring slot) of the applied events in order, the event leaf read from the candidate's kept
//      receipts as run_rcheck reads it; the result digest (result_digest, core_b.cuh);
//   4. the candidate copied into D on the grid and D re-tagged on the node (auth::set_version, as admit tags a
//      stored entry), so the next node's walk derives its kept trees from D.
// Nothing per order runs on the lane: exec_queue queues the job (O(1)), exec_finish takes the one answer.
//
// The job runs in the batch slot or in the enrolled execution worker. Input and answer stay in tc_cb_exec
// until the owner takes the answer. The dedicated worker never owns batch::tc_batch.
//
// Arrival fields of a receipt leaf: the number and receive slot the leader gave each event. They are not in ExecIn;
// whoever copies a node's events into the ring may note them in tc_cb_arrival (by absolute ring position, tagged);
// an event with no note takes (0, 0), as receipts.cuh does for a receipt without arrival fields.
#if TC_CORE_B
#if !(defined(TC_SETTLE_REPLAY_PAR) && TC_SETTLE_REPLAY_PAR) || !TC_STREAM_RING || !TC_BATCH_RECEIPTS || !TC_FORMAT_B
#error "core B's execution job: the grid settle-replay walk (TC_SETTLE_REPLAY_PAR), the stream ring, S4's receipt tree, format B"
#endif
#if TC_MAKER_SLOTS
#error "core B's execution job: no maker slots (the walk's section is not carried by ExecIn)"
#endif
#if TC_CB_CHAIN_RECEIPT_ROOTS
#include "core_b_rolling.cuh"
#endif
#if TC_CB_EXEC_OPENING_MAP && (!TC_ENGINE || !TC_INDEX_PAR || !TC_BOOK_ROOT_GRID)
#error "Core B opening book map requires the index engine and the grid book checker"
#endif
#if TC_CB_EXEC_OVERLAP_AUTH_MATCH && (!TC_CB_EXEC_OPENING_MAP || !TC_CB_EXEC_OVERLAP_AUTH_ROOT)
#error "Core B concurrent matching and authentication requires the opening map and provisional trade walk"
#endif
#if TC_CB_GRID_PRICE_PACK && (!TC_BOOK_ROOT_GRID || !TC_CB_PACKED_PRICE_LEAF || !TC_SHA_WORDS || TC_CHUNKED_LEVELS)
#error "Core B grid price packing needs the grid book check and packed v2 word hashing"
#endif
#if TC_CB_REUSE_OPENING_VERDICTS && (!TC_CB_SPARSE_RETRY_FACTS || !TC_CB_ADAPTIVE_OPENING_VERIFY)
#error "Reusing early opening verdicts requires sparse retry facts and adaptive opening verification"
#endif
#if TC_CB_SPARSE_NORMALIZATION && (!TC_CB_ADAPTIVE_OPENING_VERIFY || !TC_CB_PREVERIFY_NONCE_CONTENDERS || !TC_CB_REFUSAL_EQUIVALENCE)
#error "Sparse normalization requires the adaptive opening verifier"
#endif

#if TC_PACKED_PENDING_REPLACE
#include "core_b_tree_tiles.cuh"
#endif
#if TC_CB_GRID_C2_PRICE
#include "core_b_chunked_grid.cuh"
#endif

namespace tc::consensus::coreb {

// The batch job kind of the execution job: batch::CBEXEC (batch_intake.cuh's enum) must have this value.
constexpr uint32_t EXEC_KIND = batch::CBEXEC;  // (integration: 9; CBORDER is 8)

#if TC_CB_ARCHIVE_BODY
#if !TC_CORE_B_CATCHUP || !TC_CBC_LARGE_BODY || TC_CB_EXEC_LEGACY
#error "the compact body archive needs parallel Core B execution and oversized catch-up"
#endif
struct BodyArchive {
  uint8_t* data;
  uint64_t capacity, used, bodies, full, served, served_after_reuse;
};
__device__ BodyArchive tc_body_archive[batch::WIRE_IDS];
__device__ void cbc_keep_body(uint32_t v, const Node& node, const uint8_t* body, uint32_t length);
#endif

#include "core_b_ahead_auth.cuh"
#if TC_CB_INGRESS_AUTH
namespace ingress_auth {
__device__ Fact* facts;
__device__ uint32_t consume_enabled;
__device__ unsigned long long hits, negative_hits, preclose_hits, preclose_negative_hits;

__device__ __noinline__ uint32_t answer(uint64_t position, const parallel::VerificationFact& fact) {
  if (!consume_enabled || fact.profile != 2) return 0;
  const auto& wire = fact.wire();
  if (wire.length != TRADE_BYTES) return 0;
  auto& row = facts[position & (CAP - 1)];
  using Signal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  Signal state(row.state);
  uint32_t old = READY;
  if (!state.compare_exchange_strong(old, READING, cuda::memory_order_acquire)) return 0;
  const uint32_t result = matches(row, position, wire.bytes, wire.length, fact.key) ? row.answer : 0;
  bool preclose = false;
  if (result) {
    const auto closed = atomicAdd(const_cast<unsigned long long*>(row.closed_at), 0ull);
    preclose = closed && row.checked_ns < closed;
  }
  state.store(READY, cuda::memory_order_release);
  if (result) {
    const unsigned live = __activemask();
    const unsigned negatives = __ballot_sync(live, result == 1);
    const unsigned early = __ballot_sync(live, preclose);
    if (threadIdx.x % 32 == __ffs(live) - 1) {
      atomicAdd(&hits, static_cast<unsigned long long>(__popc(live)));
      if (negatives) atomicAdd(&negative_hits, static_cast<unsigned long long>(__popc(negatives)));
      if (early) atomicAdd(&preclose_hits, static_cast<unsigned long long>(__popc(early)));
      if (early & negatives)
        atomicAdd(&preclose_negative_hits, static_cast<unsigned long long>(__popc(early & negatives)));
    }
  }
  return result;
}
}
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
#include "core_b_ack_lookahead.cuh"
#endif

#include "core_b_exec/work.cuh"
#include "core_b_exec/lane.cuh"
#include "core_b_exec/verify.cuh"
#if TC_CB_ROLLING_FRAME_PREHASH
#include "core_b_fast_rolling_leaf.cuh"

static __device__ __noinline__ void rolling_frame_digest(const auth::Request& event, uint8_t* frame,
                                                         bool fixed) {
  if (fixed && event.length == 234) fixed_trade_frame(event.bytes, frame);
  else {
    Sha256 hash;
    sha_init(&hash);
    sha_update(&hash, event.bytes, event.length);
    sha_final(&hash, frame);
  }
}
#endif

#include "core_b_exec/match_auth.cuh"
#if TC_CB_GROUP_OBSERVED_SIGNERS
#include "core_b_group_signers.cuh"
#endif

#include "core_b_exec/walk.cuh"
#if TC_PACKED_PENDING_REPLACE
#include "core_b_window_tree_tiled.cuh"
#endif
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
#include "core_b_receipt_rolling_fusion.cuh"
#endif

#include "core_b_exec/opening_checks.cuh"
#include "core_b_exec/state_root.cuh"
#include "core_b_exec/run.cuh"
}  // namespace tc::consensus::coreb
#endif
