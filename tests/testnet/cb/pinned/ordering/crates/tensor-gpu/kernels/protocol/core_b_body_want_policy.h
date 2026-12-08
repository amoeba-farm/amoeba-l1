#pragma once
#include <stdint.h>
// When a follower asks the leader again for a whole body it holds no fragment of (funded::prompt_body_wants;
// The span storm of 30 November).
//
// The leader sends each follower's bodies in range order, so two kinds of evidence say range k is missing here:
//   later:   a later range's body is already verified here, so k's frames came before it and were lost;
//   stalled: the certificate cursors have not moved for STALL_NS (the silence fallback), which covers a body lost
//            at the tail, where no later body can prove the loss.
// Stalled is not evidence about k by itself: anything that holds the cursors (a slow disk under the durable
// acknowledgement, the gate before every PREPARE) stalls them while bodies arrive normally. Under the rule before,
// a stall made every held proposal without a body due at once, so a follower asked for a range whose proposal had
// just arrived and whose frames were a few milliseconds behind it; the leader, having queued every frame of k to that
// follower (bulk phase DONE), rewound and queued the whole range again; the copies arrived as duplicates, the rewound
// follower's cursor went back under the other followers' (the span sender's multi-range batches) and its receive
// fell back to the scalar path. On 30 November's card run every one of those rewinds was of a range sent whole, with
// no datagram lost anywhere.
//
// absent_due: on stalled evidence alone, an absent body is due only once its proposal has been held here for grace_ns
// (the body had time to arrive) and no body frame of any range has arrived for grace_ns (frames come in range order,
// so while the lane delivers, k's frames are queued behind, not lost). A body lost at the tail still is asked for:
// the lane goes quiet. grace_ns 0: the rule before.
namespace tc_body_want {
#ifdef __CUDACC__
#define TC_WANT_HD __host__ __device__ inline
#else
#define TC_WANT_HD inline
#endif
constexpr uint64_t GRACE_NS = 25000000ull;  // funded::RETRY_NS / 8, recovery's STALL_NS
// later: a later body is verified here. held_at: when this follower first saw k's proposal held with no body
// (nonzero). lane_at: when it last saw a body frame arrive (0: none yet).
TC_WANT_HD bool absent_due(bool later, bool stalled, uint64_t now, uint64_t held_at, uint64_t lane_at,
                           uint64_t grace_ns) {
  if (later) return true;
  if (!stalled) return false;
  if (!grace_ns) return true;
  const bool held_long = held_at && now >= held_at && now - held_at >= grace_ns;
  const bool lane_quiet = !lane_at || (now >= lane_at && now - lane_at >= grace_ns);
  return held_long && lane_quiet;
}
#undef TC_WANT_HD
}  // namespace tc_body_want
