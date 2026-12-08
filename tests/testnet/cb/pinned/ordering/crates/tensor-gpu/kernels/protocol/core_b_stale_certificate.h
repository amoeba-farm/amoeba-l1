#pragma once
#include <stdint.h>
// A verified certificate at the head of an endpoint's queue whose target anchor no longer resolves here
// (height() NONE) on the range ring. It resolved when it was queued (receive()
// checks that), so either the ring retired its anchor since, or it names a position this endpoint does not hold.
//   DROP_APPLIED: its target position is at or below this endpoint's own committed tip (the anchor of
//                 live.verified_commit): the ranges it certifies are already committed here, so dropping it loses
//                 nothing. Counted; never fatal.
//   WAIT:         its target lies above the committed tip (ahead of the window, or unknown): it may certify ranges not
//                 committed here yet, so it is never dropped; it stays at the head until its anchor resolves.
// Nothing here applies or signs anything.
namespace tc_stale_certificate {
#ifdef __CUDACC__
#define TC_STALE_HD __host__ __device__ inline
#else
#define TC_STALE_HD inline
#endif
enum Action : uint32_t { WAIT = 0, DROP_APPLIED = 1 };
TC_STALE_HD Action action(uint64_t target_position, uint64_t committed_tip_position) {
  return target_position <= committed_tip_position ? DROP_APPLIED : WAIT;
}
#undef TC_STALE_HD
}  // namespace tc_stale_certificate
