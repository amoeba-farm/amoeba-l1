#pragma once
// ---- Outbound ring holds ----
// The card never overwrites slots the host has not sent: when its outbound ring has no room it
// holds the frames and tries again on a later turn. These counters say how often, per path:
// [0] word repair wave, [1] packed fan-out wave, [2] plain transmit turn, [3] API replies.
// Counters only; nothing reads them on the card.
__device__ unsigned long long tc_tx_hold_counts[4];
__device__ __forceinline__ void tc_tx_hold(unsigned path) { atomicAdd(&tc_tx_hold_counts[path], 1ull); }
extern "C" __global__ void tc_term_tx_hold_stats(unsigned long long* out) {
  if (threadIdx.x < 4) out[threadIdx.x] = tc_tx_hold_counts[threadIdx.x];
}
// ---- end section 12.11 ----
