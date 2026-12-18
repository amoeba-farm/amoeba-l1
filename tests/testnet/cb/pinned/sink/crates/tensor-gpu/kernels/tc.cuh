// Tensor Chain v0 device logic: everything a market does, as device code.
// Layouts mirror tensor-core/src/wire.rs and tensor-gpu/src/state.rs; a layout
// probe checks them on every GPU run (tc_layout).
#pragma once
#include <stddef.h>
#include <string.h>
#include <stdint.h>

#define TC_FN __device__ inline
#define TC_CONST __constant__ const

#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
// Diagnostic only: cycles of the dispatching lane's per-frame and
// hashing work, per owner. `owner` is set by tc_runtime_step around each dispatch() call (8:
// none, so grid jobs and other threads count nothing); read by tc_lane_diag. No rule reads it.
namespace tc::lane {
__device__ unsigned long long diag[8][128];
__device__ long long lap_at;
__device__ unsigned owner = 8;
// Section 14: the dispatch phase of the call open on the lane (set by tc_runtime_step) and, per owner
// and phase, the decision-time kind OTHER's cycles and pieces (decision_time.cuh charge()).
__device__ unsigned phase_now;
__device__ unsigned long long other_ph[8][16][2];
struct Timer {
  unsigned i; long long t;
  __device__ explicit Timer(unsigned k, unsigned long long bytes = 0) : i(k), t(0) {
    if (owner >= 8 || blockIdx.x || threadIdx.x) { i = 128; return; }
    diag[owner][k] += 1; diag[owner][k + 2] += bytes; t = clock64();
  }
  __device__ ~Timer() { if (i < 128 && owner < 8) diag[owner][i + 1] += (unsigned long long)(clock64() - t); }
};
#if defined(TC_DECISION_TIME)
// The decision-time kind open on the lane, mirrored by runtime/decision_time.cuh.
__device__ unsigned kind_now;
// Hashing by the decision-time kind open on the lane: [owner][kind] finals, bytes updated, update cycles.
__device__ unsigned long long kinds[8][32][3];
struct KTimer {
  long long t; unsigned on;
  __device__ explicit KTimer(unsigned long long bytes) : t(0), on(owner < 8 && !blockIdx.x && !threadIdx.x) {
    if (on) { kinds[owner][kind_now & 31][1] += bytes; t = clock64(); }
  }
  __device__ ~KTimer() { if (on && owner < 8) kinds[owner][kind_now & 31][2] += (unsigned long long)(clock64() - t); }
};
__device__ inline void final_count() { if (owner < 8 && !blockIdx.x && !threadIdx.x) kinds[owner][kind_now & 31][0] += 1; }
#define TC_LANE_K(bytes) ::tc::lane::KTimer tc_lane_ktimer{(unsigned long long)(bytes)}
#define TC_LANE_FINAL() ::tc::lane::final_count()
#else
#define TC_LANE_K(bytes) ((void)0)
#define TC_LANE_FINAL() ((void)0)
#endif
// Laps: lap_start() then lap(k): the cycles since the last lap (or start) to bucket k (k: calls, k+1: cycles).
__device__ inline void lap_start() { if (owner < 8 && !blockIdx.x && !threadIdx.x) lap_at = clock64(); }
__device__ inline void lap(unsigned k) {
  if (owner >= 8 || blockIdx.x || threadIdx.x) return;
  const long long t = clock64(); diag[owner][k] += 1; diag[owner][k + 1] += (unsigned long long)(t - lap_at); lap_at = t;
}
}  // namespace tc::lane
#define TC_LANE_T(k, bytes) ::tc::lane::Timer tc_lane_timer_##k{k, (unsigned long long)(bytes)}
#endif

#include "tc/switches_slices.cuh"
#include "tc/switches_core_b.cuh"
#if TC_UNIFIED_WORM_VM
// The engine's worm (tc/unified_worm.cuh): the Core B embedding of Worm VM v2 (crates/tensor-gpu/worm_vm, the pinned
// copy of crates/tensor-gpu/kernels/worm_vm) outside namespace tc, at protocol/auth.cuh's sizes: the tick's working book
// holds the whole order pool and the state arena every registered worm at its tier's largest state.
#ifndef TC_MARKET_ORDERS
#define TC_MARKET_ORDERS 4096
#endif
#ifndef TC_WORM_VM_BOOK
#define TC_WORM_VM_BOOK TC_MARKET_ORDERS
#endif
#ifndef TC_WORM_VM_STATE_BYTES
#define TC_WORM_VM_STATE_BYTES (80u * 16384u)
#endif
#include "../worm_vm/coreb/coreb.cuh"
#endif
namespace tc {

#include "tc/types.cuh"
#include "tc/sha256.cuh"
// ---- The market -------------------------------------------------------------

#if TC_UNIFIED
// The unified engine (switches_core_b.cuh TC_UNIFIED): its rows, sections, rules and checks, in place of the market's.
#include "tc/unified.cuh"
#else
#if TC_MARKET_TRANSFER
#include "transfer.cuh"
#endif
#include "tc/market.cuh"
#include "tc/events.cuh"
#endif
}  // namespace tc
