// TEST ONLY. A model run of the kernel sources on the VM: not a GPU result and
// not a CPU path of the chain. Nothing outside tests/through_model.py uses it.
//
// One block of 32 threads as 32 cooperative coroutines that meet at every warp
// or block primitive (shuffle, ballot, __syncwarp, __syncthreads). Between two
// meetings the lanes run one at a time, in an order the harness chooses:
// ascending (rank 0 first), descending (rank 0 last) or shuffled. A result that
// depends on which lane runs first after a barrier then shows up as a
// difference, or as lanes that are no longer at the same primitive (LOCKSTEP
// VIOLATION). The card cannot be asked for a particular order; this can.
// x86-64 only (the context switch is a few lines of assembly).
// Written by the second independent reviewer of parallel/through.cuh on
// 10 November 2026; adopted as it was, with this comment.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <functional>

#define __device__
#define __noinline__ __attribute__((noinline))
#define __constant__
#define __global__

namespace warp {
constexpr int N = 32;
enum Kind { K_NONE, K_SHUP, K_SHXOR, K_SHFL, K_BALLOT, K_ANY, K_SYNCWARP, K_SYNCTHREADS, K_MAX, K_OR, K_DONE };
struct State {
  void* main_sp = nullptr; void* sp[N];
  char* stacks[N] = {};
  int cur = -1;
  bool active = false;
  uint64_t in[N], snap[N];
  int kind[N];
  int order_mode = 0; // 0 ascending, 1 descending, 2 shuffled
  uint64_t rng = 88172645463325252ull;
  std::function<void(int)> body;
  unsigned long long rounds = 0;
};
inline State& S() { static State s; return s; }
inline uint64_t next_rng() { auto& s = S(); s.rng ^= s.rng << 13; s.rng ^= s.rng >> 7; s.rng ^= s.rng << 17; return s.rng; }
extern "C" void model_ctx_switch(void** save_sp, void* load_sp);
asm(".text\n.globl model_ctx_switch\nmodel_ctx_switch:\n"
    "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
    "movq %rsp,(%rdi)\nmovq %rsi,%rsp\n"
    "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");
inline void lane_entry() {
  auto& s = S(); int lane = s.cur;
  s.body(lane);
  s.kind[lane] = K_DONE;
  model_ctx_switch(&s.sp[lane], s.main_sp);
  abort();
}
inline void meet(int kind, uint64_t value) {
  auto& s = S();
  int lane = s.cur;
  s.in[lane] = value; s.kind[lane] = kind;
  model_ctx_switch(&s.sp[lane], s.main_sp);
}
inline void run(std::function<void(int)> body) {
  auto& s = S();
  s.body = body; s.active = true;
  const size_t stack = 1 << 20;
  for (int i = 0; i < N; ++i) {
    if (!s.stacks[i]) s.stacks[i] = (char*)aligned_alloc(64, stack);
    uint64_t* top = (uint64_t*)(s.stacks[i] + stack);
    top[-1] = 0; top[-2] = (uint64_t)(void (*)())lane_entry;
    for (int k = 3; k <= 8; ++k) top[-k] = 0;
    s.sp[i] = (void*)(top - 8);
    s.kind[i] = K_NONE;
  }
  for (;;) {
    int order[N];
    for (int i = 0; i < N; ++i) order[i] = s.order_mode == 1 ? N - 1 - i : i;
    if (s.order_mode == 2) for (int i = N - 1; i > 0; --i) { int j = next_rng() % (i + 1); int t = order[i]; order[i] = order[j]; order[j] = t; }
    for (int k = 0; k < N; ++k) {
      int lane = order[k];
      if (s.kind[lane] == K_DONE) continue;
      s.cur = lane;
      model_ctx_switch(&s.main_sp, s.sp[lane]);
    }
    ++s.rounds;
    int kind = s.kind[0];
    for (int i = 1; i < N; ++i) if (s.kind[i] != kind) {
      fprintf(stderr, "LOCKSTEP VIOLATION: lane 0 at %d, lane %d at %d\n", kind, i, s.kind[i]); abort();
    }
    if (kind == K_DONE) break;
    memcpy(s.snap, s.in, sizeof s.snap);
  }
  s.active = false; s.cur = -1;
}
} // namespace warp

struct ModelIdx { unsigned x; };
struct ModelLaneIdx { struct X { operator unsigned() const { return (unsigned)warp::S().cur; } } x; };
static ModelLaneIdx threadIdx;
static const ModelIdx blockDim{32}, blockIdx{0}, gridDim{1};

template <typename T> inline T __shfl_up_sync(unsigned, T v, unsigned d) {
  int lane = warp::S().cur; warp::meet(warp::K_SHUP, (uint64_t)v);
  return (unsigned)lane >= d ? (T)warp::S().snap[lane - d] : v;
}
template <typename T> inline T __shfl_xor_sync(unsigned, T v, unsigned d) {
  int lane = warp::S().cur; warp::meet(warp::K_SHXOR, (uint64_t)v);
  return (T)warp::S().snap[lane ^ d];
}
template <typename T> inline T __shfl_sync(unsigned, T v, unsigned src) {
  warp::meet(warp::K_SHFL, (uint64_t)v);
  return (T)warp::S().snap[src % 32];
}
inline unsigned __ballot_sync(unsigned, bool p) {
  warp::meet(warp::K_BALLOT, p ? 1 : 0);
  unsigned r = 0; for (int i = 0; i < 32; ++i) if (warp::S().snap[i]) r |= 1u << i; return r;
}
inline unsigned __reduce_max_sync(unsigned mask, unsigned value) {
  warp::meet(warp::K_MAX, value);
  unsigned result = 0;
  for (int i = 0; i < 32; ++i)
    if ((mask & (1u << i)) && result < warp::S().snap[i]) result = warp::S().snap[i];
  return result;
}
inline unsigned __reduce_or_sync(unsigned mask, unsigned value) {
  warp::meet(warp::K_OR, value);
  unsigned result = 0;
  for (int i = 0; i < 32; ++i) if (mask & (1u << i)) result |= warp::S().snap[i];
  return result;
}
inline bool __any_sync(unsigned, bool p) {
  warp::meet(warp::K_ANY, p ? 1 : 0);
  for (int i = 0; i < 32; ++i) if (warp::S().snap[i]) return true; return false;
}
inline void __syncwarp() { warp::meet(warp::K_SYNCWARP, 0); }
inline void __syncthreads() { warp::meet(warp::K_SYNCTHREADS, 0); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline int __ffs(unsigned v) { return __builtin_ffs((int)v); }
inline unsigned atomicOr(unsigned* p, unsigned v) { unsigned o = *p; *p |= v; return o; }
inline unsigned atomicExch(unsigned* p, unsigned v) { unsigned o = *p; *p = v; return o; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p += v; return o; }
inline unsigned atomicMin(unsigned* p, unsigned v) { unsigned o = *p; if (v < o) *p = v; return o; }
inline unsigned atomicMax(unsigned* p, unsigned v) { unsigned o = *p; if (v > o) *p = v; return o; }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { auto o = *p; *p += v; return o; }
inline unsigned long long atomicOr(unsigned long long* p, unsigned long long v) { auto o = *p; *p |= v; return o; }
inline uint64_t clock64() { return 0; }
template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
