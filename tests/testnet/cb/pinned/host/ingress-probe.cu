#include <cuda/atomic>
#include <stdint.h>

using Word = uint64_t;
using Read = cuda::atomic_ref<Word, cuda::thread_scope_system>;

struct Config {
  Word* ring_head;
  Word* stopped;
};

struct State {
  Word start;
  Word last_work;
  Word last_head;
  Word probes;
  Word signals;
  Word rechecks;
  Word launches;
};

__device__ __forceinline__ Word ticks() {
  Word n;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n));
  return n;
}

extern "C" __global__ void ingress_probe(const Config* config, State* state,
                                         Word duration, Word spin,
                                         cudaGraphConditionalHandle repeat,
                                         cudaGraphConditionalHandle work) {
  if (threadIdx.x || blockIdx.x) return;
  const Word opened = ticks();
  if (!state->start) {
    state->start = opened;
    ++state->launches;
  }
  ++state->probes;
  Word head = 0, now;
  bool stopped, due;
  do {
    now = ticks();
    stopped = Read(*config->stopped).load(cuda::memory_order_acquire) != 0 ||
              now - state->start >= duration;
    head = Read(*config->ring_head).load(cuda::memory_order_acquire);
    due = !state->last_work || now - state->last_work >= 500'000;
    if (stopped || head != state->last_head || due) break;
    __nanosleep(1024);
  } while (now - opened < spin);

  const bool changed = head != state->last_head;
  const bool eligible = !stopped && (changed || due);
  if (eligible) {
    state->last_head = head;
    state->last_work = now;
    state->signals += changed;
    state->rechecks += !changed;
  }
  if (stopped) state->start = 0;
  cudaGraphSetConditional(work, eligible);
  cudaGraphSetConditional(repeat, !stopped);
}
