#include <cstdint>

extern "C" __global__ void tc_live_clock_sample(uint64_t* output) {
  if (!blockIdx.x && !threadIdx.x) {
    uint64_t ticks;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ticks));
    output[0] = ticks;
  }
}
