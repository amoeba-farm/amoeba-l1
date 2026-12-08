#pragma once
#include <cooperative_groups.h>

namespace tc::parallel {
// GridGroup requires cuLaunchCooperativeKernel and an occupancy-bounded grid.
// No software spin barrier or assumption that an arbitrary grid is resident.
struct NoIdleWork {
  __device__ void operator()(unsigned, unsigned) const {}
};
#if TC_CB_FOREGROUND_PROJECTION
template<class Work>
__device__ auto foreground_done(const Work& work, int) -> decltype(work.foreground_done(), void()) {
  work.foreground_done();
}
template<class Work> __device__ void foreground_done(const Work&, long) {}
#endif
struct BlockGroup {
  __device__ unsigned rank() const { return threadIdx.x; }
  __device__ unsigned task_rank() const { return threadIdx.x; }
  __device__ unsigned size() const { return blockDim.x; }
  __device__ void sync() const { __syncthreads(); }
  __device__ void worked() const {}
};
struct GridGroup {
  unsigned long long* sm_mask=nullptr;
  __device__ unsigned rank() const { return blockIdx.x*blockDim.x+threadIdx.x; }
  // Spread short independent job arrays across blocks instead of assigning all
  // H<=32 requests to the first block. Dense state copies keep coalesced rank().
  __device__ unsigned task_rank() const { return threadIdx.x*gridDim.x+blockIdx.x; }
  __device__ unsigned size() const { return gridDim.x*blockDim.x; }
  __device__ void sync() const { cooperative_groups::this_grid().sync(); }
  __device__ void worked() const {
    if(sm_mask&&!threadIdx.x) {
      unsigned sm;asm("mov.u32 %0, %%smid;" : "=r"(sm));
      if(sm<512)atomicOr(sm_mask+sm/64,1ull<<(sm%64));
    }
  }
};
// Diagnostic only. Called by workers that actually execute work, never used
// for priority, allocation, protocol time, or any financial decision.
__device__ inline unsigned sm_id() { unsigned sm; asm("mov.u32 %0, %%smid;" : "=r"(sm)); return sm; }
} // namespace tc::parallel
