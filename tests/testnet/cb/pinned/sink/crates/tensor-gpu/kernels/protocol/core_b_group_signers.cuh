#pragma once
// Included in coreb execution after its exact signature predicates.
namespace observed_signers {
__device__ bool enabled;
__device__ unsigned long long waves, session_checks, root_checks;

extern "C" __global__ void tc_live_observed_signers(uint32_t value, unsigned long long* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (value <= 1 && !tc_cb_replay) enabled = value;
  out[0] = enabled; out[1] = waves; out[2] = session_checks; out[3] = root_checks;
}

TC_FN void record_wave(uint32_t sessions, uint32_t roots) {
  ++waves; session_checks += sessions; root_checks += roots;
}

template<uint32_t S> struct Plan {
  // One extra bucket for Ed25519 keys introduced in this range, then a scan sentinel.
  uint32_t count[S+2], start[S+2], within[dense::N], row[dense::N];
};
template<uint32_t S> __device__ Plan<S> plan;

// A two-level block scan. Only the first CTA participates; callers join the
// whole grid before reading any offset. Each lane owns consecutive buckets.
template<uint32_t S> TC_FN void scan(Plan<S>& a) {
  if (blockIdx.x) return;
  __shared__ uint32_t warp_total[32];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t width = (S + 2 + blockDim.x - 1) / blockDim.x;
  const uint32_t begin = threadIdx.x * width, end = min(begin + width, S + 2);
  uint32_t local = 0;
  for (uint32_t k = begin; k < end; ++k) local += a.count[k];
  uint32_t prefix = local;
  for (unsigned shift = 1; shift < 32; shift *= 2) {
    const uint32_t x = __shfl_up_sync(0xffffffffu, prefix, shift);
    if (lane >= shift) prefix += x;
  }
  if (lane == 31) warp_total[warp] = prefix;
  __syncthreads();
  if (warp == 0) {
    uint32_t total = lane < blockDim.x / 32 ? warp_total[lane] : 0;
    for (unsigned shift = 1; shift < 32; shift *= 2) {
      const uint32_t x = __shfl_up_sync(0xffffffffu, total, shift);
      if (lane >= shift) total += x;
    }
    warp_total[lane] = total;
  }
  __syncthreads();
  uint32_t cursor = prefix - local + (warp ? warp_total[warp - 1] : 0);
  for (uint32_t k = begin; k < end; ++k) {
    a.start[k] = cursor;
    cursor += a.count[k];
  }
}

template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ void verify(const auth::State<R,S,H>& parent,
    const auth::Request* ev, uint32_t n,
    parallel::VerificationFact* facts, auth::Scratch* scratch, uint32_t v, uint64_t start,
    const uint32_t* map, const parallel::FalconQueue<H>& queue, parallel::GridGroup g, bool grouped) {
  auto& a = plan<S>;
  const uint32_t lane = threadIdx.x % 32, lanes = g.size(), rank = g.rank();
  for (uint32_t k = rank; k < S + 2; k += lanes) a.count[k] = 0;
  g.sync();
  for (uint32_t i = rank; i < n; i += lanes) {
    auto& f = facts[i];
    if (f.profile != 2) continue;
    const uint32_t k = min(f.session, S);
    const uint32_t peers = __match_any_sync(__activemask(), k);
    const unsigned leader = __ffs(peers) - 1;
    uint32_t base = 0;
    if (lane == leader) base = atomicAdd(&a.count[k], uint32_t(__popc(peers)));
    a.within[i] = __shfl_sync(peers, base, leader) + __popc(peers & ((1u << lane) - 1));
  }
  g.sync();
  scan(a);
  g.sync();
  for (uint32_t i = rank; i < n; i += lanes)
    if (facts[i].profile == 2) a.row[a.start[min(facts[i].session, S)] + a.within[i]] = i;
  g.sync();
  const uint32_t sessions = a.start[S + 1], controls = queue.count, warps = lanes / 32;
  const uint32_t roots = sessions ? min(controls, max(1u, warps / 8)) : warps;
  const uint32_t warp = (threadIdx.x / 32) * gridDim.x + blockIdx.x;
  if (warp < roots) {
    for (uint32_t j = warp; j < controls; j += roots) {
      const uint32_t i = queue.rows[j];
      exec_finish_falcon(facts[i], scratch[i]);
    }
  } else {
    for (uint32_t j = (warp - roots) * 32 + lane; j < sessions; j += (warps - roots) * 32) {
      const uint32_t i = a.row[j];
      verify_bound_session_row(parent, ev, n, facts[i], scratch[i], v, start, map, i, grouped);
    }
  }
  if (!rank) record_wave(sessions, queue.root_count);
  g.sync();
}
} // namespace observed_signers
