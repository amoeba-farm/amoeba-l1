// Included in api_source by core_b_external_api_receive.cuh.
#if !TC_CB_TERM_ARRIVAL_MIXED || !TC_CB_TERM_MIXED_LEASE_CLOSE || !TC_CB_TERM_MIXED_RETAIN_HEAD || !TC_CB_TERM_API_GRID_RX || !TC_CB_INGRESS_AUTH
#error TC_CB_EDGE_SIGNATURE requires mixed arrival grid RX, retained lease close and the committed key registry
#endif
#include "core_b_external_api_edge_queue.cuh"

extern "C" __global__ void tc_term_edge_config(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  // Edge admission answers its refusals at peer slot 5: not with open clients.
  if (mode == 1 && !TC_OPEN_CLIENTS && !live.who && !accepted && !live.published && grid_rx_enabled &&
      arrival::mixed_enabled && arrival::close_mode && arrival::ingress_root && arrival::retain_head &&
      arrival::end_position && ingress_keys) {
    const auto& genesis = live.anchors[0];
    edge::potential_grants = !genesis.position && !genesis.term && !arrival::cursor.position &&
        auth::equal(genesis.id, members.genesis, 32) ? 0 : UINT64_MAX;
    edge::open_end = arrival::end_position == arrival::OPEN_END;
    edge::active = true;
  }
  out[0] = edge::enabled();
}
extern "C" __global__ void tc_term_edge_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  const auto ranges = edge::Counter(edge::final_ranges).load(cuda::memory_order_acquire);
  const auto offered = edge::Counter(edge::offered).load(cuda::memory_order_acquire);
  const auto rejected = min(offered, edge::Counter(edge::rejected).load(cuda::memory_order_relaxed));
  out[0] = offered;
  out[1] = offered - rejected;
  out[2] = rejected;
  out[3] = ranges != 0;
  out[4] = edge::Counter(edge::head).load(cuda::memory_order_acquire);
  out[5] = edge::Counter(edge::tail).load(cuda::memory_order_acquire);
  out[6] = ranges;
  out[7] = edge::Counter(edge::held).load(cuda::memory_order_acquire);
  out[8] = ranges ? edge::Counter(edge::final_end).load(cuda::memory_order_relaxed) : 0;
}
