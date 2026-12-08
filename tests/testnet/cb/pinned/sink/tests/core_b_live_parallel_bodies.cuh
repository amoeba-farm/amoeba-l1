// The final staged body shares the grid with certificate verification.
namespace parallel_bodies {
__device__ uint32_t enabled;
__device__ uint64_t groups, ranges, grid_levels, separate_levels;
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
__device__ uint64_t verified_groups_reused, preview_groups_reused;
#endif

__device__ __noinline__ bool materialize(const mb::Item& item, uint32_t j, parallel::GridGroup g) {
  const bool have_body = j < item.range_count;
  if (have_body && !materialize_header(item.body[j], item.ranges[j])) return false;
  const bool overlap_proof = enabled == 2;
#if TC_CB_TERM_OVERLAP_INGRESS_SEAL
  // The final full body's verified groups stay immutable until item.copied.
  // A separate CTA can seal them while the owners copy the request frames.
  constexpr uint32_t seal_groups = 256;
  const uint64_t groups_address = have_body ? item.body[j].group_address() : 0;
  const bool split_seal = overlap_proof && gridDim.x >= 3 && groups_address &&
      item.body[j].count == seal_groups * mb::REPLY_ROWS;
#else
  constexpr bool split_seal = false;
#endif
  if (overlap_proof && !blockIdx.x) {
    const bool valid = term_verify_prefix_block<N,true>(committee,MARKET,TERM_COMMIT,item.target,
                                                  local.proof.certificate,local.verify);
    if (!threadIdx.x) local.good[0]=valid || mutated(4);
#if TC_CB_TERM_OVERLAP_INGRESS_SEAL
  } else if (split_seal && blockIdx.x == 1) {
    const auto* groups = reinterpret_cast<const uint8_t (*)[32]>(groups_address);
    for (uint32_t level = 1; seal_groups >> level; ++level) {
      window_level(groups, nodes, seal_groups, level, threadIdx.x, blockDim.x);
      __syncthreads();
    }
    if (!threadIdx.x) window_range(groups, nodes, seal_groups, 0, seal_groups, local.seals[j].root);
#endif
  } else {
    const uint32_t reserved = overlap_proof ? (split_seal ? 2u : 1u) * blockDim.x : 0;
    if (have_body) {
      const auto& body = item.body[j];
      for (uint32_t i = g.rank()-reserved; i < body.count; i += g.size()-reserved)
        if (!materialize_row(body, i)) atomicOr(&local.bad, 1u);
    }
  }
  g.sync();
  if (local.bad || (overlap_proof && !local.good[0])) return false;
  if (!have_body) return true;
  const uint32_t count = body_leaf_count(item.body[j]);
  for (uint32_t level = 1; !split_seal && (count >> level); ++level) {
    window_level(leaves, nodes, count, level, g.rank(), g.size());
    g.sync();
  }
  if (!g.rank()) {
    ++groups;
    ++ranges;
    if (!split_seal) grid_levels += 31 - __clz(count);
    separate_levels += 31 - __clz(count);
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
    verified_groups_reused += item.body[j].group_address() != 0;
#endif
    if (!split_seal) window_range(leaves, nodes, count, 0, count, local.seals[j].root);
    local.seals[j].orders = item.body[j].count;
    verified_body_groups[j] = item.body[j].group_address() != 0;
  }
  g.sync();
  return true;
}
} // namespace parallel_bodies

extern "C" __global__ void tc_live_sink_parallel_bodies_enable(uint32_t mode) {
  if (!blockIdx.x && !threadIdx.x && !local.rows && mode<=2) parallel_bodies::enabled = mode;
}

extern "C" __global__ void tc_live_sink_parallel_bodies_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = parallel_bodies::groups;
  out[1] = parallel_bodies::ranges;
  out[2] = parallel_bodies::grid_levels;
  out[3] = parallel_bodies::separate_levels;
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
  out[4] = parallel_bodies::verified_groups_reused;
  out[5] = parallel_bodies::preview_groups_reused;
#endif
}
