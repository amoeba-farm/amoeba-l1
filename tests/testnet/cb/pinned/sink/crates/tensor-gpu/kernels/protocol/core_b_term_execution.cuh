#pragma once
#include "core_b_term_prefix.cuh"

namespace tc::consensus::coreb {

// Check a contiguous, locally sealed extension of an execution worker's
// applied anchor. The first warp participates. A separate block can verify
// the COMMIT for the same target.
struct TermExecutionPath {
  TermAnchor anchors[TERM_PROOF_RANGES + 1];
  uint32_t count;
};

__device__ __noinline__ bool term_execution_path(const uint8_t genesis[32], uint32_t market, const TermAnchor& prior,
                                                const TermAnchor& target, const TermRange* ranges,
                                                const TermOrderSeal* seals, uint32_t count, TermExecutionPath& work) {
  static_assert(TERM_PROOF_RANGES < 32, "one additional lane checks the target anchor");
  if (blockDim.x < 32 || blockDim.y != 1 || blockDim.z != 1 || threadIdx.x >= 32) return false;
  const uint32_t rank = threadIdx.x;
  if (!rank) { work.count = 0; work.anchors[0] = prior; }
  bool ok = ranges && seals && count && count <= TERM_PROOF_RANGES &&
            prior.position < target.position && prior.term <= target.term && !zero32(prior.id);
  if (ok && rank < count) {
    const auto& range = ranges[rank];
    const auto& seal = seals[rank];
    auto& anchor = work.anchors[rank + 1];
    ok = range.term == target.term && range.end > range.begin && range.end - range.begin == seal.orders &&
         equal(range.orders, seal.root, 32) && term_range_name(genesis, market, range, anchor);
    if (!ok) anchor = {};
  }
  __syncwarp();
  if (ok && rank < count) ok = term_range_follows(work.anchors[rank], ranges[rank]);
  if (ok && rank == count) ok = term_same_anchor(work.anchors[count], target);
  const bool valid = __all_sync(0xffffffffu, ok);
  if (!rank && valid) work.count = count;
  __syncwarp();
  return valid;
}

}  // namespace tc::consensus::coreb
