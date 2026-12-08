#pragma once

// Private execution scratch only. Both leaf sets read the sealed outcome and
// neither tree consumes the other's internal nodes.
__device__ uint32_t tc_receipt_rolling_fusion;
__device__ uint64_t tc_receipt_rolling_joined, tc_receipt_rolling_measured, tc_receipt_rolling_ns;
__device__ uint64_t tc_receipt_rolling_prefilled;

#include "core_b_fast_rolling_leaf.cuh"

static __device__ __noinline__ void receipt_rolling_parent(const uint8_t (*leaves)[32],
    uint8_t (*nodes)[32], uint32_t count, uint32_t level, uint32_t i) {
  const auto left = i << level;
  const auto right = left + (1u << (level - 1));
  tree_tiles::hash_pair(window_block(leaves, nodes, count, left, level - 1),
                        window_block(leaves, nodes, count, right, level - 1),
                        nodes[window_level_at(count, level) + i]);
}

template<typename X, typename W, typename S>
static __device__ __noinline__ void receipt_rolling_make_leaf(
    const X& x, const W* work, S* scratch, uint64_t begin, uint32_t i, bool fixed) {
  uint8_t frame_bytes[32];
  const uint8_t* frame = frame_bytes;
#if TC_CB_ROLLING_FRAME_PREHASH
  if (scratch->rolling_frames_ready) frame = scratch->rolling_frames[i];
  else rolling_frame_digest(x.in.events[i], frame_bytes, fixed);
#else
  const auto& event = x.in.events[i];
  if (fixed && event.length == 234) fixed_trade_frame(event.bytes, frame_bytes);
  else {
    Sha256 hash;
    sha_init(&hash);
    sha_update(&hash, event.bytes, event.length);
    sha_final(&hash, frame_bytes);
  }
#endif
  const auto admission = work->admissions[i];
  const auto* receipt = admission == auth::APPLIED
      ? scratch->leaves[work->results[i].position - x.parent_executed - 1] : nullptr;
  auto* leaf = scratch->rolling.range.leaves[i];
  if (fixed) fixed_rolling_leaf(begin + i, admission, frame, receipt, leaf);
  else rolling_leaf(begin + i, admission, frame, receipt, leaf);
}

constexpr uint32_t PREFILL_ROWS = 8192;
constexpr uint32_t PREFILL_GRID = 12;
constexpr uint32_t PREFILL_BLOCK = 128;
constexpr uint32_t PREFILL_AUTH_LANES = PREFILL_GRID * PREFILL_BLOCK - 32;
constexpr uint32_t PREFILL_SHORT_BEGIN = ((PREFILL_ROWS % PREFILL_AUTH_LANES) + 31u) & ~31u;
constexpr uint32_t PREFILL_NORMALIZERS = PREFILL_ROWS / 8;
constexpr uint32_t PREFILL_ROLLING_ROWS = 4096;

template<typename X, typename W, typename S, typename G>
static __device__ __noinline__ void receipt_rolling_levels(
    const X& x, const W* w, S* scratch, uint32_t applied, G g, bool prefilled, uint32_t rolling_prefix) {
  auto& rolling = scratch->rolling.range;
  const uint64_t end = x.in.node.position;
  const uint64_t begin = end - x.in.count;
  constexpr uint32_t receipt_stride = 4;
  const uint32_t split = blockIdx.x / receipt_stride;
  const uint32_t receipt_blocks = (gridDim.x + receipt_stride - 1) / receipt_stride;
  const bool fixed = tc_receipt_rolling_fusion == 2;
  if (prefilled) {
    for (uint32_t i = PREFILL_ROLLING_ROWS + g.rank(); i < x.in.count; i += g.size())
      receipt_rolling_make_leaf(x, w, scratch, begin, i, fixed);
  } else if (blockIdx.x % receipt_stride == 0) {
    const uint32_t first = split * blockDim.x + threadIdx.x;
    for (uint32_t i = first; i < (applied >> 1); i += receipt_blocks * blockDim.x)
      receipt_rolling_parent(scratch->leaves, scratch->nodes, applied, 1, i);
  } else {
    const uint32_t first = (blockIdx.x - split - 1) * blockDim.x + threadIdx.x;
    for (uint32_t i = rolling_prefix + first; i < x.in.count; i += (gridDim.x - receipt_blocks) * blockDim.x) {
      receipt_rolling_make_leaf(x, w, scratch, begin, i, fixed);
    }
  }
  g.sync();

  for (uint32_t level = 1; (x.in.count >> level) || (applied >> (level + 1)); ++level) {
    const uint32_t receipts = applied >> (level + 1);
    const uint64_t first = rolling_first_block(begin, level);
    const uint64_t past = end >> level;
    const uint32_t rolling_nodes = first < past ? uint32_t(past - first) : 0;
    const uint32_t rolling_start = (receipts + 31u) & ~31u;
    for (uint32_t i = g.rank(); i < rolling_start + rolling_nodes; i += g.size()) {
      if (i < receipts) receipt_rolling_parent(scratch->leaves, scratch->nodes, applied, level + 1, i);
      else if (i >= rolling_start) {
        const auto j = i - rolling_start;
        const uint64_t child = (first + j) << 1;
        tree_tiles::hash_pair(rolling.block(begin, child, level - 1),
                              rolling.block(begin, child + 1, level - 1),
                              rolling.nodes[rolling.offset(level) + j]);
      }
    }
    g.sync();
  }
}
