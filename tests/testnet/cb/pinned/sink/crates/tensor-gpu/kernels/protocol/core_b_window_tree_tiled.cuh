// Included inside tc::consensus::coreb after the engine has released range_workspace.
#pragma once

// The caller places leaves [lo, hi) at their aligned offsets in cur. Each
// complete parent stays at its aligned tile offset, including in a partial tile.
template<typename Destination>
TC_FN void fold_window_tile(uint32_t lo, uint32_t hi, Destination destination) {
  auto& tile = engine::range_workspace.tree;
  auto* cur = tile.cur;
  auto* nxt = tile.nxt;
  __syncthreads();
  for (uint32_t level = 1; level <= 6; ++level) {
    lo = (lo + 1) >> 1;
    hi >>= 1;
    if (lo >= hi) break;
    const uint32_t i = lo + threadIdx.x;
    if (i < hi) {
      tree_tiles::hash_pair(cur[2 * i], cur[2 * i + 1], nxt[i]);
      merkle::copy32(destination(level, i), nxt[i]);
    }
    __syncthreads();
    auto* previous = cur;
    cur = nxt;
    nxt = previous;
  }
}

TC_FN void window_receipt_tile(const uint8_t (*leaves)[32], uint8_t (*nodes)[32], uint32_t n, uint32_t t) {
  const uint32_t start = t * 64, len = min(64u, n - start);
  if (threadIdx.x < len) merkle::copy32(engine::range_workspace.tree.cur[threadIdx.x], leaves[start + threadIdx.x]);
  fold_window_tile(0, len, [&](uint32_t level, uint32_t i) {
    return nodes[window_level_at(n, level) + (start >> level) + i];
  });
}

TC_FN void window_receipt_upper(uint8_t (*nodes)[32], uint32_t n) {
  // For the live 8192-row range, at most 128 level-six roots survive.
  // Consume pairs into separate storage, then use the ordinary tile fold.
  const uint32_t pairs = n >> 7;
  if (pairs && pairs <= 64) {
    const auto* src = nodes + window_level_at(n, 6);
    auto* cur = engine::range_workspace.tree.cur;
    const uint32_t i = threadIdx.x;
    if (i < pairs) {
      tree_tiles::hash_pair(src[2 * i], src[2 * i + 1], cur[i]);
      merkle::copy32(nodes[window_level_at(n, 7) + i], cur[i]);
    }
    fold_window_tile(0, pairs, [&](uint32_t level, uint32_t j) {
      return nodes[window_level_at(n, level + 7) + j];
    });
  } else {
    for (uint32_t level = 7; n >> level; ++level) {
      window_level(nullptr, nodes, n, level, threadIdx.x, blockDim.x);
      __syncthreads();
    }
  }
}

TC_FN void window_tree_tiled(const uint8_t (*leaves)[32], uint8_t (*nodes)[32],
                             uint32_t n, parallel::GridGroup g) {
  for (uint32_t t = blockIdx.x; t < (n + 63) / 64; t += gridDim.x)
    window_receipt_tile(leaves, nodes, n, t);
  g.sync();
  if (!blockIdx.x) window_receipt_upper(nodes, n);
  g.sync();
}
