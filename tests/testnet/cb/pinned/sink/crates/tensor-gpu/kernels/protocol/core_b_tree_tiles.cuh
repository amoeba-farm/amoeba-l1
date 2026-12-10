#pragma once
#include "../commitment/tree.cuh"

namespace tc::consensus::tree_tiles {
TC_FN void hash_pair(const uint8_t* left, const uint8_t* right, uint8_t* out) {
  merkle::node_hash_words(left, right, out);
}

constexpr uint32_t TILE_LEVEL = 7;
constexpr uint32_t MIN_LEAVES = 1024;

// Each CTA computes all of its aligned tiles before handing off upper levels.
// The canonical level layout and the binary shape of an incomplete last tile
// are unchanged. No cross-CTA reads take place before the grid rendezvous.
template<typename Group>
__device__ __noinline__ void build_receipts(const uint8_t (*leaves)[32], uint8_t (*nodes)[32],
                                            uint32_t n, Group g) {
  constexpr uint32_t tile_width = 1u << TILE_LEVEL;
  const uint32_t tiles = (n + tile_width - 1) / tile_width;
  const uint32_t rounds = (tiles + gridDim.x - 1) / gridDim.x;
  uint32_t prev = 0;
  uint32_t at = 0;
  for (uint32_t level = 1; (n >> level); ++level) {
    const auto* src = level == 1 ? leaves : nodes + prev;
    const uint32_t width = n >> level;
    if (level <= TILE_LEVEL) {
      const uint32_t tile_nodes = tile_width >> level;
      for (uint32_t task = threadIdx.x; task < rounds * tile_nodes; task += blockDim.x) {
        const uint32_t tile = blockIdx.x + gridDim.x * (task / tile_nodes);
        const uint32_t index = tile * tile_nodes + task % tile_nodes;
        if (index < width) hash_pair(src[2 * index], src[2 * index + 1], nodes[at + index]);
      }
      if (level == TILE_LEVEL || width == 1) g.sync();
      else __syncthreads();
    } else {
      for (uint32_t index = g.rank(); index < width; index += g.size())
        hash_pair(src[2 * index], src[2 * index + 1], nodes[at + index]);
      g.sync();
    }
    prev = at;
    at += width;
  }
}
}  // namespace tc::consensus::tree_tiles
