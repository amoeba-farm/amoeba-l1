#pragma once
#include "../commitment/tree.cuh"
#include "auth_wire.cuh"

namespace tc::consensus::coreb {

// Positions in a prefix are counts. The position inside a leaf is its zero-based index.
struct RollingPrefix {
  uint64_t ordered, applied, view;
  uint8_t anchor[32], root[32];
};

TC_FN void rolling_leaf(uint64_t index, uint32_t admission, const uint8_t frame[32],
                        const uint8_t* receipt, uint8_t out[32]) {
  const char domain[32] = "amoeba/tensor/rolling-leaf/v1";
  const uint8_t zero[32] = {};
  uint8_t fields[12];
  auth::write64(fields, index);
  auth::write32(fields + 8, admission);
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  sha_update(&h, fields, sizeof(fields)); sha_update(&h, frame, 32);
  sha_update(&h, receipt ? receipt : zero, 32); sha_final(&h, out);
}

// Append a globally aligned, already hashed perfect subtree to the same
// frontier used by the scalar transcript. Alignment and size are checked before
// the first write, including at the last representable stream position.
TC_FN bool rolling_append(merkle::Transcript& tree, const uint8_t digest[32], uint32_t level) {
  if (level >= merkle::PEAKS) return false;
  const uint64_t width = uint64_t(1) << level;
  if ((tree.size & (width - 1)) || width > UINT64_MAX - tree.size) return false;
  uint8_t carry[32]; merkle::copy32(carry, digest);
  for (uint64_t bits = tree.size >> level; bits & 1; bits >>= 1, ++level) {
    merkle::node_hash(tree.peaks[level], carry, carry);
    for (auto& byte : tree.peaks[level]) byte = 0;
  }
  merkle::copy32(tree.peaks[level], carry);
  tree.size += width;
  return true;
}

// The range tree uses global alignment even when the node begins inside a
// power-of-two subtree. A complete node at level k has two children in level
// k-1. Incomplete edges are folded into the already committed frontier.
TC_FN uint64_t rolling_first_block(uint64_t begin, uint32_t level) {
  const auto mask = (uint64_t(1) << level) - 1;
  return (begin >> level) + uint64_t((begin & mask) != 0);
}

template<uint32_t H> struct RollingRange {
  uint8_t leaves[H][32], nodes[H][32];

  TC_FN static uint32_t offset(uint32_t level) {
    uint32_t offset = 0;
    for (uint32_t i = 1; i < level; ++i) offset += H >> i;
    return offset;
  }

  TC_FN const uint8_t* block(uint64_t begin, uint64_t global_block, uint32_t level) const {
    const auto index = uint32_t(global_block - rolling_first_block(begin, level));
    return level ? nodes[offset(level) + index] : leaves[index];
  }

  TC_FN void build_level(uint64_t begin, uint64_t end, uint32_t level, uint32_t rank, uint32_t ranks) {
    const uint64_t first = rolling_first_block(begin, level), last = end >> level;
    if (first >= last) return;
    const auto count = uint32_t(last - first);
    for (uint32_t i = rank; i < count; i += ranks) {
      const uint64_t left = (first + i) << 1;
      merkle::node_hash(block(begin, left, level - 1), block(begin, left + 1, level - 1), nodes[offset(level) + i]);
    }
  }

  TC_FN bool extend(uint64_t begin, uint64_t end, merkle::Transcript& tree) const {
    if (tree.size < begin || tree.size > end || end - begin > H) return false;
    while (tree.size < end) {
      const uint64_t remaining = end - tree.size;
      // At most log2(H) and no arithmetic overflow, including at size zero.
      uint32_t level = 0;
      while ((remaining >> (level + 1)) && !(tree.size & ((uint64_t(1) << (level + 1)) - 1))) ++level;
      if (!rolling_append(tree, block(begin, tree.size >> level, level), level)) return false;
    }
    return true;
  }
};

}  // namespace tc::consensus::coreb
