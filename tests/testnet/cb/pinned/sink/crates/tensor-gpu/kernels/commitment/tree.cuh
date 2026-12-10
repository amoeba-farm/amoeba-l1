// Commitment format 2: the Merkle rules, the position-addressed transcript and
// the fixed-shape tree used for state. See docs/state-commitments.md.
//
// The signed path (protocol/auth.cuh) binds this format. The legacy self-test
// keeps format 1 (state_commitment.cuh), which is what goldens.txt pins.
#pragma once
#include "../state_commitment.cuh"

namespace tc::merkle {
constexpr uint32_t PEAKS = 64; // one per bit of a u64 position; not a market limit

TC_FN void copy32(uint8_t* out, const uint8_t* in) { for (int i = 0; i < 32; ++i) out[i] = in[i]; }
TC_FN bool equal32(const uint8_t* a, const uint8_t* b) {
  uint8_t difference = 0;
  for (int i = 0; i < 32; ++i) difference |= a[i] ^ b[i];
  return difference == 0;
}
// One rule for every interior node of every tree. Leaves use their own domains,
// so a leaf can never be read as a node or the reverse. `out` may be an input.
static __device__ __noinline__ void node_hash_words(const uint8_t* left, const uint8_t* right, uint8_t* out) {
  constexpr char domain[32] = "amoeba/tensor/merkle-node/v2";
  sha_fixed_words<16>(domain, [&](unsigned i) {
    return sha_load_be((i < 8 ? left : right) + 4 * (i % 8));
  }, out);
}
TC_FN void node_hash(const uint8_t* left, const uint8_t* right, uint8_t* out) {
#if TC_SHA_FAST
  node_hash_words(left, right, out);
#else
  const char domain[32] = "amoeba/tensor/merkle-node/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  sha_update(&h, left, 32); sha_update(&h, right, 32); sha_final(&h, out);
#endif
}
TC_FN void empty_hash(uint8_t* out) {
  const char domain[32] = "amoeba/tensor/merkle-empty/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_final(&h, out);
}

// ---- Transcript ---------------------------------------------------------------
// An append-only Merkle tree over events, in the shape RFC 6962 section 2.1
// defines. Its hash at size n depends on the n leaves alone, never on how the
// stream was cut into windows, launches or proposals. Only the roots of the
// complete subtrees are kept: one per set bit of the size.
// P bounds the leaf count at 2^P - 1. The transcript uses one peak per bit of a
// u64 position; a tree over a fixed, small number of leaves can use fewer.
template<uint32_t P> struct Accumulator {
  uint64_t size;
  uint8_t peaks[P][32]; // peaks[i] covers 2^i leaves; all zero when bit i of size is clear
};
using Transcript = Accumulator<PEAKS>;
template<uint32_t P> TC_FN void transcript_init(Accumulator<P>& t) {
  t.size = 0;
  for (uint32_t i = 0; i < P; ++i) for (int j = 0; j < 32; ++j) t.peaks[i][j] = 0;
}
template<uint32_t P> TC_FN bool transcript_append(Accumulator<P>& t, const uint8_t* leaf) {
  static_assert(P >= 1 && P <= 64, "one peak per bit of the size");
  if (P < 64 ? t.size >= (uint64_t(1) << (P < 64 ? P : 0)) - 1 : t.size == UINT64_MAX) return false;
  uint8_t carry[32]; copy32(carry, leaf);
  uint32_t i = 0;
  for (uint64_t n = t.size; n & 1; n >>= 1, ++i) {
    node_hash(t.peaks[i], carry, carry);
    for (int j = 0; j < 32; ++j) t.peaks[i][j] = 0; // keep equal transcripts byte-identical
  }
  copy32(t.peaks[i], carry); ++t.size;
  return true;
}
template<uint32_t P> TC_FN void transcript_tree(const Accumulator<P>& t, uint8_t* out) {
  if (!t.size) { empty_hash(out); return; }
  bool started = false;
  for (uint32_t i = 0; i < P; ++i) {
    if (!((t.size >> i) & 1)) continue;
    if (started) node_hash(t.peaks[i], out, out);
    else { copy32(out, t.peaks[i]); started = true; }
  }
}
// What a certified node binds as its history: the chain, the market, how many
// events, and the tree over exactly those events.
TC_FN void bound_transcript(const uint8_t* tree, uint64_t size, const uint8_t* genesis, uint32_t market, uint8_t* out) {
  const char domain[32] = "amoeba/tensor/transcript/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32);
  hash_u32(h, market); hash_u64(h, size); sha_update(&h, tree, 32); sha_final(&h, out);
}
TC_FN void transcript_root(const Transcript& t, const uint8_t* genesis, uint32_t market, uint8_t* out) {
  uint8_t tree[32]; transcript_tree(t, tree);
  bound_transcript(tree, t.size, genesis, market, out);
}
// The leaf for one stream position: which request, and everything it did.
// `trade.digest` already chains the event's bytes and each of its fills (tc.cuh).
struct EventLeaf {
  uint8_t request[32];
  uint64_t position;
  uint32_t kind, control;
  Outcome trade;
};
TC_FN void event_leaf(const EventLeaf& e, uint8_t* out) {
  const char domain[32] = "amoeba/tensor/event-leaf/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, e.request, 32);
  hash_u64(h, e.position); hash_u32(h, e.kind); hash_u32(h, e.control);
  const auto& o = e.trade;
  hash_u64(h, o.position); hash_u32(h, o.status); hash_u32(h, o.reason); hash_u32(h, o.fills);
  hash_u32(h, o.filled); hash_u32(h, o.rested); hash_u64(h, o.notional); sha_update(&h, o.digest, 32);
  sha_final(&h, out);
}
// RFC 9162 section 2.1.3 (verifying an inclusion proof): walk an audit path from a leaf to the hash of the
// tree it implies. `index` is zero-based; `size` is the claimed leaf count. False
// when the path's length does not fit that index and size.
TC_FN bool inclusion_tree(const uint8_t* leaf, uint64_t index, uint64_t size,
                          const uint8_t (*path)[32], uint32_t count, uint8_t* tree) {
  if (index >= size) return false;
  uint64_t at = index, last = size - 1;
  copy32(tree, leaf);
  for (uint32_t i = 0; i < count; ++i) {
    if (!last) return false;
    if ((at & 1) || at == last) {
      node_hash(path[i], tree, tree);
      if (!(at & 1)) while (at && !(at & 1)) { at >>= 1; last >>= 1; }
    } else node_hash(tree, path[i], tree);
    at >>= 1; last >>= 1;
  }
  return !last;
}
// For a tree whose leaf count is fixed and bound elsewhere (the state trees).
// A tree hash alone does not say how many leaves it covers: several sizes can
// share one path shape. Never use this with a size the prover chose.
TC_FN bool verify_inclusion(const uint8_t* leaf, uint64_t index, uint64_t size,
                            const uint8_t (*path)[32], uint32_t count, const uint8_t* tree) {
  uint8_t computed[32];
  return inclusion_tree(leaf, index, size, path, count, computed) && equal32(computed, tree);
}
// For an event: the check ends at the transcript root, which binds the chain,
// the market and the size, so a wrong position or a wrong size both fail.
// `position` is the event's one-based stream position; `size` is the certified one.
TC_FN bool verify_event(const uint8_t* leaf, uint64_t position, uint64_t size,
                        const uint8_t (*path)[32], uint32_t count,
                        const uint8_t* genesis, uint32_t market, const uint8_t* root) {
  uint8_t tree[32], computed[32];
  if (!position || !inclusion_tree(leaf, position - 1, size, path, count, tree)) return false;
  bound_transcript(tree, size, genesis, market, computed);
  return equal32(computed, root);
}

// ---- Fixed-shape tree -----------------------------------------------------------
// G leaves, G a power of two, so the RFC 6962 shape is a perfect binary tree and
// the same node rule and the same proof check apply. Interior nodes are kept, so
// a change to one leaf costs log2(G) node hashes instead of a pass over the state.
// `dirty` and `built` are local bookkeeping; they are never hashed.
template<uint32_t G> struct Tree {
  uint8_t nodes[2 * G][32]; // heap order: nodes[1] is the root, leaf g is nodes[G + g]
  uint64_t dirty[(G + 63) / 64];
  uint32_t built, pad;
};
#if TC_CB_DISJOINT_ROOT_FORESTS || TC_AUTH_MERKLE_AUTHORITY
// Narrow launches and small trees use the same dirty words at every height,
// without a second per-node change bitmap.
template<uint32_t N, class Leaf, class Grid>
TC_FN void grid_tree_leaves(Tree<N>& tree, bool incremental, Leaf leaf, Grid g) {
  for (unsigned i = g.rank(); i < N; i += g.size())
    if (!incremental || ((tree.dirty[i / 64] >> (i % 64)) & 1)) leaf(i, tree.nodes[N + i]);
}

template<uint32_t N, class Grid>
TC_FN void grid_tree_layer(Tree<N>& tree, unsigned width, bool incremental, Grid g) {
  if (!width) return;
  const unsigned span = N / width;
  for (unsigned i = g.rank(); i < width; i += g.size()) {
    const unsigned first = i * span;
    bool dirty = !incremental;
    if (incremental && span <= 64) {
      const uint64_t mask = ~uint64_t(0) >> (64 - span);
      dirty = ((tree.dirty[first / 64] >> (first % 64)) & mask) != 0;
    } else if (incremental) {
      for (unsigned t = first / 64; !dirty && t < (first + span) / 64; ++t) dirty = tree.dirty[t] != 0;
    }
    if (dirty) {
      const unsigned node = width + i;
      node_hash_words(tree.nodes[node * 2], tree.nodes[node * 2 + 1], tree.nodes[node]);
    }
  }
}

// All marked leaf digests are visible before the CTA enters this fold.
template<uint32_t N>
TC_FN void fold_tile_prehashed(Tree<N>& tree, uint32_t tile, uint64_t bits) {
  for (unsigned width = 32, span = 2; width; width >>= 1, span <<= 1) {
    const uint64_t mask = ~uint64_t(0) >> (64 - span);
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      if ((bits >> (i * span)) & mask) {
        const unsigned node = (N / 64 + tile) * width + i;
        node_hash_words(tree.nodes[node * 2], tree.nodes[node * 2 + 1], tree.nodes[node]);
      }
    }
    __syncthreads();
  }
}

// One complete CTA owns the 64 leaves selected by a dirty word. The word
// stays intact until the upper tree has consumed it.
template<uint32_t N, class Leaf>
TC_FN void fold_tile(Tree<N>& tree, uint32_t tile, bool incremental, Leaf leaf) {
  static_assert(N >= 64 && (N & (N - 1)) == 0);
  const uint64_t bits = incremental ? tree.dirty[tile] : ~uint64_t(0);
  if (!bits) return;
  for (unsigned i = threadIdx.x; i < 64; i += blockDim.x) {
    const unsigned index = tile * 64 + i;
    if ((bits >> i) & 1) leaf(index, tree.nodes[N + index]);
  }
  __syncthreads();
  fold_tile_prehashed(tree, tile, bits);
}

// Called after all tile roots are visible. Each upper node covers whole dirty words.
template<uint32_t N>
TC_FN void fold_tile_roots(Tree<N>& tree, bool incremental) {
  constexpr unsigned tiles = N / 64;
  bool changed = !incremental;
  for (unsigned t = threadIdx.x; !changed && t < tiles; t += blockDim.x) changed = tree.dirty[t] != 0;
  if (__syncthreads_or(changed)) {
    for (unsigned width = tiles / 2, span = 2; width; width >>= 1, span <<= 1) {
      for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        bool dirty = !incremental;
        for (unsigned t = i * span; !dirty && t < (i + 1) * span; ++t) dirty = tree.dirty[t] != 0;
        if (dirty) {
          const unsigned node = width + i;
          node_hash_words(tree.nodes[node * 2], tree.nodes[node * 2 + 1], tree.nodes[node]);
        }
      }
      __syncthreads();
    }
    for (unsigned t = threadIdx.x; t < tiles; t += blockDim.x) tree.dirty[t] = 0;
  }
  if (!threadIdx.x) tree.built = 1;
}
#endif
template<uint32_t G> TC_FN void tree_reset(Tree<G>& t) {
  for (uint32_t w = 0; w < (G + 63) / 64; ++w) t.dirty[w] = 0;
  t.built = 0; t.pad = 0;
}
template<uint32_t G> TC_FN void tree_mark(Tree<G>& t, uint32_t leaf) {
  if (leaf < G) t.dirty[leaf / 64] |= uint64_t(1) << (leaf % 64);
}
// `leaf(g, out)` hashes leaf g from the state. Only marked leaves are recomputed,
// then only the ancestors of a recomputed child, one level at a time. A tree that
// was never built is rebuilt whole.
template<uint32_t G, typename Leaf>
static __device__ void tree_refresh(Tree<G>& t, const Leaf& leaf) {
  static_assert(G >= 2 && (G & (G - 1)) == 0, "a perfect binary tree needs a power-of-two leaf count");
  // A built tree with no marked leaves already holds its canonical root (critical at 100k accounts where
  // G == 8192 and finish_tree_grid already cleared dirty[], avoiding 16,383 serial stack iterations on rank 0).
  if (t.built) {
    uint64_t any = 0;
    for (uint32_t w = 0; w < (G + 63) / 64; ++w) any |= t.dirty[w];
    if (!any) return;
  }
  uint64_t changed[(G + 63) / 64];
  for (uint32_t w = 0; w < (G + 63) / 64; ++w) { changed[w] = t.built ? t.dirty[w] : ~uint64_t(0); t.dirty[w] = 0; }
  for (uint32_t g = 0; g < G; ++g)
    if ((changed[g / 64] >> (g % 64)) & 1) leaf(g, t.nodes[G + g]);
  for (uint32_t width = G; width > 1; width >>= 1) {
    // Bit i of `changed` describes node width+i. Parent bits are written into the
    // low half only after both of its children have been read.
    for (uint32_t i = 0; i < width; i += 2) {
      bool either = ((changed[i / 64] >> (i % 64)) & 1) || ((changed[(i + 1) / 64] >> ((i + 1) % 64)) & 1);
      uint32_t parent = i / 2;
      if (either) {
        node_hash(t.nodes[width + i], t.nodes[width + i + 1], t.nodes[(width + i) / 2]);
        changed[parent / 64] |= uint64_t(1) << (parent % 64);
      } else changed[parent / 64] &= ~(uint64_t(1) << (parent % 64));
    }
  }
  t.built = 1;
}
template<uint32_t G> TC_FN const uint8_t* tree_root(const Tree<G>& t) { return t.nodes[1]; }
} // namespace tc::merkle
#if TC_FORMAT_B
#include "format_b.cuh"
#endif
