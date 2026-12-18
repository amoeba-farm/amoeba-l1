#pragma once
#include "../parallel/book_check.cuh"
#include "../commitment/market.cuh"
#if TC_CB_DISJOINT_ROOT_FORESTS
#include "core_b_tree_tiles.cuh"
#endif

#if TC_CB_C2_PACK_WORDS && !TC_SHA_WORDS
#error "packed C2 price leaves need the canonical SHA-256 word input"
#endif

namespace tc::merkle::chunk_grid {
#if TC_CB_TEST_C2_GRID
__device__ bool reference;
extern "C" __global__ void tc_c2_grid_select(unsigned use_serial) {
  if (!threadIdx.x && !blockIdx.x) reference = use_serial != 0;
}
#endif
TC_FN bool enabled() {
#if TC_CB_TEST_C2_GRID
  return !reference;
#else
  return true;
#endif
}
constexpr unsigned GROUPS = 2 * LEVEL_GROUPS, PRICES = 2 * TICKS;
static_assert(GROUP == 16 && GROUPS == 128, "one warp scans four price groups per lane");
struct Work {
  PackedLevelMessage packed;
  unsigned count[PRICES], offset[PRICES], group_chunks[GROUPS], base[GROUPS], dirty[GROUPS];
  unsigned chunk_price[ORDERS], chunk_first[ORDERS], total, longest;
  // Adjacent child digest bytes form a single 64-byte hash message.
  alignas(4) uint8_t hashes[2][32 * ORDERS];
  TC_FN uint8_t* digest(unsigned plane, unsigned i) { return hashes[plane] + 32 * i; }
#if TC_CB_C2_PACK_WORDS
  // Four words per record and four per nonempty chunk. Number of chunks <= live orders.
  unsigned record_local[PRICES], group_records[GROUPS], records_base[GROUPS];
#if TC_RANGES
  static constexpr unsigned RECORD_WORDS = 4 + (TC_RANGES ? 1 : 0);
  unsigned payload[(4 + RECORD_WORDS) * ORDERS], group_payload[GROUPS][2 + 9 * GROUP];
#else
  unsigned payload[8 * ORDERS], group_payload[GROUPS][2 + 9 * GROUP];
#endif
#endif
};

#if TC_CB_DISJOINT_ROOT_FORESTS
static_assert(TC_COLLATERAL && TC_CB_C2_PACK_WORDS && !TC_MAKER_SLOTS &&
              (ACCOUNT_GROUPS & (ACCOUNT_GROUPS - 1)) == 0 && ACCOUNT_GROUPS >= 64 && LEVEL_GROUPS == 64,
              "disjoint commitment trees require the packed C2 collateral market");
struct ContiguousAccountLeaf {
  const MarketState* market;
  TC_FN void operator()(unsigned group, uint8_t* out) const {
    accounts_leaf_words(*market, group, out);
  }
};
// A single CTA owns this complete tree. Unmarked children retain their parent-bank
// digests. Each height reads the hashes produced before its CTA barrier.
template<class Leaf> TC_FN void finish_tree(Tree<64>& tree, bool follows, Leaf leaf) {
  fold_tile(tree, 0, follows && tree.built, leaf);
  __syncthreads();
  if (!threadIdx.x) {
    tree.dirty[0] = 0;
    tree.built = 1;
  }
}

TC_FN void finish_tree_prehashed(Tree<64>& tree, bool follows) {
  const uint64_t bits = follows && tree.built ? tree.dirty[0] : ~uint64_t(0);
  if (!bits) return;  // already built and clean
  fold_tile_prehashed(tree, 0, bits);  // final CTA barrier precedes clearing the mask
  if (!threadIdx.x) {
    tree.dirty[0] = 0;
    tree.built = 1;
  }
}

template<uint32_t N, class Leaf>
static __device__ __noinline__ void finish_tree_grid(Tree<N>& tree, bool follows, Leaf leaf, parallel::GridGroup grid) {
  static_assert(N > 64 && (N & (N - 1)) == 0 && N % 64 == 0);
  const unsigned rank = grid.rank(), stride = grid.size();
  const bool incremental = follows && tree.built;
  grid_tree_leaves(tree, incremental, leaf, grid);
  grid.sync();
  for (unsigned width = N / 2; width; width >>= 1) {
    grid_tree_layer(tree, width, incremental, grid);
    grid.sync();
  }
  for (unsigned w = rank; w < N / 64; w += stride) tree.dirty[w] = 0;
  if (!rank) tree.built = 1;
}
#endif

// Complete groups, and only dirty groups, produce leaves. A checked order
// owns exactly one slot, so the number of nonempty chunks cannot exceed ORDERS.
static __device__ __noinline__ void build(const MarketState &market, const Kept &kept,
                                          const parallel::book::Work &checked, Work &work,
                                          parallel::GridGroup grid
#if TC_CB_DISJOINT_ROOT_FORESTS
                                          , Kept* finish = nullptr
#endif
                                          ) {
  const unsigned rank = grid.rank(), stride = grid.size();
  const auto *tail = checked.jump[parallel::book::ROUNDS & 1];
  if (!rank) work.longest = 0;
  grid.sync();
  const bool rebuild = !kept_follows(kept, market);
  for (unsigned group = rank; group < GROUPS; group += stride) {
    const unsigned side = group / LEVEL_GROUPS, local = group % LEVEL_GROUPS;
    const auto &tree = kept.trees.levels[side];
    const bool dirty = rebuild || !tree.built || (tree.dirty[local / 64] >> (local % 64) & 1u);
    work.dirty[group] = dirty;
    unsigned total = 0, longest = 0, records = 0;
    if (dirty)
      for (unsigned j = 0; j < GROUP; ++j) {
        const unsigned price = group * GROUP + j, head = parallel::book::head_of(&market, price);
        const unsigned count = head == NIL ? 0 : parallel::book::jump_distance(tail[head]) + 1;
        const unsigned chunks = chunks_of(count);
#if TC_CB_C2_PACK_WORDS
        work.record_local[price] = records;
        records += count;
#endif
        work.count[price] = count;
        work.offset[price] = total;
        total += chunks;
        longest = max(longest, chunks);
      }
    if (longest) atomicMax(&work.longest, longest);
    work.group_chunks[group] = total;
#if TC_CB_C2_PACK_WORDS
    work.group_records[group] = records;
#endif
  }
  grid.sync();
  // A lane owns four consecutive groups, then a warp scan supplies its base.
  if (rank < 32) {
    const unsigned begin = rank * 4;
    unsigned sum = 0;
    for (unsigned i = 0; i < 4; ++i)
      sum += work.group_chunks[begin + i];
    unsigned inclusive = sum;
    for (unsigned shift = 1; shift < 32; shift *= 2) {
      const unsigned peer = __shfl_up_sync(0xffffffffu, inclusive, shift);
      if (rank >= shift) inclusive += peer;
    }
    unsigned offset = inclusive - sum;
    for (unsigned i = 0; i < 4; ++i) {
      work.base[begin + i] = offset;
      offset += work.group_chunks[begin + i];
    }
    if (rank == 31) work.total = inclusive;
#if TC_CB_C2_PACK_WORDS
    unsigned records = 0;
    for (unsigned i = 0; i < 4; ++i)
      records += work.group_records[begin + i];
    unsigned end = records;
    for (unsigned shift = 1; shift < 32; shift *= 2) {
      const unsigned peer = __shfl_up_sync(0xffffffffu, end, shift);
      if (rank >= shift) end += peer;
    }
    unsigned rb = end - records;
    for (unsigned i = 0; i < 4; ++i) {
      work.records_base[begin + i] = rb;
      rb += work.group_records[begin + i];
    }
#endif
  }
  grid.sync();
  const unsigned total = work.total;
  if (total) {
    for (unsigned slot = rank; slot < ORDERS; slot += stride) {
      const unsigned price = checked.owner[parallel::book::jump_slot<true>(tail[slot])];
      if (price >= PRICES || !work.dirty[price / GROUP]) continue;
      const unsigned fifo = work.count[price] - 1 - parallel::book::jump_distance(tail[slot]);
      const unsigned index = work.base[price / GROUP] + work.offset[price] + fifo / CHUNK;
#if TC_CB_C2_PACK_WORDS
      // Each preceding chunk starts with four header words; preceding records occupy four words each.
#if TC_RANGES
      const unsigned at =
          4 * index + work.RECORD_WORDS * (work.records_base[price / GROUP] + work.record_local[price] + fifo / CHUNK * CHUNK);
      const auto &order = market.orders[slot];
      unsigned *dst = work.payload + at + 4 + work.RECORD_WORDS * (fifo % CHUNK);
#else
      const unsigned at =
          4 * (index + work.records_base[price / GROUP] + work.record_local[price] + fifo / CHUNK * CHUNK);
      const auto &order = market.orders[slot];
      unsigned *dst = work.payload + at + 4 + 4 * (fifo % CHUNK);
#endif
      dst[0] = unsigned(order.position);
      dst[1] = unsigned(order.position >> 32);
      dst[2] = order.account;
      dst[3] = order.remaining;
#if TC_RANGES
      dst[4] = market.order_range[slot];
#endif
#endif
      if (fifo % CHUNK) continue;
#if TC_CB_C2_PACK_WORDS
      auto *head = work.payload + at;
      head[0] = price / TICKS;
      head[1] = price % TICKS;
      head[2] = fifo / CHUNK;
      head[3] = min(CHUNK, work.count[price] - fifo);
#endif
      work.chunk_price[index] = price;
      work.chunk_first[index] = slot;
    }
    grid.sync();
    for (unsigned i = rank; i < total; i += stride) {
      const unsigned p = work.chunk_price[i], q = i - work.base[p / GROUP] - work.offset[p];
      const unsigned used = min(CHUNK, work.count[p] - CHUNK * q);
#if TC_CB_C2_PACK_WORDS
#if TC_RANGES
      const unsigned start = 4 * i + work.RECORD_WORDS * (work.records_base[p / GROUP] + work.record_local[p] + q * CHUNK);
      sha_domain_words_aligned(reinterpret_cast<const uint32_t*>(CHUNK_DOMAIN_V3),
                               work.payload + start, 4 + work.RECORD_WORDS * used, work.digest(0, i));
#else
      const unsigned start = 4 * (i + work.records_base[p / GROUP] + work.record_local[p] + q * CHUNK);
      sha_domain_words_aligned(reinterpret_cast<const uint32_t*>(CHUNK_DOMAIN_V3),
                               work.payload + start, 4 + 4 * used, work.digest(0, i));
#endif
#else
      chunk_digest_v3(market, p / TICKS, p % TICKS, q, work.chunk_first[i], used, work.digest(0, i));
#endif
    }
    grid.sync();
  }
  // Pair neighboring children at each height, carrying the last child unchanged.
  unsigned current = 0;
  for (unsigned span = 1; span < work.longest; span *= 2) {
    for (unsigned i = rank; i < total; i += stride) {
      const unsigned p = work.chunk_price[i], q = i - work.base[p / GROUP] - work.offset[p];
#if TC_CB_C2_PACK_WORDS
      const unsigned children = (chunks_of(work.count[p]) + span - 1) / span, base = i - q;
      if (2 * q >= children) continue;
      const auto *left = work.digest(current, base + 2 * q);
      auto *dest = work.digest(current ^ 1, i);
      if (2 * q + 1 < children)
        sha_fixed_words<16>(QUEUE_NODE_DOMAIN_V3, [&](unsigned j) { return sha_load_be_aligned(left + 4 * j); }, dest);
      else
        copy32(dest, left);
#else
      if (q % (2 * span)) continue;
      auto *dest = work.digest(current ^ 1, i);
      if (q + span < chunks_of(work.count[p]))
        queue_node_v3(work.digest(current, i), work.digest(current, i + span), dest);
      else
        copy32(dest, work.digest(current, i));
#endif
    }
    grid.sync();
    current ^= 1;
  }
#if TC_CB_C2_PACK_WORDS
  for (unsigned price = rank; price < PRICES; price += stride) {
    const unsigned group = price / GROUP, j = price % GROUP;
    if (!work.dirty[group]) continue;
    auto *msg = work.group_payload[group];
    if (!j) {
      msg[0] = group / LEVEL_GROUPS;
      msg[1] = group % LEVEL_GROUPS;
    }
    auto *dst = msg + 2 + 9 * j;
    dst[0] = work.count[price];
    if (dst[0])
      copy32(reinterpret_cast<uint8_t *>(dst + 1), work.digest(current, work.base[group] + work.offset[price]));
    else
      for (unsigned k = 1; k <= 8; ++k)
        dst[k] = 0;
  }
  grid.sync();
#endif
  // Stripe the expensive leaf hashes by CTA even when GROUPS fits in one block.
  for (unsigned group = grid.task_rank(); group < GROUPS; group += stride) {
    if (!work.dirty[group]) continue;
    uint8_t* out = work.packed.leaves[group];
#if TC_CB_DISJOINT_ROOT_FORESTS
    if (finish) out = finish->trees.levels[group / LEVEL_GROUPS].nodes[LEVEL_GROUPS + group % LEVEL_GROUPS];
#endif
#if TC_CB_C2_PACK_WORDS
    sha_domain_words_aligned(reinterpret_cast<const uint32_t*>(LEVELS_LEAF_DOMAIN_V3),
                             work.group_payload[group], 2 + 9 * GROUP, out);
#else
    Sha256 h;
    sha_init(&h);
    sha_update(&h, LEVELS_LEAF_DOMAIN_V3, 32);
    b::put_le(out, group / LEVEL_GROUPS, 4);
    b::put_le(out + 4, group % LEVEL_GROUPS, 4);
    sha_update(&h, out, 8);
    for (unsigned j = 0; j < GROUP; ++j) {
      const unsigned price = group * GROUP + j, count = work.count[price];
      b::put_le(out, count, 4);
      sha_update(&h, out, 4);
      if (count)
        sha_update(&h, work.digest(current, work.base[group] + work.offset[price]), 32);
      else {
        for (unsigned k = 0; k < 32; ++k)
          out[k] = 0;
        sha_update(&h, out, 32);
      }
    }
    sha_final(&h, out);
#endif
  }
#if TC_CB_DISJOINT_ROOT_FORESTS
  if (finish) {
    auto& accounts = finish->trees.accounts;
    const ContiguousAccountLeaf leaf{&market};
#if TC_MARKET_ACCOUNTS > 1024
    if (gridDim.x >= 3 && blockDim.x >= 64) {
      const bool incremental = !rebuild && accounts.built;
      for (unsigned t = blockIdx.x; t < ACCOUNT_GROUPS / 64; t += gridDim.x)
        fold_tile(accounts, t, incremental, leaf);
      grid.sync();
      if (blockIdx.x == 0) fold_tile_roots(accounts, incremental);
    } else {
      finish_tree_grid(accounts, !rebuild, leaf, grid);
    }
#else
    if (!blockIdx.x) finish_tree(accounts, !rebuild, leaf);
    grid.sync();
#endif
#if TC_RANGES
#if TC_MARKET_ACCOUNTS > 1024
    auto& ranges = finish->trees.ranges;
    bool dirty = rebuild || !ranges.built;
    for (unsigned i = 0; !dirty && i < (ACCOUNT_GROUPS + 63) / 64; ++i) dirty = ranges.dirty[i] != 0;
    if (dirty) finish_tree_grid(ranges, !rebuild, RangesLeaf{&market}, grid);
#else
    if (!blockIdx.x) finish_tree(finish->trees.ranges, !rebuild, RangesLeaf{&market});
#endif
#endif
    // The three CTA jobs write disjoint trees, including their bookkeeping.
    for (unsigned side = 0; side < 2; ++side)
      if (blockIdx.x == (1 + side) % gridDim.x)
        finish_tree_prehashed(finish->trees.levels[side], !rebuild);
    grid.sync();
    if (!rank) kept_name(*finish, market);
    grid.sync();
    return;
  }
#endif
  grid.sync();
}
} // namespace tc::merkle::chunk_grid
