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
  unsigned payload[8 * ORDERS], group_payload[GROUPS][2 + 9 * GROUP];
#endif
};

#if TC_CB_DISJOINT_ROOT_FORESTS
static_assert(TC_COLLATERAL && TC_CB_C2_PACK_WORDS && !TC_MAKER_SLOTS &&
              (ACCOUNT_GROUPS & (ACCOUNT_GROUPS - 1)) == 0 && ACCOUNT_GROUPS >= 64 && LEVEL_GROUPS == 64,
              "disjoint commitment trees require the packed C2 collateral market");
struct ContiguousAccountLeaf {
  const MarketState* market;
  TC_FN void operator()(unsigned group, uint8_t* out) const {
    static_assert(sizeof(Balance) == 32 && offsetof(Balance, net_lots) == 0 &&
                  offsetof(Balance, collateral) == 8 && offsetof(Balance, sent) == 16 &&
                  offsetof(Balance, received) == 24);
    const char domain[32] = "amoeba/tensor/accounts-leaf/c1";
    Sha256 hash;
    sha_init(&hash);
    sha_update(&hash, domain, 32);
    hash_u32(hash, group);
    sha_update(&hash, market->accounts + group * GROUP, GROUP * sizeof(Balance));
    sha_final(&hash, out);
  }
};
struct PreparedPriceGroupLeaf {
  const Work* work;
  unsigned side;
  TC_FN void operator()(unsigned group, uint8_t* out) const {
    const auto& payload = work->group_payload[side * LEVEL_GROUPS + group];
    sha_domain_words(reinterpret_cast<const uint8_t*>(LEVELS_LEAF_DOMAIN_V3),
                     reinterpret_cast<const uint8_t*>(payload), sizeof(payload), out);
  }
};
// A single CTA owns this complete tree. Unmarked children retain their parent-bank
// digests. Each height reads the hashes produced before its CTA barrier.
template<class Leaf> TC_FN void finish_tree(Tree<64>& tree, bool follows, Leaf leaf) {
  const uint64_t dirty = follows && tree.built ? tree.dirty[0] : ~uint64_t(0);
  const unsigned lane = threadIdx.x;
  if (lane < 64 && ((dirty >> lane) & 1u)) leaf(lane, tree.nodes[64 + lane]);
  __syncthreads();
  for (unsigned width = 32, span = 2; width; width >>= 1, span <<= 1) {
    const uint64_t mask = span == 64 ? ~uint64_t(0) : (uint64_t(1) << span) - 1;
    if (lane < width && ((dirty >> (lane * span)) & mask)) {
      const unsigned parent = width + lane;
      tc::consensus::tree_tiles::hash_pair(tree.nodes[2 * parent], tree.nodes[2 * parent + 1],
                                           tree.nodes[parent]);
    }
    __syncthreads();
  }
  if (!lane) {
    tree.dirty[0] = 0;
    tree.built = 1;
  }
}

template<uint32_t N, class Leaf>
static __device__ __noinline__ void finish_tree_grid(Tree<N>& tree, bool follows, Leaf leaf, parallel::GridGroup grid) {
  static_assert(N > 64 && (N & (N - 1)) == 0 && N % 64 == 0);
  const unsigned rank = grid.rank(), stride = grid.size();
  const bool incremental = follows && tree.built;
  for (unsigned g = rank; g < N; g += stride) {
    if (!incremental || ((tree.dirty[g / 64] >> (g % 64)) & 1u)) leaf(g, tree.nodes[N + g]);
  }
  grid.sync();
  for (unsigned width = N / 2, span = 2; width; width >>= 1, span <<= 1) {
    for (unsigned i = rank; i < width; i += stride) {
      bool dirty = !incremental;
      if (!dirty) {
        if (span <= 64) {
          const uint64_t mask = span == 64 ? ~uint64_t(0) : (uint64_t(1) << span) - 1;
          dirty = ((tree.dirty[(i * span) / 64] >> ((i * span) % 64)) & mask) != 0;
        } else {
          const unsigned lo = (i * span) / 64, hi = ((i + 1) * span) / 64;
          for (unsigned w = lo; w < hi; ++w) {
            if (tree.dirty[w]) { dirty = true; break; }
          }
        }
      }
      if (dirty) {
        const unsigned parent = width + i;
        tc::consensus::tree_tiles::hash_pair(tree.nodes[2 * parent], tree.nodes[2 * parent + 1],
                                             tree.nodes[parent]);
      }
    }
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
      const unsigned at =
          4 * (index + work.records_base[price / GROUP] + work.record_local[price] + fifo / CHUNK * CHUNK);
      const auto &order = market.orders[slot];
      unsigned *dst = work.payload + at + 4 + 4 * (fifo % CHUNK);
      dst[0] = unsigned(order.position);
      dst[1] = unsigned(order.position >> 32);
      dst[2] = order.account;
      dst[3] = order.remaining;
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
      const unsigned start = 4 * (i + work.records_base[p / GROUP] + work.record_local[p] + q * CHUNK);
      sha_domain_words(reinterpret_cast<const uint8_t *>(CHUNK_DOMAIN_V3),
                       reinterpret_cast<const uint8_t *>(work.payload + start), 16 + 16 * used, work.digest(0, i));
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
        sha_domain_words(reinterpret_cast<const uint8_t *>(QUEUE_NODE_DOMAIN_V3), left, 64, dest);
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
#if TC_CB_DISJOINT_ROOT_FORESTS
  if (finish) {
    // group_payload is complete after the preceding grid barrier. These CTAs
    // write separate trees in the exclusive candidate bank.
#if TC_MARKET_ACCOUNTS <= 1024
    if (!blockIdx.x) finish_tree(finish->trees.accounts, !rebuild, ContiguousAccountLeaf{&market});
    if (blockIdx.x == 1) finish_tree(finish->trees.levels[BID], !rebuild, PreparedPriceGroupLeaf{&work, BID});
    if (blockIdx.x == 2) finish_tree(finish->trees.levels[ASK], !rebuild, PreparedPriceGroupLeaf{&work, ASK});
    grid.sync();
#else
    if (blockIdx.x == 1) finish_tree(finish->trees.levels[BID], !rebuild, PreparedPriceGroupLeaf{&work, BID});
    if (blockIdx.x == 2) finish_tree(finish->trees.levels[ASK], !rebuild, PreparedPriceGroupLeaf{&work, ASK});
    grid.sync();
    finish_tree_grid(finish->trees.accounts, !rebuild, ContiguousAccountLeaf{&market}, grid);
    grid.sync();
#endif
    if (!rank) kept_name(*finish, market);
    grid.sync();
    return;
  }
#endif
  for (unsigned group = rank; group < GROUPS; group += stride) {
    if (!work.dirty[group]) continue;
    uint8_t *out = work.packed.leaves[group];
#if TC_CB_C2_PACK_WORDS
    sha_domain_words(reinterpret_cast<const uint8_t *>(LEVELS_LEAF_DOMAIN_V3),
                     reinterpret_cast<const uint8_t *>(work.group_payload[group]),
                     sizeof(work.group_payload[group]), out);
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
  grid.sync();
}
} // namespace tc::merkle::chunk_grid
