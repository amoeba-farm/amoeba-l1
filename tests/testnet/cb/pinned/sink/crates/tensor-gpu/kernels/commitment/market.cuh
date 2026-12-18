// Commitment format 2 for one market's state: three fixed trees (accounts, bids,
// asks) under one root. See docs/state-commitments.md.
//
// It commits the same logical state as format 1 (state_commitment.cuh): balances
// by account, then each side's levels by price with their FIFO records, never
// slot numbers, allocator order, dead-slot bytes or scratch.
#pragma once
#include "tree.cuh"
#if TC_CHUNKED_LEVELS && !TC_FORMAT_B
#error "TC_CHUNKED_LEVELS (chunked price levels, label b2) needs TC_FORMAT_B=1"
#endif
#if TC_CB_GRID_PRICE_SHA && !TC_CB_GRID_PRICE_PACK
#error "Hot price SHA schedules need grid price packing"
#endif

namespace tc::merkle {
// A leaf covers GROUP consecutive accounts, or GROUP consecutive prices on one
// side. A format constant, bound into the root; not a market rule.
constexpr uint32_t GROUP = 16;
constexpr uint32_t ACCOUNT_GROUPS = ACCOUNTS / GROUP, LEVEL_GROUPS = TICKS / GROUP;
static_assert(ACCOUNTS % GROUP == 0 && TICKS % GROUP == 0, "leaves cover whole groups");

struct MarketTrees {
  Tree<ACCOUNT_GROUPS> accounts;
  Tree<LEVEL_GROUPS> levels[2];
#if TC_RANGES
  Tree<ACCOUNT_GROUPS> ranges;  // capped ranges: eight claims per account (ranges_leaf), its own fourth tree
#endif
};

#if TC_RANGES
#if !TC_CHUNKED_LEVELS || !TC_COLLATERAL || !TC_FORMAT_B
#error "TC_RANGES (capped ranges, market-state/r1) extends market-state/c2: it needs collateral and chunked format B"
#endif
// With TC_CB_DISJOINT_ROOT_FORESTS, protocol/core_b_chunked_grid.cuh's finishing pass refreshes this tree too
// (its marked groups only) before it names the Kept.
// Fixed slot order is consensus state. Empty groups use the constant zero leaf.
TC_CONST char RANGES_LEAF_DOMAIN_R1[32] = "amoeba/tensor/ranges-leaf/r1";
TC_CONST char MARKET_DOMAIN_R1[32] = "amoeba/tensor/market-state/r1";
TC_CONST uint8_t RANGES_ZERO_LEAF[32] = {};
static __device__ __noinline__ void ranges_leaf(const MarketState& m, uint32_t group, uint8_t* out) {
  static_assert(sizeof(RangeClaim) == 8);
  const auto* rows = m.claims + group * GROUP;
  uint32_t any = 0;
  for (uint32_t i = 0; i < GROUP; ++i)
    for (uint32_t j = 0; j < RG_MAX_CLAIMS; ++j) any |= rows[i][j].range | uint32_t(rows[i][j].lots);
  if (!any) { copy32(out, RANGES_ZERO_LEAF); return; }
  Sha256 h; sha_init(&h); sha_update(&h, RANGES_LEAF_DOMAIN_R1, 32);
  hash_u32(h, group);
  sha_update(&h, reinterpret_cast<const uint8_t*>(rows), GROUP * sizeof(*rows));
  sha_final(&h, out);
}
struct RangesLeaf {
  const MarketState* m;
  TC_FN void operator()(uint32_t group, uint8_t* out) const { ranges_leaf(*m, group, out); }
};
// Canonical multi-claim r1 preimage, shared by the kept, streaming and settlement folds.
TC_FN void range_market_root(const MarketState& m, const uint8_t* accounts, const uint8_t* bids,
                             const uint8_t* asks, const uint8_t* ranges, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, MARKET_DOMAIN_R1, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); hash_u64(h, m.total_collateral);
#if TC_CREDIT
  hash_u32(h, m.credit_owner); hash_u64(h, m.credit_limit); hash_u64(h, m.short_d); hash_u64(h, m.short_r);
#endif
#if TC_ORACLE_CASH
  hash_u64(h, m.oracle_in); hash_u64(h, m.oracle_out);
#endif
#if TC_MARKET_TRANSFER
  sha_update(&h, m.xh, 32);
#endif
  hash_u64(h, uint64_t(m.pool_pay_at_0)); hash_u64(h, rg_pool_max_e(&m));
  hash_u32(h, m.rterms.sigma); hash_u32(h, m.rterms.spread_bps); hash_u32(h, m.rterms.pool);
  hash_u32(h, TICKS); hash_u32(h, ORDERS); hash_u32(h, ACCOUNTS); hash_u32(h, GROUP); hash_u32(h, m.live);
  sha_update(&h, accounts, 32); sha_update(&h, bids, 32); sha_update(&h, asks, 32); sha_update(&h, ranges, 32);
  sha_final(&h, out);
}
#endif

#if TC_SPOT
// The spot market (docs/markets.md): the 48-byte rows {base, quote,
// base_received, base_sent, quote_received, quote_sent} under their own label (accounts-leaf/s1); the bytes are the row
// memory, little-endian.
static __device__ __noinline__ void accounts_leaf_words(const MarketState& m, uint32_t group, uint8_t* out) {
  static_assert(sizeof(Balance) == 48 && offsetof(Balance, base) == 0 && offsetof(Balance, quote) == 8 &&
                offsetof(Balance, base_received) == 16 && offsetof(Balance, base_sent) == 24 &&
                offsetof(Balance, quote_received) == 32 && offsetof(Balance, quote_sent) == 40);
  constexpr char domain[32] = "amoeba/tensor/accounts-leaf/s1";
  const auto* rows = reinterpret_cast<const uint8_t*>(m.accounts + group * GROUP);
  sha_fixed_words<1 + GROUP * 12>(domain, [&](unsigned i) {
    return i ? sha_load_be_aligned(rows + 4 * (i - 1)) : sha_bswap32(group);
  }, out);
}
TC_FN void accounts_leaf(const MarketState& m, uint32_t group, uint8_t* out) {
#if TC_SHA_FAST
  accounts_leaf_words(m, group, out);
#else
  const char domain[32] = "amoeba/tensor/accounts-leaf/s1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, group);
  for (uint32_t a = group * GROUP; a < (group + 1) * GROUP; ++a) {
    const Balance& r = m.accounts[a];
    hash_u64(h, uint64_t(r.base)); hash_u64(h, uint64_t(r.quote));
    hash_u64(h, r.base_received); hash_u64(h, r.base_sent); hash_u64(h, r.quote_received); hash_u64(h, r.quote_sent);
  }
  sha_final(&h, out);
#endif
}
// The spot header's fields after its label (market-state/s1, or s2 over chunked levels): market u32, executed u64,
// total_base, total_quote u64, the grid lo, step, LOT u64 (a root names its prices, which move between terms).
TC_FN void spot_header(Sha256& h, const MarketState& m) {
  hash_u32(h, m.market); hash_u64(h, m.executed);
  hash_u64(h, m.total_base); hash_u64(h, m.total_quote);
  hash_u64(h, m.grid_lo); hash_u64(h, m.grid_step); hash_u64(h, m.grid_lot);
  hash_u64(h, m.roll_lots[0]); hash_u64(h, m.roll_lots[1]); hash_u64(h, m.roll_ticks[0]); hash_u64(h, m.roll_ticks[1]);
}
#elif TC_COLLATERAL
// Collateral (docs/markets.md): the 32-byte rows
// {net_lots, collateral, sent, received} under their own label; the bytes are
// the row memory, little-endian.
static __device__ __noinline__ void accounts_leaf_words(const MarketState& m, uint32_t group, uint8_t* out) {
  static_assert(sizeof(Balance) == 32 && offsetof(Balance, net_lots) == 0 &&
                offsetof(Balance, collateral) == 8 && offsetof(Balance, sent) == 16 &&
                offsetof(Balance, received) == 24);
  constexpr char domain[32] = "amoeba/tensor/accounts-leaf/c1";
  const auto* rows = reinterpret_cast<const uint8_t*>(m.accounts + group * GROUP);
  sha_fixed_words<1 + GROUP * 8>(domain, [&](unsigned i) {
    return i ? sha_load_be_aligned(rows + 4 * (i - 1)) : sha_bswap32(group);
  }, out);
}
TC_FN void accounts_leaf(const MarketState& m, uint32_t group, uint8_t* out) {
#if TC_SHA_FAST
  accounts_leaf_words(m, group, out);
#else
  const char domain[32] = "amoeba/tensor/accounts-leaf/c1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, group);
  for (uint32_t a = group * GROUP; a < (group + 1) * GROUP; ++a) {
    hash_u64(h, uint64_t(m.accounts[a].net_lots));
    hash_u64(h, uint64_t(m.accounts[a].collateral));
    hash_u64(h, m.accounts[a].sent);
    hash_u64(h, m.accounts[a].received);
  }
  sha_final(&h, out);
#endif
}
#else
TC_FN void accounts_leaf(const MarketState& m, uint32_t group, uint8_t* out) {
  const char domain[32] = "amoeba/tensor/accounts-leaf/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, group);
  for (uint32_t a = group * GROUP; a < (group + 1) * GROUP; ++a) {
    hash_u64(h, uint64_t(m.accounts[a].net_lots));
    hash_u64(h, uint64_t(m.accounts[a].cash_ticks));
  }
  sha_final(&h, out);
}
#endif
TC_FN void levels_leaf(const MarketState& m, uint32_t side, uint32_t group, uint8_t* out) {
  const char domain[32] = "amoeba/tensor/levels-leaf/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, side); hash_u32(h, group);
  for (uint32_t price = group * GROUP; price < (group + 1) * GROUP; ++price) {
    uint32_t count = 0;
    for (auto slot = m.levels[side][price].head; slot != NIL; slot = m.orders[slot].next) ++count;
    hash_u32(h, count);
    for (auto slot = m.levels[side][price].head; slot != NIL; slot = m.orders[slot].next) {
      const auto& order = m.orders[slot];
      hash_u64(h, order.position); hash_u32(h, order.account); hash_u32(h, order.remaining);
    }
  }
  sha_final(&h, out);
}
struct PackedLevelMessage;
#if TC_CB_GRID_C2_PRICE
#if !TC_CHUNKED_LEVELS || !TC_COLLATERAL || !TC_FORMAT_B || !TC_BOOK_ROOT_GRID
#error "grid C2 leaves require collateral, chunked format B and the grid book checker"
#endif
struct PackedLevelMessage { uint8_t leaves[2 * LEVEL_GROUPS][32]; };
#endif
#if TC_CB_PACKED_PRICE_LEAF && TC_SHA_WORDS && !TC_CHUNKED_LEVELS
#if TC_CB_GRID_PRICE_SHA
constexpr uint32_t HOT_PRICE_ORDERS = 512;
constexpr uint32_t HOT_PRICE_GROUPS = ORDERS / HOT_PRICE_ORDERS;
// Four orders fill one message block. Each group needs at most three extra
// blocks for the domain, counts, residual records and SHA padding.
constexpr uint32_t HOT_PRICE_BLOCKS = ORDERS / 4 + 3 * HOT_PRICE_GROUPS;
static_assert(uint64_t(8 + 2 + GROUP + 4 * ORDERS) * 32 <= UINT32_MAX, "SHA padding length fits its low word");
struct HotPriceSchedule {
  uint32_t index[2 * LEVEL_GROUPS], groups[HOT_PRICE_GROUPS];
  uint32_t blocks[HOT_PRICE_GROUPS + 1], count;
  uint32_t expanded[HOT_PRICE_BLOCKS][64];
};
#endif
struct PackedLevelMessage {
#if TC_CB_GRID_PRICE_PACK
  uint32_t words[2 * LEVEL_GROUPS * (2 + GROUP) + 4 * ORDERS];
  uint32_t group_words[2 * LEVEL_GROUPS + 1];
  uint32_t price_words[2 * TICKS];
#if TC_CB_GRID_PRICE_SHA
  HotPriceSchedule hot;
#endif
#else
  uint32_t words[2 + GROUP + 4 * ORDERS];
#endif
};
TC_CONST uint8_t LEVELS_LEAF_DOMAIN_V2[32] = "amoeba/tensor/levels-leaf/v2";
// The structure check before tree_refresh proves all lists are bounded and disjoint.
// CUDA's little-endian u32 words spell exactly levels_leaf's counts and FIFO records.
static __device__ __noinline__ uint32_t pack_level_message(const MarketState& m, uint32_t side, uint32_t group,
                                                            PackedLevelMessage& message) {
  uint32_t used = 0;
  message.words[used++] = side;
  message.words[used++] = group;
  for (uint32_t i = 0; i < GROUP; ++i) {
    const uint32_t count_at = used++;
    const auto& level = m.levels[side][group * GROUP + i];
    for (uint32_t slot = level.head; slot != NIL; slot = m.orders[slot].next) {
      const auto& o = m.orders[slot];
      message.words[used++] = uint32_t(o.position);
      message.words[used++] = uint32_t(o.position >> 32);
      message.words[used++] = o.account;
      message.words[used++] = o.remaining;
    }
    message.words[count_at] = (used - count_at - 1) / 4;
  }
  return used * sizeof(uint32_t);
}
#endif
#if TC_CHUNKED_LEVELS
// ---- Chunked price levels (format B, label b2; docs/state-commitments.md) ----
// A level's FIFO is committed in chunks of CHUNK records by queue rank (rank 0 is
// the next order to fill), each chunk with its own digest; a level's value is the
// RFC 6962-shaped tree over its chunk digests (queue-node/v3), or 32 zero bytes
// when it is empty; the level leaf carries (count, queue root) for each of its 16
// prices. Rulebooks: tests/chunked_levels_model.py and model/src/levels.rs.
//
// Every function here that hashes is out of line, takes its inputs by pointer and
// stages its integers in its own output buffer (commitment/format_b.cuh's style),
// so no inline helper with a scratch buffer runs while a caller's array is live
// (the CUDA 12.8/12.9 hazard). The one local array, queue_root_v3's peaks, lives
// in that out-of-line function's own frame and is passed only to out-of-line hashers.
alignas(4) TC_CONST char CHUNK_DOMAIN_V3[32] = "amoeba/tensor/level-chunk/v3";
TC_CONST char QUEUE_NODE_DOMAIN_V3[32] = "amoeba/tensor/queue-node/v3";
alignas(4) TC_CONST char LEVELS_LEAF_DOMAIN_V3[32] = "amoeba/tensor/levels-leaf/v3";
#ifdef TC_BREAK_CHUNKED_OLD_LABEL
// Broken build (tests/chunked_levels_mutations.py old-label): the v3 leaves under b1's label.
TC_CONST char MARKET_DOMAIN_B2[32] = "amoeba/tensor/market-state/b1";
#else
TC_CONST char MARKET_DOMAIN_B2[32] = "amoeba/tensor/market-state/b2";
#endif
#if TC_WIDE_BOOK
// A wide book (tc.cuh TC_MARKET_ORDERS): one peak per bit of ORDERS / CHUNK (the hash is the same tree).
constexpr uint32_t queue_peaks_for(uint32_t n) { return n == 0 ? 0 : 1 + queue_peaks_for(n / 2); }
constexpr uint32_t CHUNK = 32, QUEUE_PEAKS = queue_peaks_for(ORDERS / CHUNK);
#else
constexpr uint32_t CHUNK = 32, QUEUE_PEAKS = 8;
#endif
static_assert(ORDERS / CHUNK < (1u << QUEUE_PEAKS), "one peak per bit of a level's chunk count");

// A level's resting orders, bounded by ORDERS (a broken list is refused by the
// root's structure check before any of this is read).
static __device__ __noinline__ uint32_t level_count(const MarketState& m, uint32_t side, uint32_t price) {
  uint32_t count = 0;
  for (uint32_t slot = m.levels[side][price].head; slot != NIL && count < ORDERS; slot = m.orders[slot].next) ++count;
  return count;
}
static __device__ __forceinline__ uint32_t chunks_of(uint32_t count) {
#ifdef TC_BREAK_CHUNKED_PARTIAL
  return count / CHUNK;  // Broken build (partial-dropped): the last partly filled chunk is dropped.
#else
  return (count + CHUNK - 1) / CHUNK;
#endif
}
// chunk = H("level-chunk/v3" || side u32 || price u32 || c u32 || n u32
//           || n x (position u64 || account u32 || remaining u32)), the records from
// slot `first` in queue order. Returns the slot after the chunk.
static __device__ __noinline__ uint32_t chunk_digest_v3(const MarketState& m, uint32_t side, uint32_t price, uint32_t c,
                                                        uint32_t first, uint32_t n, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, CHUNK_DOMAIN_V3, 32);
  b::put_le(out, side, 4); b::put_le(out + 4, price, 4);
#ifdef TC_BREAK_CHUNKED_INDEX
  b::put_le(out + 8, 0, 4);  // Broken build (index-unbound): the chunk's index is not bound.
#else
  b::put_le(out + 8, c, 4);
#endif
  b::put_le(out + 12, n, 4); sha_update(&h, out, 16);
  uint32_t slot = first;
  for (uint32_t j = 0; j < n; ++j) {
    const Order& o = m.orders[slot];
    b::put_le(out, o.position, 8); b::put_le(out + 8, o.account, 4); b::put_le(out + 12, o.remaining, 4);
#if TC_RANGES
    b::put_le(out + 16, m.order_range[slot], 4);
    sha_update(&h, out, 20);
#else
    sha_update(&h, out, 16);
#endif
    slot = o.next;
  }
  sha_final(&h, out);
  return slot;
}
// node = H("queue-node/v3" || left || right). `out` may be `right`.
static __device__ __noinline__ void queue_node_v3(const uint8_t* left, const uint8_t* right, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, QUEUE_NODE_DOMAIN_V3, 32);
  sha_update(&h, left, 32); sha_update(&h, right, 32); sha_final(&h, out);
}
// A level's queue root into `out`: the RFC 6962 tree over its chunk digests in
// chunk order, built as a stack of perfect subtrees (peak b holds 2^b chunks while
// bit b of `done` is set) and folded smallest first; zero for an empty level.
static __device__ __noinline__ void queue_root_v3(const MarketState& m, uint32_t side, uint32_t price, uint32_t count,
                                                  uint8_t* out) {
  uint8_t peaks[QUEUE_PEAKS][32];
  uint32_t done = 0, slot = m.levels[side][price].head;
  const uint32_t chunks = chunks_of(count);
  for (uint32_t c = 0; c < chunks; ++c) {
    const uint32_t n = count - CHUNK * c < CHUNK ? count - CHUNK * c : CHUNK;
    slot = chunk_digest_v3(m, side, price, c, slot, n, out);
    uint32_t b = 0;
    for (; (done >> b) & 1; ++b) queue_node_v3(peaks[b], out, out);
    copy32(peaks[b], out);
    ++done;
  }
  if (!done) { for (int i = 0; i < 32; ++i) out[i] = 0; return; }
  uint32_t b = 0;
  while (!((done >> b) & 1)) ++b;
  copy32(out, peaks[b]);
  for (++b; b < QUEUE_PEAKS; ++b)
    if ((done >> b) & 1) queue_node_v3(peaks[b], out, out);
}
// leaf = H("levels-leaf/v3" || side u32 || group u32 || 16 x (count u32 || queue root)).
static __device__ __noinline__ void levels_leaf_v3(const MarketState& m, uint32_t side, uint32_t group, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, LEVELS_LEAF_DOMAIN_V3, 32);
  b::put_le(out, side, 4); b::put_le(out + 4, group, 4); sha_update(&h, out, 8);
  for (uint32_t price = group * GROUP; price < (group + 1) * GROUP; ++price) {
    const uint32_t count = level_count(m, side, price);
#ifdef TC_BREAK_CHUNKED_COUNT
    b::put_le(out, 0, 4);  // Broken build (count-unbound): the level's count is not bound.
#else
    b::put_le(out, count, 4);
#endif
    sha_update(&h, out, 4);
    queue_root_v3(m, side, price, count, out);
    sha_update(&h, out, 32);
  }
  sha_final(&h, out);
}
#endif
struct AccountsLeaf {
  const MarketState* m;
  const uint8_t (*prepared)[32] = nullptr;
  TC_FN void operator()(uint32_t group, uint8_t* out) const {
    if (prepared) copy32(out, prepared[group]);
    else accounts_leaf(*m, group, out);
  }
};
struct LevelsLeaf {
  const MarketState* m; uint32_t side;
  PackedLevelMessage* packed = nullptr;
#if TC_CHUNKED_LEVELS
  TC_FN void operator()(uint32_t group, uint8_t* out) const {
#if TC_CB_GRID_C2_PRICE
    if (packed) { copy32(out, packed->leaves[side * LEVEL_GROUPS + group]); return; }
#endif
    levels_leaf_v3(*m, side, group, out);
  }
#else
  TC_FN void operator()(uint32_t group, uint8_t* out) const {
#if TC_CB_PACKED_PRICE_LEAF && TC_SHA_WORDS
    if (packed) {
#if TC_CB_GRID_PRICE_PACK
      const uint32_t index = side * LEVEL_GROUPS + group;
#if TC_CB_GRID_PRICE_SHA
      const uint32_t hot = packed->hot.index[index];
      if (hot != NIL) {
        const uint32_t start = packed->hot.blocks[hot];
        sha_expanded_finish(packed->hot.expanded + start, packed->hot.blocks[hot + 1] - start, out);
        return;
      }
#endif
      const uint32_t begin = packed->group_words[index];
      const uint32_t bytes = (packed->group_words[index + 1] - begin) * sizeof(uint32_t);
      const uint32_t* words = packed->words + begin;
#else
      const uint32_t bytes = pack_level_message(*m, side, group, *packed);
      const uint32_t* words = packed->words;
#endif
      sha_domain_words(LEVELS_LEAF_DOMAIN_V2, reinterpret_cast<const uint8_t*>(words), bytes, out);
      return;
    }
#endif
    levels_leaf(*m, side, group, out);
  }
#endif
};

TC_FN void trees_reset(MarketTrees& t) {
  tree_reset(t.accounts); tree_reset(t.levels[BID]); tree_reset(t.levels[ASK]);
#if TC_RANGES
  tree_reset(t.ranges);
#endif
}
// Whoever changes an account or a level says so. A change that is not marked
// leaves a stale root, which is why every caller is checked against a full
// rebuild in the tests.
TC_FN void touch_account(MarketTrees& t, uint32_t account) { tree_mark(t.accounts, account / GROUP); }
TC_FN void touch_level(MarketTrees& t, uint32_t side, uint32_t price) {
  if (side <= ASK) tree_mark(t.levels[side], price / GROUP);
}
#if TC_RANGES
TC_FN void touch_range(MarketTrees& t, uint32_t account) { tree_mark(t.ranges, account / GROUP); }
#endif

// False, with `out` zeroed, for a state whose book structure is not valid: the
// same precondition as format 1. Read only while this market is quiescent.
#if TC_BOOK_ROOT_GRID
// The book's structure already checked by the grid for exactly this state (parallel/book_check.cuh,
// the same decision as valid_book_structure; history.cuh validate sets it just before the root and
// clears it just after).
__device__ const MarketState* tc_book_checked;
__device__ uint32_t tc_book_checked_ok;
#endif
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
// Diagnostic: valid_book_structure inside market_root, globaltimer ns summed ([0]) and calls ([1]).
__device__ unsigned long long tc_lat_book[2];
#endif
static __device__ __noinline__ bool market_root(const MarketState& m, MarketTrees& t, uint8_t* out,
                                                PackedLevelMessage* packed = nullptr,
                                                const uint8_t (*account_leaves)[32] = nullptr) {
  for (int i = 0; i < 32; ++i) out[i] = 0;
#if TC_BOOK_ROOT_GRID || (defined(TC_LAT_DIAG) && TC_LAT_DIAG)
  bool book_ok;
#if TC_BOOK_ROOT_GRID
  if (tc_book_checked == &m) book_ok = tc_book_checked_ok != 0; else
#endif
  {
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
    unsigned long long b0; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(b0));
    book_ok = valid_book_structure(m);
    unsigned long long b1; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(b1)); tc_lat_book[0] += b1 - b0; ++tc_lat_book[1];
#else
    book_ok = valid_book_structure(m);
#endif
  }
  if (!book_ok) return false;
#else
  if (!valid_book_structure(m)) return false;
#endif
  tree_refresh(t.accounts, AccountsLeaf{&m, account_leaves});
  tree_refresh(t.levels[BID], LevelsLeaf{&m, BID, packed});
  tree_refresh(t.levels[ASK], LevelsLeaf{&m, ASK, packed});
#if TC_RANGES
  tree_refresh(t.ranges, RangesLeaf{&m});
  range_market_root(m, tree_root(t.accounts), tree_root(t.levels[BID]), tree_root(t.levels[ASK]), tree_root(t.ranges), out);
#else
#if TC_FORMAT_B
  // Format B (plan I4): the header without the market digest, under its own
  // domain. A pure function of the state; a consumer pairs it with the node id (D7).
#if TC_SPOT && TC_CHUNKED_LEVELS
  // The spot market over chunked levels: market-state/s2, s1's header over the s1 account leaves and b2's v3 levels.
  const char domain[32] = "amoeba/tensor/market-state/s2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); spot_header(h, m);
#elif TC_SPOT
  // The spot market (amba-spot design section 4 item 3): market-state/s1, format B's header with both assets'
  // totals and the grid, over the s1 account leaves and the v2 level leaves.
  const char domain[32] = "amoeba/tensor/market-state/s1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); spot_header(h, m);
#elif TC_CHUNKED_LEVELS && TC_COLLATERAL
  // Chunked levels with collateral (docs/state-commitments.md): market-state/c2,
  // c1's header (with the total) over c1's account leaves and b2's v3 level leaves.
  const char domain[32] = "amoeba/tensor/market-state/c2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); hash_u64(h, m.total_collateral);
#elif TC_CHUNKED_LEVELS
  // Chunked levels: market-state/b2, the same header over the v3 level leaves.
  Sha256 h; sha_init(&h); sha_update(&h, MARKET_DOMAIN_B2, 32);
#elif TC_COLLATERAL
  // Collateral: market-state/c1, format B's header with the market's total collateral.
  const char domain[32] = "amoeba/tensor/market-state/c1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); hash_u64(h, m.total_collateral);
#else
  const char domain[32] = "amoeba/tensor/market-state/b1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
#endif
#if !TC_COLLATERAL
  hash_u32(h, m.market); hash_u64(h, m.executed);
#endif
#if TC_CREDIT
  // The credit line after the total (docs/markets.md): owner u32, limit, D, R u64.
  hash_u32(h, m.credit_owner); hash_u64(h, m.credit_limit); hash_u64(h, m.short_d); hash_u64(h, m.short_r);
#endif
#if TC_ORACLE_CASH
  // The oracle's two totals after the credit line (docs/oracle.md): in, out u64.
  hash_u64(h, m.oracle_in); hash_u64(h, m.oracle_out);
#endif
#if TC_MARKET_TRANSFER
  sha_update(&h,m.xh,32);
#endif
#else
  const char domain[32] = "amoeba/tensor/market-state/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); sha_update(&h, m.digest, 32);
#endif
  hash_u32(h, TICKS); hash_u32(h, ORDERS); hash_u32(h, ACCOUNTS); hash_u32(h, GROUP); hash_u32(h, m.live);
  sha_update(&h, tree_root(t.accounts), 32);
  sha_update(&h, tree_root(t.levels[BID]), 32);
  sha_update(&h, tree_root(t.levels[ASK]), 32);
  sha_final(&h, out);
#endif
  return true;
}
// The same root with nothing kept: leaves are hashed in order and folded as they
// come, so the working memory is a dozen hashes instead of three stored trees.
// It reads the state and nothing else: the reference the kept trees are checked against.
static __device__ __noinline__ bool market_root_stream(const MarketState& m, uint8_t* out) {
  for (int i = 0; i < 32; ++i) out[i] = 0;
  if (!valid_book_structure(m)) return false;
  static_assert(ACCOUNT_GROUPS < 65536 && LEVEL_GROUPS < 65536, "sixteen peaks cover the leaf counts");
#if TC_RANGES
  uint8_t leaf[32], roots[4][32];
#else
  uint8_t leaf[32], roots[3][32];
#endif
  Accumulator<16> fold;
  transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g) { accounts_leaf(m, g, leaf); transcript_append(fold, leaf); }
  transcript_tree(fold, roots[0]);
  for (uint32_t side = 0; side < 2; ++side) {
    transcript_init(fold);
#if TC_CHUNKED_LEVELS
    for (uint32_t g = 0; g < LEVEL_GROUPS; ++g) { levels_leaf_v3(m, side, g, leaf); transcript_append(fold, leaf); }
#else
    for (uint32_t g = 0; g < LEVEL_GROUPS; ++g) { levels_leaf(m, side, g, leaf); transcript_append(fold, leaf); }
#endif
    transcript_tree(fold, roots[1 + side]);
  }
#if TC_RANGES
  transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g) { ranges_leaf(m, g, leaf); transcript_append(fold, leaf); }
  transcript_tree(fold, roots[3]);
  range_market_root(m, roots[0], roots[1], roots[2], roots[3], out);
#else
#if TC_FORMAT_B
  // Format B (plan I4): the header without the market digest, under its own
  // domain. A pure function of the state; a consumer pairs it with the node id (D7).
#if TC_SPOT && TC_CHUNKED_LEVELS
  // The spot market over chunked levels: market-state/s2 (as market_root above).
  const char domain[32] = "amoeba/tensor/market-state/s2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); spot_header(h, m);
#elif TC_SPOT
  // The spot market: market-state/s1 (as market_root above).
  const char domain[32] = "amoeba/tensor/market-state/s1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); spot_header(h, m);
#elif TC_CHUNKED_LEVELS && TC_COLLATERAL
  // Chunked levels with collateral (docs/state-commitments.md): market-state/c2,
  // c1's header (with the total) over c1's account leaves and b2's v3 level leaves.
  const char domain[32] = "amoeba/tensor/market-state/c2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); hash_u64(h, m.total_collateral);
#elif TC_CHUNKED_LEVELS
  // Chunked levels: market-state/b2, the same header over the v3 level leaves.
  Sha256 h; sha_init(&h); sha_update(&h, MARKET_DOMAIN_B2, 32);
#elif TC_COLLATERAL
  // Collateral: market-state/c1, format B's header with the market's total collateral.
  const char domain[32] = "amoeba/tensor/market-state/c1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); hash_u64(h, m.total_collateral);
#else
  const char domain[32] = "amoeba/tensor/market-state/b1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
#endif
#if !TC_COLLATERAL
  hash_u32(h, m.market); hash_u64(h, m.executed);
#endif
#if TC_CREDIT
  // The credit line after the total (docs/markets.md): owner u32, limit, D, R u64.
  hash_u32(h, m.credit_owner); hash_u64(h, m.credit_limit); hash_u64(h, m.short_d); hash_u64(h, m.short_r);
#endif
#if TC_ORACLE_CASH
  // The oracle's two totals after the credit line (docs/oracle.md): in, out u64.
  hash_u64(h, m.oracle_in); hash_u64(h, m.oracle_out);
#endif
#if TC_MARKET_TRANSFER
  sha_update(&h,m.xh,32);
#endif
#else
  const char domain[32] = "amoeba/tensor/market-state/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); sha_update(&h, m.digest, 32);
#endif
  hash_u32(h, TICKS); hash_u32(h, ORDERS); hash_u32(h, ACCOUNTS); hash_u32(h, GROUP); hash_u32(h, m.live);
  sha_update(&h, roots[0], 32); sha_update(&h, roots[1], 32); sha_update(&h, roots[2], 32);
  sha_final(&h, out);
#endif
  return true;
}
// Rebuild every leaf and node from the state, ignoring whatever was kept.
static __device__ __noinline__ bool market_root_rebuilt(const MarketState& m, MarketTrees& t, uint8_t* out) {
  trees_reset(t);
  return market_root(m, t, out);
}

// ---- Trees that follow a market ---------------------------------------------
// Kept trees, and the one state they describe. `digest` is that state's stream
// digest. The digest chains every trade a market has executed, with its
// position, its fills and its result (tc.cuh), so it names one sequence of
// trades and therefore one set of balances and one book. The rule every writer
// of a Kept keeps:
//
//   once all three trees are built, every leaf that is not marked is the hash
//   of that leaf in the state whose stream digest is `digest`.
//
// So a Kept may be used with a market only when the digests are equal
// (`kept_follows`). A state that was changed by something that did not tell
// its trees no longer has their digest, and its next root rebuilds everything:
// forgetting to carry or mark trees costs time, not correctness. What the rule
// does not cover is memory changed outside the market rules with the digest
// left alone; `market_root_stream` reads the state and nothing else.
//
// None of this is hashed or signed, and two validators may keep it differently.
#if TC_FORMAT_B
// Format B has no running digest. The state a Kept describes is named by the
// market's version tag (m.digest, never committed under B: auth.cuh
// set_version, H(base node id || tentative serial), set where a state is based
// on a node) AND its executed position, which every event moves (plan I13).
// The tag tells two forks with equal positions apart; the position tells the
// states of one fork apart. The rule above holds with (digest, executed).
struct Kept {
  MarketTrees trees;
  uint8_t digest[32];
  uint64_t executed;
};
TC_FN void kept_reset(Kept& k) {
  trees_reset(k.trees);
  for (int i = 0; i < 32; ++i) k.digest[i] = 0;
  k.executed = 0;
}
TC_FN bool kept_follows(const Kept& k, const MarketState& m) {
  return k.trees.accounts.built == 1 && k.trees.levels[BID].built == 1 && k.trees.levels[ASK].built == 1 &&
#if TC_RANGES
         k.trees.ranges.built == 1 &&
#endif
#ifdef TC_BREAK_KEPT_TAG_EXECUTED_ONLY
         // Broken build (tests/format_b_runtime_mutations.py kept-tag-executed-only):
         // the position alone names the state, as if the tag were not there.
         k.executed == m.executed;
#else
         equal32(k.digest, m.digest) && k.executed == m.executed;
#endif
}
TC_FN void kept_name(Kept& k, const MarketState& m) { copy32(k.digest, m.digest); k.executed = m.executed; }
#else
struct Kept {
  MarketTrees trees;
  uint8_t digest[32];
};
TC_FN void kept_reset(Kept& k) {
  trees_reset(k.trees);
  for (int i = 0; i < 32; ++i) k.digest[i] = 0;
}
TC_FN bool kept_follows(const Kept& k, const MarketState& m) {
  return k.trees.accounts.built == 1 && k.trees.levels[BID].built == 1 && k.trees.levels[ASK].built == 1 &&
         equal32(k.digest, m.digest);
}
#endif
// What an event wrote (tc.cuh), as marks on the leaves that hold it.
static_assert(64 % GROUP == 0, "a leaf's bits lie within one word of Touched");
TC_FN void kept_mark(Kept& k, const Touched& touched) {
  const uint64_t leaf = (uint64_t(1) << GROUP) - 1;
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g)
    if ((touched.accounts[g * GROUP / 64] >> (g * GROUP % 64)) & leaf) tree_mark(k.trees.accounts, g);
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t g = 0; g < LEVEL_GROUPS; ++g)
      if ((touched.levels[side][g * GROUP / 64] >> (g * GROUP % 64)) & leaf) tree_mark(k.trees.levels[side], g);
#if TC_RANGES
  // Touched.ranges identifies accounts whose claim slots changed.
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g)
    if ((touched.ranges[g * GROUP / 64] >> (g * GROUP % 64)) & leaf) tree_mark(k.trees.ranges, g);
#endif
}
// One event by the market rules, with the trees following it. The rules are
// tc.cuh's and are given no say here: the trees learn what the event wrote, and
// that the state they describe is now the one after it. Trees that did not
// describe the state before the event are left alone, and still do not.
#if TC_FORMAT_B
#if TC_MARKET_ACCOUNTS > 1024
__device__ Touched scalar_apply_touched;
#endif
// `request`: the event's request hash, which its leaf binds (tc.cuh apply_event).
static __device__ __noinline__ void apply_event_kept(MarketState* m, Kept* k, const TxVector* tx, Outcome* out,
                                                    const uint8_t* request
#if TC_MARKET_TRANSFER
                                                    ,const uint8_t* root_id=nullptr,const uint8_t* dest_chain=nullptr
#endif
                                                    ) {
#if TC_MARKET_TRANSFER
#define TC_CASH_CONTEXT ,root_id,dest_chain
#else
#define TC_CASH_CONTEXT
#endif
  if (!k || !kept_follows(*k, *m)) { apply_event(m, tx, out, nullptr, request TC_CASH_CONTEXT); return; }
#if TC_MARKET_ACCOUNTS > 1024
  for (uint32_t i = 0; i < ACCOUNTS / 64; ++i) scalar_apply_touched.accounts[i] = 0;
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t i = 0; i < TICKS / 64; ++i) scalar_apply_touched.levels[s][i] = 0;
#if TC_RANGES
  for (uint32_t i = 0; i < ACCOUNTS / 64; ++i) scalar_apply_touched.ranges[i] = 0;
#endif
  apply_event(m, tx, out, &scalar_apply_touched, request TC_CASH_CONTEXT);
  kept_mark(*k, scalar_apply_touched);
#else
  Touched touched = {};
  apply_event(m, tx, out, &touched, request TC_CASH_CONTEXT);
  kept_mark(*k, touched);
#endif
  kept_name(*k, *m);
#undef TC_CASH_CONTEXT
}
#else
static __device__ __noinline__ void apply_event_kept(MarketState* m, Kept* k, const TxVector* tx, Outcome* out) {
  if (!k || !kept_follows(*k, *m)) { apply_event(m, tx, out); return; }
  Touched touched = {};
  apply_event(m, tx, out, &touched);
  kept_mark(*k, touched);
  copy32(k->digest, m->digest);
}
#endif
// The market root from kept trees: only marked leaves and their ancestors are
// hashed. Trees that do not describe this state are rebuilt from it whole. The
// bytes are `market_root_stream`'s in both cases. `rebuilt`, when given, says
// which happened.
static __device__ __noinline__ bool market_root_kept(const MarketState& m, Kept& k, uint8_t* out,
                                                    uint32_t* rebuilt = nullptr, PackedLevelMessage* packed = nullptr,
                                                    const uint8_t (*account_leaves)[32] = nullptr) {
  bool follows = kept_follows(k, m);
  if (rebuilt) *rebuilt = !follows;
  if (!follows) trees_reset(k.trees);
  if (!market_root(m, k.trees, out, packed, account_leaves)) return false; // no root: the trees are as they were, or not built
#if TC_FORMAT_B
  kept_name(k, m);
#else
  copy32(k.digest, m.digest);
#endif
  return true;
}

struct ForestChanged {
  uint8_t accounts[2 * ACCOUNT_GROUPS];
  uint8_t levels[2][2 * LEVEL_GROUPS];
#if TC_RANGES
  uint8_t ranges[2 * ACCOUNT_GROUPS];
#endif
};

template<uint32_t Count, typename Leaf, typename Group>
TC_FN void forest_leaves(Tree<Count>& tree, uint8_t* changed, bool follows, Leaf leaf, Group g) {
  for (uint32_t i = g.task_rank(); i < Count; i += g.size()) {
    const bool dirty = !follows || ((tree.dirty[i / 64] >> (i % 64)) & 1);
    changed[Count + i] = dirty;
    if (dirty) leaf(i, tree.nodes[Count + i]);
  }
}

template<uint32_t Count, typename Group>
TC_FN void forest_layer(Tree<Count>& tree, uint8_t* changed, uint32_t width, Group g) {
  for (uint32_t i = g.task_rank(); i < width; i += g.size()) {
    const uint32_t parent = width + i, left = 2 * parent;
    const bool dirty = changed[left] || changed[left + 1];
    changed[parent] = dirty;
    if (dirty) node_hash(tree.nodes[left], tree.nodes[left + 1], tree.nodes[parent]);
  }
}

template<uint32_t Count, typename Group>
TC_FN void forest_clean(Tree<Count>& tree, Group g) {
  for (uint32_t i = g.rank(); i < (Count + 63) / 64; i += g.size()) tree.dirty[i] = 0;
  if (!g.rank()) tree.built = 1;
}

// The caller checked this quiescent book. Use all three disjoint trees in the
// same grid pass. Every layer reads the exact children hashed by the prior pass.
template<typename Group>
static __device__ __noinline__ void refresh_market_forest(const MarketState& m, Kept& k,
                                                          PackedLevelMessage* packed, ForestChanged& changed, Group g) {
  const bool follows = kept_follows(k, m);
  forest_leaves(k.trees.accounts, changed.accounts, follows, AccountsLeaf{&m}, g);
  forest_leaves(k.trees.levels[BID], changed.levels[BID], follows, LevelsLeaf{&m, BID, packed}, g);
  forest_leaves(k.trees.levels[ASK], changed.levels[ASK], follows, LevelsLeaf{&m, ASK, packed}, g);
#if TC_RANGES
  forest_leaves(k.trees.ranges, changed.ranges, follows, RangesLeaf{&m}, g);
#endif
  g.sync();
  for (uint32_t accounts = ACCOUNT_GROUPS / 2, levels = LEVEL_GROUPS / 2; accounts || levels;
       accounts >>= 1, levels >>= 1) {
    forest_layer(k.trees.accounts, changed.accounts, accounts, g);
    forest_layer(k.trees.levels[BID], changed.levels[BID], levels, g);
    forest_layer(k.trees.levels[ASK], changed.levels[ASK], levels, g);
#if TC_RANGES
    forest_layer(k.trees.ranges, changed.ranges, accounts, g);
#endif
    g.sync();
  }
  forest_clean(k.trees.accounts, g);
  forest_clean(k.trees.levels[BID], g);
  forest_clean(k.trees.levels[ASK], g);
#if TC_RANGES
  forest_clean(k.trees.ranges, g);
#endif
  if (!g.rank()) {
#if TC_FORMAT_B
    kept_name(k, m);
#else
    copy32(k.digest, m.digest);
#endif
  }
  g.sync();
}

// Whether a leaf commits the same content in two states: the same balances, or
// the same resting orders in the same order at each of its prices. Where the
// orders sit in memory does not matter, as in the leaf itself. The walk is
// bounded, so a broken list ends as "different" and the root's own structure
// check then refuses the state.
TC_FN bool same_account(const MarketState& a, const MarketState& b, uint32_t i) {
  const auto& x = a.accounts[i];
  const auto& y = b.accounts[i];
#if TC_SPOT
  return x.base == y.base && x.quote == y.quote && x.base_received == y.base_received && x.base_sent == y.base_sent &&
         x.quote_received == y.quote_received && x.quote_sent == y.quote_sent;
#elif TC_COLLATERAL
  return x.net_lots == y.net_lots && x.collateral == y.collateral && x.sent == y.sent && x.received == y.received;
#else
  return x.net_lots == y.net_lots && x.cash_ticks == y.cash_ticks;
#endif
}
TC_FN bool same_accounts(const MarketState& a, const MarketState& b, uint32_t group) {
  for (uint32_t i = group * GROUP; i < (group + 1) * GROUP; ++i)
    if (!same_account(a, b, i)) return false;
  return true;
}
TC_FN bool same_levels(const MarketState& a, const MarketState& b, uint32_t side, uint32_t group) {
  for (uint32_t price = group * GROUP; price < (group + 1) * GROUP; ++price) {
    uint32_t x = a.levels[side][price].head, y = b.levels[side][price].head;
    for (uint32_t steps = 0; x != NIL || y != NIL; ++steps) {
      if (x >= ORDERS || y >= ORDERS || steps == ORDERS) return false; // NIL is not below ORDERS
      const auto& p = a.orders[x]; const auto& q = b.orders[y];
      if (p.position != q.position || p.account != q.account || p.remaining != q.remaining) return false;
#if TC_RANGES
      if (a.order_range[x] != b.order_range[y]) return false;
#endif
      x = p.next; y = q.next;
    }
  }
  return true;
}
// A collective copy, one writer a node. The caller supplies the barrier after it.
template<typename Group>
TC_FN void kept_copy(const Kept& from, Kept& to, Group group) {
  const uint32_t rank = group.rank(), size = group.size();
  for (uint32_t i = rank; i < 2 * ACCOUNT_GROUPS; i += size) copy32(to.trees.accounts.nodes[i], from.trees.accounts.nodes[i]);
  for (uint32_t i = rank; i < 4 * LEVEL_GROUPS; i += size)
    copy32(to.trees.levels[i / (2 * LEVEL_GROUPS)].nodes[i % (2 * LEVEL_GROUPS)],
           from.trees.levels[i / (2 * LEVEL_GROUPS)].nodes[i % (2 * LEVEL_GROUPS)]);
#if TC_RANGES
  for (uint32_t i = rank; i < 2 * ACCOUNT_GROUPS; i += size) copy32(to.trees.ranges.nodes[i], from.trees.ranges.nodes[i]);
#endif
  if (!rank) {
    for (uint32_t w = 0; w < (ACCOUNT_GROUPS + 63) / 64; ++w) to.trees.accounts.dirty[w] = from.trees.accounts.dirty[w];
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t w = 0; w < (LEVEL_GROUPS + 63) / 64; ++w) to.trees.levels[side].dirty[w] = from.trees.levels[side].dirty[w];
    to.trees.accounts.built = from.trees.accounts.built; to.trees.accounts.pad = from.trees.accounts.pad;
    for (uint32_t side = 0; side < 2; ++side) {
      to.trees.levels[side].built = from.trees.levels[side].built; to.trees.levels[side].pad = from.trees.levels[side].pad;
    }
#if TC_RANGES
    for (uint32_t w = 0; w < (ACCOUNT_GROUPS + 63) / 64; ++w) to.trees.ranges.dirty[w] = from.trees.ranges.dirty[w];
    to.trees.ranges.built = from.trees.ranges.built; to.trees.ranges.pad = from.trees.ranges.pad;
#endif
    copy32(to.digest, from.digest);
#if TC_FORMAT_B
    to.executed = from.executed;
#endif
  }
}
// Trees for a state that some other computation produced from `parent`: the
// parallel lanes build a window's states without going through apply_event, and
// there are four of them. Instead of asking each lane what it wrote, compare
// the result with the parent leaf by leaf and mark every leaf that differs. A
// leaf that is not marked holds the same content as in the parent, so the
// parent's hash of it is right for the child. This reads both states; it hashes
// nothing. Every thread of the group enters; it ends behind its own barrier.
// If `from` did not describe `parent`, `to` describes nothing and is rebuilt.
template<typename Group>
TC_FN void kept_derive(const MarketState& parent, const Kept& from, const MarketState& child, Kept& to,
                       Group group, bool market_leaves_unchanged = false,
                       const BookJump* opening_ends = nullptr, const uint32_t* opening_owners = nullptr,
                       bool child_has_parent_kept = false, const uint32_t* active_accounts = nullptr,
                       uint32_t active_count = 0) {
  const uint32_t rank = group.rank(), size = group.size();
  if (!child_has_parent_kept) {
    kept_copy(from, to, group);
    group.sync();
  }
  const uint32_t accounts = market_leaves_unchanged ? 0 : active_accounts ? active_count : ACCOUNTS;
  for (uint32_t i = rank; i < accounts; i += size) {
    const uint32_t account = active_accounts ? active_accounts[i] : i;
#if TC_RANGES
    bool changed_claim = false;
    for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) {
      const auto& a = parent.claims[account][j];
      const auto& b = child.claims[account][j];
      changed_claim |= a.range != b.range || a.lots != b.lots;
    }
    if (changed_claim) {
      const uint32_t leaf = account / GROUP;
      atomicOr(reinterpret_cast<unsigned long long*>(&to.trees.ranges.dirty[leaf / 64]), 1ull << (leaf % 64));
    }
#endif
    if (!same_account(parent, child, account)) {
      const uint32_t leaf = account / GROUP;
      atomicOr(reinterpret_cast<unsigned long long*>(&to.trees.accounts.dirty[leaf / 64]), 1ull << (leaf % 64));
    }
  }
  uint32_t leaves = market_leaves_unchanged ? 0 : 2 * LEVEL_GROUPS;
#if TC_CB_PARALLEL_KEPT_SLOTS
  static_assert((ORDERS & (ORDERS - 1u)) == 0);
  if (opening_ends && !market_leaves_unchanged) {
    // A list with the same head, unchanged next links on its opening path,
    // and identical payload at every such slot has the same FIFO hash input.
    // Any insertion changes a head or a reachable predecessor link. A slot
    // reuse can mark extra groups dirty; rehashing them is always exact.
    auto dirty_level = [&](uint32_t level) {
      const uint32_t leaf = (level % TICKS) / GROUP;
      atomicOr(reinterpret_cast<unsigned long long*>(&to.trees.levels[level / TICKS].dirty[leaf / 64]),
               1ull << (leaf % 64));
    };
    for (uint32_t level = rank; level < 2 * TICKS; level += size) {
      const uint32_t side = level / TICKS, price = level % TICKS;
      if (parent.levels[side][price].head != child.levels[side][price].head) dirty_level(level);
    }
    for (uint32_t slot = rank; slot < ORDERS; slot += size) {
      const auto& a = parent.orders[slot];
      const auto& b = child.orders[slot];
#if TC_RANGES
      if (a.next == b.next && a.position == b.position && a.account == b.account && a.remaining == b.remaining
          && parent.order_range[slot] == child.order_range[slot]) continue;
#else
      if (a.next == b.next && a.position == b.position && a.account == b.account && a.remaining == b.remaining) continue;
#endif
      const uint32_t level = opening_owners[opening_ends[slot] & (ORDERS - 1u)];
      if (level < 2 * TICKS) dirty_level(level);
    }
    leaves = 0;
  }
#endif
  for (uint32_t leaf = rank; leaf < leaves; leaf += size) {
    const uint32_t side = leaf / LEVEL_GROUPS, g = leaf % LEVEL_GROUPS;
    if (!same_levels(parent, child, side, g))
      atomicOr(reinterpret_cast<unsigned long long*>(&to.trees.levels[side].dirty[g / 64]), 1ull << (g % 64));
  }
  group.sync(); // still describes the parent, with every leaf the child changed marked
  if (!rank) {
#if TC_FORMAT_B
    if (kept_follows(to, parent)) kept_name(to, child);
#else
    if (kept_follows(to, parent)) copy32(to.digest, child.digest);
#endif
    else kept_reset(to);
  }
  group.sync();
}
} // namespace tc::merkle
