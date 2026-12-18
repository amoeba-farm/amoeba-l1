// Commitments of a closing or final market (docs/markets.md,
// "Settlement"), block-level: settled-leaf/v1, market-settled/v1 (final_root),
// market-closed/v1 (closed_root over format 2's market-state/v2 root).
//
// Device port of settle.rs settled_leaf / settled_leaves / tree / final_root;
// closed_root is specified in section 7 but not in the rulebook (its reference is
// tests/settle_reference.py and the vector bin's own code, see the record).
// H, D, tree and little-endian integers are format 2's: every 64-leaf tree here
// is the RFC 6962 tree of commitment/tree.cuh over exactly 64 leaves, which is
// the perfect binary tree, folded six levels in shared memory.
#pragma once
#include "settle.cuh"

namespace tc::settle {
constexpr uint32_t ACCOUNT_LEAVES = ACCOUNTS / GROUP, LEVEL_LEAVES = TICKS / GROUP;
static_assert((ACCOUNT_LEAVES & (ACCOUNT_LEAVES - 1)) == 0 && ACCOUNT_LEAVES >= 64 && LEVEL_LEAVES == 64,
              "the trees fold power-of-two leaves");
// accounts_root's one-thread fold (16 peaks: 2^16 - 1 leaves; merkle::transcript_append refuses past them).
static_assert(ACCOUNT_LEAVES < (1u << 16), "accounts_root's fold holds every account leaf");

// Which leaf domain the account table is hashed under.
constexpr bool SETTLED_LEAF = true, ACCOUNTS_LEAF = false;

// Out-of-line calls of format 2's helpers that keep a local buffer.
static __device__ __noinline__ void node(const uint8_t* left, const uint8_t* right, uint8_t* out) {
  tc::merkle::node_hash(left, right, out);
}
static __device__ __noinline__ bool book_structure(const MarketState* m) { return valid_book_structure(*m); }

// A leaf over 16 account rows: H(D(domain) || g u32 || the 16 rows' 256 bytes).
// Open rows are format 2's accounts leaf (net_lots i64, cash_ticks i64, both
// little-endian: the Balance bytes); settled rows are settled-leaf/v1 (the i128
// written over the same 16 bytes). Either way the bytes are the row memory.
static __device__ __noinline__ void rows_leaf(const MarketState& m, bool settled, uint32_t g, uint8_t* out) {
  Sha256 h;
  sha_init(&h);
#if TC_SPOT
  // The spot market: its 48-byte rows open (accounts-leaf/s1, commitment/market.cuh); it never settles (the settled
  // label is s1's own and never reached).
  if (settled) domain_hash(h, "amoeba/tensor/settled-leaf/s1");
  else domain_hash(h, "amoeba/tensor/accounts-leaf/s1");
  hash_le(h, g, 4);
  sha_bytes(&h, &m.accounts[g * GROUP], sizeof(Balance) * GROUP);
#elif TC_COLLATERAL
  // Collateral: 32-byte rows, open (accounts-leaf/c1, commitment/market.cuh) or
  // settled (settled-leaf/c1: the same row form after the payout).
  if (settled) domain_hash(h, "amoeba/tensor/settled-leaf/c1");
  else domain_hash(h, "amoeba/tensor/accounts-leaf/c1");
  hash_le(h, g, 4);
  sha_bytes(&h, &m.accounts[g * GROUP], sizeof(Balance) * GROUP);
#else
  if (settled) domain_hash(h, "amoeba/tensor/settled-leaf/v1");
  else domain_hash(h, "amoeba/tensor/accounts-leaf/v2");
  hash_le(h, g, 4);
  sha_bytes(&h, &m.accounts[g * GROUP], 16 * GROUP);
#endif
  sha_done(&h, out);
}

// format 2's levels_leaf: H(D("levels-leaf/v2") || side u32 || g u32 || per price:
// count u32, then (position u64, account u32, remaining u32) in FIFO order).
#if TC_CHUNKED_LEVELS
// Chunked levels (b2): the one v3 leaf of commitment/market.cuh, not a copy.
static __device__ __noinline__ void book_leaf(const MarketState& m, uint32_t side, uint32_t g, uint8_t* out) {
  tc::merkle::levels_leaf_v3(m, side, g, out);
}
#else
static __device__ __noinline__ void book_leaf(const MarketState& m, uint32_t side, uint32_t g, uint8_t* out) {
  Sha256 h;
  sha_init(&h);
  domain_hash(h, "amoeba/tensor/levels-leaf/v2");
  hash_le(h, side, 4);
  hash_le(h, g, 4);
  for (uint32_t price = g * GROUP; price < (g + 1) * GROUP; ++price) {
    uint32_t count = 0;
    for (uint32_t at = m.levels[side][price].head; at != NIL && count < ORDERS; at = m.orders[at].next) ++count;
    hash_le(h, count, 4);
    uint32_t steps = 0;
    for (uint32_t at = m.levels[side][price].head; at != NIL && steps < ORDERS; at = m.orders[at].next, ++steps) {
      hash_le(h, m.orders[at].position, 8);
      hash_le(h, m.orders[at].account, 4);
      hash_le(h, m.orders[at].remaining, 4);
    }
  }
  sha_done(&h, out);
}
#endif

// Fold sh.leaves[0][0..64) to one root, six levels; the leaves are consumed.
static __device__ __noinline__ void fold64(Shared& sh, uint8_t* out) {
  uint32_t from = 0;
  for (uint32_t width = 32; width; width /= 2) {
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x)
      node(sh.leaves[from][2 * i], sh.leaves[from][2 * i + 1], sh.leaves[1 - from][i]);
    __syncthreads();
    from = 1 - from;
  }
  if (!threadIdx.x) for (int j = 0; j < 32; ++j) out[j] = sh.leaves[from][0][j];
  __syncthreads();
}

// The tree over the account table's 64 leaves (settled-leaf/v1 or accounts-leaf/v2). `leaves_out`, when
// given, receives the 64 leaves (2,048 bytes).
static __device__ __noinline__ void accounts_root(const MarketState& m, bool settled, Shared& sh, uint8_t* out,
                                                  uint8_t* leaves_out) {
  if constexpr (ACCOUNT_LEAVES == 64) {
    for (uint32_t g = threadIdx.x; g < ACCOUNT_LEAVES; g += blockDim.x) {
      rows_leaf(m, settled, g, sh.leaves[0][g]);
      if (leaves_out) for (int j = 0; j < 32; ++j) leaves_out[32 * g + j] = sh.leaves[0][g][j];
    }
    __syncthreads();
    fold64(sh, out);
  } else {
    if (!threadIdx.x) {
      tc::merkle::Accumulator<16> acc;
      tc::merkle::transcript_init(acc);
      uint8_t leaf[32];
      for (uint32_t g = 0; g < ACCOUNT_LEAVES; ++g) {
        rows_leaf(m, settled, g, leaf);
        if (leaves_out) for (int j = 0; j < 32; ++j) leaves_out[32 * g + j] = leaf[j];
        tc::merkle::transcript_append(acc, leaf);
      }
      tc::merkle::transcript_tree(acc, out);
    }
    __syncthreads();
  }
}
static __device__ __noinline__ void book_root(const MarketState& m, uint32_t side, Shared& sh, uint8_t* out) {
  for (uint32_t g = threadIdx.x; g < LEVEL_LEAVES; g += blockDim.x) book_leaf(m, side, g, sh.leaves[0][g]);
  __syncthreads();
  fold64(sh, out);
}

// final_root = H(D("market-settled/v1") || market u32 || executed u64 || digest
//   || TICKS ORDERS ACCOUNTS GROUP u32 || n u64 || source u8 || value u64 || k u64
//   || s u64 || tree(settled leaves)). One thread.
static __device__ __noinline__ void final_hash(const MarketState& m, const Record& r, const uint8_t* tree, uint8_t* out) {
  Sha256 h;
  sha_init(&h);
  domain_hash(h, "amoeba/tensor/market-settled/v1");
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); sha_bytes(&h, m.digest, 32);
  hash_le(h, TICKS, 4); hash_le(h, ORDERS, 4); hash_le(h, ACCOUNTS, 4); hash_le(h, GROUP, 4);
  hash_le(h, r.n, 8); hash_le(h, r.source, 1); hash_le(h, r.value, 8); hash_le(h, r.k, 8); hash_le(h, r.s, 8);
  sha_bytes(&h, tree, 32);
  sha_done(&h, out);
}
#if TC_FORMAT_B
// Format B (plan I16; model/src/settle.rs final_root_b1, vectors settlement-v2.txt):
// market-settled/b1 with the node's event root where v1 has the stream digest.
static __device__ __noinline__ void final_hash_b(const MarketState& m, const Record& r, const uint8_t* events,
                                                 const uint8_t* tree, uint8_t* out) {
  Sha256 h;
  sha_init(&h);
#if TC_SPOT
  // A spot market never settles (never reached): b1's fields and both totals under s1's own label.
  domain_hash(h, "amoeba/tensor/market-settled/s1");
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); sha_bytes(&h, events, 32);
  hash_le(h, TICKS, 4); hash_le(h, ORDERS, 4); hash_le(h, ACCOUNTS, 4); hash_le(h, GROUP, 4);
  hash_le(h, r.n, 8); hash_le(h, r.source, 1); hash_le(h, r.value, 8); hash_le(h, r.k, 8); hash_le(h, r.s, 8);
  hash_le(h, m.total_base, 8); hash_le(h, m.total_quote, 8);
#elif TC_COLLATERAL
  // Collateral: market-settled/c1, b1's fields and the market's total collateral.
  domain_hash(h, "amoeba/tensor/market-settled/c1");
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); sha_bytes(&h, events, 32);
  hash_le(h, TICKS, 4); hash_le(h, ORDERS, 4); hash_le(h, ACCOUNTS, 4); hash_le(h, GROUP, 4);
  hash_le(h, r.n, 8); hash_le(h, r.source, 1); hash_le(h, r.value, 8); hash_le(h, r.k, 8); hash_le(h, r.s, 8);
  hash_le(h, m.total_collateral, 8);
#if TC_CREDIT
  // The credit line after the total, as the open header (commitment/market.cuh): what a Final market's withdrawals
  // read (short_d, short_r; docs/markets.md).
  hash_le(h, m.credit_owner, 4); hash_le(h, m.credit_limit, 8); hash_le(h, m.short_d, 8); hash_le(h, m.short_r, 8);
#endif
#if TC_ORACLE_CASH
  hash_le(h, m.oracle_in, 8); hash_le(h, m.oracle_out, 8);  // after the credit line (docs/oracle.md)
#endif
#if TC_MARKET_TRANSFER
  sha_update(&h,m.xh,32);
#endif
#else
  domain_hash(h, "amoeba/tensor/market-settled/b1");
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); sha_bytes(&h, events, 32);
  hash_le(h, TICKS, 4); hash_le(h, ORDERS, 4); hash_le(h, ACCOUNTS, 4); hash_le(h, GROUP, 4);
  hash_le(h, r.n, 8); hash_le(h, r.source, 1); hash_le(h, r.value, 8); hash_le(h, r.k, 8); hash_le(h, r.s, 8);
#endif
  sha_bytes(&h, tree, 32);
  sha_done(&h, out);
}
// closed_root_b1 = H(D("market-closed/b1") || market-state/b1 root || n u64 || events). `state` may be `out`.
static __device__ __noinline__ void closed_hash_b(const uint8_t* state, uint64_t n, const uint8_t* events, uint8_t* out) {
  Sha256 h;
  sha_init(&h);
  domain_hash(h, "amoeba/tensor/market-closed/b1");
  sha_bytes(&h, state, 32);
  hash_le(h, n, 8);
  sha_bytes(&h, events, 32);
  sha_done(&h, out);
}
#endif
static __device__ __noinline__ void final_root(const MarketState& m, const Record& r, Shared& sh, uint8_t* out,
                                               uint8_t* leaves_out) {
  accounts_root(m, SETTLED_LEAF, sh, sh.roots[0], leaves_out);
  if (!threadIdx.x) final_hash(m, r, sh.roots[0], out);
  __syncthreads();
}

// format 2's market root (commitment/market.cuh market_root_stream), block-level.
// False, with `out` zeroed, when the book structure is not valid.
static __device__ __noinline__ void state_hash(const MarketState& m, const Shared& sh, uint8_t* out) {
#if TC_RANGES
  merkle::range_market_root(m, sh.roots[0], sh.roots[1], sh.roots[2], sh.roots[3], out);
#else
  Sha256 h;
  sha_init(&h);
#if TC_SPOT
  // The spot market's header (commitment/market.cuh spot_header): s2 over chunked levels, s1 over v2's.
#if TC_CHUNKED_LEVELS
  domain_hash(h, "amoeba/tensor/market-state/s2");
#else
  domain_hash(h, "amoeba/tensor/market-state/s1");
#endif
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); hash_le(h, m.total_base, 8); hash_le(h, m.total_quote, 8);
  hash_le(h, m.grid_lo, 8); hash_le(h, m.grid_step, 8); hash_le(h, m.grid_lot, 8);
  hash_le(h, m.roll_lots[0], 8); hash_le(h, m.roll_lots[1], 8); hash_le(h, m.roll_ticks[0], 8); hash_le(h, m.roll_ticks[1], 8);
#elif TC_COLLATERAL && (TC_CHUNKED_LEVELS || TC_MARKET_TRANSFER)
#if TC_CHUNKED_LEVELS
  domain_hash(h, "amoeba/tensor/market-state/c2");
#else
  domain_hash(h, "amoeba/tensor/market-state/c1");
#endif
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); hash_le(h, m.total_collateral, 8);
#if TC_CREDIT
  hash_le(h, m.credit_owner, 4); hash_le(h, m.credit_limit, 8); hash_le(h, m.short_d, 8); hash_le(h, m.short_r, 8);
#endif
#if TC_ORACLE_CASH
  hash_le(h, m.oracle_in, 8); hash_le(h, m.oracle_out, 8);  // after the credit line (docs/oracle.md)
#endif
#if TC_MARKET_TRANSFER
  sha_update(&h,m.xh,32);
#endif
#elif TC_CHUNKED_LEVELS
  // Chunked levels (B only): market-state/b2, B's header without the digest.
  sha_update(&h, tc::merkle::MARKET_DOMAIN_B2, 32);
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8);
#else
  domain_hash(h, "amoeba/tensor/market-state/v2");
  hash_le(h, m.market, 4); hash_le(h, m.executed, 8); sha_bytes(&h, m.digest, 32);
#endif
  hash_le(h, TICKS, 4); hash_le(h, ORDERS, 4); hash_le(h, ACCOUNTS, 4); hash_le(h, GROUP, 4); hash_le(h, m.live, 4);
  sha_bytes(&h, sh.roots[0], 32); sha_bytes(&h, sh.roots[1], 32); sha_bytes(&h, sh.roots[2], 32);
  sha_done(&h, out);
#endif
}
static __device__ __noinline__ bool market_root(const MarketState& m, Shared& sh, uint8_t* out, uint8_t* leaves_out) {
  if (!threadIdx.x) sh.ok = book_structure(&m);
  __syncthreads();
  bool ok = sh.ok;
  accounts_root(m, ACCOUNTS_LEAF, sh, sh.roots[0], leaves_out);
  book_root(m, BID, sh, sh.roots[1]);
  book_root(m, ASK, sh, sh.roots[2]);
#if TC_RANGES
  if constexpr (ACCOUNT_LEAVES == 64) {
    for (uint32_t g = threadIdx.x; g < ACCOUNT_LEAVES; g += blockDim.x)
      merkle::ranges_leaf(m, g, sh.leaves[0][g]);
    __syncthreads();
    fold64(sh, sh.roots[3]);
  } else if (!threadIdx.x) {
    merkle::Accumulator<16> fold;
    merkle::transcript_init(fold);
    uint8_t leaf[32];
    for (uint32_t g = 0; g < ACCOUNT_LEAVES; ++g) {
      merkle::ranges_leaf(m, g, leaf);
      merkle::transcript_append(fold, leaf);
    }
    merkle::transcript_tree(fold, sh.roots[3]);
  }
#endif
  if (!threadIdx.x) {
    if (ok) state_hash(m, sh, out);
    else for (int j = 0; j < 32; ++j) out[j] = 0;
  }
  __syncthreads();
  return ok;
}

// closed_root = H(D("market-closed/v1") || market-state/v2 root of the closed
// state || n u64). Zero when the state's book structure is not valid.
static __device__ __noinline__ void closed_hash(const uint8_t* state, uint64_t n, uint8_t* out) {
  Sha256 h;
  sha_init(&h);
  domain_hash(h, "amoeba/tensor/market-closed/v1");
  sha_bytes(&h, state, 32);
  hash_le(h, n, 8);
  sha_done(&h, out);
}
static __device__ __noinline__ bool closed_root(const MarketState& m, const Record& r, Shared& sh, uint8_t* out,
                                                uint8_t* leaves_out) {
  bool ok = market_root(m, sh, out, leaves_out);
  if (!threadIdx.x && ok) closed_hash(out, r.n, out);
  __syncthreads();
  return ok;
}

// The root of the market in its phase: format 2's while open, closed_root once
// closed, final_root once final. `leaves_out` gets the account table's leaves in
// the domain that phase uses.
static __device__ __noinline__ bool phase_root(const MarketState& m, const Record& r, Shared& sh, uint8_t* out,
                                               uint8_t* leaves_out) {
  if (r.phase == PHASE_FINAL) { final_root(m, r, sh, out, leaves_out); return true; }
  if (r.phase == PHASE_CLOSED) return closed_root(m, r, sh, out, leaves_out);
  return market_root(m, sh, out, leaves_out);
}
}  // namespace tc::settle
