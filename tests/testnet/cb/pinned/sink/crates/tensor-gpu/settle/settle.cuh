// Settlement of a market on the card (docs/markets.md):
// the close event, the settle event and the payout pass over the account table.
//
// Device port of the CPU rulebook model/src/settle.rs (Terms::per_lot,
// settled_amount, Market::close, Market::settle), which it must match byte for
// byte. Exact integer arithmetic only: the 128-bit products and the one
// 128-by-64-bit division are written out below, never left to a compiler type.
// NOT wired into the chain: nothing under kernels/ includes this directory.
//
// Why this is not under kernels/: tensor-gpu's build.rs reruns on any change in
// kernels/ ("cargo:rerun-if-changed=kernels") and rebuilds every chain kernel.
// Wiring moves these headers there.
//
// The market is the chain's own MarketState (tc.cuh). What the device layout has
// no room for lives beside it:
// - the terms (section 3) the pass reads: lo_value, value_per_tick, k. Product,
//   expiry and value decimals are read only by the CPU-side checks (section 6);
// - the phase and the settlement record { n, source, value, k, s } (Record).
// A settled row is written in place over the account's 16-byte Balance as one
// little-endian signed 128-bit integer (Q8): the low 8 bytes where net_lots was,
// the high 8 bytes where cash_ticks was.
//
// COMPILER HAZARD (CUDA 12.8 and 12.9, maker-slots integration record): an inline
// helper with a small local buffer, called while a caller's local array was live
// and later passed by pointer, was given the caller's stack address. So nothing
// here keeps a scratch buffer in an inline helper: bytes reach a hash through the
// slot layer's fixed out-of-line writers (slots/bank.cuh, taken unchanged from
// the slots integration at 5ed3658f0), and chain helpers that keep a local
// buffer (tc::apply_event, valid_book_structure, node_hash) are called only
// through the out-of-line wrappers below and in commit.cuh.
#pragma once
#include "../slots/bank.cuh"

namespace tc::settle {
using tc::merkle::GROUP;
using tc::slots::domain_hash;
using tc::slots::hash_le;
using tc::slots::sha_bytes;
using tc::slots::sha_done;

// ---- Constants (settle.rs) ------------------------------------------------------
constexpr uint8_t OP_CLOSE = 3, OP_SETTLE = 4;
// The rulebook's new reject reason: 14, the next free number (tc.cuh stops at 12;
// 13 is the maker-slots layer's SLOT_QUOTE, slots/bank.cuh). It was 13 until the
// oracle integration (docs/oracle.md) resolved the clash.
constexpr uint8_t MARKET_CLOSED = 14;
constexpr uint8_t PHASE_OPEN = 0, PHASE_CLOSED = 1, PHASE_FINAL = 2;
constexpr uint8_t SOURCE_ORACLE = 0, SOURCE_COUNCIL = 1;

struct Terms {
  uint64_t lo_value;        // the oracle value tick 0 stands for
  uint64_t value_per_tick;  // > 0
  uint64_t k;               // 1 to 2^32: fine units per tick
};
// Phase and settlement record. Open: all zero. Closed: phase and n. Final: all.
struct Record {
  uint64_t n, value, k, s;
  uint8_t phase, source, pad[6];
};
static_assert(sizeof(Record) == 40, "Record is 40 bytes");

// ---- 128-bit integers, explicitly -------------------------------------------------
struct U128 { uint64_t lo, hi; };

TC_FN U128 mul64(uint64_t a, uint64_t b) { return U128{a * b, __umul64hi(a, b)}; }
TC_FN U128 add128(U128 a, U128 b) {
  uint64_t lo = a.lo + b.lo;
  return U128{lo, a.hi + b.hi + (lo < a.lo ? 1u : 0u)};
}
// a * b as a two's-complement 128-bit integer (exact: |a * b| < 2^127). The
// unsigned product of a's bit pattern is a * b + 2^64 * b when a < 0.
TC_FN U128 smul(int64_t a, uint64_t b) {
  U128 p = mul64(uint64_t(a), b);
  if (a < 0) p.hi -= b;
  return p;
}
// floor(n / d) for d > 0: restoring long division, one bit a step. The
// remainder stays below d < 2^64; its shifted-out top bit means "at least d".
TC_FN U128 div128(U128 n, uint64_t d) {
  U128 q{0, 0};
  uint64_t r = 0;
  for (int i = 127; i >= 0; --i) {
    uint64_t bit = i >= 64 ? (n.hi >> (i - 64)) & 1 : (n.lo >> i) & 1;
    uint64_t top = r >> 63;
    r = (r << 1) | bit;
    if (top || r >= d) {
      r -= d;
      if (i >= 64) q.hi |= uint64_t(1) << (i - 64); else q.lo |= uint64_t(1) << i;
    }
  }
  return q;
}

// Terms::per_lot: 0 at or below lo_value, else
// min(floor((value - lo_value) * k / value_per_tick), (TICKS - 1) * k).
// The product is below 2^96; the cap below 2^42.
TC_FN uint64_t per_lot(const Terms& t, uint64_t value) {
  if (value <= t.lo_value) return 0;
  U128 q = div128(mul64(value - t.lo_value, t.k), t.value_per_tick);
  uint64_t cap = uint64_t(TICKS - 1) * t.k;
  if (q.hi || q.lo > cap) return cap;
  return q.lo;
}

#if TC_SPOT
// A spot market never settles (chain.cuh chain_import_reason): no payout.
#elif TC_COLLATERAL
// Collateral (spec section 3.6): payout = collateral + net_lots * s, cash units.
// It is >= 0 and fits i64 for every admitted state (spec sections 3.6, 6.2).
TC_FN int64_t co_payout(const Balance& b, uint64_t s) {
  __int128 payout = (__int128)b.collateral + (__int128)b.net_lots * (__int128)s;
#ifdef TC_BREAK_CO_SETTLE_OVERPAYS
  if (payout < (__int128)b.collateral) payout = b.collateral;  // Broken build: the loser's lock is never consumed.
#endif
  return (int64_t)payout;
}
#if TC_RANGES
TC_FN __int128 range_credit(const Balance& b, const RangeClaim* slots, uint64_t k, uint64_t s) {
  __int128 payout = (__int128)b.net_lots * s;
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) {
    const RangeClaim c = slots[i];
    if (!c.range) continue;
    const uint64_t lo = rg_lo(c.range) * k, hi = rg_hi(c.range) * k;
    const uint64_t tick = s < lo ? lo : s > hi ? hi : s;
    payout += (__int128)rg_abs(c.lots) * (c.lots > 0 ? tick - lo : hi - tick);
  }
  return payout;
}
TC_FN int64_t co_payout_range(const Balance& b, __int128 credit) {
  __int128 payout = (__int128)b.collateral + credit;
#ifdef TC_BREAK_CO_SETTLE_OVERPAYS
  if (payout < (__int128)b.collateral) payout = b.collateral;  // Broken build: the loser's lock is never consumed.
#endif
  return (int64_t)payout;
}
// The pool's credit: minus the sum of every account's range payout. No pool (rterms.pool outside the table): no
// range fill was ever admitted (POOL_SHORT), so the sum is 0 and nothing is written.
TC_FN void credit_pool(MarketState& m, __int128 sum) {
  const uint64_t pool = uint64_t(m.rterms.pool);
  if (pool < ACCOUNTS && sum) m.accounts[pool].collateral = (int64_t)((__int128)m.accounts[pool].collateral - sum);
}
#endif
#else
// settled_amount: cash_ticks * k + net_lots * s, exact (|.| < 2^106).
TC_FN U128 settled_amount(Balance b, uint64_t k, uint64_t s) {
  return add128(smul(b.cash_ticks, k), smul(b.net_lots, s));
}
#endif

// ---- Block-level passes: every thread of the block enters ------------------------
// Scratch shared by a block's threads (shared memory, not the stack).
struct Shared {
  uint8_t leaves[2][64][32];  // ping-pong buffers of a 64-leaf tree (commit.cuh)
#if TC_RANGES
  uint8_t roots[4][32];
#else
  uint8_t roots[3][32];
#endif
  unsigned long long notional;
  uint32_t rested;
  uint32_t reason, path;
  uint64_t s;
  uint32_t ok;
#if TC_RANGES
  uint64_t range_sum[1024][2];  // each thread's partial sum of range payouts (128 bits: low, high)
  uint32_t ranged;
#endif
};
#if TC_RANGES && !TC_COLLATERAL
#error "TC_RANGES needs TC_COLLATERAL (the range payout is paid into the collateral row)"
#endif

// Market::empty_book: count the resting orders and their lots, then leave the
// book as market_init does (every level empty, every entry free in ascending
// order, no best prices). Nothing was reserved, so nothing is released.
static __device__ __noinline__ void empty_book(MarketState& m, Shared& sh) {
  if (!threadIdx.x) { sh.rested = 0; sh.notional = 0; }
  __syncthreads();
  uint32_t count = 0;
  uint64_t lots = 0;
  for (uint32_t l = threadIdx.x; l < 2 * TICKS; l += blockDim.x) {
    uint32_t steps = 0;
    for (uint32_t at = m.levels[l / TICKS][l % TICKS].head; at != NIL && steps < ORDERS; at = m.orders[at].next, ++steps) {
      ++count;
      lots += m.orders[at].remaining;
    }
  }
  atomicAdd(&sh.rested, count);
  atomicAdd(&sh.notional, (unsigned long long)lots);
  __syncthreads();
  for (uint32_t l = threadIdx.x; l < 2 * TICKS; l += blockDim.x) {
    m.levels[l / TICKS][l % TICKS].head = NIL;
    m.levels[l / TICKS][l % TICKS].tail = NIL;
  }
  for (uint32_t i = threadIdx.x; i < ORDERS; i += blockDim.x) {
    Order& o = m.orders[i];
    o.position = 0; o.account = 0; o.remaining = 0; o.prev = NIL;
    o.next = i + 1 < ORDERS ? i + 1 : NIL;
  }
  if (!threadIdx.x) { m.live = 0; m.free_head = 0; m.best_bid = NIL; m.best_ask = NIL; }
#if TC_COLLATERAL
  for (uint32_t a = threadIdx.x; a < ACCOUNTS; a += blockDim.x) m.agg[a] = {};
#endif
#if TC_RANGES
  // Closing clears orders and releases premiums. Claims survive until settlement.
  for (unsigned i = threadIdx.x; i < ORDERS; i += blockDim.x) m.order_range[i] = 0;
  if (!threadIdx.x) sh.ranged = 0;
  __syncthreads();
  uint32_t ranged = 0;
  for (uint32_t a = threadIdx.x; a < ACCOUNTS; a += blockDim.x) { m.prem[a] = 0; ranged += rg_flag(&m, a); }
  atomicAdd(&sh.ranged, ranged);
  __syncthreads();
  if (!threadIdx.x) { m.ranged = sh.ranged; m.ranged_resting = 0; }
#endif
  __syncthreads();
}

#if TC_RANGES
// The block's sum of the threads' 128-bit partials: each thread's in its own slot (any blockDim up to 1,024), then
// thread 0 adds them. Once per settlement: nothing here is on a hot path. Every thread enters.
static __device__ __noinline__ __int128 block_sum128(__int128 mine, Shared& sh) {
  sh.range_sum[threadIdx.x][0] = uint64_t((unsigned __int128)mine);
  sh.range_sum[threadIdx.x][1] = uint64_t((unsigned __int128)mine >> 64);
  __syncthreads();
  unsigned __int128 sum = 0;
  if (!threadIdx.x)
    for (uint32_t t = 0; t < blockDim.x; ++t) sum += ((unsigned __int128)sh.range_sum[t][1] << 64) | sh.range_sum[t][0];
  __syncthreads();
  return (__int128)sum;  // thread 0's is the sum; every other thread's is 0
}
#endif

#if TC_RANGES
// Pay the whole-grid lots and zero-floor claims, then debit the pool for
// the sum of payouts before the credit line is repaid.
static __device__ __noinline__ void settle_rows(MarketState& m, uint64_t k, uint64_t s, Shared& sh) {
  __int128 sum = 0;
  for (uint32_t a = threadIdx.x; a < ACCOUNTS; a += blockDim.x) {
    const __int128 credit = range_credit(m.accounts[a], m.claims[a], k, s);
    sum += credit;
    m.accounts[a].collateral = co_payout_range(m.accounts[a], credit);
    m.accounts[a].net_lots = 0;
    for (auto& c : m.claims[a]) c = {};
    m.prem[a] = 0;
  }
  for (unsigned t = threadIdx.x; t < TICKS; t += blockDim.x) m.pool_slope[t] = 0;
  sum = block_sum128(sum, sh);
  if (!threadIdx.x) {
#ifndef TC_BREAK_RANGE_SETTLE_NO_POOL
    credit_pool(m, sum);
#endif
    m.pool_pay_at_0 = m.pool_e_bound = m.pool_wg_net = 0;
    m.ranged = 0;
    m.ranged_resting = 0;
  }
  __syncthreads();
}
#else
// settle_rows: one thread an account, each row on its own, written in place.
static __device__ __noinline__ void settle_rows(MarketState& m, uint64_t k, uint64_t s) {
  for (uint32_t a = threadIdx.x; a < ACCOUNTS; a += blockDim.x) {
#if TC_SPOT
    (void)k; (void)s;   // a spot market never settles: no row changes
#elif TC_COLLATERAL
    (void)k;
    m.accounts[a].collateral = co_payout(m.accounts[a], s);
    m.accounts[a].net_lots = 0;
#else
    U128 v = settled_amount(m.accounts[a], k, s);
    uint64_t* row = reinterpret_cast<uint64_t*>(&m.accounts[a]);
    row[0] = v.lo;
    row[1] = v.hi;
#endif
  }
  __syncthreads();
}
#endif

#if TC_RANGES && TC_CREDIT
#include "credit_settle.cuh"
#endif

// Market::settle after its phase check: empty the book, s, every row, the record.
static __device__ __noinline__ void settle_pass(MarketState& m, Record& r, const Terms& t, uint64_t n,
                                                uint8_t source, uint64_t value, Shared& sh) {
  empty_book(m, sh);
  if (!threadIdx.x) sh.s = per_lot(t, value);
  __syncthreads();
  uint64_t s = sh.s;
#if TC_RANGES
  settle_rows(m, t.k, s, sh);
#else
  settle_rows(m, t.k, s);
#endif
  if (!threadIdx.x) {
#if TC_RANGES && TC_CREDIT
    credit_settle(m);
#endif
    r.n = n; r.value = value; r.k = t.k; r.s = s;
    r.phase = PHASE_FINAL; r.source = source;
    for (int i = 0; i < 6; ++i) r.pad[i] = 0;
  }
  __syncthreads();
}

// Market::close after its phase check.
static __device__ __noinline__ void close_pass(MarketState& m, Record& r, uint64_t n, Shared& sh) {
  empty_book(m, sh);
  if (!threadIdx.x) { r.n = n; r.phase = PHASE_CLOSED; }
  __syncthreads();
}

// ---- Rows of the market's stream ----------------------------------------------------
// An import row (section 5): OP_CLOSE target = n; OP_SETTLE target = n,
// reserved[0] = value, side = source. Every other field must be zero (mine; the
// rulebook has no row encoding). Checks in the chain's order (tc::validate):
// version, format, market, then the side, then the rulebook's phase rule.
TC_FN uint8_t import_reason(const MarketState& m, const Record& r, const TxVector& tx) {
  if (tx.version != VERSION) return BAD_VERSION;
  bool is_close = tx.op == OP_CLOSE;
  if (tx.flags || tx.account || tx.price || tx.qty || tx.pad || tx.nonce || tx.reserved[1] || tx.reserved[2] ||
      (is_close && (tx.side || tx.reserved[0])))
    return BAD_FORMAT;
  if (tx.market != m.market) return BAD_MARKET;
  if (!is_close && tx.side > SOURCE_COUNCIL) return BAD_SIDE;
  if (is_close ? r.phase != PHASE_OPEN : r.phase == PHASE_FINAL) return MARKET_CLOSED;
  return OK;
}

// tc::apply_event keeps a hash state and an outcome on its stack: out of line.
static __device__ __noinline__ void chain_event(MarketState* m, const TxVector* tx, Outcome* out) {
  apply_event(m, tx, out);
}
static __device__ __noinline__ uint8_t chain_reason(const MarketState* m, const TxVector* tx) { return validate(m, tx); }

// The outcome row and the stream digest, as tc::apply_event forms them:
// digest' = H(digest || row (64 bytes) || outcome bytes 0..32).
#if TC_FORMAT_B
// Format B (plan I16): the row is an event leaf at its position, H("amoeba/tensor/
// event-leaf/b1" || request hash || outcome head) (no fills; tc.cuh leaf_begin),
// and m.digest is not chained. `request` null: 32 zero bytes (the block-level
// settle kernel, which has no signed request).
static __device__ __noinline__ void finish_event(MarketState& m, const TxVector& tx, uint8_t reason, uint32_t rested,
                                                 uint64_t notional, Outcome& out, const uint8_t* request = nullptr) {
  (void)tx;
  out.position = ++m.executed;
  out.status = reason == OK ? STATUS_ACCEPTED : STATUS_REJECTED;
  out.reason = reason;
  out.pad[0] = 0; out.pad[1] = 0;
  out.fills = 0; out.filled = 0;
  out.rested = reason == OK ? rested : 0;
  out.notional = reason == OK ? notional : 0;
  Sha256 h;
  leaf_begin(&h, request);
#ifdef TC_BREAK_S4B_SETTLE_ROW_UNBOUND
  out.rested ^= 0;  // Broken build (s4b mutations): the row's outcome left out of its leaf.
#else
  sha_bytes(&h, &out, 32);
#endif
  sha_done(&h, out.digest);
}
#else
static __device__ __noinline__ void finish_event(MarketState& m, const TxVector& tx, uint8_t reason, uint32_t rested,
                                                 uint64_t notional, Outcome& out) {
  out.position = ++m.executed;
  out.status = reason == OK ? STATUS_ACCEPTED : STATUS_REJECTED;
  out.reason = reason;
  out.pad[0] = 0; out.pad[1] = 0;
  out.fills = 0; out.filled = 0;
  out.rested = reason == OK ? rested : 0;
  out.notional = reason == OK ? notional : 0;
  Sha256 h;
  sha_init(&h);
  sha_bytes(&h, m.digest, 32);
  sha_bytes(&h, &tx, 64);
  sha_bytes(&h, &out, 32);
  sha_done(&h, out.digest);
  for (int i = 0; i < 32; ++i) m.digest[i] = out.digest[i];
}
#endif

// One row of the market's stream, block-level. Imports run here. Every other row
// goes to the chain's rules while the market is open; once it is closed or final
// it is rejected with the chain's own validation reason, else MARKET_CLOSED
// (section 5: "Once Closed or Final, OP_LIMIT and OP_CANCEL are rejected").
constexpr uint32_t PATH_IMPORT = 0, PATH_CHAIN = 1, PATH_REFUSE = 2;
static __device__ __noinline__ void settle_event(MarketState& m, Record& r, const Terms& t, const TxVector& tx,
                                                 Outcome& out, Shared& sh) {
  if (!threadIdx.x) {
    if (tx.op == OP_CLOSE || tx.op == OP_SETTLE) {
      sh.path = PATH_IMPORT;
      sh.reason = import_reason(m, r, tx);
    } else if (r.phase == PHASE_OPEN) {
      sh.path = PATH_CHAIN;
      sh.reason = OK;
    } else {
      sh.path = PATH_REFUSE;
      uint8_t reason = chain_reason(&m, &tx);
      sh.reason = reason == OK ? MARKET_CLOSED : reason;
    }
  }
  __syncthreads();
  uint32_t path = sh.path, reason = sh.reason;
  __syncthreads();
  if (path == PATH_CHAIN) {
    if (!threadIdx.x) chain_event(&m, &tx, &out);
    __syncthreads();
    return;
  }
  if (path == PATH_IMPORT && reason == OK) {
    if (tx.op == OP_CLOSE) close_pass(m, r, tx.target, sh);
    else settle_pass(m, r, t, tx.target, tx.side, tx.reserved[0], sh);
  }
  if (!threadIdx.x) {
    bool did = path == PATH_IMPORT && reason == OK;
    finish_event(m, tx, uint8_t(reason), did ? sh.rested : 0, did ? sh.notional : 0, out);
  }
  __syncthreads();
}
}  // namespace tc::settle
