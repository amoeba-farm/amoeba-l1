#pragma once
// The engine's serial lane on the runtime's state layout.
// Lifted from tests/book_parallel.cu (bp_walk: Walker::one, the cancel index, the level
// bitmap, the staging ring, rebuild_scratch) and
// changed only where the runtime's walk (parallel/walk.cuh) differs from the test program:
//  * positions: an event's stream position is positions[i] (the runtime's window has gaps
//    where non-trade events took positions), not first + i;
//  * collateral (TC_COLLATERAL): tc's co_admits / co_agg_add / CO_K / do_cash, as walk.cuh;
//  * no persistent cancel index between windows: it is built from the book at the window's
//    start (the runtime has no place to keep it; record, mismatch M7);
//  * no __ldg of the window's trades (the runtime writes them in the same launch);
//  * where the market and the scratch live is chosen at entry from the dynamic shared memory
//    the launch gives (window.cuh Place): a test-size choice, never a rule.
// Every result is tc's (tc::apply_event's market and outcome, event after event).
#include "../tc.cuh"
#include <type_traits>
#ifndef TC_HOST_WALK_EQ
#include <cuda/atomic>
#endif

#ifndef TC_PACKED_ENDPOINT_UPPER
#define TC_PACKED_ENDPOINT_UPPER 0
#endif

#ifndef TC_PACKED_PENDING_REPLACE
#define TC_PACKED_PENDING_REPLACE 0
#endif
#if TC_PACKED_PENDING_REPLACE && (!TC_PACKED_OCCUPANCY_SUMMARY || !TC_COLLATERAL || !TC_CO_SERIAL_MARGIN_BOUND || defined(TC_BREAK_CO_NET_SIDES))
#error "Pending replacement requires the packed occupancy and endpoint walker"
#endif

namespace tc::engine {
// ---- The cancel index (bp_walk's: position -> slot, linear probing, backward shift) ----
#if TC_WIDE_BOOK
// A wide book (tc.cuh TC_MARKET_ORDERS): a slot + 1 needs more than 16 bits, so the index entries, the
// compact links and the window's rested slots are 32-bit words; the table keeps twice ORDERS entries.
using SlotLink = uint32_t;
constexpr uint32_t log2_exact(uint32_t n) { return n <= 1 ? 0 : 1 + log2_exact(n / 2); }
constexpr uint32_t HBITS = log2_exact(ORDERS) + 1, HSIZE = 1u << HBITS;
#else
using SlotLink = uint16_t;
constexpr uint32_t HBITS = 13, HSIZE = 1u << HBITS;
#endif
constexpr uint32_t RING = 256;  // staging ring entries (32 bytes each)
constexpr uint32_t RING_BYTES = RING * 32;
#if TC_PACKED_PENDING_REPLACE
struct RangeBuffers {
  uint32_t ring_words[2], k_after;
#if TC_MARKET_ACCOUNTS <= 1024
  uint32_t funded[2 * ((ACCOUNTS + 31) / 32)];
#endif
  SlotLink heads[2 * TICKS], tails[2 * TICKS];
};
// Admission and matching join before switching uses. During overlap the
// serial matching CTA owns its market workspace; only other CTAs run proofs.
static __shared__ union RangeWorkspace {
  struct {
#if defined(TC_ENGINE_RESIDENT) && TC_ENGINE_RESIDENT == 0
    uint4 ring[2 * RING];
#endif
    RangeBuffers market;
  } walk;
  uint16_t falcon_tile[8][1024];
  struct {
    uint8_t cur[64][32], nxt[32][32];
  } tree;
} range_workspace;
#endif
static_assert(HSIZE >= 2 * ORDERS, "load at most one half");
struct IndexScratch {
  union {
    SlotLink table[HSIZE];   // slot + 1, 0 = empty
    uint32_t maker[HSIZE / 2];  // private walking block after eager cancel lookup
  };
  uint16_t where[ORDERS];  // side << 10 | price of a live slot
#if TC_MARKET_ACCOUNTS > 1024
  uint8_t maker_owner_hi[ORDERS];  // bits [10..17] of maker account (up to 262,144 accounts)
#endif
};
static_assert(sizeof(IndexScratch) % 16 == 0 && TICKS <= 1024, "where packs side and a 10-bit price");
#if !TC_COLLATERAL
static_assert(sizeof(IndexScratch) >= ACCOUNTS * 9, "rebuild_scratch reuses the index's bytes");
#endif
// In the private plain-book walker eager cancel references replace the opening hash.
// Keep one maker word per slot in the hash storage and the forward links in where[].
// A nonzero tag identifies this occupancy through partial fills. A quantity
// byte of 255 selects the full remaining quantity in the physical order.
struct MakerView { uint32_t remaining, account, origin; };
struct OpeningMaker { uint64_t position; uint32_t account; uint16_t price, predecessor; };
static_assert(sizeof(OpeningMaker) == 16);
TC_FN void set_maker(IndexScratch& index, uint32_t slot, uint32_t tag, uint32_t owner, uint32_t qty) {
  index.maker[slot] = (tag << 18) | ((owner & 1023u) << 8) | min(qty, 255u);
#if TC_MARKET_ACCOUNTS > 1024
  index.maker_owner_hi[slot] = uint8_t(owner >> 10);
#endif
}
template<bool Packed>
TC_FN MakerView read_maker(const MarketState& book, const IndexScratch* index, uint32_t slot) {
  if constexpr (Packed) {
    const uint32_t word = index->maker[slot];
    const uint32_t small = word & 255u;
#if TC_MARKET_ACCOUNTS > 1024
    const uint32_t owner = ((word >> 8) & 1023u) | (uint32_t(index->maker_owner_hi[slot]) << 10);
#else
    const uint32_t owner = (word >> 8) & 1023u;
#endif
    return {small == 255u ? book.orders[slot].remaining : small, owner, word >> 18};
  } else return {book.orders[slot].remaining, book.orders[slot].account, 0};
}
constexpr uint32_t BM_WORDS = 2 * TICKS / 64;


static_assert(ORDERS < SlotLink(~SlotLink(0)) && NIL == UINT32_MAX, "compact links use zero for NIL");
TC_FN SlotLink pack_link(uint32_t link) { return SlotLink(link + 1u); }
TC_FN uint32_t unpack_link(SlotLink link) { return uint32_t(link) - 1u; }
TC_FN bool slot_link_valid(uint32_t link) { return link == NIL || link < ORDERS; }

template<bool Compact>
TC_FN uint32_t slot_next(const MarketState& book, const SlotLink* links, uint32_t slot) {
  if constexpr (Compact) return unpack_link(links[slot]);
  else return book.orders[slot].next;
}

template<bool Compact>
TC_FN uint32_t level_head(const MarketState& book, const SlotLink* heads, uint32_t side, uint32_t price) {
  if constexpr (Compact) return unpack_link(heads[side * TICKS + price]);
  else return book.levels[side][price].head;
}

TC_FN uint32_t slot_home(uint64_t position) {
#ifdef TC_ENGINE_BREAK_HASH_LOW
  // Broken build (record, prediction E5): the index hashes the position's low 12 bits only.
  return uint32_t(position) & (HSIZE / 2 - 1);
#endif
  return uint32_t((position * 0x9E3779B97F4A7C15ull) >> (64 - HBITS));
}
TC_FN uint32_t up_from(const uint64_t* bm, uint32_t p) {  // lowest non-empty level >= p
  uint32_t w = p >> 6;
  uint64_t x = bm[w] & (~0ull << (p & 63));
  for (;;) {
    if (x) return (w << 6) + __ffsll((long long)x) - 1;
    if (++w == TICKS / 64) return NIL;
    x = bm[w];
  }
}
TC_FN uint32_t down_from(const uint64_t* bm, uint32_t p) {  // highest non-empty level <= p
  uint32_t w = p >> 6;
  uint64_t x = bm[w] & (~0ull >> (63 - (p & 63)));
  for (;;) {
    if (x) return (w << 6) + 63 - __clzll((long long)x);
    if (w-- == 0) return NIL;
    x = bm[w];
  }
}
// The level bitmap of a book: threads [t0, t0 + step) of the caller.
TC_FN void build_bitmap(const MarketState* m, uint64_t* bm, uint32_t t, uint32_t step) {
  for (uint32_t w = t; w < BM_WORDS; w += step) {
    uint32_t side = w / (TICKS / 64), b0 = (w % (TICKS / 64)) * 64;
    uint64_t x = 0;
    for (uint32_t b = 0; b < 64; ++b) x |= uint64_t(m->levels[side][b0 + b].head != NIL) << b;
    bm[w] = x;
  }
}
// The index of a book (ih_step's reload: parallel inserts by 32-bit CAS on the u16 pairs).
// Phase 1 (clear): threads clear the table; phase 2 (insert) after the caller's barrier:
// every level's FIFO is walked by one thread and its live slots inserted.
#if TC_WIDE_BOOK
// Wide book: one 32-bit entry a bucket, inserted by its own CAS (the same first free bucket from home).
TC_FN void index_clear(IndexScratch* ws, uint32_t t, uint32_t step) {
  for (uint32_t i = t; i < HSIZE; i += step) ws->table[i] = 0;
}
TC_FN void index_insert_position(IndexScratch* ws, uint32_t slot, uint64_t position) {
  for (uint32_t h = slot_home(position);; h = (h + 1) & (HSIZE - 1))
    if (atomicCAS(&ws->table[h], 0u, slot + 1) == 0u) return;
}
#else
TC_FN void index_clear(IndexScratch* ws, uint32_t t, uint32_t step) {
  uint32_t* tw = reinterpret_cast<uint32_t*>(ws->table);
  for (uint32_t i = t; i < HSIZE / 2; i += step) tw[i] = 0;
}
TC_FN void index_insert_position(IndexScratch* ws, uint32_t slot, uint64_t position) {
  uint32_t* tw = reinterpret_cast<uint32_t*>(ws->table);
  for (uint32_t h = slot_home(position);;) {
    uint32_t* w = &tw[h >> 1];
    const uint32_t sh = (h & 1) * 16, old = *reinterpret_cast<volatile uint32_t*>(w);
    if ((old >> sh) & 0xffff) { h = (h + 1) & (HSIZE - 1); continue; }
    if (atomicCAS(w, old, old | ((slot + 1) << sh)) == old) return;
  }
}
#endif
template<bool Insert = true>
TC_FN void index_insert_levels(const MarketState* m, IndexScratch* ws, uint32_t t, uint32_t step) {
  for (uint32_t l = t; l < 2 * TICKS; l += step) {
    const uint32_t side = l / TICKS, price = l % TICKS;
    for (uint32_t s = m->levels[side][price].head; s != NIL; s = m->orders[s].next) {
      ws->where[s] = uint16_t(side << 10 | price);
      if constexpr (Insert) index_insert_position(ws, s, m->orders[s].position);
    }
  }
}

#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
// P4.8 (TC_INDEX_PAR): the same index of the window's opening
// book from the book check's map (parallel/book_check.cuh: end[s] = DONE | the last slot of s's list,
// owner[last] = the list: L < 2 * TICKS the level side * TICKS + price, 2 * TICKS the free list), one
// slot a thread, no list walked. The same (position -> slot) entries and the same `where` of every live
// slot as index_insert_levels; only the probe order of the table may differ, and no lookup or
// backward-shift removal depends on it. Valid only for the book the map was made of, unchanged.
static_assert(TICKS == 1024, "a level number side * TICKS + price is where's side << 10 | price");
template<bool Insert = true>
TC_FN void index_insert_slots(const MarketState* m, IndexScratch* ws, const BookJump* map_end, const uint32_t* map_owner,
                              uint32_t t, uint32_t step) {
  static_assert((ORDERS & (ORDERS - 1u)) == 0);
  for (uint32_t s = t; s < ORDERS; s += step) {
    const uint32_t L = map_owner[map_end[s] & (ORDERS - 1u)];
    if (L >= 2 * TICKS) {
      if constexpr (!Insert) ws->where[s] = UINT16_MAX;
      continue;
    }
#ifdef TC_INDEX_PAR_BREAK_WHERE
    ws->where[s] = uint16_t(L ^ 1);  // Broken build (K5): every opening order's level one price off
#else
    ws->where[s] = uint16_t(L);
#endif
    if constexpr (Insert) index_insert_position(ws, s, m->orders[s].position);
  }
}
#endif

#if !TC_COLLATERAL
// One projection of tc::project_balance, out of line, no local arrays.
static __device__ __noinline__ bool walk_project(const Balance* acc, BalancePreflight* p, uint32_t a, int64_t lots,
                                                 int64_t cash, uint32_t& touched) {
  if (!p->marked[a]) {
    p->marked[a] = 1;
    p->touched[touched++] = a;
    p->projected[a] = acc[a];
  }
  Balance b = p->projected[a];
  int64_t nl, nc;
  if (!checked_add(b.net_lots, lots, nl) || !checked_add(b.cash_ticks, cash, nc)) return false;
  p->projected[a] = {nl, nc};
  return true;
}
// tc::preflight_limit with the book from `m`, the balances from `acc`, the opposite best
// from the walker's register, the scratch in the market's global image.
static __device__ __noinline__ bool walk_preflight(const MarketState* m, const Balance* acc, BalancePreflight* p,
                                                   uint32_t side, uint32_t limit, uint32_t qty, uint32_t account,
                                                   uint32_t best) {
  uint32_t opp = side ^ 1, remaining = qty, touched = 0;
  uint32_t price = best;
  bool good = true;
  while (remaining && price != NIL && (side == BID ? price <= limit : price >= limit)) {
    for (uint32_t slot = m->levels[opp][price].head; slot != NIL && remaining; slot = m->orders[slot].next) {
      const auto& order = m->orders[slot];
      uint32_t take = remaining < order.remaining ? remaining : order.remaining;
      if (order.account != account) {
        int64_t lots = side == BID ? int64_t(take) : -int64_t(take);
        int64_t cash = lots * int64_t(price);
        good = walk_project(acc, p, account, lots, -cash, touched) && walk_project(acc, p, order.account, -lots, cash, touched);
        if (!good) break;
      }
      remaining -= take;
    }
    if (!good) break;
    price = opp == ASK ? (price + 1 == TICKS ? NIL : price + 1) : (price == 0 ? NIL : price - 1);
  }
  for (uint32_t i = 0; i < touched; ++i) p->marked[p->touched[i]] = 0;
  return good;
}
#else
// tc::co_admits with the book from `m`, the balances from `acc`, the sums from the global
// image `home`, the opposite best and the live count from the walker's registers.
template<bool Compact, bool Packed = false>
static __device__ __noinline__ uint8_t walk_co_admits(const MarketState* m, const Balance* acc, const MarketState* home,
                                                      uint32_t side, uint32_t limit, uint32_t qty, uint32_t account,
                                                      const uint64_t* opposite_levels, uint32_t best, uint32_t live,
                                                      const SlotLink* links, const SlotLink* heads,
                                                      const IndexScratch* index = nullptr) {
  uint32_t opp = side ^ 1, remaining = qty, freed = 0;
  uint32_t price = best;
  static_assert(uint64_t(UINT32_MAX) * CO_TOP * CO_K <= INT64_MAX, "one order's notional fits i64");
  int64_t lots = 0, cost = 0;
  int64_t self_lots = 0, self_cost = 0;
  while (remaining && price != NIL && (side == BID ? price <= limit : price >= limit)) {
    for (uint32_t slot = level_head<Compact>(*m, heads, opp, price); slot != NIL && remaining;
         slot = slot_next<Compact>(*m, links, slot)) {
      const auto o = read_maker<Packed>(*m, index, slot);
      uint32_t take = remaining < o.remaining ? remaining : o.remaining;
      if (o.account == account) {
        self_lots += take;
        self_cost += (int64_t)take * price;
      } else {
        lots += take;
        cost += int64_t(take) * price;
      }
      if (take == o.remaining) freed++;
      remaining -= take;
    }
    if (!remaining) break;
    // The walk maintains this bitmap on every rest, cancel and completed fill.
    price = opp == ASK ? (price + 1 == TICKS ? NIL : up_from(opposite_levels, price + 1))
                       : (price == 0 ? NIL : down_from(opposite_levels, price - 1));
  }
  CoAgg g = home->agg[account];
  if (opp == BID) { g.bid_lots -= self_lots; g.bid_cost -= self_cost; }
  else { g.ask_lots -= self_lots; g.ask_cost -= self_cost; }
  if (remaining && live - freed < ORDERS) co_agg_add(g, side, remaining, limit);
  const Balance& a = acc[account];
  int64_t n, c;
  if (!checked_add(a.net_lots, side == BID ? lots : -lots, n) ||
      !checked_add(a.collateral, (side == BID ? -cost : cost) * market_k(*home), c)) return ARITHMETIC_OVERFLOW;
  return co_free_at(market_k(*home), n, c, g) >= 0 ? OK : COLLATERAL_SHORT;
}
#endif

#ifndef TC_PACKED_ENDPOINT_ROOM_BITS
#define TC_PACKED_ENDPOINT_ROOM_BITS 40
#endif
constexpr uint32_t ENDPOINT_ROOM_BITS = TC_PACKED_ENDPOINT_ROOM_BITS;
static_assert(ENDPOINT_ROOM_BITS >= 31 && ENDPOINT_ROOM_BITS <= 62,
              "the opposite quantity fits in u32 and the endpoint stays nonnegative");
constexpr int64_t ENDPOINT_ROOM_MASK = (int64_t(1) << ENDPOINT_ROOM_BITS) - 1;
constexpr int64_t ENDPOINT_UPPER_MAX = INT64_MAX >> ENDPOINT_ROOM_BITS;

#if TC_CO_MARGIN_BOUND || TC_RANGES
TC_FN uint8_t co_margin_sides(const MarketState& market, uint32_t a, uint64_t bids, uint64_t asks,
                              __int128 lots, __int128 cash) {
  const auto& balance = market.accounts[a];
  const auto& g = market.agg[a];
  const __int128 n = balance.net_lots, cl = balance.collateral;
  const __int128 low = cl - (__int128)market_k(market) * g.bid_cost;
  const __int128 high = cl + (__int128)market_k(market) * (CO_TOP * (n - g.ask_lots) + g.ask_cost);
  const bool unsafe = g.bid_lots < 0 || g.ask_lots < 0 || g.bid_cost < 0 || g.ask_cost < 0 ||
      g.bid_cost > (__int128)CO_TOP * g.bid_lots || g.ask_cost > (__int128)CO_TOP * g.ask_lots ||
      n - lots < INT64_MIN || n + lots > INT64_MAX || cl - cash < INT64_MIN || cl + cash > INT64_MAX;
  const bool bid = !unsafe && low >= (__int128)market_k(market) * bids;
  const bool ask = !unsafe && high >= (__int128)market_k(market) * asks;
  return uint8_t(bid) | (uint8_t(ask) << 1);
}
#endif

struct EndpointBalance {
  int64_t room[2];
};

#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
TC_FN unsigned co_prepare_endpoint(const MarketState& m, uint32_t a, __int128 submitted,
                                   __int128 cash, EndpointBalance& out) {
  const auto& b = m.accounts[a];
  const auto& g = m.agg[a];
  const __int128 net = b.net_lots, collateral = b.collateral;
  const __int128 low = collateral - __int128(market_k(m)) * g.bid_cost;
  const __int128 high = collateral + __int128(market_k(m)) * (CO_TOP * (net - g.ask_lots) + g.ask_cost);
  const __int128 room = (2 * submitted + g.bid_lots + g.ask_lots) * CO_TOP;
  if (g.bid_lots < 0 || g.ask_lots < 0 || g.bid_cost < 0 || g.ask_cost < 0 ||
      g.bid_cost > __int128(CO_TOP) * g.bid_lots || g.ask_cost > __int128(CO_TOP) * g.ask_lots ||
#if TC_RELIST
      low < 0 || high < 0 || low / market_k(m) + room > INT64_MAX || high / market_k(m) + room > INT64_MAX ||
#else
      low < 0 || high < 0 || low / CO_K + room > INT64_MAX || high / CO_K + room > INT64_MAX ||
#endif
      net - submitted < INT64_MIN || net + submitted > INT64_MAX ||
      collateral - cash < INT64_MIN || collateral + cash > INT64_MAX) return 1;
  out = {{int64_t(low / market_k(m)), int64_t(high / market_k(m))}};
#if TC_PACKED_ENDPOINT_UPPER
  // A packed high field conservatively ignores removals.
  if (low / market_k(m) + room > ENDPOINT_ROOM_MASK || high / market_k(m) + room > ENDPOINT_ROOM_MASK ||
      g.ask_lots + submitted > ENDPOINT_UPPER_MAX || g.bid_lots + submitted > ENDPOINT_UPPER_MAX) return 2;
#endif
  return 0;
}

TC_FN uint32_t endpoint_price(uint32_t side, uint32_t price) {
  return side == BID ? price : uint32_t(CO_TOP) - price;
}

template<bool Compact, bool Packed = false, bool Upper = false>
static __device__ __noinline__ bool endpoint_admits(const MarketState& book, const EndpointBalance& balance,
    uint32_t side, uint32_t limit, uint32_t qty, uint32_t account, const uint64_t* opposite_levels,
    uint32_t best, uint32_t live, const SlotLink* links, const SlotLink* heads, const IndexScratch* index = nullptr) {
  const int64_t word = balance.room[side];
  const int64_t available = Upper ? (word & ENDPOINT_ROOM_MASK) : word;
  const int64_t unit = endpoint_price(side, limit);
  if (available >= unit * qty) return true;
  if constexpr (Upper) {
    // While the book has a spare slot, every non-self lot either crosses or
    // rests. Both cost at least the better of the limit and opposite best.
    const uint32_t self_upper = uint32_t(uint64_t(word) >> ENDPOINT_ROOM_BITS);
    const uint32_t min_unit = best == NIL ? uint32_t(unit) : min(uint32_t(unit), endpoint_price(side, best));
    if (live < ORDERS && qty > self_upper && int64_t(qty - self_upper) * min_unit > available) return false;
  }
  uint32_t remaining = qty, freed = 0;
  int64_t debit = 0;
  const uint32_t opp = side ^ 1;
  for (uint32_t price = best; remaining && price != NIL && (side == BID ? price <= limit : price >= limit);) {
    for (uint32_t slot = level_head<Compact>(book, heads, opp, price); slot != NIL && remaining;) {
      const auto maker = read_maker<Packed>(book, index, slot);
      const uint32_t take = min(remaining, maker.remaining);
      if (maker.account != account) debit += int64_t(take) * endpoint_price(side, price);
      if (debit > available) return false;
      freed += take == maker.remaining;
      remaining -= take;
      slot = slot_next<Compact>(book, links, slot);
    }
    if (!remaining) break;
    if (opp == ASK) price = price + 1 < TICKS ? up_from(opposite_levels, price + 1) : NIL;
    else price = price ? down_from(opposite_levels, price - 1) : NIL;
  }
  return debit + (live - freed < ORDERS ? unit * remaining : 0) <= available;
}
#endif

// One window event on the serial lane (bp_walk's Walker::one on the runtime's layout).
// m: the book (levels, orders; its header fields are not read: the walker keeps best
// prices, free head and live count in registers); acc: the balances; home: the market in
// global memory (preflight scratch, collateral sums and totals); ws: the cancel index, or
// null (a cancel then scans its level, as tc::do_cancel does).
struct PendingOrder {
  uint32_t qty = 0, row = 0, account = 0, level = 0;
};

struct Walker {
  static constexpr uint16_t ABSENT_LEVEL = UINT16_MAX;
  static constexpr uint32_t PENDING_SLOT = 1u << 31;
  MarketState* m;
  Balance* acc;
  MarketState* home;
  IndexScratch* ws;
  uint64_t *bmb, *bma;
  bool unsafe;
  FillRecord* fills;
  uint32_t* fill_start;
  Outcome* out;
  const uint64_t* positions;
  uint32_t best_bid, best_ask, free_head, live, k;
#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
  bool margin_certified = false;
  const uint8_t* margin_accounts = nullptr;
#endif
  SlotLink* rest_slots = nullptr;  // each event's enqueued slot + 1 in a complete serial window
  uint32_t* cancel_refs = nullptr;  // cancel rows are immutable; packed streamed rests own their limit rows
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
  EndpointBalance* endpoints = nullptr;
  const uint32_t* funded = nullptr;

  TC_FN bool funded_side(uint32_t account, uint32_t side) const {
    constexpr uint32_t words = (ACCOUNTS + 31) / 32;
    return (funded[side * words + (account >> 5)] >> (account & 31)) & 1;
  }
#endif
  SlotLink* links = nullptr;
  SlotLink* heads = nullptr;
  SlotLink* tails = nullptr;
#if TC_PACKED_OCCUPANCY_SUMMARY
  static_assert(TICKS <= 2048 && TICKS % 64 == 0);
  // Bit w is set iff bitmap word w has a live price. The serial owner is
  // the only writer of either level of the index during this walk.
  uint32_t bid_words = 0, ask_words = 0;

  TC_FN void init_level_words() {
    for (uint32_t w = 0; w < TICKS / 64; ++w) {
      bid_words |= uint32_t(bmb[w] != 0) << w;
      ask_words |= uint32_t(bma[w] != 0) << w;
    }
  }

  TC_FN void open_level(uint32_t side, uint32_t price, uint64_t* bitmap) {
    const uint32_t w = price >> 6;
    bitmap[w] |= 1ull << (price & 63);
    (side == ASK ? ask_words : bid_words) |= 1u << w;
  }

  TC_FN uint32_t close_level(uint32_t side, uint32_t price, uint32_t best, uint64_t* bitmap) {
    uint32_t w = price >> 6;
    uint64_t word = bitmap[w] & ~(1ull << (price & 63));
    bitmap[w] = word;
    uint32_t& words = side == ASK ? ask_words : bid_words;
    if (!word) words &= ~(1u << w);
    if (best != price) return best;
    if (!word) {
      if (!words) return NIL;
      w = side == ASK ? uint32_t(__ffs(words) - 1) : 31u - __clz(words);
      word = bitmap[w];
    }
    return (w << 6) + (side == ASK ? uint32_t(__ffsll(word) - 1) : 63u - __clzll(word));
  }
#endif

  template<bool Compact> TC_FN uint32_t next(uint32_t slot) const {
    return slot_next<Compact>(*m, links, slot);
  }
  template<bool Compact> TC_FN uint32_t prev(uint32_t slot) const {
    if constexpr (Compact) return unpack_link(links[ORDERS + slot]);
    else return m->orders[slot].prev;
  }
  template<bool Compact> TC_FN void link_next(uint32_t slot, uint32_t to) {
    if constexpr (Compact) links[slot] = pack_link(to);
    else m->orders[slot].next = to;
  }
  template<bool Compact> TC_FN void link_prev(uint32_t slot, uint32_t to) {
    if constexpr (Compact) links[ORDERS + slot] = pack_link(to);
    else m->orders[slot].prev = to;
  }

  template<bool Compact> TC_FN uint32_t tail(uint32_t side, uint32_t price) const {
    if constexpr (Compact) return unpack_link(tails[side * TICKS + price]);
    else return m->levels[side][price].tail;
  }
  template<bool Compact> TC_FN void set_head(uint32_t side, uint32_t price, uint32_t slot) {
    if constexpr (Compact) heads[side * TICKS + price] = pack_link(slot);
    else m->levels[side][price].head = slot;
  }
  template<bool Compact> TC_FN void set_tail(uint32_t side, uint32_t price, uint32_t slot) {
    if constexpr (Compact) tails[side * TICKS + price] = pack_link(slot);
    else m->levels[side][price].tail = slot;
  }

#if TC_PACKED_PENDING_REPLACE
  // The private base retains its free head. Installing the buffered order would
  // pop exactly this slot. Its side/price is strictly better than the base best.
  static constexpr uint32_t NEXT_CROSSES = 4u;

  TC_FN bool better_than_base(uint32_t side, uint32_t price) const {
    return side == BID ? best_bid == NIL || price > best_bid : best_ask == NIL || price < best_ask;
  }
  TC_FN void remember_pending(PendingOrder& pending, uint32_t i, uint32_t side, uint32_t price, uint32_t account, uint32_t qty) {
    pending.qty = qty;
    pending.row = i;
    pending.account = account;
    pending.level = side * TICKS + price;
    // All virtual incarnations occupy the same physical slot, with no predecessor.
    cancel_refs[i] = pack_link(free_head);
  }
  TC_FN void flush_pending(PendingOrder& pending) {
    if (!pending.qty) return;
    const uint32_t side = pending.level / TICKS, price = pending.level % TICKS;
    const uint32_t slot = free_head;
    free_head = next<true>(slot);
    auto& order = m->orders[slot];
    order.position = positions[pending.row];
    order.account = pending.account;
    order.remaining = pending.qty;
    link_next<true>(slot, NIL);
    link_prev<false>(slot, NIL);
    set_head<true>(side, price, slot);
    set_tail<true>(side, price, slot);
    set_maker(*ws, slot, ORDERS + pending.row + 1, pending.account, pending.qty);
    open_level(side, price, side == BID ? bmb : bma);
    (side == BID ? best_bid : best_ask) = price;
    ++live;
    pending.qty = 0;
  }
  // On a miss the caller installs the preceding birth before the canonical
  // ordered row sees any state. All guards precede economic and output writes.
  TC_FN bool replace_pending(PendingOrder& pending, uint32_t i, uint32_t op, uint32_t side, uint32_t price,
                             uint32_t account, uint32_t qty, uint8_t reason, uint32_t funding, uint4* result) {
    const uint32_t maker_side = pending.level / TICKS, maker_price = pending.level % TICKS;
    if (reason != OK || op != OP_LIMIT || side == maker_side || qty <= pending.qty) return false;
    if (side == BID ? price < maker_price || (best_ask != NIL && price >= best_ask)
                    : price > maker_price || (best_bid != NIL && price <= best_bid)) return false;
    if (!better_than_base(side, price)) return false;
    const uint32_t hit = pending.qty, rest = qty - hit;
    const int64_t maker_value = int64_t(hit) * endpoint_price(side, maker_price);
    const int64_t debit = int64_t(rest) * endpoint_price(side, price)
                        + (account == pending.account ? 0 : maker_value);
    if (!(funding & (1u << side)) && endpoints[account].room[side] < debit) return false;

    if (!(funding & (1u << side))) endpoints[account].room[side] -= debit;
    if (!(funding & (1u << maker_side)))
      endpoints[account].room[maker_side] += int64_t(hit) * endpoint_price(maker_side, maker_price);
    if (account != pending.account && !funded_side(pending.account, side))
      endpoints[pending.account].room[side] += maker_value;

    const uint32_t first_fill = k++;
    auto* packed = reinterpret_cast<uint64_t*>(&fills[first_fill]);
    packed[0] = (uint64_t(ORDERS + pending.row) << 32) | hit;
    const uint64_t notional = uint64_t(hit) * maker_price;
    result[0] = make_uint4(first_fill, STATUS_ACCEPTED, 1, hit);
    result[1] = make_uint4(rest, uint32_t(notional), uint32_t(notional >> 32), 0);
    remember_pending(pending, i, side, price, account, rest);
    return true;
  }
#endif

  TC_FN bool post_inline(uint32_t account) const {
#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
    if (endpoints) return false;
#endif
    return !margin_accounts || margin_accounts[account] != 3;
#else
    (void)account;
    return true;
#endif
  }
  TC_FN uint32_t window_slot(uint64_t target, uint32_t before) const {
    const uint64_t offset = target - positions[0];
    if (offset < before && positions[offset] == target)
      return rest_slots[offset] ? rest_slots[offset] - 1 : NIL;
    uint32_t lo = 0, hi = before;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      if (positions[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo < before && positions[lo] == target && rest_slots[lo] ? rest_slots[lo] - 1 : NIL;
  }

  TC_FN uint32_t resolved_slot(uint32_t ref) const {
    if (ref == NIL) return NIL;
    if (ref & PENDING_SLOT) return unpack_link(rest_slots[ref & ~PENDING_SLOT]);
    return ref;
  }

  __device__ __forceinline__ void index_remove(uint32_t slot, uint64_t position) {
    uint32_t h = slot_home(position);
    while (ws->table[h] != slot + 1) h = (h + 1) & (HSIZE - 1);
    index_remove_at(h);
  }
  __device__ __forceinline__ void index_remove_at(uint32_t h) {  // backward-shift deletion
    for (uint32_t j = (h + 1) & (HSIZE - 1);; j = (j + 1) & (HSIZE - 1)) {
      uint32_t e = ws->table[j];
      if (!e) break;
      uint32_t eh = slot_home(m->orders[e - 1].position);
      bool stays = h <= j ? (eh > h && eh <= j) : (eh > h || eh <= j);
      if (!stays) { ws->table[h] = SlotLink(e); h = j; }
    }
    ws->table[h] = 0;
  }
  // amount: a deposit's or withdraw's reserved[0] (ops 8, 9; collateral only), else unused.
  template<bool Compact, bool Packed = false, bool Streamed = false, bool Pending = false, bool Upper = false, class Effects = void>
  __device__ __forceinline__ void one(uint32_t i, uint64_t position, uint32_t op, uint32_t side, uint32_t account,
                                      uint32_t limit, uint32_t qty, uint64_t target, uint64_t amount, uint8_t reason,
                                      uint4* result = nullptr, uint32_t funding = 0, PendingOrder* pending = nullptr, Effects* effects = nullptr) {
    constexpr bool hybrid = !std::is_void_v<Effects>;
#ifdef TC_ENGINE_BREAK_POSITION
    // Broken build (record, prediction E1): the test program's rule, first + i.
    position = positions[0] + i;
#endif
    const uint32_t first_fill = k;
    if constexpr (!Streamed) fill_start[i] = first_fill;
    uint32_t nf = 0, filled = 0, rested = 0;
    uint64_t notional = 0;
    uint8_t why = OK;
    (void)amount;
    (void)funding;
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
    if constexpr (!(Packed && Streamed)) {
      if (endpoints && reason==OK && margin_accounts) {
        funding=margin_accounts[account];
        if constexpr (hybrid) if (effects->uncert_id[account]) funding=3;
      }
    }
    const bool check_side = endpoints && !(funding & (1u << (side & 1u)));
#endif
    if (reason == OK && op == OP_LIMIT) {
      uint32_t opp = side ^ 1;
      uint32_t best = opp == ASK ? best_ask : best_bid;
      uint64_t* obm = opp == ASK ? bma : bmb;
#if TC_COLLATERAL
#ifndef TC_ENGINE_BREAK_CO_UNCHECKED
      if constexpr (hybrid) {
        if (effects->uncert_id[account])
          reason=rg_uncert_admit(*this,*effects,i,best,obm,std::integral_constant<bool,Compact>{});
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
        else if (check_side && !endpoint_admits<Compact>(*m,endpoints[account],side,limit,qty,account,obm,best,live,links,heads))
          reason=COLLATERAL_SHORT;
#endif
      } else
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
      if (endpoints) {
        if (check_side &&
            !endpoint_admits<Compact, Packed, Upper>(*m, endpoints[account], side, limit, qty, account, obm, best, live, links, heads, ws))
          reason = COLLATERAL_SHORT;
      } else
#endif
#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
      if (!margin_certified && (!margin_accounts || margin_accounts[account] != 3))
#endif
      reason = walk_co_admits<Compact, Packed>(m, acc, home, side, limit, qty, account, obm, best, live, links, heads, ws);
#endif
#else
      if (unsafe && !walk_preflight(m, acc, &home->preflight, side, limit, qty, account, best)) reason = ARITHMETIC_OVERFLOW;
#endif
      if (reason == OK) {
        uint32_t remaining = qty;
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
        int64_t self_credit = 0;
#endif
        Balance* taker = &acc[account];
        const bool inline_taker = !hybrid && !(Packed && Streamed) && post_inline(account);
        while (remaining && best != NIL && (side == BID ? best <= limit : best >= limit)) {
          uint32_t slot = level_head<Compact>(*m, heads, opp, best);
          Order* mo = &m->orders[slot];
          const auto maker_row = read_maker<Packed>(*m, ws, slot);
          const uint32_t have = maker_row.remaining, maker_account = maker_row.account;
          const uint64_t maker_position = Packed ? 0 : mo->position;
          uint32_t take = remaining < have ? remaining : have;
          uint64_t* f = reinterpret_cast<uint64_t*>(&fills[k++]);
          if constexpr (Packed) {
            f[0] = (uint64_t(maker_row.origin - 1) << 32) | take;
          } else {
            f[0] = maker_position;
            f[1] = uint64_t(maker_account) | uint64_t(best) << 32;
            f[2] = take;
          }
          int64_t lots = side == BID ? (int64_t)take : -(int64_t)take;
#if TC_COLLATERAL
          int64_t cash = lots * (int64_t)best * market_k(*home);
          const bool inline_maker = !hybrid && !(Packed && Streamed) && post_inline(maker_account);
          if constexpr (hybrid) {
            if (effects->uncert_id[account] || effects->uncert_id[maker_account])
              rg_uncert_apply_fill(*effects,i,slot,maker_account,best,take);
          }
          if (inline_maker) co_agg_add(home->agg[maker_account], opp, -(int64_t)take, best);
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
          bool credit_maker = endpoints && (Packed && Streamed ? !funded_side(maker_account, side) :
              (!margin_accounts || !(margin_accounts[maker_account] & (1u << side))));
          if constexpr (hybrid) credit_maker &= !effects->uncert_id[maker_account];
          if (credit_maker) {
            const int64_t credit = int64_t(take) * endpoint_price(side, best);
            if (maker_account == account) self_credit += credit;
            else {
              // This existing write releases room and removes non-self maker lots.
              const int64_t upper_decrease = Upper ? (int64_t(take) << ENDPOINT_ROOM_BITS) : 0;
              endpoints[maker_account].room[side] += credit - upper_decrease;
            }
          }
#endif
#else
          int64_t cash = lots * (int64_t)best;
          const bool inline_maker = true;
#endif
          if (maker_account != account) {
            Balance* maker = &acc[maker_account];
            if (inline_taker) taker->net_lots += lots;
            if (inline_maker) maker->net_lots -= lots;
#if TC_COLLATERAL
            if (inline_taker) taker->collateral -= cash;
            if (inline_maker) maker->collateral += cash;
#else
            taker->cash_ticks -= cash;
            maker->cash_ticks += cash;
#endif
          }
          mo->remaining = have - take;
          remaining -= take;
          nf++;
          filled += take;
          notional += (uint64_t)take * best;
          if constexpr (Packed) {
            if (have != take) {
              set_maker(*ws, slot, maker_row.origin, maker_account, have - take);
            }
          }
          if (have == take) {
            if constexpr (Packed) ws->maker[slot] = 0;
            else if (ws) {
              if (rest_slots) ws->where[slot] = ABSENT_LEVEL;
              else index_remove(slot, maker_position);
            }
            // A verified list head has no predecessor. Packed mode keeps reverse links on the order.
            uint32_t nx = next<Compact>(slot), pv = Packed ? NIL : prev<Compact>(slot);
            if (pv != NIL) link_next<Compact>(pv, nx); else set_head<Compact>(opp, best, nx);
            if (nx != NIL) link_prev<Compact && !Packed>(nx, pv); else set_tail<Compact>(opp, best, pv);
            link_next<Compact>(slot, free_head);
            free_head = slot;
            live--;
            const bool emptied =
#if TC_PACKED_OCCUPANCY_SUMMARY
                Packed && Streamed ? nx == NIL :
#endif
                level_head<Compact>(*m, heads, opp, best) == NIL;
            if (emptied) {
#if TC_PACKED_OCCUPANCY_SUMMARY
              if constexpr (Packed && Streamed) best = close_level(opp, best, best, obm);
              else
#endif
              {
                obm[best >> 6] &= ~(1ull << (best & 63));
                best = opp == ASK ? up_from(obm, best) : down_from(obm, best);
              }
            }
          }
        }
        if (opp == ASK) best_ask = best; else best_bid = best;
        if (remaining) {
          if (free_head == NIL) {
            why = REMAINDER_DROPPED;
          }
#if TC_PACKED_PENDING_REPLACE
          else if (Pending && Packed && Streamed && endpoints && (funding & NEXT_CROSSES) && better_than_base(side, limit)) {
            remember_pending(*pending, i, side, limit, account, remaining);
            rested = remaining;
          }
#endif
          else {
            uint32_t slot = free_head;
            Order* o = &m->orders[slot];
            free_head = next<Compact>(slot);
            uint32_t old_tail = tail<Compact>(side, limit);
            o->position = position;
            o->account = account;
            o->remaining = remaining;
            link_next<Compact>(slot, NIL);
            link_prev<Compact && !Packed>(slot, old_tail);
            if (old_tail != NIL) link_next<Compact>(old_tail, slot); else set_head<Compact>(side, limit, slot);
            set_tail<Compact>(side, limit, slot);
            live++;
            rested = remaining;
#if TC_COLLATERAL
            if constexpr (hybrid) {
              effects->slot_range[slot]=effects->events[i].pad;
              effects->slot_reserve[slot]=effects->reserve[ORDERS+i];
              if (effects->uncert_id[account]) rg_uncert_rest(*effects,i,slot,remaining);
            }
            if (inline_taker) co_agg_add(home->agg[account], side, remaining, limit);
#endif
            if constexpr (Packed) {
              if constexpr (Streamed) {
                // A LIMIT's eager reference starts at NIL. Only the ordered lane
                // reads or writes this row, even while the staging warp is active.
                cancel_refs[i] = (uint32_t(pack_link(old_tail)) << 16) | pack_link(slot);
              } else rest_slots[i] = pack_link(slot);
              set_maker(*ws, slot, ORDERS + i + 1, account, remaining);
            } else if (ws) {
              if (rest_slots) rest_slots[i] = SlotLink(slot + 1);
              else {
                uint32_t h = slot_home(position);
                while (ws->table[h]) h = (h + 1) & (HSIZE - 1);
                ws->table[h] = SlotLink(slot + 1);
              }
              ws->where[slot] = uint16_t(side << 10 | limit);
            }
            uint64_t* sbm = side == ASK ? bma : bmb;
#if TC_PACKED_OCCUPANCY_SUMMARY
            if constexpr (Packed && Streamed) {
              if (old_tail == NIL) open_level(side, limit, sbm);
            } else
#endif
            sbm[limit >> 6] |= 1ull << (limit & 63);
            if (side == BID) {
              if (best_bid == NIL || limit > best_bid) best_bid = limit;
            } else {
              if (best_ask == NIL || limit < best_ask) best_ask = limit;
            }
          }
        }
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
        const bool post_opposite = endpoints && !(funding & (1u << opp));
        if (check_side || post_opposite) {
          const int64_t complement = int64_t(filled) * CO_TOP - int64_t(notional);
          if (check_side) {
            const int64_t debit = side == BID ? int64_t(notional) : complement;
            endpoints[account].room[side] += self_credit - debit - int64_t(rested) * endpoint_price(side, limit);
          }
          if (post_opposite) {
            const int64_t upper_increase = Upper ? (int64_t(rested) << ENDPOINT_ROOM_BITS) : 0;
            endpoints[account].room[opp] += upper_increase + (side == BID ? complement : int64_t(notional));
          }
        }
#endif
      }
    } else if (reason == OK && op == OP_CANCEL) {
      uint32_t slot = NIL, h = 0, predecessor = NIL;
      if constexpr (Packed) {
        // The eager reference already proves target position, side and price.
        // Its immutable origin must still own the physical slot at this event.
        const uint32_t ref = Streamed ? uint32_t(target) : cancel_refs[i];
        if constexpr (Streamed) {
          if (ref != NIL && (ref & PENDING_SLOT)) {
            const uint32_t rest = cancel_refs[ref & ~PENDING_SLOT];
            if (rest != NIL) {
              slot = unpack_link(uint16_t(rest));
              predecessor = unpack_link(uint16_t(rest >> 16));
            }
          } else {
            slot = ref;
            predecessor = unpack_link(uint16_t(target >> 32));
          }
        } else slot = resolved_slot(ref);
        if (slot != NIL) {
          const uint32_t origin = (ref & PENDING_SLOT) ? ORDERS + (ref & ~PENDING_SLOT) : ref;
          if ((ws->maker[slot] >> 18) != origin + 1) slot = NIL;
        }
      } else if (ws) {
        if (cancel_refs) {
          slot = resolved_slot(cancel_refs[i]);
        } else if (rest_slots && target >= positions[0]) {
          if (target < position) slot = window_slot(target, i);
        } else if (target) {
          // A retired opening slot leaves its bucket occupied. Other
          // opening orders can still probe past it.
          for (h = slot_home(target);; h = (h + 1) & (HSIZE - 1)) {
            uint32_t e = ws->table[h];
            if (!e) break;
            if (m->orders[e - 1].position == target) { slot = e - 1; break; }
          }
        }
        if (slot != NIL && (ws->where[slot] != (side << 10 | limit) || m->orders[slot].position != target)) slot = NIL;
      } else {  // tc::do_cancel's search
        slot = level_head<Compact>(*m, heads, side, limit);
        while (slot != NIL && m->orders[slot].position != target) slot = next<Compact>(slot);
      }
      if (slot == NIL) {
        reason = NOT_FOUND;
      } else if (read_maker<Packed>(*m, ws, slot).account != account) {
        reason = NOT_OWNER;
      } else {
        rested = read_maker<Packed>(*m, ws, slot).remaining;
        if constexpr (Packed) ws->maker[slot] = 0;
        else if (ws) {
          if (rest_slots) ws->where[slot] = ABSENT_LEVEL;
          else index_remove_at(h);
        }
#if TC_COLLATERAL
        if constexpr (hybrid)
          if (effects->uncert_id[account]) rg_uncert_cancel(*effects,i,slot,rested);
        if (!hybrid && !(Packed && Streamed) && post_inline(account)) co_agg_add(home->agg[account], side, -(int64_t)rested, limit);
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
        if (check_side) endpoints[account].room[side] += int64_t(rested) * endpoint_price(side, limit);
#endif
#endif
        const uint32_t nx = next<Compact>(slot);
        uint32_t pv;
        if constexpr (Packed && Streamed) {
          // A live non-head has one incoming forward link in the checked
          // book. A recycled predecessor slot is safe if that edge still exists.
          if (level_head<Compact>(*m, heads, side, limit) == slot) pv = NIL;
          else if (predecessor < ORDERS && next<Compact>(predecessor) == slot) pv = predecessor;
          else pv = prev<false>(slot);
        } else pv = prev<Compact && !Packed>(slot);
        if (pv != NIL) link_next<Compact>(pv, nx); else set_head<Compact>(side, limit, nx);
        if (nx != NIL) link_prev<Compact && !Packed>(nx, pv); else set_tail<Compact>(side, limit, pv);
        link_next<Compact>(slot, free_head);
        free_head = slot;
        live--;
        if (level_head<Compact>(*m, heads, side, limit) == NIL) {
          uint64_t* sbm = side == ASK ? bma : bmb;
#if TC_PACKED_OCCUPANCY_SUMMARY
          if constexpr (Packed && Streamed) {
            uint32_t& best = side == ASK ? best_ask : best_bid;
            best = close_level(side, limit, best, sbm);
          } else
#endif
          {
            sbm[limit >> 6] &= ~(1ull << (limit & 63));
            if (side == ASK) { if (best_ask != NIL && !(bma[best_ask >> 6] >> (best_ask & 63) & 1)) best_ask = up_from(bma, best_ask); }
            else { if (best_bid != NIL && !(bmb[best_bid >> 6] >> (best_bid & 63) & 1)) best_bid = down_from(bmb, best_bid); }
          }
        }
      }
    }
#if TC_COLLATERAL
    else if (reason == OK) {  // ops 8 and 9: tc::do_cash
      Balance* a = &acc[account];
      if (op == OP_DEPOSIT) {
        if (!TC_TEST_FAUCET || !home->test_faucet) reason = UNKNOWN_OP;  // tc.cuh TC_TEST_FAUCET
        else {
          uint64_t credit = amount > a->received ? amount - a->received : 0;
          if ((unsigned __int128)home->total_collateral + credit > CO_TOTAL_MAX) reason = COLLATERAL_SHORT;
          else {
            if (amount > a->received) a->received = amount;
            a->collateral += (int64_t)credit;
            home->total_collateral += credit;
            notional = credit;
          }
        }
      }
#if TC_ORACLE_CASH
      else if (op == OP_ORACLE_IN) {  // tc.cuh do_cash: into the oracle (docs/oracle.md)
        if (amount == 0) reason = BAD_QTY;
#if TC_CREDIT
        else if (home->credit_owner == account) reason = CREDIT_OWNER;
#endif
        else if ((__int128)amount > co_free_at(market_k(*home), a->net_lots, a->collateral, home->agg[account]) ||
                 home->oracle_in + amount < home->oracle_in) reason = COLLATERAL_SHORT;
        else {
          a->collateral -= (int64_t)amount;
          home->total_collateral -= amount;
          home->oracle_in += amount;
          notional = amount;
        }
      }
#endif
      else if (op == OP_WITHDRAW) {
#if TC_CREDIT
        // tc.cuh do_cash with the credit rules (credit_withdraw): the credit owner's bound while it borrows, the debit
        // after a short settlement. The row pays `debit`, the bridge releases `amount`; x in fills (low 32 bits, `nf`:
        // no fill record, k does not move) and filled (high 32 bits), section 2.6.
        uint64_t debit = amount, x = 0;
        if (amount == 0) reason = BAD_QTY;
        else if ((reason = credit_withdraw(home, account, co_free_at(market_k(*home), a->net_lots, a->collateral, home->agg[account]),
                                           amount, debit, x)) == OK) {
          a->collateral -= (int64_t)debit;
          a->sent += amount;
          home->total_collateral -= debit;
          notional = amount;
          nf = uint32_t(x);
          filled = uint32_t(x >> 32);
        }
#else
        if (amount == 0) reason = BAD_QTY;
        else if ((__int128)amount > co_free_at(market_k(*home), a->net_lots, a->collateral, home->agg[account])) reason = COLLATERAL_SHORT;
        else {
          a->collateral -= (int64_t)amount;
          a->sent += amount;
          home->total_collateral -= amount;
          notional = amount;
        }
#endif
      }
      else reason = UNKNOWN_OP;
    }
#endif
    uint32_t status = STATUS_ACCEPTED;
    if (reason != OK) { status = STATUS_REJECTED; why = reason; }
    const uint32_t verdict = status | uint32_t(why) << 8;
    if constexpr (Streamed) {
      result[0] = make_uint4(first_fill, verdict, nf, filled);
      result[1] = make_uint4(rested, uint32_t(notional), uint32_t(notional >> 32), 0);
    } else {
      // Outcome is only 8-byte aligned.
      auto* o8 = reinterpret_cast<unsigned long long*>(&out[i]);
      o8[0] = position;
      o8[1] = uint64_t(verdict) | uint64_t(nf) << 32;
      o8[2] = uint64_t(filled) | uint64_t(rested) << 32;
      o8[3] = notional;
      o8[4] = o8[5] = o8[6] = o8[7] = 0;
    }
  }
};

// ---- The staging ring (bp_walk's): a second warp copies the coming events into shared
// memory ahead of the walking thread. Entry: {position low, position high, account, price},
// {qty, target or amount low, high, op | side << 8 | reason << 16}. Loads are __ldcg
// (L2), not __ldg: the runtime writes the window's trades in the same launch (mismatch M9).
struct Ring {
  uint4* e;
  uint32_t* produced;
  uint32_t* consumed;
  using Credit = cuda::atomic_ref<uint32_t, cuda::thread_scope_block>;
};
TC_FN void load_event(const TxVector* tx, uint64_t position, uint4& a, uint4& b, uint8_t reason) {
  // 8-byte loads: TxVector is 8-byte aligned and the runtime's trade arrays (PrefixWork,
  // ReplayWork) are not 16-byte aligned (measured: CUDA error 716 with uint4 loads, record 6.5).
  const unsigned long long* t8 = reinterpret_cast<const unsigned long long*>(tx);
  unsigned long long w0 = __ldcg(&t8[0]), w1 = __ldcg(&t8[1]), w2 = __ldcg(&t8[2]), w4 = __ldcg(&t8[4]),
                     w5 = __ldcg(&t8[5]);  // bytes 0..23, target (32..39), reserved[0] (40..47)
  a = make_uint4(uint32_t(position), uint32_t(position >> 32), uint32_t(w1), uint32_t(w1 >> 32));
  const uint32_t operation = uint32_t(w0 >> 8) & 0xffff;
  uint32_t op = operation & 0xff;
  // a cash op (8, 9) carries its amount in reserved[0] and zero in target (validated)
  unsigned long long t = op > OP_CANCEL ? w5 : w4;
  b = make_uint4(uint32_t(w2), uint32_t(t), uint32_t(t >> 32), operation | uint32_t(reason) << 16);
}
// The input warp also consumes the output left in each ring slot. A
// slab's completion credit covers both the serial reads and writes.
TC_FN void drain_outcomes(Ring ring, Outcome* outcomes, uint32_t* fill_start, const uint64_t* positions,
                          uint32_t i0, uint32_t base, uint32_t count, uint32_t lane) {
  if (!lane)
    while (Ring::Credit(*ring.consumed).load(cuda::memory_order_acquire) < min(base + 32, count)) {}
  __syncwarp();
  const uint32_t i = base + lane;
  if (i < count) {
    const auto* result = &ring.e[2 * (i % RING)];
    const uint4 first = result[0], second = result[1];
    const uint32_t row = i0 + i;
    fill_start[row] = first.x;
    auto* out = reinterpret_cast<unsigned long long*>(&outcomes[row]);
#ifdef TC_ENGINE_BREAK_POSITION
    out[0] = positions[0] + row;
#else
    out[0] = positions[row];
#endif
    out[1] = uint64_t(first.y) | uint64_t(first.z) << 32;
    out[2] = uint64_t(first.w) | uint64_t(second.x) << 32;
    out[3] = uint64_t(second.y) | uint64_t(second.z) << 32;
    out[4] = out[5] = out[6] = out[7] = 0;
  }
  __syncwarp();
}

template<bool Streamed = false, bool Pending = false>
static __device__ __noinline__ void stage_events(Ring r, const TxVector* ev, const uint8_t* reasons,
                                                 const uint64_t* positions, uint32_t i0, uint32_t count,
                                                 Outcome* outcomes = nullptr, uint32_t* fill_start = nullptr,
                                                 const uint32_t* cancel_refs = nullptr,
                                                 const OpeningMaker* opening = nullptr,
                                                 const uint8_t* margin_accounts = nullptr) {
  uint32_t lane = threadIdx.x & 31;
  uint32_t c = 0;
  for (; c < count; c += 32) {
    if constexpr (Streamed) {
      if (c >= RING) drain_outcomes(r, outcomes, fill_start, positions, i0, c - RING, count, lane);
    } else {
      if (!lane)
        while (c + 32 > Ring::Credit(*r.consumed).load(cuda::memory_order_acquire) + RING) {}
      __syncwarp();
    }
    uint32_t i = c + lane;
#if TC_PACKED_PENDING_REPLACE
    uint32_t active = 0;
    if constexpr (Pending) active = __ballot_sync(0xffffffffu, i < count);
#endif
    if (i < count) {
      uint4 a, b;
      load_event(&ev[i0 + i], positions[i0 + i], a, b, __ldcg(&reasons[i0 + i]));
      // The packed walker still tests the current slot owner. Hand it the
      // immutable reference in the cancel target field it would not use.
      if constexpr (Streamed) {
        if (opening && margin_accounts && a.z < ACCOUNTS) b.w |= uint32_t(margin_accounts[a.z]) << 24;
#if TC_PACKED_PENDING_REPLACE
        if (Pending && opening && margin_accounts) {
          const uint32_t next_op = __shfl_down_sync(active, b.w & 0x00ffffffu, 1);
          const uint32_t next_price = __shfl_down_sync(active, a.w, 1);
          const uint32_t side = (b.w >> 8) & 255u;
          const bool candidate = lane < 31 && i + 1 < count && (b.w & 0xffffffu) == (OP_LIMIT | (side << 8))
                              && next_op == (OP_LIMIT | ((side ^ 1u) << 8))
                              && (side == BID ? next_price <= a.w : next_price >= a.w);
          const uint32_t shape = __ballot_sync(active, candidate);
          if (candidate && __popc(shape) >= 12) b.w |= Walker::NEXT_CROSSES << 24;
        }
#endif
        if (opening && (b.w & 0xff) == OP_CANCEL) {
          b.y = __ldcg(cancel_refs + i0 + i);
          b.z = b.y < ORDERS ? opening[b.y].predecessor : 0;
        }
      }
      uint4* e = &r.e[2 * (i % RING)];
      e[0] = a;
      e[1] = b;
    }
    __syncwarp();
    if (!lane) Ring::Credit(*r.produced).store(min(count, c + 32), cuda::memory_order_release);
  }
  if constexpr (Streamed) {
    for (uint32_t base = c > RING ? c - RING : 0; base < count; base += 32)
      drain_outcomes(r, outcomes, fill_start, positions, i0, base, count, lane);
  }
}
TC_FN void ring_get(Ring r, uint32_t i, uint32_t& seen, uint4& a, uint4& b) {
  if (i >= seen)
    while ((seen = Ring::Credit(*r.produced).load(cuda::memory_order_acquire)) <= i) {}
  const uint4* e = &r.e[2 * (i % RING)];
  a = e[0];
  b = e[1];
}
TC_FN void ring_done(Ring r, uint32_t i) {
  if ((i & 31) == 31) Ring::Credit(*r.consumed).store(i + 1, cuda::memory_order_release);
}
// Walk events [i0, i1) of the window: from the ring when one is given (the caller's warp 1
// stages), else straight from global memory.
template<bool Compact = false, bool Packed = false, bool Streamed = false, bool Pending = false, bool Upper = false>
__device__ __forceinline__ void walk_events(Walker& W, const TxVector* ev, const uint8_t* reasons, uint32_t i0,
                                            uint32_t i1, Ring* ring) {
#if TC_PACKED_OCCUPANCY_SUMMARY
  if constexpr (Packed && Streamed) W.init_level_words();
#endif
  PendingOrder pending{};
  uint32_t seen = 0;
  for (uint32_t i = i0; i < i1; ++i) {
    uint4 a, b;
    if (ring) {
      ring_get(*ring, i - i0, seen, a, b);
      if constexpr (!Streamed) ring_done(*ring, i - i0);
    } else {
      load_event(&ev[i], W.positions[i], a, b, __ldcg(&reasons[i]));
    }
    uint64_t t = uint64_t(b.y) | uint64_t(b.z) << 32;
    const uint64_t position = uint64_t(a.x) | uint64_t(a.y) << 32;
    const uint32_t op = b.w & 0xff;
    uint4* result = nullptr;
    if constexpr (Streamed) result = &ring->e[2 * ((i - i0) % RING)];
#if TC_PACKED_PENDING_REPLACE
    bool replaced = false;
    if constexpr (Pending && Packed && Streamed) {
      if (pending.qty) {
        replaced = W.replace_pending(pending, i, op, (b.w >> 8) & 0xff, a.w, a.z, b.x, uint8_t(b.w >> 16), b.w >> 24, result);
        if (!replaced) W.flush_pending(pending);
      }
    }
    if (!replaced)
#endif
    W.one<Compact, Packed, Streamed, Pending, Upper>(i, position, op, (b.w >> 8) & 0xff, a.z, a.w, b.x,
                               op > OP_CANCEL ? 0 : t, t, uint8_t(b.w >> 16), result, b.w >> 24, Pending ? &pending : nullptr);
    if constexpr (Streamed) {
      const uint32_t done = i - i0 + 1;
      if (done % 32 == 0 || i + 1 == i1)
        Ring::Credit(*ring->consumed).store(done, cuda::memory_order_release);
    }
  }
#if TC_PACKED_PENDING_REPLACE
  if constexpr (Pending && Packed && Streamed) W.flush_pending(pending);
#endif
}

#if !TC_COLLATERAL
// bp_walk's rebuild_scratch on the runtime's window arrays (base 0), by the calling block:
// the preflight scratch tc leaves after a window in which no overflow was possible.
// `freed`: ACCOUNTS * 9 bytes of scratch (the index's, once the walk is done).
static __device__ __noinline__ void rebuild_scratch(MarketState* home, const TxVector* ev, const uint8_t* reasons,
                                                    const Outcome* out, const uint32_t* fill_start,
                                                    const FillRecord* fills, uint32_t count, uint8_t* freed) {
  uint8_t* flag = freed;                                            // ACCOUNTS bytes
  uint32_t* stamp = reinterpret_cast<uint32_t*>(flag + ACCOUNTS);   // ACCOUNTS words
  uint32_t* list = stamp + ACCOUNTS;                               // ACCOUNTS words
  for (uint32_t a = threadIdx.x; a < ACCOUNTS; a += blockDim.x) { flag[a] = 0; stamp[a] = 0; }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
    if (reasons[i] != OK || ev[i].op != OP_LIMIT) continue;
    uint32_t taker = ev[i].account, nf = out[i].fills, f0 = fill_start[i];
    for (uint32_t j = 0; j < nf; ++j) {
      uint32_t a = fills[f0 + j].maker_account;
      if (a != taker) { flag[a] = 1; flag[taker] = 1; }
    }
  }
  __syncthreads();
  for (uint32_t a = threadIdx.x; a < ACCOUNTS; a += blockDim.x)
    if (flag[a]) home->preflight.projected[a] = home->accounts[a];
  if (threadIdx.x < 32) {
    uint32_t lane = threadIdx.x, have = 0;
    for (int64_t c0 = count; c0 > 0 && have < ACCOUNTS; c0 -= 32) {
      int64_t i = c0 - 1 - lane;  // lane 0: the latest event of the chunk
      uint32_t b = 0;
      if (i >= 0 && reasons[i] == OK && ev[i].op == OP_LIMIT) {
        uint32_t nf = out[i].fills;
        if (nf) b = nf + 1;
      }
      uint32_t mask = __ballot_sync(0xffffffffu, b > have);
      while (mask) {
        uint32_t L = __ffs(mask) - 1, len = 0;
        if (lane == 0) {
          uint32_t e = uint32_t(c0 - 1 - L);
          uint32_t taker = ev[e].account, nf = out[e].fills, f0 = fill_start[e];
          for (uint32_t j = 0; j < nf; ++j) {
            uint32_t a = fills[f0 + j].maker_account;
            if (a == taker) continue;
            if (stamp[taker] != e + 1) { stamp[taker] = e + 1; list[len++] = taker; }
            if (stamp[a] != e + 1) { stamp[a] = e + 1; list[len++] = a; }
          }
          for (uint32_t j = have; j < len; ++j) home->preflight.touched[j] = list[j];
        }
        len = __shfl_sync(0xffffffffu, len, 0);
        if (len > have) have = len;
        mask = __ballot_sync(0xffffffffu, b > have) & ~((2u << L) - 1u);
      }
    }
  }
  __syncthreads();
}
#endif
}  // namespace tc::engine
