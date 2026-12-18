#pragma once
#include "ranges_g_table.cuh"

// Shared by the scalar fallback, deferred workers, recovery and Worm auctions.
// Keep their pricing loops and claim scratch out of each caller's stack frame.
#ifdef __CUDACC__
#define TC_RG_OUTLINE static __device__ __noinline__
#else
#define TC_RG_OUTLINE TC_FN
#endif

struct RangeTerms {
  uint32_t sigma;       // ticks, >= 1 when a pool is configured
  uint32_t spread_bps;  // of the premium's magnitude, charged to the trader
  uint32_t pool;        // the pool's account index; >= ACCOUNTS: no pool
  uint32_t pad0;        // zero
};
static_assert(sizeof(RangeTerms) == 16, "four words");

constexpr uint32_t RG_T = CO_TOP;  // 1023

TC_FN uint32_t rg_lo(uint32_t r) { return r & 0xffffu; }
TC_FN uint32_t rg_hi(uint32_t r) { return RG_T - (r >> 16); }   // only for a valid word (r >> 16 <= T)
TC_FN uint32_t rg_gap(uint32_t r) { return r >> 16; }           // T - hi
TC_FN bool rg_has_pool(const RangeTerms& t) { return t.pool < ACCOUNTS; }

// BAD_RANGE's arithmetic (the pool clause, an order of the pool's own with a
// range, is validate's): a field above T, or lo >= hi. v3: the price may lie
// outside the range (`price` is unused, kept for the interface). pad 0 is [0, T].
TC_FN bool rg_bad(uint32_t pad, uint32_t price) {
  (void)price;
  const uint32_t lo = pad & 0xffffu, gap = pad >> 16;
  if (lo > RG_T || gap > RG_T) return true;
  return lo >= RG_T - gap;
}

TC_FN uint64_t rg_g(uint32_t i) {
#ifdef __CUDA_ARCH__
  return __ldg(&TC_RG_G[i]);
#else
  return TC_RG_G[i];
#endif
}

// k*sigma*G(-d/sigma) for a distance d >= 0 ticks (range_book._tail). up: the
// trader pays, so the table index rounds down (a larger G) and the atoms up.
TC_FN int64_t rg_tail(uint32_t d, bool up, uint32_t sigma, int64_t k) {
  if (sigma == 0) return 0;
  static_assert(uint64_t(RG_T) * TC_RG_PER_UNIT + 0xffffffu <= UINT32_MAX);
  const uint32_t num = d * TC_RG_PER_UNIT;
  const uint32_t i = sigma <= 0xffffffu ? (up ? num / sigma : (num + sigma - 1u) / sigma)
      : uint32_t(up ? uint64_t(num) / sigma : (uint64_t(num) + sigma - 1) / sigma);
  if (i >= TC_RG_ENTRIES) return 0;
  const unsigned __int128 x = (unsigned __int128)((uint64_t)k * sigma) * rg_g((uint32_t)i);
  const uint64_t whole = (uint64_t)(x >> TC_RG_SHIFT);
  const bool frac = (uint32_t)x != 0;  // TC_RG_SHIFT == 32: the low word is the fraction
  return (int64_t)(up && frac ? whole + 1 : whole);
}
static_assert(TC_RG_SHIFT == 32, "rg_tail reads the fraction as the low 32 bits");

// Every order in a window uses the same sigma and tick value. Tabulate
// both rounded tails once across the grid for the exact reserve scans.
struct RgTailTable { int64_t value[2][TICKS]; };

// Unbounded P(x) = k*max(0, x - p) + tail(|x - p|) and C(x) = k*max(0, p - x) + tail(|p - x|).
template<bool Cached=false>
TC_FN int64_t rg_put_raw(uint32_t x, uint32_t p, bool up, uint32_t sigma, int64_t k, const RgTailTable* table=nullptr) {
  const uint32_t d = x > p ? x - p : p - x;
  return (x > p ? k * (int64_t)d : 0) + (Cached ? table->value[up][d] : rg_tail(d, up, sigma, k));
}
template<bool Cached=false>
TC_FN int64_t rg_call_raw(uint32_t x, uint32_t p, bool up, uint32_t sigma, int64_t k, const RgTailTable* table=nullptr) {
  const uint32_t d = p > x ? p - x : x - p;
  return (p > x ? k * (int64_t)d : 0) + (Cached ? table->value[up][d] : rg_tail(d, up, sigma, k));
}
// The put and call a range holds (settlement clamps S to [0, T]): put(lo) = P(lo) - P(0)
// in [0, lo*k], 0 at lo = 0; call(hi) = C(hi) - C(T) in [0, (T - hi)*k], 0 at hi = T.
template<bool Cached=false>
TC_FN int64_t rg_put(uint32_t lo, uint32_t p, bool up, uint32_t sigma, int64_t k, const RgTailTable* table=nullptr) {
  if (lo == 0) return 0;
  const int64_t v = rg_put_raw<Cached>(lo, p, up, sigma, k, table) - rg_put_raw<Cached>(0, p, !up, sigma, k, table);
  const int64_t cap = (int64_t)lo * k;
  return v < 0 ? 0 : v > cap ? cap : v;
}
template<bool Cached=false>
TC_FN int64_t rg_call(uint32_t hi, uint32_t p, bool up, uint32_t sigma, int64_t k, const RgTailTable* table=nullptr) {
  if (hi == RG_T) return 0;
  const int64_t v = rg_call_raw<Cached>(hi, p, up, sigma, k, table) - rg_call_raw<Cached>(RG_T, p, !up, sigma, k, table);
  const int64_t cap = (int64_t)(RG_T - hi) * k;
  return v < 0 ? 0 : v > cap ? cap : v;
}
// adj = put(lo, p, up) - call(hi, p, !up): the tails' value per lot long, 0 for r == 0.
TC_FN int64_t rg_adj(uint32_t r, uint32_t p, bool up, const RangeTerms& t, int64_t k) {
  if (r == 0) return 0;
  return rg_put(rg_lo(r), p, up, t.sigma, k) - rg_call(rg_hi(r), p, !up, t.sigma, k);
}

TC_FN uint64_t rg_spread(uint64_t gross, uint32_t bps) {
  if ((gross >> 31) == 0) return (gross * bps + 9999) / 10000;
  return (uint64_t)(((unsigned __int128)gross * bps + 9999) / 10000);
}

// What an account pays the pool for dn lots (signed: + bought, - sold) of the
// tails of range r at price p, the spread included (range_book.tails): the spread
// is ceil(spread_bps * (put_up + call_up) / 10^4) a lot, always charged. 0 for
// r == 0 or dn == 0.
TC_FN __int128 rg_tails(uint32_t r, uint32_t p, int64_t dn, const RangeTerms& t, int64_t k) {
  if (r == 0 || dn == 0) return 0;
  const int64_t put_up = rg_put(rg_lo(r), p, true, t.sigma, k), call_up = rg_call(rg_hi(r), p, true, t.sigma, k);
  const int64_t put_dn = rg_put(rg_lo(r), p, false, t.sigma, k), call_dn = rg_call(rg_hi(r), p, false, t.sigma, k);
  const int64_t up = put_up - call_dn, down = put_dn - call_up;
  const uint64_t gross = (uint64_t)put_up + (uint64_t)call_up;  // each in [0, T*k]
  const uint64_t spread = rg_spread(gross,t.spread_bps);
  const __int128 n = dn;
  return n * (dn > 0 ? up : down) + (n < 0 ? -n : n) * (__int128)spread;
}

constexpr uint32_t RG_MAX_CLAIMS = 8;
struct RangeClaim { uint32_t range; int32_t lots; };
static_assert(sizeof(RangeClaim) == 8, "range slot ABI");

TC_FN uint32_t rg_word(uint32_t lo, uint32_t hi) { return lo | ((RG_T - hi) << 16); }
TC_FN uint32_t rg_width(uint32_t r) { return rg_hi(r) - rg_lo(r); }
TC_FN int64_t rg_abs(int64_t n) { return n < 0 ? -n : n; }

TC_RG_OUTLINE __int128 rg_cash(uint32_t r, uint32_t p, int64_t dn, const RangeTerms& t, int64_t k) {
  if (!r) return (__int128)dn * p * k;
  const int64_t ticks = dn > 0 ? int64_t(p) - rg_lo(r) : int64_t(rg_hi(r)) - p;
  return (__int128)rg_abs(dn) * ticks * k + rg_tails(r, p, dn, t, k);
}

template<bool Cached=false>
TC_RG_OUTLINE __int128 rg_rest_prem(uint32_t r, uint32_t limit, int side, const RangeTerms& t, int64_t k, const RgTailTable* table=nullptr) {
  if (!r) return 0;
  // A better execution price can increase the gross spread. Both fixed-point
  // roundings are price-dependent, so take the integer prefix/suffix maximum.
  const uint32_t lo = rg_lo(r), hi = rg_hi(r);
  const bool buy = side == BID;
  __int128 worst = 0;
  for (uint32_t p = buy ? 0 : limit, end = buy ? limit : RG_T; p <= end; ++p) {
    const int64_t put = lo ? rg_put<Cached>(lo, p, buy, t.sigma, k, table) : 0;
    const int64_t call = hi != RG_T ? rg_call<Cached>(hi, p, !buy, t.sigma, k, table) : 0;
    __int128 paid = buy ? (int64_t(p) - lo) * k + put - call : (int64_t(hi) - p) * k + call - put;
    if (t.spread_bps) {
      const uint64_t gross = buy ? put + rg_call<Cached>(hi,p,true,t.sigma,k,table) : rg_put<Cached>(lo,p,true,t.sigma,k,table) + call;
      paid += rg_spread(gross,t.spread_bps);
    }
    if (paid > worst) worst = paid;
  }
  return worst;
}

// A resting range holds capacity for its eventual claim, even when that
// claim is currently empty. The book is the authoritative reservation ledger.
struct RgHolds {
  uint32_t range[RG_MAX_CLAIMS];
  int64_t qty[RG_MAX_CLAIMS][2];
};
TC_FN bool rg_hold_delta(RgHolds& h, uint32_t r, uint32_t side, int64_t dn) {
  if (!r || !dn) return true;
  unsigned free = RG_MAX_CLAIMS;
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) {
    if (h.range[i] == r) {
      h.qty[i][side] += dn;
      if (!h.qty[i][0] && !h.qty[i][1]) h.range[i] = 0;
      return h.qty[i][side] >= 0;
    }
    if (!h.range[i] && free == RG_MAX_CLAIMS) free = i;
  }
  if (free == RG_MAX_CLAIMS || dn < 0) return false;
  h.range[free] = r; h.qty[free][side] = dn;
  return true;
}
TC_FN bool rg_held(const RgHolds& h, uint32_t r) {
  for (auto w : h.range) if (w == r) return true;
  return false;
}
TC_FN uint8_t rg_holds_fit(const RangeClaim* row, const RgHolds& h) {
  unsigned used = 0;
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) used += row[i].range != 0;
  bool overflow = false;
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) if (h.range[i]) {
    bool active = false;
    int64_t buy = 0, sell = 0;
    for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) if (row[j].range == h.range[i]) {
      active = true;
      const int64_t n = row[j].lots;
      if (n > buy) buy = n;
      if (-n > sell) sell = -n;
    }
    used += !active;
    overflow |= buy + h.qty[i][BID] > INT32_MAX || sell + h.qty[i][ASK] > -int64_t(INT32_MIN);
  }
  return used > RG_MAX_CLAIMS ? RANGE_BUSY : overflow ? ARITHMETIC_OVERFLOW : OK;
}
TC_FN unsigned rg_empty(const RangeClaim* row) {
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) if (!row[i].range) return i;
  return RG_MAX_CLAIMS;
}
TC_FN void rg_shrink(RangeClaim& c, int64_t m) {
  c.lots = int32_t(int64_t(c.lots) + (c.lots < 0 ? m : -m));
  if (!c.lots) c.range = 0;
}
// An exact redemption does not need a free slot. After joining the remainder,
// net only this fill's lots, against each opening opposite slot in order.
// Each split is staged as a unit. Insufficient room ends overlap processing.
TC_RG_OUTLINE uint8_t rg_plan_net(RangeClaim* row, uint32_t r, int64_t dn, const RgHolds& held, int64_t& redeemed) {
  const int sign = dn > 0 ? 1 : -1;
  int64_t q = rg_abs(dn);
  unsigned f = RG_MAX_CLAIMS;
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) if (row[i].range == r) {
    const int64_t n = row[i].lots;
    if ((n > 0) == (dn > 0)) {
      if (f == RG_MAX_CLAIMS) f = i;
    } else {
      const int64_t m = q < rg_abs(n) ? q : rg_abs(n);
      rg_shrink(row[i], m);
      redeemed += m * rg_width(r);
      q -= m;
      if (!q) return OK;
    }
  }
  if (f == RG_MAX_CLAIMS) f = rg_empty(row);
  if (f == RG_MAX_CLAIMS) return RANGE_BUSY;
  const int64_t total = int64_t(row[f].lots) + sign * q;
  if (total < INT32_MIN || total > INT32_MAX) return ARITHMETIC_OVERFLOW;
  row[f] = {r, int32_t(total)};
  const uint8_t reason = rg_holds_fit(row, held);
  if (reason) return reason;

  unsigned opposite = 0;
  for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i)
    if (row[i].lots && (row[i].lots > 0) != (dn > 0)) opposite |= 1u << i;
  if (!opposite) return OK;
  struct Piece { unsigned slot; int64_t qty; };
  // During one opposite slot each original piece can create at most two
  // new pieces. Compact spent entries before visiting the next opponent.
  Piece pieces[3 * RG_MAX_CLAIMS] = {{f, q}};
  unsigned count = 1;
  for (unsigned c = 0; c < RG_MAX_CLAIMS; ++c) if (opposite & (1u << c)) {
    int64_t remaining = rg_abs(row[c].lots);
    for (unsigned j = 0, end = count; j < end && remaining; ++j) {
      const Piece piece = pieces[j];
      if (!piece.qty) continue;
      const uint32_t x = row[piece.slot].range, y = row[c].range;
      const uint32_t a = rg_lo(x) > rg_lo(y) ? rg_lo(x) : rg_lo(y);
      const uint32_t z = rg_hi(x) < rg_hi(y) ? rg_hi(x) : rg_hi(y);
      if (a >= z) continue;
      const int64_t m = piece.qty < remaining ? piece.qty : remaining;
      // Solana checks available slots before either leg shrinks. A leg
      // consumed exactly can retain its first residual in its own slot.
      unsigned free = 0, need = 0;
      for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) free += !row[i].range;
      for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) if (held.range[i]) {
        bool present = false;
        for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) present |= row[j].range == held.range[i];
        free -= !present;
      }
      for (unsigned leg = 0; leg < 2; ++leg) {
        const auto old = row[leg ? c : piece.slot];
        unsigned outside = (rg_lo(old.range) < a) + (rg_hi(old.range) > z);
        if (outside && rg_abs(old.lots) == m && !rg_held(held, old.range)) --outside;
        need += outside;
      }
      if (need > free) return OK;
      RangeClaim trial[RG_MAX_CLAIMS];
      for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) trial[i] = row[i];
      Piece parts[2];
      unsigned n_parts = 0;
      for (unsigned leg = 0; leg < 2; ++leg) {
        const unsigned i = leg ? c : piece.slot;
        const RangeClaim old = row[i];
        rg_shrink(trial[i], m);
        bool reuse = !trial[i].range && !rg_held(held, old.range);
        for (unsigned half = 0; half < 2; ++half) {
          const uint32_t lo = half ? z : rg_lo(old.range), hi = half ? rg_hi(old.range) : a;
          if (lo >= hi) continue;
          const unsigned dest = reuse ? i : rg_empty(trial);
          if (dest == RG_MAX_CLAIMS) return OK;
          reuse = false;
          trial[dest] = {rg_word(lo, hi), int32_t(old.lots > 0 ? m : -m)};
          if (!leg) parts[n_parts++] = {dest, m};
        }
      }
      if (rg_holds_fit(trial, held)) return OK;
      for (unsigned i = 0; i < RG_MAX_CLAIMS; ++i) row[i] = trial[i];
      pieces[j].qty -= m;
      for (unsigned i = 0; i < n_parts; ++i) pieces[count++] = parts[i];
      remaining -= m;
      redeemed += m * (z - a);
    }
    unsigned live = 0;
    for (unsigned i = 0; i < count; ++i) if (pieces[i].qty) pieces[live++] = pieces[i];
    count = live;
  }
  return OK;
}
