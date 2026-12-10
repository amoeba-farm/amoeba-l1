#pragma once
#if TC_SPOT && defined(TC_ENGINE) && TC_ENGINE
#error "TC_SPOT: the engine's contested matcher (engine/contested.cuh) is not ported to the spot rows yet (docs/markets.md)"
#endif
#if TC_CO_CAPACITY_TILES
#include "capacity_transfer.cuh"
#if !TC_COLLATERAL || !TC_INDEX_PAR || !TC_CO_MARGIN_BOUND || !TC_CO_PREFIX_SCAN || !TC_CO_CONTESTED || TC_MAKER_SLOTS
#error "capacity tiles require a funded non-slot contested matcher and its endpoint bound"
#endif
#endif
// The engine's contested lane and the adaptive step's classification, on the runtime's
// state layout. Lifted from tests/intra_market.cu
// (namespace ip: ip_core, its scans, scratch_par, classify, est_visits;
// the intra-market parallel work) with these changes only:
//  * positions: an event's stream position is c.positions[base + i] (the runtime's window
//    has gaps), not first + i (four places: the in-step entries, the cancel's "arrived
//    before" test, the outcomes, the market's executed);
//  * the block size is the launch's: loops over prices stride by blockDim.x and the block
//    scans use the block's own warp count (the test program fixed 1,024 threads a block);
//  * the grid barrier is the runtime's (cooperative groups), not a software spin barrier;
//  * no __ldg of the window's trades (the runtime writes them in the same launch);
//  * the serial fallback (serial_step) is the serial lane's Walker with tc's preflight
//    (lanes.cuh), as bp_walk's unsafe step was;
//  * the test program's broken-build and diagnostic switches are gone, but one (the
//    interval edge, TC_ENGINE_BREAK_EDGE); its b19 and b20 choices are kept.
// The collateral build enables this lane with TC_CO_CONTESTED. Its speculative match
// is checked by ordered account effects before changing the book or balances.
#include "lanes.cuh"
#include <cooperative_groups.h>
#include <climits>
// P4.11 (TC_CO_CONTESTED): the contested lane with collateral.
#if defined(TC_CO_CONTESTED) && TC_CO_CONTESTED && !TC_COLLATERAL
#error "TC_CO_CONTESTED is the contested lane with TC_COLLATERAL"
#endif
#if TC_CO_MARGIN_BOUND && (!TC_CO_CONTESTED || !TC_CO_PREFIX_SCAN)
#error "TC_CO_MARGIN_BOUND needs contested matching and its prefix scan scratch"
#endif
#if !TC_COLLATERAL || (defined(TC_CO_CONTESTED) && TC_CO_CONTESTED)
#define TC_CONTESTED_ON 1
#else
#define TC_CONTESTED_ON 0
#endif
#if TC_CO_SERIAL_MARGIN_BOUND && !TC_CO_MARGIN_BOUND
#error "TC_CO_SERIAL_MARGIN_BOUND requires TC_CO_MARGIN_BOUND"
#endif
#if TC_CO_TRACE_MARGIN && (!TC_CO_CONTESTED || !TC_CO_PREFIX_SCAN || defined(TC_CO_BREAK_TAKER_ONLY))
#error "TC_CO_TRACE_MARGIN needs the funded contested prefix scratch"
#endif
#if TC_CONTESTED_ON
namespace tc::engine {
namespace ip {
#include "contested/scans.cuh"
#include "contested/levels.cuh"
// One step (or one segment of a step: events [c.base, c.base + c.n), fills from
// c.fills = the market's fills + k0) on the global image c.m. Returns false, with the
// state untouched, when the rounds did not converge within rmax. Not done here: the
// preflight scratch (rebuild_scratch, by the caller once a step).
#if TC_COLLATERAL
// ---- P4.11: the admission check of a speculated segment ----
// ip_core resolves the segment as if every limit were admitted. Each limit's co_admits is then decided
// at its own position from the account's ordered prefix: the account's balance and resting sums at the
// segment's start (home, not yet written) plus every earlier event's effect on it (its own fills as
// taker, fills against its resting orders, its rests, its cancels), the live count before it, and the
// limit's own fills. If the speculation holds up to event i, events before i are exactly the serial
// lane's, so the prefix at i is exact, and the first refused limit is found exactly. Returns it (NONE:
// every limit admitted).
TC_FN void co_add_eff(CoWork* w, uint32_t a, uint32_t j, long long n, long long cl, long long bl, long long bc,
                      long long al, long long ac) {
  const uint32_t q = atomicAdd(&w->cur[a], 1u);
  CoEff& e = w->eff[q];
  e.j = j; e.acct = a; e.d[0] = n; e.d[1] = cl; e.d[2] = bl; e.d[3] = bc; e.d[4] = al; e.d[5] = ac;
}
// The effects of event i (pass 0: count them, pass 1: write them).
TC_FN void co_effects(Ctx& c, uint32_t i, uint32_t pass) {
  View& v = c.v; CoWork* w = c.co;
  const uint32_t k = v.kind[i];
  if (k == K_REJ) return;
  Ev x = load_ev(&c.ev[c.base + i]);
  if (k == K_LIMIT) {
    const uint32_t f0 = v.opb[i], nf = v.cnt[i], opp = x.side ^ 1;
    for (uint32_t f = f0; f < f0 + nf; ++f) {
      const uint64_t* fw = reinterpret_cast<const uint64_t*>(&c.fills[f]);
      const uint32_t ma = uint32_t(fw[1]), p = uint32_t(fw[1] >> 32), q = uint32_t(fw[2]);
      const long long lots = x.side == BID ? (long long)q : -(long long)q;
      const long long cash = (long long)((unsigned long long)lots * (unsigned long long)p * (unsigned long long)CO_K);
      const long long ql = (long long)q, qc = (long long)q * (long long)p;
      // the maker's resting sums lose the lots taken (self-trades too)
      if (pass) co_add_eff(w, ma, i, ma != x.account ? -lots : 0, ma != x.account ? cash : 0,
                           opp == BID ? -ql : 0, opp == BID ? -qc : 0, opp == ASK ? -ql : 0, opp == ASK ? -qc : 0);
      else atomicAdd(&w->cnt[ma], 1u);
      if (ma != x.account) {
        if (pass) co_add_eff(w, x.account, i, lots, -cash, 0, 0, 0, 0);
        else atomicAdd(&w->cnt[x.account], 1u);
      }
    }
    const uint32_t r = v.stock[i];
    if (r) {
      const long long rl = r, rc = (long long)r * (long long)x.price;
      if (pass) co_add_eff(w, x.account, i, 0, 0, x.side == BID ? rl : 0, x.side == BID ? rc : 0, x.side == ASK ? rl : 0,
                           x.side == ASK ? rc : 0);
      else atomicAdd(&w->cnt[x.account], 1u);
    }
  } else if (v.cres[i] == OK && v.crem[i]) {
    const long long rl = v.crem[i], rc = (long long)v.crem[i] * (long long)x.price;
    if (pass) co_add_eff(w, x.account, i, 0, 0, x.side == BID ? -rl : 0, x.side == BID ? -rc : 0, x.side == ASK ? -rl : 0,
                         x.side == ASK ? -rc : 0);
    else atomicAdd(&w->cnt[x.account], 1u);
  }
}
#if TC_CO_PREFIX_SCAN && !defined(TC_CO_BREAK_TAKER_ONLY)
struct CoCount {
  __device__ P2 operator()(P2 x, P2 y) const {
    return P2{x.a + y.a, max(x.b, y.b)};
  }
};

struct CoWrappingAdd {
  __device__ P2 operator()(P2 x, P2 y) const {
    return P2{(long long)((unsigned long long)x.a + (unsigned long long)y.a),
              (long long)((unsigned long long)x.b + (unsigned long long)y.b)};
  }
};

// Each merge pass stays inside the immutable account buckets. Equal event
// indices are ordered by reference so each effect has a unique destination.
static __device__ __noinline__ const uint64_t* co_prefixes(Ctx& c, uint32_t count, uint32_t widest) {
  CoWork& w = *c.co;
  uint64_t* order = w.order[0];
  uint64_t* scratch = w.order[1];
  for (uint32_t i = c.gt; i < count; i += c.G) order[i] = (uint64_t(w.eff[i].j) << 32) | i;
  gsync(c);
  for (uint32_t span = 1; span < widest; span <<= 1) {
    for (uint32_t i = c.gt; i < count; i += c.G) {
      const uint64_t key = order[i];
      const uint32_t account = w.eff[uint32_t(key)].acct;
      const uint32_t base = w.off[account], end = w.off[account + 1];
      const uint32_t run = base + ((i - base) & ~(2 * span - 1));
      const uint32_t split = min(run + span, end);
      const bool left = i < split;
      const uint32_t other = left ? split : run;
      uint32_t lo = other, hi = left ? min(split + span, end) : split;
      while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (order[mid] < key) lo = mid + 1;
        else hi = mid;
      }
      const uint32_t own_rank = i - (left ? run : split);
      scratch[run + own_rank + (lo - other)] = key;
    }
    gsync(c);
    uint64_t* previous = order;
    order = scratch;
    scratch = previous;
  }

  // The scan is over the flattened buckets. Subtracting the prefix at an
  // account's start leaves just that account's delta, even after wraparound.
  if (c.gt == 0) w.prefix[0] = {};
  for (uint32_t q = 0; q < 6; q += 2) {
    bscan(c, count, P2{0, 0}, CoWrappingAdd{},
          [&](uint32_t i) {
            const CoEff& effect = w.eff[uint32_t(order[i])];
            return P2{effect.d[q], effect.d[q + 1]};
          },
          [&](uint32_t i, P2 before) {
            const CoEff& effect = w.eff[uint32_t(order[i])];
            const P2 inclusive = CoWrappingAdd{}(before, P2{effect.d[q], effect.d[q + 1]});
            w.prefix[i + 1].d[q] = (unsigned long long)inclusive.a;
            w.prefix[i + 1].d[q + 1] = (unsigned long long)inclusive.b;
          });
  }
  return order;
}
#endif
#if TC_CO_TRACE_MARGIN
#include "trace_margin.cuh"
#endif
#if TC_CO_MARGIN_BOUND
// Each process runs one validator in Core B. These totals are diagnostics only:
// certified segments/events and segments/events sent to the ordered verifier.
__device__ unsigned long long tc_co_margin_counts[4];
extern "C" __global__ void tc_co_margin_read(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x)
    for (unsigned i = 0; i < 4; ++i) out[i] = tc_co_margin_counts[i];
}

// On a valid book co_free is the smaller of two endpoint margins:
// C - k*bid_cost and C + k*(T*net - T*ask_lots + ask_cost). A taker buy
// can reduce only the first, by at most k*p*q; a sell only the second, by
// at most k*(T-p)*q. Maker fills, self fills and cancels can release margin.
// Compare the sums for all orders against the untouched segment opening.
// The scratch is reused by the exact verifier only after this group returns.
template<bool SideMask = false, class Fetch, class Sync, class Any>
static __device__ __noinline__ bool co_margin_proves(const MarketState* market, uint32_t count, uint32_t rank,
    uint32_t threads, uint64_t* bid_buf, uint64_t* ask_buf, Fetch fetch, Sync sync, Any any,
    uint8_t* certified = nullptr, const uint32_t* active_accounts = nullptr, uint32_t active_count = 0) {
  const uint32_t span = active_accounts ? active_count : ACCOUNTS;
  if (count > ULLONG_MAX / (uint64_t(UINT32_MAX) * CO_TOP)) {
    if (certified) {
      for (uint32_t idx = rank; idx < span; idx += threads) {
        const uint32_t a = active_accounts ? active_accounts[idx] : idx;
        certified[a] = 0;
      }
      sync();
    }
    return false;
  }
  auto* bids = reinterpret_cast<unsigned long long*>(bid_buf);
  auto* asks = reinterpret_cast<unsigned long long*>(ask_buf);
  for (uint32_t idx = rank; idx < span; idx += threads) {
    const uint32_t a = active_accounts ? active_accounts[idx] : idx;
    bids[a] = asks[a] = 0;
  }
  if (!rank) bids[ACCOUNTS] = asks[ACCOUNTS] = 0;
  sync();
  bool tight = false;
  uint32_t max_qty = 0;
  for (uint32_t i = rank; i < count; i += threads) {
    const Ev x = fetch(i);
    if (!x.op || x.op == OP_CANCEL) continue;
    if (x.op != OP_LIMIT) { tight = true; continue; } // a cash operation changes the opening bound
    max_qty = max(max_qty, x.qty);
    const uint32_t ticks = x.side == BID ? x.price : uint32_t(CO_TOP) - x.price;
    atomicAdd((x.side == BID ? bids : asks) + x.account, (unsigned long long)x.qty * ticks);
  }
  const unsigned mask = __activemask();
  max_qty = __reduce_max_sync(mask, max_qty);
  const bool cash_op = certified && __any_sync(mask, tight);
  if ((threadIdx.x & 31) == unsigned(__ffs(mask) - 1)) {
    if (max_qty) atomicMax(bids + ACCOUNTS, (unsigned long long)max_qty);
    if (cash_op) atomicOr(asks + ACCOUNTS, 1ull);
  }
  sync();
  // Cash changes the opening bounds. A certificate for any individual
  // account is only used in a window consisting entirely of book activity.
  if (certified && asks[ACCOUNTS]) {
    for (uint32_t idx = rank; idx < span; idx += threads) {
      const uint32_t a = active_accounts ? active_accounts[idx] : idx;
      certified[a] = 0;
    }
    sync();
    return false;
  }
  // Any account's gross executed volume is at most the total submitted quantity,
  // including fills against its resting orders. Keep the scalar i64 guard exact.
  const __int128 lots = (__int128)bids[ACCOUNTS] * count, cash = lots * CO_TOP * CO_K;
  for (uint32_t idx = rank; idx < span; idx += threads) {
    const uint32_t a = active_accounts ? active_accounts[idx] : idx;
    const auto& balance = market->accounts[a];
    const auto& g = market->agg[a];
    const __int128 n = balance.net_lots, cl = balance.collateral;
    const __int128 low = cl - (__int128)CO_K * g.bid_cost;
    const __int128 high = cl + (__int128)CO_K * (CO_TOP * (n - g.ask_lots) + g.ask_cost);
    const bool unsafe = g.bid_lots < 0 || g.ask_lots < 0 || g.bid_cost < 0 || g.ask_cost < 0 ||
        g.bid_cost > (__int128)CO_TOP * g.bid_lots || g.ask_cost > (__int128)CO_TOP * g.ask_lots ||
        n - lots < INT64_MIN || n + lots > INT64_MAX || cl - cash < INT64_MIN || cl + cash > INT64_MAX;
    const bool bid = !unsafe && low >= (__int128)CO_K * bids[a];
    const bool ask = !unsafe && high >= (__int128)CO_K * asks[a];
    if (certified) {
      if constexpr (SideMask) certified[a] = uint8_t(bid) | (uint8_t(ask) << 1);
      else certified[a] = bid && ask;
    }
    tight |= !(bid && ask);
  }
  return !any(tight);
}

static __device__ __noinline__ bool co_margin_bound(Ctx& c) {
  auto& w = *c.co;
  if (w.cap <= ACCOUNTS) return false;
  const bool covered = co_margin_proves(c.m, c.n, c.gt, c.G, w.order[0], w.order[1],
      [&](uint32_t i) { return c.v.kind[i] == K_LIMIT ? load_ev(&c.ev[c.base + i]) : Ev{}; },
      [&]() { gsync(c); }, [&](bool tight) { return gor(c, tight); });
  if (!c.gt) {
    const uint32_t offset = covered ? 0 : 2;
    atomicAdd(&tc_co_margin_counts[offset], 1ull);
    atomicAdd(&tc_co_margin_counts[offset + 1], (unsigned long long)c.n);
  }
  return covered;
}
#endif
static __device__ __noinline__ uint32_t co_verify(Ctx& c) {
  View& v = c.v; CoWork* w = c.co; MarketState* m = c.m;
  const uint32_t n = c.n, gt = c.gt, G = c.G;
  for (uint32_t a = gt; a < ACCOUNTS; a += G) w->cnt[a] = 0;
  if (gt == 0) { w->first = NONE; w->big = 0; }
  gsync(c);
  for (uint32_t i = gt; i < n; i += G) co_effects(c, i, 0);
  gsync(c);
#if TC_CO_PREFIX_SCAN && !defined(TC_CO_BREAK_TAKER_ONLY)
  P2 tot = bscan(c, ACCOUNTS, P2{0, 0}, CoCount{}, [&](uint32_t a) { return P2{w->cnt[a], w->cnt[a]}; },
#else
  P2 tot = bscan(c, ACCOUNTS, P2{0, 0}, Add{}, [&](uint32_t a) { return P2{w->cnt[a], 0}; },
#endif
                 [&](uint32_t a, P2 pre) { w->off[a] = uint32_t(pre.a); w->cur[a] = uint32_t(pre.a); });
  if (gt == 0) w->off[ACCOUNTS] = uint32_t(tot.a);
  const bool fits = uint64_t(tot.a) <= w->cap;
  gsync(c);
  if (!fits) { if (gt == 0) w->big = 1; gsync(c); return 0; }  // no room: treated as refused at 0 (walked)
  for (uint32_t i = gt; i < n; i += G) co_effects(c, i, 1);
#if TC_CO_MARGIN_BOUND
  if (co_margin_bound(c)) {
    if (gt == 0) w->checked++;
    return NONE;
  }
#endif
#if TC_CO_TRACE_MARGIN
  uint32_t trace_first = NONE;
  const bool traced = co_trace_margin(c, uint32_t(tot.a), trace_first);
  if (traced) {
#if TC_CO_TRACE_MARGIN_COMPARE
    // All threads have their copy before the ordinary verifier resets its minimum.
    gsync(c);
    if (!gt) w->first = NONE;
    gsync(c);
#else
    if (!gt) w->checked++;
    return trace_first;
#endif
  }
#endif
  // the live count before each event: rests in, makers emptied and cancelled orders out
  bscan(c, n, P2{0, 0}, Add{},
        [&](uint32_t i) {
          const uint32_t k = v.kind[i];
          long long d = 0;
          if (k == K_LIMIT) d = (v.stock[i] ? 1 : 0) - (long long)v.frees[i];
          else if (k == K_CANCEL && v.cres[i] == OK) d = -1;
          return P2{d, 0};
        },
        [&](uint32_t i, P2 pre) { w->livepre[i] = (long long)c.live0 + pre.a; });
  gsync(c);
#if TC_CO_PREFIX_SCAN && !defined(TC_CO_BREAK_TAKER_ONLY)
  const uint64_t* order = co_prefixes(c, uint32_t(tot.a), uint32_t(tot.b));
#endif
  // every limit's co_admits at its position
  for (uint32_t i = gt; i < n; i += G) {
    if (v.kind[i] != K_LIMIT) continue;
    Ev x = load_ev(&c.ev[c.base + i]);
    const uint32_t a = x.account;
    unsigned long long st[6] = {(unsigned long long)m->accounts[a].net_lots, (unsigned long long)m->accounts[a].collateral,
                                (unsigned long long)m->agg[a].bid_lots, (unsigned long long)m->agg[a].bid_cost,
                                (unsigned long long)m->agg[a].ask_lots, (unsigned long long)m->agg[a].ask_cost};
#if TC_CO_PREFIX_SCAN && !defined(TC_CO_BREAK_TAKER_ONLY)
    const uint32_t start = w->off[a];
    uint32_t lo = start, hi = w->off[a + 1];
    // Exclude every effect of this event, including its maker-side effects.
    // The limit's own after-state is computed from its fills below.
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      if (order[mid] < (uint64_t(i) << 32)) lo = mid + 1;
      else hi = mid;
    }
    for (uint32_t q = 0; q < 6; ++q) st[q] += w->prefix[lo].d[q] - w->prefix[start].d[q];
#elif !defined(TC_CO_BREAK_TAKER_ONLY)
    for (uint32_t e = w->off[a]; e < w->off[a + 1]; ++e) {
      const CoEff& f = w->eff[e];
      if (f.j < i) for (int q = 0; q < 6; ++q) st[q] += (unsigned long long)f.d[q];
    }
#else
    // K8 (not a fault): the prefix of the account's own limits
    // only (fills against its resting orders left out). Such a fill never lowers the account's free collateral
    // (proof in the record), so this check is only stricter: a false refusal ends the segment and the serial
    // lane decides. A scheduling variant: more segments walked, the same bytes.
    for (uint32_t e = w->off[a]; e < w->off[a + 1]; ++e) {
      const CoEff& f = w->eff[e];
      if (f.j < i && v.kind[f.j] == K_LIMIT && load_ev(&c.ev[c.base + f.j]).account == a)
        for (int q = 0; q < 6; ++q) st[q] += (unsigned long long)f.d[q];
    }
#endif
    // co_admits on that state with the limit's own fills (tc.cuh, lanes.cuh walk_co_admits)
    const uint32_t f0 = v.opb[i], nf = v.cnt[i];
    __int128 dl = 0, dc = 0;
    long long self_lots = 0, self_cost = 0;
    uint32_t freed = 0, filled = 0;
    for (uint32_t f = f0; f < f0 + nf; ++f) {
      const uint64_t* fw = reinterpret_cast<const uint64_t*>(&c.fills[f]);
      const uint32_t ma = uint32_t(fw[1]), p = uint32_t(fw[1] >> 32), q = uint32_t(fw[2]);
      if (ma == a) { self_lots += q; self_cost += (long long)q * p; }
      else { __int128 lots = x.side == BID ? (__int128)q : -(__int128)q; dl += lots; dc -= lots * p * CO_K; }
      freed += v.ffree[f]; filled += q;
    }
    CoAgg g{(long long)st[2], (long long)st[3], (long long)st[4], (long long)st[5]};
    if (x.side == BID) { g.ask_lots -= self_lots; g.ask_cost -= self_cost; }  // opp == ASK
    else { g.bid_lots -= self_lots; g.bid_cost -= self_cost; }
    const uint32_t remaining = x.qty - filled;
    if (remaining && w->livepre[i] - (long long)freed < (long long)ORDERS) co_agg_add(g, x.side, remaining, x.price);
    const __int128 nn = (__int128)(long long)st[0] + dl, cc = (__int128)(long long)st[1] + dc;
    uint8_t why = OK;
    if (nn > INT64_MAX || nn < INT64_MIN || cc > INT64_MAX || cc < INT64_MIN) why = ARITHMETIC_OVERFLOW;
    else if (co_free(int64_t(nn), int64_t(cc), g) < 0) why = COLLATERAL_SHORT;
#ifdef TC_CO_BREAK_NO_VERIFY
    why = OK;  // Broken build (K7): the speculation never checked
#endif
    if (why != OK) atomicMin(&w->first, i);
  }
  gsync(c);
  if (gt == 0) w->checked++;
#if TC_CO_TRACE_MARGIN && TC_CO_TRACE_MARGIN_COMPARE
  if (traced) {
    if (!gt && w->first != trace_first) atomicAdd(tc_co_trace_counts + 5, 1ull);
    return trace_first;
  }
#endif
  return *reinterpret_cast<volatile uint32_t*>(&w->first);
}
// Every effect of an admitted segment, applied to home (64-bit adds: the same values in any order).
static __device__ __noinline__ void co_apply(Ctx& c) {
  CoWork* w = c.co; MarketState* m = c.m;
  const uint32_t E = w->off[ACCOUNTS];
  for (uint32_t e = c.gt; e < E; e += c.G) {
    const CoEff& f = w->eff[e];
    unsigned long long* b = reinterpret_cast<unsigned long long*>(&m->accounts[f.acct]);
    unsigned long long* g = reinterpret_cast<unsigned long long*>(&m->agg[f.acct]);
    if (f.d[0]) atomicAdd(&b[0], (unsigned long long)f.d[0]);
    if (f.d[1]) atomicAdd(&b[1], (unsigned long long)f.d[1]);
    for (int q = 0; q < 4; ++q) if (f.d[2 + q]) atomicAdd(&g[q], (unsigned long long)f.d[2 + q]);
  }
  gsync(c);
}
#endif
#if TC_CO_CAPACITY_TILES
#include "capacity_trace.cuh"
#if TC_CO_BILATERAL_TICK
#include "bilateral_tick.cuh"
#endif
#endif
#if TC_CO_FIVE_STACK
#include "five_stack.cuh"
#endif
#include "contested/ip_core.cuh"
}  // namespace ip

namespace ip {
// b20: the level visits a segment's first evaluation may need, estimated before its setup
// (scheduling only). Price levels that may supply a match: the opening book's occupied
// levels and the segment's own limits' levels. An ask level counts when some bid of the
// segment is at or above it, a bid level when some ask is at or below it (arrival order is
// ignored, so it over-counts): this sees the remainders that rest at the touch inside the
// segment with opposite limits reaching them, and every level a sweep may cross.
constexpr uint32_t EST_MAX = 16;  // structured stream (3 seeds, M): converged segments estimated 0 to 16, abandoned 21 to 123
static __device__ __noinline__ uint32_t est_visits(Ctx& c) {
  View& v = c.v;
  const MarketState* m = c.m;
  const uint32_t gt = c.gt, G = c.G, n = c.n;
  for (uint32_t l = gt; l < LEVELS; l += G) v.supplied[l] = m->levels[l / TICKS][l % TICKS].head != NIL;
  if (gt == 0) { v.sync[13] = 0; v.sync[14] = NONE; v.sync[15] = 0; }
  gsync(c);
#if TC_PACKED_VISIT_REDUCTION
  uint32_t bid_max = 0, ask_min = NONE;
#endif
  for (uint32_t i = gt; i < n; i += G) {
    if (c.reasons[c.base + i] != OK || c.ev[c.base + i].op != OP_LIMIT) continue;
    uint32_t side = c.ev[c.base + i].side, p = c.ev[c.base + i].price;
    v.supplied[side * TICKS + p] = 1;
#if TC_PACKED_VISIT_REDUCTION
    if (side == BID) bid_max = max(bid_max, p + 1); else ask_min = min(ask_min, p);
#else
    if (side == BID) atomicMax(&v.sync[13], p + 1); else atomicMin(&v.sync[14], p);
#endif
  }
#if TC_PACKED_VISIT_REDUCTION
  const uint32_t mask = __activemask();
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t highest_bid = __reduce_max_sync(mask, bid_max);
  const uint32_t lowest_ask = __reduce_min_sync(mask, ask_min);
  if (lane == uint32_t(__ffs(mask) - 1)) {
    if (highest_bid) atomicMax(&v.sync[13], highest_bid);
    if (lowest_ask != NONE) atomicMin(&v.sync[14], lowest_ask);
  }
#endif
  gsync(c);
  const uint32_t bmax = __ldcg(&v.sync[13]), amin = __ldcg(&v.sync[14]);
  uint32_t cnt = 0;
  for (uint32_t l = gt; l < LEVELS; l += G) {
    if (!__ldcg(&v.supplied[l])) continue;
    uint32_t p = l % TICKS;
    cnt += l / TICKS == ASK ? (p + 1 <= bmax) : (amin != NONE && p >= amin);
  }
#if TC_PACKED_VISIT_REDUCTION
  const uint32_t active = __activemask();
  const uint32_t visits = __reduce_add_sync(active, cnt);
  if (visits && lane == uint32_t(__ffs(active) - 1)) atomicAdd(&v.sync[15], visits);
#else
  if (cnt) atomicAdd(&v.sync[15], cnt);
#endif
  gsync(c);
  const uint32_t r = __ldcg(&v.sync[15]);
  gsync(c);
  return r;
}
}  // namespace ip
}  // namespace tc::engine
#endif
