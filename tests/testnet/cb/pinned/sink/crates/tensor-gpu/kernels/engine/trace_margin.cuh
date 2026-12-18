#pragma once
// Included in engine::ip after the speculative FIFO trace and CoWrappingAdd.
// Diagnostics: resolved segments/events, resolved segments with a refusal,
// ordinary-verifier fallbacks, ordinary-verifier events, first-cut mismatches in compare mode.
__device__ unsigned long long tc_co_trace_counts[6];
#if TC_CO_TRACE_MARGIN_AB
// Setup for an isolated fixture A/B on this exact module, between runs.
__device__ uint32_t tc_co_trace_selected = 1;
extern "C" __global__ void tc_co_trace_margin_select(uint32_t enabled) {
  if (!blockIdx.x && !threadIdx.x) tc_co_trace_selected = enabled != 0;
}
#endif
extern "C" __global__ void tc_co_trace_margin_read(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) {
    for (unsigned i = 0; i < 6; ++i) out[i] = tc_co_trace_counts[i];
#if !TC_CO_TRACE_MARGIN_COMPARE
    out[5] = UINT64_MAX; // the ordinary first cut was not computed for comparison
#endif
  }
}

// An event has one total change to each account even if the account filled
// both as maker and as taker. Scatter these into a dense table only when the
// active accounts x event rows fit scratch and are proportional to the trace.
static __device__ __noinline__ bool co_trace_margin(Ctx& c, uint32_t effects, uint32_t& first) {
#if TC_CO_TRACE_MARGIN_AB
  if (!tc_co_trace_selected) return false;
#endif
  auto& w = *c.co;
  gsync(c); // effect scatter is complete; its account cursors may now be reused
  const P2 active = bscan(c, ACCOUNTS, P2{}, Add{}, [&](uint32_t a) { return P2{w.cnt[a] != 0, 0}; },
      [&](uint32_t a, P2 before) { w.cur[a] = w.cnt[a] ? uint32_t(before.a) : NONE; });
  const uint64_t cells = uint64_t(active.a) * c.n;
  bool invalid = cells > w.cap || cells > uint64_t(c.n) + 4ull * effects;
  for (uint32_t a = c.gt; a < ACCOUNTS && !invalid; a += c.G) {
    const auto& g = c.m->agg[a];
    constexpr int64_t max_lots = int64_t(ORDERS) * UINT32_MAX;
    if (g.bid_lots < 0 || g.bid_lots > max_lots || g.ask_lots < 0 || g.ask_lots > max_lots ||
        g.bid_cost < 0 || g.bid_cost > (__int128)CO_TOP * g.bid_lots ||
        g.ask_cost < 0 || g.ask_cost > (__int128)CO_TOP * g.ask_lots) invalid = true;
  }
  if (gor(c, invalid)) {
    if (!c.gt) { atomicAdd(tc_co_trace_counts + 3, 1ull); atomicAdd(tc_co_trace_counts + 4, (unsigned long long)c.n); }
    return false;
  }
  const uint32_t size = uint32_t(cells);
  for (uint32_t s = c.gt; s < size; s += c.G)
    for (unsigned j = 0; j < 4; ++j) w.prefix[s].d[j] = 0;
  gsync(c);
  for (uint32_t e = c.gt; e < effects; e += c.G) {
    const auto& f = w.eff[e];
    auto* d = w.prefix[w.cur[f.acct] * c.n + f.j].d;
    // Net, cash, bid reservation and ask obligation in tick-lots.
    const long long dv[4] = {f.d[0], f.d[1], f.d[3], CO_TOP * f.d[4] - f.d[5]};
    for (unsigned j = 0; j < 4; ++j) if (dv[j]) atomicAdd(&d[j], (unsigned long long)dv[j]);
  }
  gsync(c);
  bscan(c, size, P2{}, CoWrappingAdd{},
      [&](uint32_t s) { return P2{(long long)w.prefix[s].d[0], (long long)w.prefix[s].d[1]}; },
      [&](uint32_t s, P2 before) { w.prefix[s].d[4] = before.a; w.prefix[s].d[5] = before.b; });
  bscan(c, size, P2{}, CoWrappingAdd{},
      [&](uint32_t s) { return P2{(long long)w.prefix[s].d[2], (long long)w.prefix[s].d[3]}; },
      [&](uint32_t s, P2 before) { w.order[0][s] = before.a; w.order[1][s] = before.b; });

  for (uint32_t i = c.gt; i < c.n; i += c.G) {
    if (c.v.kind[i] != K_LIMIT) continue;
    const uint32_t a = load_ev(&c.ev[c.base + i]).account, key = w.cur[a];
    if (key == NONE) {
      // No staged effect on this account anywhere, e.g. a dropped remainder.
      if (co_free_of(c.m, a) < 0) atomicMin(&w.first, i);
      continue;
    }
    const uint32_t base = key * c.n, s = base + i;
    const auto* d = w.prefix[s].d;
    const auto& row = c.m->accounts[a];
    const auto& agg = c.m->agg[a];
    const auto* start = w.prefix[base].d;
    // Until the first failure the pre-event row is an exact stored i64.
    // One order's signed net/cash deltas fit i64 by its u32 quantity.
    // Adding those in i128 also recognizes a hypothetical overflow on this event.
    const __int128 net = (__int128)(long long)((unsigned long long)row.net_lots + d[4] - start[4]) + (long long)d[0];
    const __int128 cash = (__int128)(long long)((unsigned long long)row.collateral + d[5] - start[5]) + (long long)d[1];
    const long long bid = (long long)((unsigned long long)agg.bid_cost + w.order[0][s] - w.order[0][base] + d[2]);
    const long long ask = (long long)((unsigned long long)(CO_TOP * agg.ask_lots - agg.ask_cost)
                                   + w.order[1][s] - w.order[1][base] + d[3]);
    if (net < INT64_MIN || net > INT64_MAX || cash < INT64_MIN || cash > INT64_MAX ||
        cash < (__int128)market_k(*c.m) * bid || cash + (__int128)market_k(*c.m) * (CO_TOP * net - ask) < 0)
      atomicMin(&w.first, i);
  }
  gsync(c);
  first = *reinterpret_cast<volatile uint32_t*>(&w.first);
  if (!c.gt) {
    atomicAdd(tc_co_trace_counts, 1ull); atomicAdd(tc_co_trace_counts + 1, (unsigned long long)c.n);
    if (first != NONE) atomicAdd(tc_co_trace_counts + 2, 1ull);
  }
  return true;
}
