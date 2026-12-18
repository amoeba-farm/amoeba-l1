// VM intents are whole-grid. Opening orders in the clearing auction carry
// their original range, including two orders belonging to the same trader.
struct WormRangeAccount {
  RangeClaim claims[RG_MAX_CLAIMS];
  RgHolds holds;
  CoAgg agg;
  __int128 prem;
  bool changed;
};
struct WormRangeWork {
  WormRangeAccount accounts[tc_worm::coreb::ACCOUNTS];
  int64_t slope_changes[TICKS];
};
__device__ WormRangeWork worm_grid_ranges, worm_scalar_ranges;

static __device__ __noinline__ tc_worm::coreb::Outcome worm_range_commit(
    tc_worm::coreb::Bank& bank, WormVmMarket& view, tc_worm::coreb::Work& w, const tc_worm::coreb::TickRecord& rec,
    WormRangeWork& work) {
  namespace vm = tc_worm::coreb;
  MarketState& m = view.m;
  if ((!m.pool_e_bound && !m.ranged_resting) || w.release_only) return vm::tick_commit(bank, view, w, rec);
  auto& scratch = work.accounts;
  const int64_t k = market_k(m);
  const unsigned pool = m.rterms.pool;
  auto range = [&](const vm::TOrder& o) -> uint32_t { return o.fresh ? 0 : w.mkt[o.origin].range; };
  for (unsigned i = 0; i < w.n_accts; ++i) {
    auto& x = scratch[i]; x = {};
    for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) x.claims[j] = m.claims[w.accts[i].slot][j];
  }
  for (unsigned i = 0; i < w.n_final; ++i) if (!w.dropped[i]) {
    const auto& o = w.ord[w.fin[i]];
    auto& x = scratch[o.acct];
    const auto r = range(o);
    if (r) {
      if (!rg_hold_delta(x.holds, r, o.side, o.size)) return vm::refused(vm::T_OVERFLOW);
      x.prem += o.size * rg_rest_prem(r, uint32_t(o.price / k), o.side, m.rterms, k);
    } else co_agg_add(x.agg, o.side, o.size, o.price / k);
  }
  for (unsigned i = 0; i < w.n_fills; ++i)
    for (unsigned side = 0; side < 2; ++side) {
      const auto& f = w.fills[i]; const auto& o = w.ord[f.order[side]];
      if (!rg_hold_delta(scratch[o.acct].holds, range(o), side, f.size)) return vm::refused(vm::T_OVERFLOW);
    }
  __int128 pool_cash = 0;
  auto& diff = work.slope_changes;
  __builtin_memset(diff, 0, sizeof(diff));
  int64_t base = m.pool_pay_at_0, wg = m.pool_wg_net;
  uint64_t bound = m.pool_e_bound;
  for (unsigned i = 0; i < w.n_fills; ++i) {
    const auto& f = w.fills[i];
    if (!(range(w.ord[f.order[0]]) || range(w.ord[f.order[1]]))) continue;
    if (pool >= ACCOUNTS) return vm::refused(vm::T_INVALID_INPUT);
    for (unsigned side = 0; side < 2; ++side) {
      const auto& o = w.ord[f.order[side]];
      const auto r = range(o);
      auto& x = scratch[o.acct];
      auto& row = w.accts[o.acct].row;
      const int64_t n = side == BID ? f.size : -f.size;
      __int128 pay = rg_cash(r, rec.clearing_tick, n, m.rterms, k);
      if (r) {
        rg_hold_delta(x.holds, r, side, -f.size);
        int64_t redeemed = 0;
        if (rg_plan_net(x.claims, r, n, x.holds, redeemed)) return vm::refused(vm::T_OVERFLOW);
        pay -= (__int128)redeemed * k;
        row.net_lots -= n;
        const __int128 c = (__int128)row.collateral + (__int128)n * w.clearing - pay;
        if (!rg_i64(c)) return vm::refused(vm::T_OVERFLOW);
        row.collateral = int64_t(c);
        base += (n < 0 ? -n * rg_width(r) : 0) - redeemed;
        bound += rg_abs(n) * rg_width(r) - 2 * redeemed;
        x.changed = true;
      } else wg += n;
      diff[rg_lo(r)] += n; diff[rg_hi(r)] -= n;
      pool_cash += pay;
    }
  }
  bound += (rg_abs(wg) - rg_abs(m.pool_wg_net)) * RG_T;
  int64_t peak = base, liability = base, slope = 0;
  for (unsigned t = 0; t < RG_T; ++t) {
    slope += diff[t]; diff[t] = slope;
    liability += slope + m.pool_slope[t];
    if (liability > peak) peak = liability;
  }
  __int128 pool_free = 0;
  if (pool < ACCOUNTS)
    pool_free = co_free_at(k, m.accounts[pool].net_lots, m.accounts[pool].collateral, m.agg[pool]);
  for (unsigned i = 0; i < w.n_accts; ++i) {
    const auto& a = w.accts[i]; const auto& x = scratch[i];
    const __int128 free = co_free_at(k, a.row.net_lots, a.row.collateral, x.agg) - x.prem;
    if (a.slot == pool) pool_free = free;
    else if (free < 0) return vm::refused(vm::T_OVERFLOW);
  }
  if (pool_free + pool_cash < (__int128)k * peak) return vm::refused(vm::T_OVERFLOW);
  const auto outcome = vm::tick_commit(bank, view, w, rec);
  if (outcome.cls) return outcome;
  if (pool_cash) {
    m.accounts[pool].collateral = int64_t((__int128)m.accounts[pool].collateral + pool_cash);
    merkle::touch_account(view.kept.trees, pool);
  }
  for (unsigned i = 0; i < w.n_accts; ++i) if (scratch[i].changed) {
    const unsigned a = w.accts[i].slot;
    const bool was = rg_flag(&m, a);
    for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) m.claims[a][j] = scratch[i].claims[j];
    rg_track(&m, a, was);
    merkle::touch_range(view.kept.trees, a);
  }
  for (unsigned t = 0; t < RG_T; ++t) m.pool_slope[t] += diff[t];
  m.pool_pay_at_0 = base; m.pool_wg_net = wg; m.pool_e_bound = bound;
  return outcome;
}
