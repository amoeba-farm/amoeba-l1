// Included inside tc, after the whole-grid collateral primitives.
TC_FN bool rg_i64(__int128 n) { return n >= INT64_MIN && n <= INT64_MAX; }

TC_RG_OUTLINE bool rg_rebuild_exposure(MarketState* m) {
  __int128 wg = 0, base = 0, bound = 0;
  m->ranged = 0;
  __builtin_memset(m->pool_slope, 0, sizeof(m->pool_slope));
  for (unsigned a = 0; a < ACCOUNTS; ++a) {
    wg += m->accounts[a].net_lots;
    bool active = false;
    for (const RangeClaim& c : m->claims[a]) {
      if ((c.lots == 0) != (c.range == 0)) return false;
      if (!c.range) continue;
      if (rg_bad(c.range, 0) || a == m->rterms.pool || !rg_has_pool(m->rterms)) return false;
      active = true;
      const int64_t w = rg_width(c.range);
      bound += w * rg_abs(c.lots);
      if (c.lots < 0) base -= w * c.lots;
      // Difference array during rebuild. Integrate once after the account pass.
      m->pool_slope[rg_lo(c.range)] += c.lots;
      m->pool_slope[rg_hi(c.range)] -= int64_t(c.lots);
    }
    m->ranged += active;
  }
  bound += (wg < 0 ? -wg : wg) * RG_T;
  if (!rg_i64(bound) || !rg_i64(base) || !rg_i64(wg)) return false;
  int64_t slope = int64_t(wg);
  for (unsigned t = 0; t < RG_T; ++t) {
    slope += m->pool_slope[t];
    m->pool_slope[t] = slope;
  }
  m->pool_slope[RG_T] = 0;
  m->pool_pay_at_0 = int64_t(base);
  m->pool_wg_net = int64_t(wg);
  m->pool_e_bound = uint64_t(bound);
  return true;
}

TC_RG_OUTLINE bool rg_read_holds(const MarketState* m, uint32_t a, RgHolds& h) {
  for (unsigned side = 0; side < 2; ++side)
    for (unsigned p = 0; p < TICKS; ++p) {
      unsigned steps = 0;
      for (unsigned i = m->levels[side][p].head; i != NIL; i = m->orders[i].next) {
        if (i >= ORDERS || ++steps > ORDERS) return false;
        if (m->orders[i].account == a &&
            !rg_hold_delta(h, m->order_range[i], side, m->orders[i].remaining)) return false;
      }
    }
  return true;
}

TC_FN RgHolds rg_book_holds(const MarketState* m, uint32_t a) {
  RgHolds h{};
  if (m->ranged_resting) rg_read_holds(m, a, h);
  return h;
}

// Exact-window scratch. Each live (account, range) uses one node, hence
// there are never more nodes than resting slots. Only the ordered owner
// changes the lists after the parallel opening snapshot.
struct RgHoldNode {
  uint32_t range, next;
  int64_t qty[2];
};
struct RgExactCache {
  uint32_t *heads, *spares, spare_count;
  RgHoldNode* nodes;
  int64_t* slot_rate;
  int64_t rate;

  TC_FN RgHolds holds(uint32_t a) const {
    RgHolds h{};
    unsigned j=0;
    for (uint32_t i=heads[a]; i; i=nodes[i-1].next, ++j) {
      const auto& n=nodes[i-1];
      h.range[j]=n.range;
      h.qty[j][0]=n.qty[0]; h.qty[j][1]=n.qty[1];
    }
    return h;
  }
  TC_FN void delta(uint32_t a, uint32_t r, uint32_t side, int64_t qty) {
    uint32_t* link=&heads[a];
    while (*link && nodes[*link-1].range!=r) link=&nodes[*link-1].next;
    if (!*link) {
      *link=spares[--spare_count]+1;
      nodes[*link-1]={r,0,{0,0}};
    }
    auto& n=nodes[*link-1];
    n.qty[side]+=qty;
    if (!n.qty[0] && !n.qty[1]) {
      spares[spare_count++]=*link-1;
      *link=n.next;
    }
  }
};

template<class Fill>
TC_FN uint32_t rg_walk(const MarketState* m, const TxVector* tx, uint32_t& freed, Fill fill) {
  const unsigned opp = tx->side ^ 1;
  unsigned rem = tx->qty;
  for (unsigned p = opp == ASK ? m->best_ask : m->best_bid;
       rem && p < TICKS && (opp == ASK ? p <= tx->price : p >= tx->price);
       p = opp == ASK ? p + 1 : p - 1) {
    for (unsigned i = m->levels[opp][p].head; i != NIL && rem; i = m->orders[i].next) {
      const uint32_t avail = m->orders[i].remaining, take = rem < avail ? rem : avail;
      fill(i, p, take);
      rem -= take;
      freed += take == avail;
    }
  }
  return rem;
}

// Projection excluding all redemptions. Each redemption reduces the pool's
// cash and every point of its liability by the same number of atoms.
TC_RG_OUTLINE bool rg_pool_covers_order(const MarketState* m, const TxVector* tx, __int128 cash_free,
                                __int128 gross_bound, __int128 gross_base) {
  const int64_t k = market_k(*m);
  if (cash_free >= k * gross_bound) return true;
  if (cash_free < k * gross_base) return false;
  // Admission can inspect the same opening from multiple lanes. Keep a small
  // private strip of edge deltas; carry the slope across gaps and revisit the
  // fills only at the next endpoint beyond this strip.
  constexpr unsigned strip = 64;
  int64_t slope = 0;
  for (unsigned first = 0; first < RG_T;) {
    int64_t diff[strip] = {};
    unsigned next = RG_T;
    auto edge = [&](unsigned tick, int64_t delta) {
      if (tick < first) return;
      if (tick - first < strip) diff[tick - first] += delta;
      else if (tick < next) next = tick;
    };
    uint32_t ignored = 0;
    rg_walk(m, tx, ignored, [&](unsigned i, unsigned, unsigned q) {
      const uint32_t rt = tx->pad, rm = m->order_range[i];
      if (rt == rm) return;
      const int64_t n = tx->side == BID ? q : -int64_t(q);
      edge(rg_lo(rt), n); edge(rg_hi(rt), -n);
      edge(rg_lo(rm), -n); edge(rg_hi(rm), n);
    });
    for (unsigned t = first; t < next; ++t) {
      if (t - first < strip) slope += diff[t - first];
      gross_base += m->pool_slope[t] + slope;
      if (cash_free < k * gross_base) return false;
    }
    first = next;
  }
  return true;
}

template<bool Cached=false>
TC_RG_OUTLINE uint8_t rg_admits(const MarketState* m, const TxVector* tx, uint32_t capacity, const RgExactCache* cache=nullptr) {
  const uint32_t a = tx->account, pool = m->rterms.pool, rt = tx->pad, opp = tx->side ^ 1;
  const int64_t k = market_k(*m);
  RangeClaim slots[RG_MAX_CLAIMS];
  RgHolds held{};
  bool projected_claims = false;
  auto project_claims = [&]() {
    if (!projected_claims) {
      for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) slots[j] = m->claims[a][j];
      held = Cached ? cache->holds(a) : rg_book_holds(m, a);
      projected_claims = true;
    }
  };
  CoAgg agg = m->agg[a], pg{};
  if (pool < ACCOUNTS) pg = m->agg[pool];
  __int128 net = m->accounts[a].net_lots, cash = m->accounts[a].collateral, prem = m->prem[a];
  __int128 pool_net = 0, pool_cash = 0, wg = m->pool_wg_net;
  __int128 bound = m->pool_e_bound - rg_abs(m->pool_wg_net) * RG_T, base = m->pool_pay_at_0;
  bool mixed = false;
  uint8_t reason = OK;
  unsigned freed = 0;
  const unsigned rem = rg_walk(m, tx, freed, [&](unsigned i, unsigned p, unsigned q) {
    if (reason) return;
    const unsigned maker = m->orders[i].account, rm = m->order_range[i];
    if (a == maker) {
      if (rm) {
        project_claims();
        rg_hold_delta(held, rm, opp, -int64_t(q));
        prem -= q * (Cached ? (__int128)cache->slot_rate[i] : rg_rest_prem(rm, p, opp, m->rterms, k));
      } else co_agg_add(agg, opp, -int64_t(q), p);
    }
    if (pool == maker) co_agg_add(pg, opp, -int64_t(q), p);
    if (!(rt || rm) && a == maker) return;
    if ((rt || rm) && pool >= ACCOUNTS) { reason = POOL_SHORT; return; }
    mixed |= (rt || rm);
    for (unsigned leg = 0; leg < 2; ++leg) {
      const unsigned who = leg ? maker : a, r = leg ? rm : rt;
      const int64_t n = (tx->side ^ leg) == BID ? q : -int64_t(q);
      const __int128 pay = rg_cash(r, p, n, m->rterms, k);
      if (rt || rm) pool_cash += pay;
      if (who == pool) { pool_cash -= pay; pool_net += n; }  // pool orders are whole-grid
      if (r) {
        bound += rg_abs(n) * rg_width(r);
        if (n < 0) base -= n * rg_width(r);
      } else wg += n;
      if (who == a) {
        cash -= pay;
        if (!r) net += n;
        else {
          project_claims();
          int64_t redeemed = 0;
          reason = rg_plan_net(slots, r, n, held, redeemed);
          if (reason) return;
          cash += (__int128)redeemed * k;
        }
      }
    }
  });
  if (reason) return reason;
  if (rem && m->live - freed < capacity) {
    if (rt) {
      project_claims();
      if (!rg_hold_delta(held, rt, tx->side, rem)) return RANGE_BUSY;
      reason = rg_holds_fit(slots, held);
      if (reason) return reason;
      prem += rem * (Cached ? (__int128)cache->rate : rg_rest_prem(rt, tx->price, tx->side, m->rterms, k));
    } else co_agg_add(agg, tx->side, rem, tx->price);
  }
  if (!rg_i64(cash) || !rg_i64(net) || !rg_i64(prem)) return ARITHMETIC_OVERFLOW;
  if (a != pool && co_free_at(k, int64_t(net), int64_t(cash), agg) < prem) return COLLATERAL_SHORT;
  if (pool < ACCOUNTS && (a == pool || mixed)) {
    // Add the projected wide cash separately: gross cash includes all funds
    // redeemed into makers' rows and need not fit a stored balance.
    const auto& b = m->accounts[pool];
    if (!rg_i64(b.net_lots + pool_net)) return ARITHMETIC_OVERFLOW;
    const __int128 f = co_free_at(k, int64_t(b.net_lots + pool_net), b.collateral, a == pool ? agg : pg)
                       - m->prem[pool] + pool_cash;
    bound += (wg < 0 ? -wg : wg) * RG_T;
    if (!rg_pool_covers_order(m, tx, f, bound, base)) return a == pool ? COLLATERAL_SHORT : POOL_SHORT;
  }
  return OK;
}

template<bool Cached=false>
TC_RG_OUTLINE void rg_fill(MarketState* m, const TxVector* tx, unsigned i, unsigned p, unsigned q, Touched* touched, RgExactCache* cache=nullptr) {
  const unsigned a = tx->account, maker = m->orders[i].account, rt = tx->pad, rm = m->order_range[i];
  const unsigned pool = m->rterms.pool, opp = tx->side ^ 1;
  const int64_t k = market_k(*m);
  __int128 to_pool = 0;
  const int64_t old_wg = m->pool_wg_net;
  for (unsigned leg = 0; leg < 2; ++leg) {
    const unsigned who = leg ? maker : a, r = leg ? rm : rt;
    const int64_t n = (tx->side ^ leg) == BID ? q : -int64_t(q);
    __int128 paid = rg_cash(r, p, n, m->rterms, k);
    if (r) {
      const bool was = rg_flag(m, who);
      RgHolds held = Cached ? cache->holds(who) : rg_book_holds(m, who);
      if (who == maker) rg_hold_delta(held, rm, opp, -int64_t(q));
      int64_t redeemed = 0;
      rg_plan_net(m->claims[who], r, n, held, redeemed);
      paid -= (__int128)redeemed * k;
      m->pool_pay_at_0 += (n < 0 ? -n * rg_width(r) : 0) - redeemed;
      m->pool_e_bound += rg_abs(n) * rg_width(r) - 2 * redeemed;
      rg_track(m, who, was);
      wrote_range(touched, who);
    } else {
      m->accounts[who].net_lots += n;
      m->pool_wg_net += n;
    }
    if (rt != rm)
      for (unsigned t = rg_lo(r); t < rg_hi(r); ++t) m->pool_slope[t] += n;
    m->accounts[who].collateral = int64_t((__int128)m->accounts[who].collateral - paid);
    to_pool += paid;
    wrote_account(touched, who);
  }
  m->pool_e_bound += (rg_abs(m->pool_wg_net) - rg_abs(old_wg)) * RG_T;
  m->accounts[pool].collateral = int64_t((__int128)m->accounts[pool].collateral + to_pool);
  wrote_account(touched, pool);
  if (rm) {
    m->prem[maker] -= int64_t(q * (Cached ? (__int128)cache->slot_rate[i] : rg_rest_prem(rm, p, opp, m->rterms, k)));
    if constexpr (Cached) cache->delta(maker,rm,opp,-int64_t(q));
    if (q == m->orders[i].remaining) { m->order_range[i] = 0; --m->ranged_resting; }
  } else co_agg_add(m->agg[maker], opp, -int64_t(q), p);
}
