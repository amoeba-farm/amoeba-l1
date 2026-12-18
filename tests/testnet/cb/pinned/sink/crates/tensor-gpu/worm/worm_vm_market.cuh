// Included inside tc::auth.
// The market as coreb sees it (coreb/API.md, "Market view"): every write keeps the account's resting sums (co_agg_add)
// and marks the kept trees, as apply_worm's book writes do.
struct WormVmMarket {
  MarketState& m;
  merkle::Kept& kept;
#if TC_RELIST
  TC_FN int64_t tick_k() const { return market_k(m); }
#endif
  // A futures market (coreb tick.cuh FuturesKind: Core B's grid, its capped claim; the tick's k under TC_RELIST).
  TC_FN tc_worm::coreb::FuturesKind kind() const { return {}; }
  TC_FN uint64_t executed() const { return m.executed; }
  TC_FN void set_executed(uint64_t e) { m.executed = e; }
  TC_FN tc_worm::coreb::Funded row(uint32_t a) const {
    if (a >= ACCOUNTS) return {0, 0};
#if TC_COLLATERAL
#if TC_RELIST
    return {m.accounts[a].net_lots, m.accounts[a].collateral, market_k(m)};
#else
    return {m.accounts[a].net_lots, m.accounts[a].collateral};
#endif
#else
    return {m.accounts[a].net_lots, m.accounts[a].cash_ticks};
#endif
  }
  TC_FN void set_row(uint32_t a, tc_worm::coreb::Funded r) {
    if (a >= ACCOUNTS) return;
    m.accounts[a].net_lots = r.net_lots;
#if TC_COLLATERAL
    m.accounts[a].collateral = r.collateral;
#else
    m.accounts[a].cash_ticks = r.collateral;
#endif
    merkle::touch_account(kept.trees, a);
  }
  TC_FN uint32_t live() const { return m.live; }
  TC_FN uint32_t capacity() const { return ORDERS; }
  template<class F> TC_FN void each(F f) const {
    for (uint32_t u = 0; u < units(); ++u) each_unit(u, f);
  }
  // The book in independent parts for the tick's lanes (coreb tick_prepare_lanes): one price level each, both sides.
  TC_FN uint32_t units() const { return 2u * TICKS; }
  template<class F> TC_FN void each_unit(uint32_t u, F f) const {
    const uint32_t side = u / TICKS, tick = u % TICKS;
    if (side > 1) return;
    for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next) {
      const Order& o = m.orders[at];
      tc_worm::coreb::CbOrder c{};
      c.position = o.position; c.account = o.account; c.side = uint8_t(side); c.tick = uint16_t(tick);
      c.remaining = o.remaining;
#if TC_RANGES
      c.range = m.order_range[at];
#endif
      f(c);
    }
  }
  TC_FN uint32_t slot_of(uint64_t position, uint8_t side, uint16_t tick) const {
    if (side > 1 || tick >= TICKS) return NIL;
    for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next)
      if (m.orders[at].position == position) return at;
    return NIL;
  }
  TC_FN bool find(uint64_t position, uint8_t side, uint16_t tick, tc_worm::coreb::CbOrder& out) const {
    const uint32_t at = slot_of(position, side, tick);
    if (at == NIL) return false;
    out.position = position; out.account = m.orders[at].account; out.side = side; out.tick = tick;
    out.remaining = m.orders[at].remaining;
#if TC_RANGES
      out.range = m.order_range[at];
#endif
    return true;
  }
  TC_FN void remove(const tc_worm::coreb::CbOrder& c) {
    const uint32_t at = slot_of(c.position, c.side, c.tick);
    if (at == NIL) return;
#if TC_COLLATERAL
#if TC_RANGES
    if (c.range) {
      m.prem[c.account] -= int64_t(m.orders[at].remaining * rg_rest_prem(c.range, c.tick, c.side, m.rterms, market_k(m)));
      m.order_range[at] = 0; --m.ranged_resting;
    } else
#endif
    co_agg_add(m.agg[m.orders[at].account], c.side, -int64_t(m.orders[at].remaining), c.tick);
#endif
    unlink_order(&m, c.side, c.tick, at);
    merkle::touch_level(kept.trees, c.side, c.tick);
  }
  TC_FN void set_remaining(const tc_worm::coreb::CbOrder& c, uint32_t remaining) {
    const uint32_t at = slot_of(c.position, c.side, c.tick);
    if (at == NIL) return;
    if (!remaining) { remove(c); return; }
#if TC_COLLATERAL
#if TC_RANGES
    if (c.range) {
      m.prem[c.account] -= int64_t((m.orders[at].remaining - remaining) * rg_rest_prem(c.range, c.tick, c.side, m.rterms, market_k(m)));
    } else
#endif
    co_agg_add(m.agg[m.orders[at].account], c.side, int64_t(remaining) - int64_t(m.orders[at].remaining), c.tick);
#endif
    m.orders[at].remaining = remaining;
    merkle::touch_level(kept.trees, c.side, c.tick);
  }
  // Rest at the tail of its level, as tc::do_limit rests a remainder.
  TC_FN bool append(const tc_worm::coreb::CbOrder& c) {
    if (m.free_head == NIL || m.live >= ORDERS || c.side > 1 || c.tick >= TICKS || c.account >= ACCOUNTS) return false;
    const uint32_t at = m.free_head;
    Order* order = &m.orders[at];
    m.free_head = order->next;
    Level* lv = &m.levels[c.side][c.tick];
    order->position = c.position; order->account = c.account; order->remaining = c.remaining;
    order->next = NIL; order->prev = lv->tail;
    if (lv->tail != NIL) m.orders[lv->tail].next = at; else lv->head = at;
    lv->tail = at;
    m.live++;
    if (c.side == BID) { if (m.best_bid == NIL || c.tick > m.best_bid) m.best_bid = c.tick; }
    else if (m.best_ask == NIL || c.tick < m.best_ask) m.best_ask = c.tick;
#if TC_COLLATERAL
    co_agg_add(m.agg[c.account], c.side, int64_t(c.remaining), c.tick);
#endif
    merkle::touch_level(kept.trees, c.side, c.tick);
    return true;
  }
};
