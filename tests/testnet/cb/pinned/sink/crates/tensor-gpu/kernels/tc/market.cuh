// Part of tc.cuh, included only from there (inside namespace tc).
// The market: init, touched accounts, best prices and order links, the market's state, the collateral and the credit line.

TC_FN void market_init(MarketState* m, uint32_t market) {
  // "amoeba/tensor/v0/market-stream" padded with NULs to 32 bytes.
  const char domain[32] = "amoeba/tensor/v0/market-stream";
  Sha256 h;
  sha_init(&h);
  sha_update(&h, domain, 32);
  sha_update(&h, &market, 4);
  sha_final(&h, m->digest);
  m->executed = 0;
  m->market = market;
#if TC_RELIST
  m->k = CO_K; m->k_pad = 0;
#endif
  m->live = 0;
  m->best_bid = NIL;
  m->best_ask = NIL;
  m->pad = 0;
  for (uint32_t s = 0; s < 2; s++) {
    for (uint32_t p = 0; p < TICKS; p++) {
      m->levels[s][p].head = NIL;
      m->levels[s][p].tail = NIL;
    }
  }
  for (uint32_t i = 0; i < ORDERS; i++) {
    Order* o = &m->orders[i];
    o->position = 0;
    o->account = 0;
    o->remaining = 0;
    o->prev = NIL;
    o->next = i + 1 < ORDERS ? i + 1 : NIL;
  }
  m->free_head = 0;
  for (uint32_t i = 0; i < ACCOUNTS; i++) {
#if TC_COLLATERAL
    m->accounts[i] = {};
    m->agg[i] = {};
#else
    m->accounts[i].net_lots = 0;
    m->accounts[i].cash_ticks = 0;
#endif
#if TC_HAS_BALANCE_PREFLIGHT
    m->preflight.projected[i] = {};
    m->preflight.touched[i] = m->preflight.marked[i] = 0;
#endif
  }
#if TC_COLLATERAL
#if TC_SPOT
  m->total_base = m->total_quote = 0;
  m->grid_lo = m->grid_step = m->grid_lot = 0;  // no grid: the genesis sets it (spot_grid_valid)
  m->roll_lots[0] = m->roll_lots[1] = m->roll_ticks[0] = m->roll_ticks[1] = 0;
#else
  m->total_collateral = 0;
#endif
  m->test_faucet = 0;
  m->co_pad = 0;
#if TC_MARKET_TRANSFER
  m->xpage=0; m->last_out=0; __builtin_memset(m->xh,0,32);
#endif
#endif
#if TC_CREDIT
  m->credit_owner = CREDIT_NONE;
  m->credit_pad = 0;
  m->credit_limit = m->short_d = m->short_r = 0;
#endif
#if TC_ORACLE_CASH
  m->oracle_in = m->oracle_out = 0;
#endif
#if TC_RANGES
  __builtin_memset(m->claims, 0, sizeof(m->claims));
  __builtin_memset(m->prem, 0, sizeof(m->prem));
  __builtin_memset(m->order_range, 0, sizeof(m->order_range));
  __builtin_memset(m->pool_slope, 0, sizeof(m->pool_slope));
  m->pool_pay_at_0 = m->pool_wg_net = m->pool_e_bound = 0;
  m->ranged = m->ranged_resting = 0;
  m->rterms = {0, 0, NIL, 0};
#endif
}

TC_FN void wrote_account(Touched* t, uint32_t account) {
  if (t) t->accounts[account / 64] |= uint64_t(1) << (account % 64);
}
TC_FN void wrote_level(Touched* t, uint32_t side, uint32_t price) {
  if (t) t->levels[side][price / 64] |= uint64_t(1) << (price % 64);
}
#if TC_RANGES
TC_FN void wrote_range(Touched* t, uint32_t account) {
  if (t) t->ranges[account / 64] |= uint64_t(1) << (account % 64);
}
TC_FN bool rg_flag(const MarketState* m, unsigned a) {
  for (const auto& c : m->claims[a]) if (c.range) return true;
  return false;
}
TC_FN void rg_track(MarketState* m, uint32_t a, bool was) {
  const bool now = rg_flag(m, a);
  if (now != was) m->ranged += now ? 1u : 0xffffffffu;
}
#endif

TC_FN void refresh_best(MarketState* m, uint32_t side) {
  if (side == BID) {
    uint32_t p = m->best_bid;
    while (p != NIL && m->levels[BID][p].head == NIL) p = p == 0 ? NIL : p - 1;
    m->best_bid = p;
  } else {
    uint32_t p = m->best_ask;
    while (p != NIL && m->levels[ASK][p].head == NIL) p = p + 1 == TICKS ? NIL : p + 1;
    m->best_ask = p;
  }
}

TC_FN void unlink_order(MarketState* m, uint32_t side, uint32_t price, uint32_t slot) {
  Level* lv = &m->levels[side][price];
  Order* o = &m->orders[slot];
  if (o->prev != NIL) m->orders[o->prev].next = o->next; else lv->head = o->next;
  if (o->next != NIL) m->orders[o->next].prev = o->prev; else lv->tail = o->prev;
  o->next = m->free_head;
  m->free_head = slot;
  m->live--;
  if (lv->head == NIL) refresh_best(m, side);
}

TC_FN bool checked_add(int64_t a, int64_t b, int64_t& result) {
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
  result = a + b;
  return true;
}

#if !TC_COLLATERAL
// (With collateral the overflow preflight is co_admits below, spec section 10.2.)
TC_FN bool project_balance(MarketState* m, uint32_t account, int64_t lots,
                           int64_t cash, uint32_t& touched) {
  auto& p = m->preflight;
  if (!p.marked[account]) {
    p.marked[account] = 1;
    p.touched[touched++] = account;
    p.projected[account] = m->accounts[account];
  }
  auto& b = p.projected[account];
  int64_t next_lots, next_cash;
  if (!checked_add(b.net_lots, lots, next_lots) ||
      !checked_add(b.cash_ticks, cash, next_cash)) return false;
  b = {next_lots, next_cash};
  return true;
}

// Read the exact price/FIFO walk before modifying it. One GPU thread owns this
// market throughout preflight and execution. An unrepresentable later fill
// rejects the whole event, including earlier fills and its resting remainder.
// The current u32 quantity and price domain bound per-event deltas below i64.
static_assert(uint64_t(UINT32_MAX) * (TICKS - 1) <= INT64_MAX, "widen preflight deltas");
TC_FN bool preflight_limit(MarketState* m, const TxVector* tx) {
  uint32_t opp = tx->side ^ 1, remaining = tx->qty, touched = 0;
  uint32_t price = opp == ASK ? m->best_ask : m->best_bid;
  bool good = true;
  while (remaining && price != NIL && (tx->side == BID ? price <= tx->price : price >= tx->price)) {
    for (uint32_t slot = m->levels[opp][price].head; slot != NIL && remaining;
         slot = m->orders[slot].next) {
      const auto& order = m->orders[slot];
      uint32_t take = remaining < order.remaining ? remaining : order.remaining;
      // Existing self-trades have zero net balance effect. Do not manufacture
      // an overflowing intermediate by debiting and crediting the same object.
      if (order.account != tx->account) {
        int64_t lots = tx->side == BID ? int64_t(take) : -int64_t(take);
        int64_t cash = lots * int64_t(price);
        if (!project_balance(m, tx->account, lots, -cash, touched) ||
            !project_balance(m, order.account, -lots, cash, touched)) {
          good = false;
          break;
        }
      }
      remaining -= take;
    }
    if (!good) break;
    price = opp == ASK ? (price + 1 == TICKS ? NIL : price + 1) : (price == 0 ? NIL : price - 1);
  }
  for (uint32_t i = 0; i < touched; ++i) m->preflight.marked[m->preflight.touched[i]] = 0;
  return good;
}

#endif
#if TC_COLLATERAL
#if TC_SPOT
// ---- The spot market (docs/markets.md) ----------------------
// A tick p costs cost(p) = lo + p * step quote units a lot of LOT base units. The resting sums are the futures' CoAgg
// unchanged, so reserved quote = bid_lots * lo + bid_cost * step (the bids' cost at their own prices) and reserved
// base = ask_lots * LOT; free = held - reserved, for each asset. Every rule keeps both frees at or above zero. Exact in
// 128 bits.
TC_FN __int128 spot_cost(const MarketState* m, __int128 lots, uint32_t price) {
  return lots * ((__int128)m->grid_lo + (__int128)price * m->grid_step);
}
TC_FN __int128 spot_free_quote(const MarketState* m, uint32_t account) {
  const CoAgg& g = m->agg[account];
  return (__int128)m->accounts[account].quote -
         ((__int128)g.bid_lots * m->grid_lo + (__int128)g.bid_cost * m->grid_step);
}
TC_FN __int128 spot_free_base(const MarketState* m, uint32_t account) {
#ifdef TC_BREAK_SPOT_ASK_UNRESERVED
  return m->accounts[account].base;  // Broken build: a resting ask reserves no base.
#else
  return (__int128)m->accounts[account].base - (__int128)m->agg[account].ask_lots * m->grid_lot;
#endif
}
// A grid the market can hold: whole steps and lots (step, LOT >= 1, which also keeps the resting sums inside i64: each
// is bounded by its asset's total), and every tick's cost and LOT within a market's total (CO_TOTAL_MAX), so a lot's
// price is representable in the rows. For the opening to check: the engine assumes it.
TC_FN bool spot_grid_valid(uint64_t lo, uint64_t step, uint64_t lot) {
  return step && lot && lot <= CO_TOTAL_MAX && lo <= CO_TOTAL_MAX && step <= (CO_TOTAL_MAX - lo) / (TICKS - 1);
}
// The term's roll input: a fill of `take` lots at `tick` joins the sums (u128, [low, high]); a self fill does not
// (the caller skips it). The roll's tick is their volume-weighted tick rounded to the nearest (ties up): with no
// counted fill, NIL (the grid stays).
TC_FN void spot_roll_add(MarketState* m, uint32_t take, uint32_t tick) {
  unsigned __int128 lots = (unsigned __int128)m->roll_lots[1] << 64 | m->roll_lots[0];
  unsigned __int128 ticks = (unsigned __int128)m->roll_ticks[1] << 64 | m->roll_ticks[0];
  lots += take;
  ticks += (unsigned __int128)take * tick;
  m->roll_lots[0] = uint64_t(lots); m->roll_lots[1] = uint64_t(lots >> 64);
  m->roll_ticks[0] = uint64_t(ticks); m->roll_ticks[1] = uint64_t(ticks >> 64);
}
// floor(n / d) for d > 0, bit by bit (no 128-bit division on the card).
TC_FN unsigned __int128 spot_div(unsigned __int128 n, unsigned __int128 d) {
  unsigned __int128 q = 0, r = 0;
  for (int i = 127; i >= 0; --i) {
    r = (r << 1) | ((n >> i) & 1);
    if (r >= d) { r -= d; q |= (unsigned __int128)1 << i; }
  }
  return q;
}
TC_FN uint32_t spot_roll_tick(const uint64_t lots_words[2], const uint64_t ticks_words[2]) {
  const unsigned __int128 lots = (unsigned __int128)lots_words[1] << 64 | lots_words[0];
  const unsigned __int128 ticks = (unsigned __int128)ticks_words[1] << 64 | ticks_words[0];
  if (!lots) return NIL;
  return uint32_t(spot_div(2 * ticks + lots, 2 * lots));   // round(ticks / lots); <= the largest tick filled
}
// The taker's admission (design section 2): a buy of q at p needs q * cost(p) <= free quote (the limit's cost is
// reserved; fills at the makers' lower prices spend less), a sell q * LOT <= free base. OK or COLLATERAL_SHORT, read
// only. Makers need no check: a fill takes from the maker's row exactly what its resting order had reserved. The row
// after any admitted event stays inside [0, the asset's total] (<= CO_TOTAL_MAX), so nothing needs an overflow check.
TC_FN uint8_t co_admits(const MarketState* m, const TxVector* tx, uint32_t capacity) {
  (void)capacity;  // the reservation is the whole order's, whether or not its remainder can rest
  if (tx->side == BID) return spot_cost(m, tx->qty, tx->price) <= spot_free_quote(m, tx->account) ? OK : COLLATERAL_SHORT;
  return (__int128)tx->qty * m->grid_lot <= spot_free_base(m, tx->account) ? OK : COLLATERAL_SHORT;
}
#else
// ---- Collateral (docs/markets.md) ----------------------
// free = collateral - k * (lock + reserve), exact in 128 bits (spec section 2):
// lock = T * max(0, -n); reserve = max(0, -bid_gain, -ask_gain).
#if TC_RELIST
TC_FN __int128 co_free_at(int64_t k, int64_t net_lots, int64_t collateral, const CoAgg& g) {
#else
#define co_free_at(k, ...) co_free(__VA_ARGS__)
TC_FN __int128 co_free(int64_t net_lots, int64_t collateral, const CoAgg& g) {
#endif
  __int128 n = net_lots;
  __int128 shortl = n < 0 ? -n : 0, longl = n > 0 ? n : 0;
  __int128 b = (__int128)g.bid_lots < shortl ? (__int128)g.bid_lots : shortl;
  __int128 bid_gain = CO_TOP * b - g.bid_cost;
#ifdef TC_BREAK_CO_NET_SIDES
  bid_gain += g.ask_cost;  // Broken build: the asks' proceeds offset the bids' cost (rulebook NetBothSides).
#endif
  __int128 over = (__int128)g.ask_lots - longl;
  __int128 ask_gain = (__int128)g.ask_cost - CO_TOP * (over > 0 ? over : 0);
  __int128 reserve = 0;
  if (-bid_gain > reserve) reserve = -bid_gain;
  if (-ask_gain > reserve) reserve = -ask_gain;
#if TC_RELIST
  return (__int128)collateral - (__int128)k * (CO_TOP * shortl + reserve);
#else
  return (__int128)collateral - (__int128)CO_K * (CO_TOP * shortl + reserve);
#endif
}
#if TC_RANGES
TC_FN uint64_t rg_pool_max_e(const MarketState* m) {
  int64_t v = m->pool_pay_at_0, peak = v;
  for (unsigned t = 0; t < RG_T; ++t) {
    v += m->pool_slope[t];
    if (v > peak) peak = v;
  }
  return uint64_t(peak);
}
TC_FN __int128 co_free_of(const MarketState* m, uint32_t a) {
  const int64_t k = market_k(*m);
  const auto& b = m->accounts[a];
  __int128 f = co_free_at(k, b.net_lots, b.collateral, m->agg[a]) - m->prem[a];
  if (a == m->rterms.pool && m->pool_e_bound) f -= (__int128)k * rg_pool_max_e(m);
  return f;
}
#else
TC_FN __int128 co_free_of(const MarketState* m, uint32_t account) {
  return co_free_at(market_k(*m), m->accounts[account].net_lots, m->accounts[account].collateral, m->agg[account]);
}
#endif  // TC_RANGES
#endif
// A resting order's lots join (lots > 0) or leave (lots < 0) its owner's sums.
TC_FN void co_agg_add(CoAgg& g, uint32_t side, int64_t lots, int64_t price) {
  if (side == BID) { g.bid_lots += lots; g.bid_cost += lots * price; }
  else { g.ask_lots += lots; g.ask_cost += lots * price; }
}
#if !TC_SPOT
// The taker's after-state, read-only (spec section 3.3): what the walk would
// fill (self-trades included) and whether the remainder could rest
// (`capacity`: live orders at most; ORDERS on the chain). OK, COLLATERAL_SHORT,
// or ARITHMETIC_OVERFLOW for an after-state outside i64 (a defence: spec 6.2).
// Makers need no check (spec 3.1). Same walk as preflight_limit.
#if TC_RANGES
#include "range_market.cuh"
// The original whole-grid preflight is also used on a book with zero ranged
// orders and no range exposure (including before the first range fill).
#define co_admits co_admits_grid
#endif
TC_FN uint8_t co_admits(const MarketState* m, const TxVector* tx, uint32_t capacity) {
  uint32_t opp = tx->side ^ 1, remaining = tx->qty, freed = 0;
  uint32_t price = opp == ASK ? m->best_ask : m->best_bid;
  __int128 dl = 0, dc = 0;
  int64_t self_lots = 0, self_cost = 0;
  while (remaining && price != NIL && (tx->side == BID ? price <= tx->price : price >= tx->price)) {
    for (uint32_t slot = m->levels[opp][price].head; slot != NIL && remaining; slot = m->orders[slot].next) {
      const Order& o = m->orders[slot];
      uint32_t take = remaining < o.remaining ? remaining : o.remaining;
      if (o.account == tx->account) {
        self_lots += take;
        self_cost += (int64_t)take * price;
      } else {
        __int128 lots = tx->side == BID ? (__int128)take : -(__int128)take;
        dl += lots;
        dc -= lots * price * market_k(*m);
      }
      if (take == o.remaining) freed++;
      remaining -= take;
    }
    price = opp == ASK ? (price + 1 == TICKS ? NIL : price + 1) : (price == 0 ? NIL : price - 1);
  }
  CoAgg g = m->agg[tx->account];
  if (opp == BID) { g.bid_lots -= self_lots; g.bid_cost -= self_cost; }
  else { g.ask_lots -= self_lots; g.ask_cost -= self_cost; }
  if (remaining && m->live - freed < capacity) co_agg_add(g, tx->side, remaining, tx->price);
  const Balance& a = m->accounts[tx->account];
  __int128 n = (__int128)a.net_lots + dl, c = (__int128)a.collateral + dc;
  if (n > INT64_MAX || n < INT64_MIN || c > INT64_MAX || c < INT64_MIN) return ARITHMETIC_OVERFLOW;
#ifdef TC_BREAK_CO_CHECK_MAKER
  // Broken build: the check applied to the first maker the order meets, not the taker.
  {
    uint32_t first = opp == ASK ? m->best_ask : m->best_bid;
    if (first != NIL && (tx->side == BID ? first <= tx->price : first >= tx->price)) {
      uint32_t mk = m->orders[m->levels[opp][first].head].account;
      return co_free_of(m, mk) >= 0 ? OK : COLLATERAL_SHORT;
    }
    return OK;
  }
#endif
  return co_free_at(market_k(*m), int64_t(n), int64_t(c), g) >= 0 ? OK : COLLATERAL_SHORT;
}
#if TC_RANGES
#undef co_admits
TC_FN uint8_t co_admits(const MarketState* m, const TxVector* tx, uint32_t capacity) {
  if (!tx->pad && !m->ranged_resting && (tx->account != m->rterms.pool || !m->pool_e_bound))
    return co_admits_grid(m, tx, capacity);
  return rg_admits(m, tx, capacity);
}
#endif  // TC_RANGES
#endif
// The sums recomputed from the book (recovery and checks: a state that came
// from anywhere but the market's own rules). One thread.
#if TC_RANGES
TC_FN bool co_rebuild(MarketState* m) {
  m->ranged = m->ranged_resting = 0;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    m->prem[a] = 0;
    m->ranged += rg_flag(m, a);
  }
#else
TC_FN void co_rebuild(MarketState* m) {
#endif
  for (uint32_t a = 0; a < ACCOUNTS; ++a) m->agg[a] = {};
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      uint32_t steps = 0;
      for (uint32_t at = m->levels[side][p].head; at != NIL && steps < ORDERS; at = m->orders[at].next, ++steps) {
#if TC_RANGES
        if (at >= ORDERS) return false;
#endif
        const Order& o = m->orders[at];
#if TC_RANGES
        if (o.account >= ACCOUNTS) return false;
        const uint32_t r = m->order_range[at];
        if (r) {
          if (rg_bad(r, p) || o.account == m->rterms.pool) return false;
          RgHolds holds{};
          if (!rg_read_holds(m, o.account, holds) || rg_holds_fit(m->claims[o.account], holds)) return false;
          const __int128 prem = (__int128)o.remaining * rg_rest_prem(r, p, side, m->rterms, market_k(*m));
          if (prem > INT64_MAX - m->prem[o.account]) return false;
          m->prem[o.account] += int64_t(prem);
          ++m->ranged_resting;
          continue;
        }
#endif
        if (o.account < ACCOUNTS) co_agg_add(m->agg[o.account], side, o.remaining, p);
      }
    }
#if TC_RANGES
  return true;
#endif
}
// Whether the kept sums equal a recomputation from the book. One thread.
// `scratch`: ACCOUNTS entries of GPU memory (not the stack: the compiler hazard).
// The kept sums are copied there, every resting order is taken out of its
// owner's, and every account must end at zero.
TC_FN bool co_sums_match(const MarketState* m, CoAgg* scratch) {
  for (uint32_t a = 0; a < ACCOUNTS; ++a) scratch[a] = m->agg[a];
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      uint32_t steps = 0;
      for (uint32_t at = m->levels[side][p].head; at != NIL && steps < ORDERS; at = m->orders[at].next, ++steps) {
        const Order& o = m->orders[at];
        if (o.account >= ACCOUNTS) return false;
#if TC_RANGES
        if (m->order_range[at]) continue;
#endif
        co_agg_add(scratch[o.account], side, -(int64_t)o.remaining, p);
      }
    }
  for (uint32_t a = 0; a < ACCOUNTS; ++a)
    if (scratch[a].bid_lots || scratch[a].bid_cost || scratch[a].ask_lots || scratch[a].ask_cost) return false;
  return true;
}
#if TC_CREDIT
// ---- The credit line (docs/markets.md) ----------------------------------------------------
// Whether `account` borrows now: the market's credit owner while its line is open.
TC_FN bool credit_borrows(const MarketState* m, uint32_t account) {
  return m->credit_owner == account && m->credit_limit > 0;
}
// floor(n / d), d > 0, written out bit by bit as settle.cuh div128 (no compiler 128-bit division).
TC_FN unsigned __int128 credit_div(unsigned __int128 n, uint64_t d) {
  unsigned __int128 q = 0;
  uint64_t r = 0;
  for (int i = 127; i >= 0; --i) {
    const uint64_t bit = uint64_t(n >> i) & 1, top = r >> 63;
    r = (r << 1) | bit;
    if (top || r >= d) { r -= d; q |= (unsigned __int128)1 << i; }
  }
  return q;
}
// A withdraw of `amount` by `account`, whose free collateral is `free` (co_free: row - k*(lock + reserve)). Both copies
// (do_cash here, engine/lanes.cuh) call this. OK with the row's `debit` and the recovery `x`, else COLLATERAL_SHORT:
// - after a settlement that came up short (short_d = D > 0, short_r = R; section 2.6): debit = ceil(amount * R /
//   (R - D)) and debit <= free (in a Final market free is the row), x = debit - amount, paid in AMBA by the pool.
//   R <= D leaves no custody to pay USDC from: refused (the division is undefined there; section 2.6 assumes R > D);
// - the credit owner while it borrows (section 2.3): amount <= free - credit_limit, its free cash without the credit;
// - anyone else: amount <= free, as before. debit = amount, x = 0.
TC_FN uint8_t credit_withdraw(const MarketState* m, uint32_t account, __int128 free, uint64_t amount, uint64_t& debit,
                              uint64_t& x) {
  debit = amount; x = 0;
  if (m->short_d) {
    const uint64_t R = m->short_r, D = m->short_d;
    if (R <= D) return COLLATERAL_SHORT;
    const uint64_t c = R - D;
    const unsigned __int128 q = credit_div((unsigned __int128)amount * R + (c - 1), c);
    if (free < 0 || q > (unsigned __int128)free) return COLLATERAL_SHORT;
    debit = uint64_t(q); x = debit - amount;
    return OK;
  }
  __int128 bound = free;
  if (credit_borrows(m, account)) bound -= (__int128)m->credit_limit;
  return (__int128)amount > bound ? COLLATERAL_SHORT : OK;
}
#endif
#if TC_SPOT
// Every state the spot market keeps satisfies: for every account, both assets and both frees >= 0, and each asset's
// rows sum to its total.
TC_FN bool co_invariants(const MarketState* m) {
  __int128 base = 0, quote = 0;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    const Balance& r = m->accounts[a];
    if (r.base < 0 || r.quote < 0 || spot_free_base(m, a) < 0 || spot_free_quote(m, a) < 0) return false;
    base += r.base;
    quote += r.quote;
  }
  return base == (__int128)m->total_base && quote == (__int128)m->total_quote;
}
#else
// Every state the chain keeps satisfies: for every account, free >= 0 (I1),
// collateral >= 0, and the rows' collateral sums to total_collateral (I2).
TC_FN bool co_invariants(const MarketState* m) {
  __int128 total = 0;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    if (m->accounts[a].collateral < 0 || co_free_of(m, a) < 0) return false;
    total += m->accounts[a].collateral;
  }
  return total == (__int128)m->total_collateral;
}
#endif
#endif

