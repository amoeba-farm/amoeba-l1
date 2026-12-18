// Part of tc.cuh, included only from there (inside namespace tc).
// Limit and cancel orders, one event in sequence (the stream step), and the layout probe.

#if TC_RANGES
template<bool Cached=false>
#endif
TC_FN uint8_t do_limit(MarketState* m, const TxVector* tx, Outcome* o, Sha256* h,
#if TC_RANGES
                       Touched* touched = nullptr, FillRecord* emitted = nullptr, RgExactCache* cache = nullptr) {
#else
                       Touched* touched = nullptr) {
#endif
#if TC_COLLATERAL
  {
    uint8_t admitted;
#if TC_RANGES
    if constexpr (Cached)
      admitted = tx->pad || m->ranged_resting || (tx->account==m->rterms.pool && m->pool_e_bound)
          ? rg_admits<true>(m,tx,ORDERS,cache) : co_admits_grid(m,tx,ORDERS);
    else
#endif
      admitted = co_admits(m,tx,ORDERS);
    if (admitted != OK) return admitted;
  }
#else
  if (!preflight_limit(m, tx)) return ARITHMETIC_OVERFLOW;
#endif
  uint32_t side = tx->side, opp = side ^ 1, remaining = tx->qty;
  Balance* taker = &m->accounts[tx->account];
#if TC_RANGES
  const uint32_t rt = tx->pad;
#endif
  while (remaining > 0) {
    uint32_t best = opp == ASK ? m->best_ask : m->best_bid;
    if (best == NIL) break;
    if (side == BID ? best > tx->price : best < tx->price) break;
    uint32_t slot = m->levels[opp][best].head;
    Order* maker_order = &m->orders[slot];
    uint32_t take = remaining < maker_order->remaining ? remaining : maker_order->remaining;

    FillRecord f;
    f.maker_position = maker_order->position;
    f.maker_account = maker_order->account;
    f.price = best;
    f.qty = take;
    f.pad = 0;
#if !(TC_FORMAT_B && defined(TC_BREAK_B_FILLS_UNBOUND))
#if TC_RANGES
    if (emitted) emitted[o->fills] = f;
    if (h)
#endif
    sha_update(h, &f, sizeof f);
#endif

    int64_t lots = side == BID ? (int64_t)take : -(int64_t)take;
#if TC_RANGES
    if (rt || m->order_range[slot]) {
      rg_fill<Cached>(m, tx, slot, best, take, touched, cache);
    } else {
#endif
#if TC_SPOT
    // The spot market: LOT base units a lot from seller to buyer, cost(best), the maker's price, a lot from buyer to
    // seller; the maker's resting lots leave its sums (what they reserved is what moves). Both fit i64: the side
    // that pays had reserved it (the maker's resting order, or the taker's admission at a limit no better than best).
    int64_t base = (int64_t)((__int128)lots * m->grid_lot);
#ifdef TC_BREAK_SPOT_TAKER_PRICE
    int64_t cash = (int64_t)spot_cost(m, lots, tx->price);  // Broken build: the fill at the taker's price.
#else
    int64_t cash = (int64_t)spot_cost(m, lots, best);
#endif
    co_agg_add(m->agg[maker_order->account], opp, -(int64_t)take, best);
#elif TC_COLLATERAL
    // k * q * p of collateral from buyer to seller; the maker's resting lots
    // leave its sums (its reservation becomes the lock, or is paid).
    int64_t cash = lots * (int64_t)best * market_k(*m);
#ifndef TC_BREAK_CO_FILL_KEEPS_RESERVE
    co_agg_add(m->agg[maker_order->account], opp, -(int64_t)take, best);
#endif
#else
    int64_t cash = lots * (int64_t)best;
#endif
    Balance* maker = &m->accounts[maker_order->account];
    if (maker != taker) {
#if TC_SPOT
      taker->base += base;
      taker->quote -= cash;
      maker->base -= base;
      maker->quote += cash;
#ifndef TC_BREAK_SPOT_ROLL_SELF
      spot_roll_add(m, take, best);   // the roll's input: fills between two accounts only
#endif
#else
      taker->net_lots += lots;
#if TC_COLLATERAL
      taker->collateral -= cash;
#else
      taker->cash_ticks -= cash;
#endif
      maker->net_lots -= lots;
#if TC_COLLATERAL
      maker->collateral += cash;
#else
      maker->cash_ticks += cash;
#endif
#endif
      wrote_account(touched, tx->account);
      wrote_account(touched, maker_order->account);
    }
#if TC_RANGES
    }
#endif

#if TC_SPOT && defined(TC_BREAK_SPOT_ROLL_SELF)
    spot_roll_add(m, take, best);  // Broken build: a self fill moves the roll's input too.
#endif
    wrote_level(touched, opp, best);
    maker_order->remaining -= take;
    remaining -= take;
    o->fills++;
    o->filled += take;
    o->notional += (uint64_t)take * best;
    if (maker_order->remaining == 0) unlink_order(m, opp, best, slot);
  }
  if (remaining == 0) return OK;
  if (m->free_head == NIL) {
    o->reason = REMAINDER_DROPPED;
    return OK;
  }
  uint32_t slot = m->free_head;
  Order* order = &m->orders[slot];
  m->free_head = order->next;
  Level* lv = &m->levels[side][tx->price];
  order->position = m->executed;
  order->account = tx->account;
  order->remaining = remaining;
  order->next = NIL;
  order->prev = lv->tail;
  if (lv->tail != NIL) m->orders[lv->tail].next = slot; else lv->head = slot;
  lv->tail = slot;
  m->live++;
#if TC_RANGES
  m->order_range[slot] = rt;
  if (rt) {
    const __int128 rate = Cached ? (__int128)cache->rate : rg_rest_prem(rt, tx->price, side, m->rterms, market_k(*m));
    m->prem[tx->account] += int64_t(remaining * rate);
    if constexpr (Cached) {
      cache->slot_rate[slot]=cache->rate;
      cache->delta(tx->account,rt,side,remaining);
    }
    ++m->ranged_resting;
  } else
#endif
#if TC_COLLATERAL
  co_agg_add(m->agg[tx->account], side, remaining, tx->price);
#endif
  wrote_level(touched, side, tx->price);
  o->rested = remaining;
  if (side == BID) {
    if (m->best_bid == NIL || tx->price > m->best_bid) m->best_bid = tx->price;
  } else {
    if (m->best_ask == NIL || tx->price < m->best_ask) m->best_ask = tx->price;
  }
  return OK;
}

TC_FN uint32_t cancel_slot(const MarketState* m, const TxVector* tx) {
  uint32_t slot = m->levels[tx->side][tx->price].head;
  while (slot != NIL && m->orders[slot].position != tx->target) slot = m->orders[slot].next;
  return slot;
}

#if TC_RANGES
template<bool Cached=false>
#endif
TC_FN uint8_t do_cancel(MarketState* m, const TxVector* tx, Outcome* o,
                        Touched* touched = nullptr
#if TC_RANGES
                        , RgExactCache* cache = nullptr
#endif
                        ) {
  const uint32_t slot = cancel_slot(m, tx);
  if (slot == NIL) return NOT_FOUND;
  if (m->orders[slot].account != tx->account) return NOT_OWNER;
  o->rested = m->orders[slot].remaining;
#ifdef TC_BREAK_CHUNKED_KEPT_MIDDLE_CANCEL
  // Broken build (tests/chunked_levels_mutations.py kept-middle-cancel): a cancel
  // from inside a queue does not tell the kept trees, so its level's chunks stay stale.
  if (m->orders[slot].prev == NIL) wrote_level(touched, tx->side, tx->price);
#else
  wrote_level(touched, tx->side, tx->price);
#endif
#if TC_COLLATERAL
#if TC_RANGES
  if (const uint32_t r = m->order_range[slot]) {
    const __int128 rate = Cached ? (__int128)cache->slot_rate[slot] : rg_rest_prem(r, tx->price, tx->side, m->rterms, market_k(*m));
    m->prem[tx->account] -= int64_t(o->rested * rate);
    if constexpr (Cached) cache->delta(tx->account,r,tx->side,-int64_t(o->rested));
    m->order_range[slot] = 0;
    --m->ranged_resting;
  } else
#endif
  co_agg_add(m->agg[tx->account], tx->side, -(int64_t)o->rested, tx->price);
#ifdef TC_BREAK_CO_CANCEL_TWICE
  co_agg_add(m->agg[tx->account], tx->side, -(int64_t)o->rested, tx->price);  // Broken build: released twice.
#endif
#endif
  unlink_order(m, tx->side, tx->price, slot);
  return OK;
}
#if TC_COLLATERAL
#if TC_SPOT
// Deposit and withdraw in the spot market (docs/markets.md): side names the asset
// (ASSET_QUOTE 0: USDC, ASSET_BASE 1: AMBA), reserved[0] the amount. A deposit carries the account's total of that
// asset moved in: it credits total - received and sets received = total, so a resend credits nothing. Only a test
// network's faucet (TC_TEST_FAUCET and the genesis flag, as the futures) or a deposit the validators observed
// (OP_BRIDGE_IN, protocol/bridge_chain.cuh: USDC, the quote) credits; otherwise a deposit is UNKNOWN_OP. A withdraw
// needs 0 < amount <= the asset's free; it is root-signed (auth).
TC_FN uint8_t do_cash(MarketState* m, const TxVector* tx, Outcome* o, Touched* touched) {
  Balance* a = &m->accounts[tx->account];
  const bool base = tx->side == ASSET_BASE;
  int64_t& held = base ? a->base : a->quote;
  uint64_t& received = base ? a->base_received : a->quote_received;
  uint64_t& sent = base ? a->base_sent : a->quote_sent;
  uint64_t& total = base ? m->total_base : m->total_quote;
  const uint64_t amount = tx->reserved[0];
  switch (tx->op) {
  case OP_DEPOSIT:
  case OP_BRIDGE_IN: {
    if (tx->op == OP_DEPOSIT && (!TC_TEST_FAUCET || !m->test_faucet)) return UNKNOWN_OP;
    const uint64_t credit = amount > received ? amount - received : 0;
    if ((unsigned __int128)total + credit > CO_TOTAL_MAX) return COLLATERAL_SHORT;
#ifndef TC_BREAK_SPOT_DEPOSIT_TWICE
    if (amount > received) received = amount;  // (Broken build: received kept, so a resend credits again.)
#endif
    held += (int64_t)credit;
    total += credit;
    o->notional = credit;
    break;
  }
  case OP_WITHDRAW: {
    if (amount == 0) return BAD_QTY;
    // sent is the bridge's running total out (u64): a withdraw that would wrap it is refused, as the futures' shared-USDC
    // build refuses one (and traffic/oracle.py Book).
    if (amount > UINT64_MAX - sent) return ARITHMETIC_OVERFLOW;
#ifdef TC_BREAK_SPOT_WITHDRAW_RESERVED
    // Broken build: a withdraw of base bounded by the row, not its free (the asks' reserve can leave).
    if ((__int128)amount > (base ? (__int128)a->base : spot_free_quote(m, tx->account))) return COLLATERAL_SHORT;
#else
    if ((__int128)amount > (base ? spot_free_base(m, tx->account) : spot_free_quote(m, tx->account)))
      return COLLATERAL_SHORT;
#endif
    held -= (int64_t)amount;
    sent += amount;
    total -= amount;
    o->notional = amount;
    break;
  }
  default: return UNKNOWN_OP;
  }
  wrote_account(touched, tx->account);
  return OK;
}
#else
// Deposit and withdraw (spec section 4.1). A deposit credits the cash list's
// outbound total less what was already received; the cash list is not built,
// so only a test network's faucet (genesis flag test_faucet) stands in for it,
// with the outbound total taken from the request; without the flag, or in a
// build without TC_TEST_FAUCET, a deposit is UNKNOWN_OP. A withdraw needs amount <= free; it is root-signed (auth).
TC_FN uint8_t do_cash(MarketState* m, const TxVector* tx, Outcome* o, Touched* touched
#if TC_MARKET_TRANSFER
                      , const uint8_t* root_id=nullptr, const uint8_t* dest_chain=nullptr
#endif
                      ) {
  Balance* a = &m->accounts[tx->account];
  uint64_t amount = tx->reserved[0];
  switch (tx->op) {
  case OP_DEPOSIT:
  case OP_BRIDGE_IN: {
    if (tx->op == OP_DEPOSIT && (!TC_TEST_FAUCET || !m->test_faucet)) return UNKNOWN_OP;
    uint64_t credit = amount > a->received ? amount - a->received : 0;
    if ((unsigned __int128)m->total_collateral + credit > CO_TOTAL_MAX) return COLLATERAL_SHORT;
#if TC_MARKET_TRANSFER && TC_CREDIT
    if (m->short_d && credit && tx->op==OP_BRIDGE_IN) {
      if (credit > uint64_t(INT64_MAX-a->collateral)) return COLLATERAL_SHORT;
      auto* x=xfer::fork(*m); if (!x) return ARITHMETIC_OVERFLOW;
      xfer::set_par(x,tx->account,xfer::par(x,tx->account)+credit); xfer::rehash(*m);
    }
#endif
    if (amount > a->received) a->received = amount;
    a->collateral += (int64_t)credit;
    m->total_collateral += credit;
    o->notional = credit;
    break;
  }
#if TC_ORACLE_CASH
  case OP_ORACLE_IN: {
    // Into the oracle (docs/oracle.md): free collateral only; the credit owner's row holds
    // borrowed cash and moves none. sent and received stay the bridge's.
    if (amount == 0) return BAD_QTY;
#if TC_CREDIT
    if (m->credit_owner == tx->account) return CREDIT_OWNER;
#endif
    if ((__int128)amount > co_free_of(m, tx->account) || m->oracle_in + amount < m->oracle_in) return COLLATERAL_SHORT;
    a->collateral -= (int64_t)amount;
    m->total_collateral -= amount;
    m->oracle_in += amount;
    o->notional = amount;
    break;
  }
#endif
#if TC_MARKET_TRANSFER
  case OP_TRANSFER_IN: {
    const unsigned s=tx->target;
    if (s>=xfer::count || s==xfer::self) return BAD_MARKET;
    auto* old=xfer::lane(xfer::section(*m),s);
    if (!amount || !tx->nonce || tx->nonce-1!=xfer::read(old+48,8)) return BAD_QTY;
    if ((__int128)a->collateral+amount>INT64_MAX || (unsigned __int128)m->total_collateral+amount>CO_TOTAL_MAX)
      return COLLATERAL_SHORT;
    auto* x=xfer::fork(*m); if (!x) return ARITHMETIC_OVERFLOW;
    auto* l=xfer::lane(x,s);
    xfer::put(l+48,tx->nonce,8); xfer::put_wide(l+72,xfer::wide(l+72)+amount);
#if TC_CREDIT
    if (m->short_d) xfer::set_par(x,tx->account,xfer::par(x,tx->account)+amount);
#endif
    xfer::rehash(*m);
    a->collateral+=int64_t(amount); m->total_collateral+=amount; o->notional=amount;
    break;
  }
  case OP_TRANSFER_OUT:
#endif
  case OP_WITHDRAW: {
#if TC_MARKET_TRANSFER
    uint8_t* page=xfer::section(*m); unsigned d=xfer::count;
    if (tx->op==OP_TRANSFER_OUT) {
      d=xfer::peer(page,uint32_t(tx->target));
      if (!root_id || !dest_chain || d==xfer::count || d==xfer::self ||
          !xfer::same(xfer::lane(page,d)+8,dest_chain,32)) return BAD_MARKET;
      if ((tx->target>>32)>=xfer::read(xfer::lane(page,d)+4,4)) return BAD_ACCOUNT;
      if (!amount) return BAD_QTY;
      if (tx->reserved[1] && amount<xfer::OPEN_TRANSFER_MIN) return BAD_QTY;   // an opening transfer: at least 1 USDC
      if (xfer::read(xfer::lane(page,d)+40,8)==UINT64_MAX) return ARITHMETIC_OVERFLOW;
#if TC_CREDIT
      if (tx->account==m->credit_owner) return CREDIT_OWNER;
#endif
    } else if (amount>UINT64_MAX-a->sent) return ARITHMETIC_OVERFLOW;
#endif
    if (amount == 0) return BAD_QTY;
#if TC_CREDIT
    // The credit owner's bound and the debit after a short settlement (credit_withdraw): the row pays `debit`, the
    // bridge releases `amount` (sent += amount, notional = amount); x = debit - amount rides in fills (low 32 bits) and
    // filled (high 32 bits), section 2.6. A cash event has no fill records: its leaf hashes the head only (apply_event;
    // the walk's leaves, parallel/walk.cuh, take 0 records for it).
    uint64_t debit = amount, x = 0;
    {
#if TC_MARKET_TRANSFER
      const uint64_t par=m->short_d ? xfer::par(page,tx->account) : 0, paid=par<amount?par:amount;
      debit=0;
      const uint8_t why=paid==amount ? uint8_t(OK) :
          credit_withdraw(m,tx->account,co_free_of(m,tx->account)-par,amount-paid,debit,x);
      debit+=paid;
#else
      const uint8_t why = credit_withdraw(m, tx->account, co_free_of(m, tx->account), amount, debit, x);
#endif
      if (why != OK) return why;
    }
#if TC_MARKET_TRANSFER
    if (tx->op==OP_TRANSFER_OUT || (m->short_d && xfer::par(page,tx->account))) {
      page=xfer::fork(*m); if (!page) return ARITHMETIC_OVERFLOW;
      const uint64_t par=xfer::par(page,tx->account);
      if (par) xfer::set_par(page,tx->account,par>amount?par-amount:0);
      if (tx->op==OP_TRANSFER_OUT) xfer::advance_out(*m,d,*tx,root_id);
      xfer::rehash(*m);
    }
#endif
    a->collateral -= (int64_t)debit;
    if (tx->op==OP_WITHDRAW) a->sent += amount;
    m->total_collateral -= debit;
    o->notional = amount;
    o->fills = uint32_t(x);
    o->filled = uint32_t(x >> 32);
#else
#ifdef TC_BREAK_CO_WITHDRAW_RESERVED
    // Broken build: only the lock is held back, not the resting orders' reserve.
    if ((__int128)amount > (__int128)a->collateral - (__int128)market_k(*m) * CO_TOP * (a->net_lots < 0 ? -(__int128)a->net_lots : 0)) return COLLATERAL_SHORT;
#else
    if ((__int128)amount > co_free_of(m, tx->account)) return COLLATERAL_SHORT;
#endif
#if TC_MARKET_TRANSFER
    if (tx->op==OP_TRANSFER_OUT) {
      if (!xfer::fork(*m)) return ARITHMETIC_OVERFLOW;
      xfer::advance_out(*m,d,*tx,root_id); xfer::rehash(*m);
    }
#endif
    a->collateral -= (int64_t)amount;
    if (tx->op==OP_WITHDRAW) a->sent += amount;
    m->total_collateral -= amount;
    o->notional = amount;
#endif
    break;
  }
  default: return UNKNOWN_OP;
  }
  wrote_account(touched, tx->account);
  return OK;
}
#endif
#endif

#if TC_SPOT
// The spot market: ops 8, 9 and 10 carry their asset in side (0 or 1: BAD_SIDE past that, as an order's side), their
// amount in reserved[0] and nothing in price, qty or target; a withdraw's reserved[1..2] hold its destination
// commitment. The limit and cancel checks are the futures'.
TC_FN uint8_t validate(const MarketState* m, const TxVector* tx) {
  if (tx->version != VERSION) return BAD_VERSION;
  const bool cash = tx->op == OP_DEPOSIT || tx->op == OP_WITHDRAW || tx->op == OP_BRIDGE_IN;
  const bool destination = tx->op == OP_WITHDRAW;
  if (tx->flags != 0 || tx->pad != 0 || (!cash && tx->reserved[0] != 0) ||
      (!destination && (tx->reserved[1] != 0 || tx->reserved[2] != 0)) ||
      (cash && (tx->price || tx->qty || tx->target))) {
    return BAD_FORMAT;
  }
  if (tx->market != m->market) return BAD_MARKET;
  if (tx->op != OP_LIMIT && tx->op != OP_CANCEL && !cash) return UNKNOWN_OP;
  if (tx->account >= ACCOUNTS) return BAD_ACCOUNT;
  if (tx->side > ASK) return BAD_SIDE;
  if (tx->price >= TICKS) return BAD_PRICE;
  if (tx->op == OP_LIMIT && tx->qty == 0) return BAD_QTY;
  return OK;
}
#elif TC_COLLATERAL
// With collateral: ops 8 and 9 carry their amount in reserved[0] and nothing in
// side, price, qty or target. The limit and cancel checks are as before.
TC_FN uint8_t validate(const MarketState* m, const TxVector* tx) {
  if (tx->version != VERSION) return BAD_VERSION;
  bool cash = tx->op == OP_DEPOSIT || tx->op == OP_WITHDRAW || tx->op == OP_BRIDGE_IN;
#if TC_ORACLE_CASH
  cash = cash || tx->op == OP_ORACLE_IN;
#endif
  // A withdraw's reserved[1..2] hold its destination commitment (auth_wire.cuh parse; the
  // chain only carries it in the signed bytes); every other op has them zero.
  bool has_target = false;
#if TC_MARKET_TRANSFER
  has_target = tx->op == OP_TRANSFER_OUT || tx->op == OP_TRANSFER_IN;
  cash = cash || has_target;
#endif
  bool destination = tx->op == OP_WITHDRAW;
#if TC_RANGES
  // An OP_LIMIT's pad is its range (checked below: BAD_RANGE); cancel and cash keep pad == 0.
  if (tx->flags != 0 || (tx->op != OP_LIMIT && tx->pad != 0) || (!cash && tx->reserved[0] != 0) ||
#else
  if (tx->flags != 0 || tx->pad != 0 || (!cash && tx->reserved[0] != 0) ||
#endif
      (!destination && ((tx->reserved[1] != 0
#if TC_MARKET_TRANSFER
                         && tx->op != OP_TRANSFER_OUT   // its open tag (transfer.cuh fact)
#endif
                         ) || tx->reserved[2] != 0)) ||
      (cash && (tx->side || tx->price || tx->qty || (!has_target && tx->target)))) {
    return BAD_FORMAT;
  }
  if (tx->market != m->market) return BAD_MARKET;
  if (tx->op != OP_LIMIT && tx->op != OP_CANCEL && !cash) return UNKNOWN_OP;
  if (tx->account >= ACCOUNTS) return BAD_ACCOUNT;
  if (tx->side > ASK) return BAD_SIDE;
  if (tx->price >= TICKS) return BAD_PRICE;
  if (tx->op == OP_LIMIT && tx->qty == 0) return BAD_QTY;
#if TC_RANGES
  if (tx->op == OP_LIMIT && tx->pad != 0 && (rg_bad(tx->pad, tx->price) || tx->account == m->rterms.pool))
    return BAD_RANGE;
#endif
  return OK;
}
#else
TC_FN uint8_t validate(const MarketState* m, const TxVector* tx) {
  if (tx->version != VERSION) return BAD_VERSION;
  if (tx->flags != 0 || tx->pad != 0 || tx->reserved[0] != 0 || tx->reserved[1] != 0 ||
      tx->reserved[2] != 0) {
    return BAD_FORMAT;
  }
  if (tx->market != m->market) return BAD_MARKET;
  if (tx->op != OP_LIMIT && tx->op != OP_CANCEL) return UNKNOWN_OP;
  if (tx->account >= ACCOUNTS) return BAD_ACCOUNT;
  if (tx->side > ASK) return BAD_SIDE;
  if (tx->price >= TICKS) return BAD_PRICE;
  if (tx->op == OP_LIMIT && tx->qty == 0) return BAD_QTY;
  return OK;
}
#endif

// One event, in sequence. The stream position comes from arrival at this
// function, never from GPU completion order: each market is one thread of
// control. The digest binds the prior digest, the event, every fill and the
// result. This is a transcript hash, NOT a state root: account balances and book
// memory are not hashed. Matching digests alone cannot establish equal state.
// `touched`, when given, receives every balance and price level the event wrote.
#if TC_FORMAT_B
// Format B (plan item I4): no running digest. The
// hash an event's outcome carries is its leaf, H("amoeba/tensor/event-leaf/b1"
// || request hash || every fill (24 B, in order) || the outcome's first 32 B),
// commitment/format_b.cuh event_leaf's bytes, streamed here as the fills occur.
// m->digest is not chained and not committed: it is the market's version tag
// for its kept trees (commitment/market.cuh). `request` null: 32 zero bytes
// (tools outside the chain, which have no signed request).
TC_CONST char EVENT_LEAF_B1[32] = "amoeba/tensor/event-leaf/b1";
TC_CONST uint8_t ZERO_REQUEST[32] = {};
TC_FN void leaf_begin(Sha256* h, const uint8_t* request) {
  sha_init(h);
  sha_update(h, EVENT_LEAF_B1, 32);
  sha_update(h, request ? request : ZERO_REQUEST, 32);
}
TC_FN void apply_event(MarketState* m, const TxVector* tx, Outcome* out,
                       Touched* touched = nullptr, const uint8_t* request = nullptr
#if TC_MARKET_TRANSFER
                       , const uint8_t* root_id=nullptr, const uint8_t* dest_chain=nullptr
#endif
                       ) {
  Sha256 h;
  leaf_begin(&h, request);
#else
TC_FN void apply_event(MarketState* m, const TxVector* tx, Outcome* out,
                       Touched* touched = nullptr) {
  Sha256 h;
  sha_init(&h);
  sha_update(&h, m->digest, 32);
  sha_update(&h, tx, 64);
#endif
  Outcome o;
  o.position = ++m->executed;
  o.status = STATUS_ACCEPTED;
  o.reason = OK;
  o.pad[0] = 0;
  o.pad[1] = 0;
  o.fills = 0;
  o.filled = 0;
  o.rested = 0;
  o.notional = 0;
  uint8_t reason = validate(m, tx);
  if (reason == OK) {
#if TC_COLLATERAL
    reason = tx->op == OP_LIMIT ? do_limit(m, tx, &o, &h, touched)
           : tx->op == OP_CANCEL ? do_cancel(m, tx, &o, touched) : do_cash(m, tx, &o, touched
#if TC_MARKET_TRANSFER
              ,root_id,dest_chain
#endif
              );
#else
    reason = tx->op == OP_LIMIT ? do_limit(m, tx, &o, &h, touched) : do_cancel(m, tx, &o, touched);
#endif
  }
  if (reason != OK) {
    o.status = STATUS_REJECTED;
    o.reason = reason;
  }
  sha_update(&h, &o, 32);
  sha_final(&h, o.digest);
#if !TC_FORMAT_B
  for (int i = 0; i < 32; i++) m->digest[i] = o.digest[i];
#endif
  *out = o;
}

constexpr uint32_t LAYOUT_FIELDS = 10;

TC_FN void layout(uint64_t* out) {
  out[0] = sizeof(TxVector);
  out[1] = sizeof(Outcome);
  out[2] = sizeof(Order);
  out[3] = sizeof(RingHeader);
  out[4] = sizeof(MarketState);
  out[5] = offsetof(MarketState, executed);
  out[6] = offsetof(MarketState, market);
  out[7] = offsetof(MarketState, levels);
  out[8] = offsetof(MarketState, orders);
  out[9] = offsetof(MarketState, accounts);
}

