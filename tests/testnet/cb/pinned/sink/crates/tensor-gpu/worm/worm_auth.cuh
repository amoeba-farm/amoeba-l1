// The worm events' admission and application (TC_WORM_GUARD; worm.cuh says what they are). Included in
// protocol/auth.cuh before apply_with, which hands every worm event here (as it hands imports to apply_import).
#pragma once
#include "worm.cuh"

namespace tc::auth {

// The request id, as apply_with forms it: SHA-256 of the request domain and the signed part (header and body).
static __device__ __noinline__ void worm_identity(const uint8_t* bytes, uint32_t signed_len, uint8_t id[32]) {
  Sha256 h; sha_init(&h);
  const uint8_t domain[32] = "amoeba/tensor/request/v1";
  sha_update(&h, domain, 32); sha_update(&h, bytes, signed_len); sha_final(&h, id);
}

// The order at `position` resting at (side, price), as tc::do_cancel finds it; NIL for none.
TC_FN uint32_t worm_find(const MarketState& m, uint32_t side, uint32_t price, uint64_t position) {
  for (uint32_t at = m.levels[side][price].head; at != NIL; at = m.orders[at].next)
    if (m.orders[at].position == position) return at;
  return NIL;
}
// Rest an order at the tail of its level, as tc::do_limit rests a remainder (slots::rest_order).
TC_FN void worm_rest(MarketState& m, uint32_t side, uint32_t price, uint64_t position, uint32_t account, uint32_t qty) {
  uint32_t at = m.free_head;
  Order* order = &m.orders[at];
  m.free_head = order->next;
  Level* lv = &m.levels[side][price];
  order->position = position; order->account = account; order->remaining = qty;
  order->next = NIL; order->prev = lv->tail;
  if (lv->tail != NIL) m.orders[lv->tail].next = at; else lv->head = at;
  lv->tail = at;
  m.live++;
  if (side == BID) { if (m.best_bid == NIL || price > m.best_bid) m.best_bid = price; }
  else if (m.best_ask == NIL || price < m.best_ask) m.best_ask = price;
}

// Withdraw every resting quote of a slot (they may be gone: filled or cancelled by their owner).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ uint32_t worm_withdraw(State<R,S,H>& s, worm::Slot& rec) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < rec.nresting; ++i) {
    const uint32_t side = rec.resting_side[i], price = rec.resting_price[i];
    const uint32_t at = worm_find(s.market, side, price, rec.resting[i]);
    if (at == NIL) continue;
#if TC_COLLATERAL
    co_agg_add(s.market.agg[s.market.orders[at].account], side, -int64_t(s.market.orders[at].remaining), price);
#endif
    unlink_order(&s.market, side, price, at);
    merkle::touch_level(s.kept.trees, side, price);  // the kept trees follow the book (commitment_kept)
    ++n;
  }
  rec.nresting = 0;
  return n;
}

// The slot's resting quotes still in the book, as (side, price, size) in index order: the set the guard's
// new plan is compared with ("replace only when different", spec 2 section 2.4).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool worm_same_set(const State<R,S,H>& s, const worm::Slot& rec, const worm::Quote* plan, uint32_t n) {
  uint32_t k = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (!plan[i].kept) continue;
    if (k >= rec.nresting) return false;
    const uint32_t at = worm_find(s.market, rec.resting_side[k], rec.resting_price[k], rec.resting[k]);
    if (at == NIL || rec.resting_side[k] != plan[i].side || rec.resting_price[k] != plan[i].price ||
        s.market.orders[at].remaining != plan[i].size) return false;
    ++k;
  }
  return k == rec.nresting;
}

#if TC_CREDIT
// The carry rule (docs/markets.md, Solana's f2) for placing quote `q` of the credit owner's
// slot `rec` while it borrows: with C = row - L its cash and n its net lots, every fill of its resting orders keeps
// carry = C + k*T*max(0, n) >= 0. The worst subset is one-sided, so with q placed:
//   drop_bids = k * (the highest-priced min(B, max(0,-n)) bid lots' prices)
//   drop_asks = k * (over the lowest-priced min(A, max(0,n)) ask lots, T - p)
//   carry_min = C + k*T*max(0, n) - max(drop_bids, drop_asks) >= 0
// Exact over the section's quotes (its resting ones, at their remaining size in the book, and q); any other resting
// order of the owner counts in full: + SB_other on the bid side, + T*A_other - SA_other on the ask side (the sums
// m.agg less the section's). Out of line: the section's sizes in a local array (the compiler hazard, slots/bank.cuh).
static __device__ __noinline__ bool worm_carry_ok(const MarketState& m, const worm::Slot& rec, const worm::Quote& q) {
  constexpr uint32_t E = worm::QUOTES + 1;
  uint32_t side[E], price[E], lots[E];
  uint32_t count = 0;
  const uint32_t owner = rec.owner;
  __int128 sec_bid_cost = 0, sec_ask_lots = 0, sec_ask_cost = 0;
  for (uint32_t i = 0; i < rec.nresting && i < worm::QUOTES; ++i) {
    const uint32_t at = worm_find(m, rec.resting_side[i], rec.resting_price[i], rec.resting[i]);
    if (at == NIL || m.orders[at].account != owner) continue;
    side[count] = rec.resting_side[i]; price[count] = rec.resting_price[i]; lots[count] = m.orders[at].remaining;
    if (side[count] == BID) sec_bid_cost += (__int128)lots[count] * price[count];
    else { sec_ask_lots += lots[count]; sec_ask_cost += (__int128)lots[count] * price[count]; }
    ++count;
  }
  // The owner's other resting orders (m.agg is every resting order of the owner; the new quote is not in it yet).
  const CoAgg& g = m.agg[owner];
  const __int128 other_bid_cost = (__int128)g.bid_cost - sec_bid_cost;
  const __int128 other_ask_lots = (__int128)g.ask_lots - sec_ask_lots, other_ask_cost = (__int128)g.ask_cost - sec_ask_cost;
  side[count] = q.side; price[count] = q.price; lots[count] = q.size; ++count;
  const Balance& b = m.accounts[owner];
  const __int128 n = b.net_lots, shorts = n < 0 ? -n : 0, longs = n > 0 ? n : 0;
  __int128 bids = 0, asks = 0;  // in ticks: the section's exact worst sums
  for (uint32_t i = 0; i < count; ++i) {
    __int128 ahead = 0;  // lots of the same side that fill first: higher bids, lower asks (index order on a tie)
    for (uint32_t j = 0; j < count; ++j)
      if (side[j] == side[i] && (side[i] == BID ? (price[j] > price[i] || (price[j] == price[i] && j < i))
                                                : (price[j] < price[i] || (price[j] == price[i] && j < i))))
        ahead += lots[j];
    const __int128 room = (side[i] == BID ? shorts : longs) - ahead;
    const __int128 take = room <= 0 ? 0 : room < (__int128)lots[i] ? room : (__int128)lots[i];
    if (side[i] == BID) bids += take * price[i];
    else asks += take * (CO_TOP - (__int128)price[i]);
  }
  const __int128 drop_bids = (__int128)market_k(m) * (bids + other_bid_cost);
  const __int128 drop_asks = (__int128)market_k(m) * (asks + CO_TOP * other_ask_lots - other_ask_cost);
  const __int128 drop = drop_bids > drop_asks ? drop_bids : drop_asks;
  return (__int128)b.collateral - (__int128)m.credit_limit + (__int128)market_k(m) * CO_TOP * longs - drop >= 0;
}
#endif

// A WORM's signature: the parallel signature stage's answer where the caller has one (parallel/auth.cuh
// worm_fact and its worm_verified overload, found by argument lookup for its FactVerification); otherwise here.
template<typename Verification>
TC_FN bool worm_verified(Verification&, const uint8_t* key, const uint8_t* bytes, uint32_t length, const Parsed& p,
                         Scratch& scratch) {
  ScalarVerification scalar;
  return scalar.verify(false, key, bytes, length, p, scratch);
}
template<uint32_t R, uint32_t S, uint32_t H, typename Verification>
static __device__ __noinline__ Admission apply_worm(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                    uint32_t length, Result& result, Scratch& scratch,
                                                    Verification& verification) {
  result = {};
  worm::Parsed w;
  if (!worm::parse(bytes, length, w)) return MALFORMED;
  if (!equal(bytes + 32, genesis.id, 32)) return WRONG_GENESIS;
  if (w.market != s.market.market) return WRONG_MARKET;
  if (!consistent(s)) return CORRUPT_STATE;
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
  worm::Table& t = s.worm;
  const uint32_t slot = worm::le16(w.body);
  worm::Slot& rec = t.slots[slot];
  if (rec.owner == worm::NO_OWNER || w.account != rec.owner || rec.owner >= R) return UNKNOWN_ACCOUNT;
  uint8_t id[32];
  worm_identity(bytes, w.signed_len, id);
  const uint64_t position = s.market.executed + 1;
  const bool follows = merkle::kept_follows(s.kept, s.market);
  Outcome& out = result.trade;
  out = {}; out.position = position;
  if (w.kind == worm::WORM_KIND) {
    // Who may send it and what it may carry, every check before the first change.
    if (w.sender != rec.home) return BAD_SIGNATURE;                               // only the slot's home (spec 3 O2)
    if (w.seq <= rec.last_seq) return ALREADY_EXECUTED;                           // stale or replayed
    if (!equal(w.body + 4, rec.model, 8)) return MALFORMED;                       // not the active model (F8)
    const uint64_t input = worm::le64w(w.body + 12);
    if (input > s.market.executed || s.market.executed - input > rec.max_age) return NONCE_EXPIRED;  // max_age (F8)
    {
      Parsed p = {}; p.signed_len = w.signed_len; p.signature = w.signature; p.signature_len = worm::SIGNATURE_BYTES;
      if (!worm_verified(verification, t.senders[w.sender], bytes, length, p, scratch)) return BAD_SIGNATURE;
    }
    // The guard, against the state at this position: R the fresh oracle mark, the outside mid moving it at most a tick
    // (worm.cuh reference).
    const int32_t r = worm::reference(s.market, t, rec);
    worm::Quote plan[worm::QUOTES];
    uint32_t n = 0;
    const bool withdraw = w.body[2] & 1;
    uint32_t kept = 0;
    if (!withdraw) kept = worm::guard(rec, w.body, r, s.market.accounts[rec.owner].net_lots, plan, n);
    else for (uint32_t i = 0; i < 2 * uint32_t(w.body[3]); ++i) plan[i] = {}, n = 2 * uint32_t(w.body[3]);
    const bool same = !withdraw && worm_same_set(s, rec, plan, n);
    uint32_t cancelled = 0;
    if (!same) cancelled = worm_withdraw(s, rec);
    for (uint32_t i = 0; i < worm::QUOTES; ++i) rec.plan[i] = i < n ? plan[i] : worm::Quote{};
    rec.nplan = uint8_t(n); rec.unchanged = same; rec.last_seq = w.seq; rec.pending_seq = w.seq;
    ++s.market.executed;
    out.status = withdraw ? worm::WITHDRAWN : same ? worm::UNCHANGED : worm::PLANNED;
    // The reference R rides in `notional` (0xFFFFFFFF: absent), not in `fills`: a worm event has no fill records, and a
    // row proof (TC_ROW_PROOFS, core_b_live_sink.cu build_row_proofs) takes `fills` as their count.
    out.filled = kept; out.rested = cancelled; out.notional = uint64_t(r < 0 ? 0xFFFFFFFFu : uint32_t(r));
  } else {
    // WORM_PLACE: the next quote of the pending section, placed as an ordinary post-only order of the owner.
    const uint32_t index = w.body[2];
    const uint64_t seq = worm::le64w(w.body + 4);
    if (!rec.pending_seq || seq != rec.pending_seq || index >= rec.nplan || !rec.plan[index].size) return MALFORMED;
    // The places come in index order, one each for every quote of the section with a size (the leader writes
    // them from the section it placed; nothing it could choose).
    for (uint32_t i = 0; i < index; ++i) if (rec.plan[i].size && rec.plan[i].kept != 0xFF) return MALFORMED;  // in order
    if (rec.plan[index].kept == 0xFF) return MALFORMED;                            // placed already
    const worm::Quote q = rec.plan[index];
    uint8_t status = worm::OMITTED;
    if (rec.unchanged) status = worm::UNCHANGED;
    else if (q.kept) {
      const uint32_t opposite = q.side == BID ? s.market.best_ask : s.market.best_bid;
      const bool crosses = opposite != NIL && (q.side == BID ? q.price >= opposite : q.price <= opposite);
      bool room = s.market.live < ORDERS && s.market.free_head != NIL;
#if TC_COLLATERAL
      CoAgg g = s.market.agg[rec.owner];
      co_agg_add(g, q.side, q.size, q.price);
#if TC_RANGES
      const auto& m = s.market;
      const auto& row = m.accounts[rec.owner];
      const __int128 reserve = m.prem[rec.owner] +
          (rec.owner == m.rterms.pool ? (__int128)market_k(m) * rg_pool_max_e(&m) : 0);
      const bool funded = co_free_at(market_k(m), row.net_lots, row.collateral, g) >= reserve;
#else
      const bool funded = co_free_at(market_k(s.market), s.market.accounts[rec.owner].net_lots, s.market.accounts[rec.owner].collateral, g) >= 0;
#endif
#else
      const bool funded = true;
#endif
#if TC_CREDIT
      // The credit owner while it borrows: the carry rule beside the funded check (cumulatively, in placement order:
      // the section's earlier places rest already). A quote that fails it is omitted like one that fails funding.
      const bool carried = !credit_borrows(&s.market, rec.owner) || worm_carry_ok(s.market, rec, q);
      if (!crosses && room && funded && carried && rec.nresting < worm::QUOTES) {  // ... and carry
#else
      if (!crosses && room && funded && rec.nresting < worm::QUOTES) {           // post-only (5), capacity, collateral
#endif
        worm_rest(s.market, q.side, q.price, position, rec.owner, q.size);
#if TC_COLLATERAL
        co_agg_add(s.market.agg[rec.owner], q.side, q.size, q.price);
#endif
        merkle::touch_level(s.kept.trees, q.side, q.price);
        rec.resting[rec.nresting] = position; rec.resting_side[rec.nresting] = q.side;
        rec.resting_price[rec.nresting] = q.price; ++rec.nresting;
        status = worm::PLACED;
      }
    }
    rec.plan[index].kept = 0xFF;                                                   // taken
    ++s.market.executed;
    out.status = status; out.filled = q.size; out.rested = index; out.notional = q.price;  // (fills: none, as above)
  }
  worm::slot_changed(t, slot);
  if (follows) merkle::kept_name(s.kept, s.market);  // the changed levels are marked: the trees follow the new state
  // The event's leaf binds the request and what the guard did (format_b event_leaf, as a control event's).
  merkle::b::event_leaf(id, nullptr, 0, &out, merkle::b::RUNTIME_LEAF, out.digest);
  result.kind = w.kind;
  result.position = s.market.executed;
  auto& saved = s.receipts[(result.position - 1) % H];
  saved = {}; saved.account = rec.owner; saved.root = 2; saved.session = 0; saved.nonce = w.seq;  // root 2: no retry matches
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}

}  // namespace tc::auth
