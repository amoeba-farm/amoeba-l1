// Part of tc/unified.cuh (inside namespace tc::uni), only with TC_UNIFIED_WORM_VM: the Worm VM v2 on a unified spot
// section, the engine's side (docs/worm.md 6.8, "the design" below). The machine and
// its Core B embedding are crates/tensor-gpu/worm_vm (coreb), unchanged: this file is the market view coreb reads and
// writes (WormMarket: a spot section and the rows, as a coreb SpotKind market) and the engine's entry points for the
// four worm events, each on the bank bound to one spot section (Engine::worm, opened by worm_open).
//
//   worm_open(e, market, chain, units)                   the opening: the bank bound to `market` (a spot section's id,
//                                                         listed now or later), the mark from its sample
//   worm_upload(e, bytes, length, id, out, t)            kind 19 (an upload part, its datagram as sent)
//   worm_register(e, blobs, signer, body, id, out, t)    kind 20 (after auth: the signer's root checked)
//   worm_control(e, blobs, signer, body, id, out, t)     kind 21 (after auth under body[1]'s authority)
//   worm_tick(e, blobs, work, rec, hash, time, id, out, t)  the leader's TICK (22): prepare, every admitted VM on one
//                                                         thread, settle, commit
// Each returns its outcome as the engine's events do: applied (status 0, reason OK) at the section's next position (a
// TICK at P with its placements at P + 1 .. P + n, the engine's count by 1 + n), or refused with no position and
// nothing changed (reason BAD_MARKET with no bank or no live spot section to bind it, else WORM_REFUSED, coreb's class
// and code in pad[0] and pad[1]). The leaf of an applied one binds sha256(pad32("amoeba/tensor/worm-vm-leaf/v2") ||
// request id || the bank's manifest head after it), the futures sink's v2 leaf (worm/worm_vm_auth.cuh worm_vm_leaf)
// in the unified event leaf's form. `id` is the request id (sha256(pad32("amoeba/tensor/request/v1") || signed bytes)).
//
// Broken builds (traffic/unified_worm_fuzz.py --mutants; predictions in its docstring): TC_BREAK_UW_VIEW_OWN,
// TC_BREAK_UW_MAKER_REQ, TC_BREAK_UW_APPEND_MARK, TC_BREAK_UW_EXEC, TC_BREAK_UW_HOUSE_TARGET_ONLY,
// TC_BREAK_UW_FROZEN_BIDS, TC_BREAK_UW_ROLL_INPUT, TC_BREAK_UW_HOUSE_ELSEWHERE (here); TC_BREAK_UW_STAKE_FREE,
// TC_BREAK_UW_MARK_FLOOR (tc/unified.cuh).
#if TC_RELIST || TC_RANGES
#error "TC_UNIFIED_WORM_VM: the unified engine has no relisted k or ranges (coreb Funded::k, CbOrder::range)"
#endif

namespace wvm = ::tc_worm::coreb;

// ---- Where the worm work is (diagnostics only; docs/worm.md 6.8) ----------------------------
// The first card run (16 December) hung all four validators inside a worm event with nothing in any log to say where.
// Every entry point below stamps this record as it goes (the event, the engine's call, each phase of a TICK and each
// VM it runs, the outcome), on the one thread a worm event runs on. Never read by a rule and never committed: a stamp
// changes no state, no outcome and no control flow. With a host-mapped mirror attached (core_b_worm_vm_unified.cuh
// tc_live_sink_worm_vm_trace) every stamp is copied there as well, so the host reads where a stuck kernel is without a
// CUDA call (pinned/bundle/driver/worm_vm_host.py Stall). Words: seq (odd while a stamp is written), stage (WT_*),
// kind (19-22), the bank section's position when the event began, two stage words (WT_INVOKE: the VM's index and the
// admitted count; WT_DONE: status | reason << 8 and class | code << 8), the card's clock (ns), events begun.
enum : uint32_t {
  WT_IDLE = 0, WT_EVENT = 1, WT_ENGINE = 2, WT_PREPARE = 3, WT_INVOKE = 4, WT_SETTLE = 5, WT_COMMIT = 6, WT_DONE = 7
};
struct WormTrace {
  uint64_t seq, stage, kind, position, a, b, ns, events;
};
constexpr uint32_t WORM_TRACE_WORDS = sizeof(WormTrace) / 8;
__device__ WormTrace worm_trace;
__device__ uint64_t* worm_trace_host;   // the host-mapped mirror (WORM_TRACE_WORDS), or null
TC_FN void worm_stamp(uint32_t stage, uint32_t kind, uint64_t position, uint64_t a, uint64_t b) {
  WormTrace& t = worm_trace;
  uint64_t ns = 0;
#ifdef __CUDA_ARCH__
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
#endif
  const uint64_t seq = t.seq + 2;
  t.seq = seq - 1;
  t.stage = stage;
  if (kind) {
    t.kind = kind;
    t.position = position;
    if (stage == WT_EVENT) ++t.events;
  }
  t.a = a; t.b = b; t.ns = ns;
  t.seq = seq;
  if (uint64_t* host = worm_trace_host) {
    volatile uint64_t* m = host;
    m[0] = seq - 1;
    __threadfence_system();
    m[1] = t.stage; m[2] = t.kind; m[3] = t.position; m[4] = t.a; m[5] = t.b; m[6] = t.ns; m[7] = t.events;
    __threadfence_system();
    m[0] = seq;
  }
}

// The bank's section slot: a live spot section whose id the opening named, or NIL.
TC_FN uint32_t worm_slot(const Engine* e) {
  if (!e->worm_open) return NIL;
  const uint32_t slot = slot_of(e, e->worm.market);
  return slot != NIL && e->sections[slot].kind == KIND_SPOT ? slot : NIL;
}

// What row `a` holds back outside section `s`: the other sections' requirements (USDC and AMBA) and the worm stake.
struct Outside {
  __int128 usdc, amba;
};
TC_FN Outside worm_outside(const Engine* e, const Section* s, uint32_t a) {
  const Req own = req_of(e, s, a);
  return Outside{req_usdc_of(e, a) - own.usdc, req_amba_of(e, a) - own.amba + worm_held(e, a)};
}

// The market as coreb sees it (coreb/API.md "Market view"; the design's adapter table): a row's Funded is what it holds
// for this section, net_lots its AMBA atoms and collateral its USDC atoms, each less what it holds back elsewhere
// (worm_outside), so SpotKind's fully-paid funding is the whole-limit rule of contract 3.2 against the engine's frees;
// the kind is the section's grid and its house's bounds. Every book write keeps the owner's resting sums, the
// requirement caches and the Touched marks as do_limit's do; set_row writes the view's change back into the row and
// the totals; set_executed moves the section's position and the engine's count together.
struct WormMarket {
  Engine* e;
  uint32_t slot;
  Touched* t;
  TC_FN Section* s() const { return &e->sections[slot]; }
  TC_FN wvm::SpotKind kind() const {
    const Section* x = s();
    wvm::SpotTerms k{};
    k.lo = int64_t(x->words[0]);
    k.step = int64_t(x->words[1]);
    k.lot = int64_t(x->words[2]);
    k.has_house = x->credit_owner != CREDIT_NONE ? 1 : 0;
    k.house = k.has_house ? x->credit_owner : 0;
    // Contract 21.4: bids at most min(target, ref), asks at least max(target, ref).
    const uint64_t lower = x->house_target < x->house_ref ? x->house_target : x->house_ref;
    const uint64_t upper = x->house_target > x->house_ref ? x->house_target : x->house_ref;
#ifdef TC_BREAK_UW_HOUSE_TARGET_ONLY
    k.bid_max = int64_t(x->house_target);  // Broken build: bounded by the target alone, the sample left out.
    k.ask_min = int64_t(x->house_target);
#else
    k.bid_max = int64_t(lower);
    k.ask_min = int64_t(upper);
#endif
#ifndef TC_BREAK_UW_FROZEN_BIDS
    // While the breaker holds, no house bid from the VM (the design: stricter than the LIMIT's own-cash rule).
    if (x->house_frozen) k.bid_max = -1;  // (Broken build: the frozen house's worm bids on.)
#endif
    return wvm::SpotKind{k};
  }
  TC_FN uint64_t executed() const { return e->sections[slot].executed; }
  TC_FN void set_executed(uint64_t v) {
    Section* x = s();
#ifndef TC_BREAK_UW_EXEC
    e->executed += v - x->executed;  // (Broken build: the engine's count left behind.)
#endif
    x->executed = v;
  }
  TC_FN wvm::Funded row(uint32_t a) const {
    if (a >= ACCOUNTS) return wvm::Funded{0, 0};
#ifdef TC_BREAK_UW_VIEW_OWN
    // Broken build: the view holds back only the stake, not what the other sections hold.
    const Outside o{0, worm_held(e, a)};
#else
    const Outside o = worm_outside(e, s(), a);
#endif
    return wvm::Funded{int64_t((__int128)e->rows[a].amba - o.amba), int64_t((__int128)e->rows[a].usdc - o.usdc)};
  }
  TC_FN void set_row(uint32_t a, wvm::Funded f) {
    if (a >= ACCOUNTS) return;
    const Outside o = worm_outside(e, s(), a);
    Row& r = e->rows[a];
    const int64_t usdc = int64_t((__int128)f.collateral + o.usdc), amba = int64_t((__int128)f.net_lots + o.amba);
    e->total_usdc = uint64_t((__int128)e->total_usdc + usdc - r.usdc);
    e->total_amba = uint64_t((__int128)e->total_amba + amba - r.amba);
    r.usdc = usdc;
    r.amba = amba;
    mark_row(t, a);
  }
  TC_FN uint32_t live() const { return e->sections[slot].live; }
  TC_FN uint32_t capacity() const { return ORDERS; }
  // The book in independent parts (coreb tick_prepare_lanes): one price level each, both sides.
  TC_FN uint32_t units() const { return 2u * TICKS; }
  template <class F> TC_FN void each_unit(uint32_t u, F f) const {
    const uint32_t side = u / TICKS, tick = u % TICKS;
    if (side > 1) return;
    const Section* x = &e->sections[slot];
    for (uint32_t at = x->levels[side][tick].head; at != NIL; at = x->orders[at].next) {
      const Order& o = x->orders[at];
      wvm::CbOrder c{};
      c.position = o.position; c.account = o.account; c.side = uint8_t(side); c.tick = uint16_t(tick);
      c.remaining = o.remaining;
      f(c);
    }
  }
  template <class F> TC_FN void each(F f) const {
    for (uint32_t u = 0; u < units(); ++u) each_unit(u, f);
  }
  TC_FN uint32_t at_of(uint64_t position, uint8_t side, uint16_t tick) const {
    if (side > 1 || tick >= TICKS) return NIL;
    const Section* x = &e->sections[slot];
    for (uint32_t at = x->levels[side][tick].head; at != NIL; at = x->orders[at].next)
      if (x->orders[at].position == position) return at;
    return NIL;
  }
  TC_FN bool find(uint64_t position, uint8_t side, uint16_t tick, wvm::CbOrder& out) const {
    const uint32_t at = at_of(position, side, tick);
    if (at == NIL) return false;
    const Order& o = e->sections[slot].orders[at];
    out.position = position; out.account = o.account; out.side = side; out.tick = tick; out.remaining = o.remaining;
    return true;
  }
  // An order leaves (a fill took it, a cancel, a tripped worm's): its lots leave its owner's sums and requirement.
  TC_FN void remove(const wvm::CbOrder& c) {
    const uint32_t at = at_of(c.position, c.side, c.tick);
    if (at == NIL) return;
    Section* x = s();
    const uint32_t a = x->orders[at].account;
    const Req before = req_of(e, x, a);
    agg_add(x->agg[a], c.side, -(int64_t)x->orders[at].remaining, c.tick);
    unlink_order(x, c.side, c.tick, at);
    req_move(e, a, before, req_of(e, x, a));
    mark_level(t, slot, c.side, c.tick);
  }
  TC_FN void set_remaining(const wvm::CbOrder& c, uint32_t remaining) {
    const uint32_t at = at_of(c.position, c.side, c.tick);
    if (at == NIL) return;
    if (!remaining) { remove(c); return; }
    Section* x = s();
    const uint32_t a = x->orders[at].account;
    const Req before = req_of(e, x, a);
    agg_add(x->agg[a], c.side, int64_t(remaining) - int64_t(x->orders[at].remaining), c.tick);
    x->orders[at].remaining = remaining;
#ifndef TC_BREAK_UW_MAKER_REQ
    req_move(e, a, before, req_of(e, x, a));  // (Broken build: a shrunk order's requirement left in the cache.)
#else
    (void)before;
#endif
    mark_level(t, slot, c.side, c.tick);
  }
  // A placement rests at its level's tail at its own position (the tick's P + j), as rest_order rests a remainder.
  TC_FN bool append(const wvm::CbOrder& c) {
    Section* x = s();
    if (x->free_head == NIL || x->live >= ORDERS || c.side > 1 || c.tick >= TICKS || c.account >= ACCOUNTS)
      return false;
    const Req before = req_of(e, x, c.account);
    const uint32_t at = x->free_head;
    Order* order = &x->orders[at];
    x->free_head = order->next;
    Level* lv = &x->levels[c.side][c.tick];
    order->position = c.position; order->account = c.account; order->remaining = c.remaining;
    order->next = NIL; order->prev = lv->tail;
    if (lv->tail != NIL) x->orders[lv->tail].next = at; else lv->head = at;
    lv->tail = at;
    x->live++;
    if (c.side == BID) { if (x->best_bid == NIL || c.tick > x->best_bid) x->best_bid = c.tick; }
    else if (x->best_ask == NIL || c.tick < x->best_ask) x->best_ask = c.tick;
    agg_add(x->agg[c.account], c.side, int64_t(c.remaining), c.tick);
    req_move(e, c.account, before, req_of(e, x, c.account));
#ifndef TC_BREAK_UW_APPEND_MARK
    mark_level(t, slot, c.side, c.tick);  // (Broken build: the placed order's level left unmarked.)
#endif
    return true;
  }
};

// ---- The opening ------------------------------------------------------------------------------------------------------
// The bank bound to `market` (a spot section's id: listed already or later; the engine refuses worm events until it is
// live and spot), Core B's default stake rules, `units` the max_tick_compute_units of every TICK, its mark from the
// section's sample. Once, at genesis (the design: the opening's words, carried as the futures opening's are).
TC_UNI void worm_open(Engine* e, uint32_t market, const uint8_t chain[32], uint64_t units) {
  wvm::init(e->worm, chain, market);
  e->worm_units = units;
  e->worm_open = 1;
  e->worm_pad = 0;
  worm_mark_refresh(e);
}

// ---- Orders the engine removes outside a TICK (tc/unified.cuh declares these; stage 2b, "the known gap") ----------------
// The registry entry whose sub-account is `account`, or WORMS.
TC_FN uint32_t worm_of_sub(const Engine* e, uint32_t account) {
  const wvm::Bank& b = e->worm;
  for (uint32_t i = 0; i < b.n_worms && i < wvm::WORMS; ++i)
    if (b.worms[i].sub_account == account) return i;
  return wvm::WORMS;
}
TC_FN void worm_order_gone(Engine* e, uint32_t slot, uint32_t account, uint64_t position, uint32_t remaining,
                           uint32_t side, int64_t cost) {
  if (!e->worm_open || slot != worm_slot(e)) return;
  const uint32_t wi = worm_of_sub(e, account);
  if (wi == wvm::WORMS) return;
  wvm::WormRec& r = e->worm.worms[wi];
  uint32_t j = 0;
  while (j < r.n_orders && j < wvm::WORM_ORDERS && r.orders[j].position != position) ++j;
  if (j >= r.n_orders || j >= wvm::WORM_ORDERS) return;
  const uint32_t had = r.orders[j].remaining;
  // What a LIMIT took since the worm's last tick: a fill, into the basis as the next tick's continuous fills read one.
  if (had > remaining) {
    const int64_t lots = int64_t(had - remaining);
    wvm::basis_fill(r, side == BID ? lots : -lots, cost);
  }
  for (uint32_t k = j + 1; k < r.n_orders && k < wvm::WORM_ORDERS; ++k) r.orders[k - 1] = r.orders[k];
  --r.n_orders;
}
TC_FN void worm_level_gone(Engine* e, uint32_t slot, uint32_t account, uint32_t side, uint32_t tick) {
  if (!e->worm_open || slot != worm_slot(e) || side > 1 || tick >= TICKS) return;
  const Section* s = &e->sections[slot];
  const int64_t cost = int64_t(s->words[0] + uint64_t(tick) * s->words[1]);
  for (uint32_t at = s->levels[side][tick].head; at != NIL; at = s->orders[at].next)
    if (s->orders[at].account == account)
      worm_order_gone(e, slot, account, s->orders[at].position, s->orders[at].remaining, side, cost);
}
TC_FN void worm_retick(Engine* e, uint32_t slot, uint64_t from_lo, uint64_t from_step, uint64_t to_lo,
                       uint64_t to_step) {
  if (!e->worm_open || slot != worm_slot(e)) return;
  const Grid from{from_lo, from_step, 1}, to{to_lo, to_step, 1};
  wvm::Bank& b = e->worm;
  for (uint32_t i = 0; i < b.n_worms && i < wvm::WORMS; ++i) {
    wvm::WormRec& r = b.worms[i];
    for (uint32_t j = 0; j < r.n_orders && j < wvm::WORM_ORDERS;) {
      wvm::Owned& o = r.orders[j];
      // An entry whose order no longer rests (a LIMIT took it whole since the last tick) moves as well.
      const uint32_t q = moved(from, to, o.tick);
      if (q != NIL) { o.tick = uint16_t(q); ++j; continue; }
#ifdef TC_BREAK_UW_ROLL_TAKEN
      ++j;  // (Broken build: the entry keeps its old tick; the next tick prices its fill on the new grid.)
#else
      // A tick the new grid lacks: the ROLL removed every order resting there (worm_order_gone), so this entry's order
      // was taken whole since the last tick. Its fill settles now, at the old grid's cost, and the entry goes.
      const int64_t lots = int64_t(o.remaining);
      wvm::basis_fill(r, o.side == BID ? lots : -lots, int64_t(from_lo + uint64_t(o.tick) * from_step));
      for (uint32_t k = j + 1; k < r.n_orders && k < wvm::WORM_ORDERS; ++k) r.orders[k - 1] = r.orders[k];
      --r.n_orders;
#endif
    }
  }
}

// ---- The events ---------------------------------------------------------------------------------------------------------
// A worm event's outcome closed: refused (no position, the counts untouched, digest zero) or applied at `position` with
// its v2 leaf (the request id and the manifest head after it; uni's event leaf over that bound request, no fills).
TC_UNI void worm_close(const Engine* e, Outcome* o, uint8_t reason, wvm::Outcome c, uint64_t position,
                       const uint8_t id[32], uint8_t* head_out = nullptr) {
  worm_stamp(WT_DONE, 0, 0, uint64_t(reason == OK ? STATUS_ACCEPTED : STATUS_REJECTED) | uint64_t(reason) << 8,
             uint64_t(c.cls) | uint64_t(c.code) << 8);
  // A refusal's class and code in the pad; an applied event's pad is zero (stage 2b: the row proofs remake its leaf from
  // the reply's head, as every other row's; an upload's "already staged" is its rested).
  o->pad[0] = reason != OK ? c.cls : 0;
  o->pad[1] = reason != OK ? c.code : 0;
  if (reason != OK) {
    o->position = 0;
    o->status = STATUS_REJECTED;
    o->reason = reason;
    o->fills = o->filled = o->rested = 0;
    o->notional = 0;
    for (int i = 0; i < 32; ++i) o->digest[i] = 0;
    return;
  }
  o->position = position;
  o->status = STATUS_ACCEPTED;
  o->reason = OK;
  uint8_t head[32], bound[32];
  wvm::manifest_head(e->worm, head);
  if (head_out) for (int i = 0; i < 32; ++i) head_out[i] = head[i];
  {
    Sha256 h;
    sha_init(&h);
    const uint8_t domain[32] = "amoeba/tensor/worm-vm-leaf/v2";
    sha_update(&h, domain, 32);
    sha_update(&h, id, 32);
    sha_update(&h, head, 32);
    sha_final(&h, bound);
  }
  Sha256 h;
  leaf_begin(&h, bound);
  sha_update(&h, o, 32);
  sha_final(&h, o->digest);
}
// The section's next position for an applied event other than a TICK (the engine's count with it).
TC_FN uint64_t worm_position(Engine* e, uint32_t slot, Touched* t) {
  ++e->executed;
  mark_section(t, slot);
  return ++e->sections[slot].executed;
}
TC_FN void worm_begin(Outcome* o) {
  o->position = 0; o->status = STATUS_ACCEPTED; o->reason = OK; o->pad[0] = o->pad[1] = 0;
  o->fills = o->filled = o->rested = 0; o->notional = 0;
}

// Kind 19: one upload part (its datagram as sent, the signature-length word included). Applied: rested = 0 staged, 1
// already staged.
TC_UNI void worm_upload(Engine* e, const uint8_t* bytes, uint32_t length, const uint8_t id[32], Outcome* o,
                        Touched* t, uint8_t* head = nullptr) {
  worm_begin(o);
  const uint32_t slot = worm_slot(e);
  worm_stamp(WT_EVENT, 19, slot == NIL ? 0 : e->sections[slot].executed, length, 0);
  if (slot == NIL) { worm_close(e, o, BAD_MARKET, wvm::Outcome{0, 0}, 0, id); return; }
  const wvm::Outcome c = wvm::upload(e->worm, bytes, length);
  if (!wvm::ok(c)) { worm_close(e, o, WORM_REFUSED, c, 0, id); return; }
  o->rested = c.code;
  worm_close(e, o, OK, c, worm_position(e, slot, t), id, head);
}

// Kind 20: REGISTER by `signer` (body: the image head, the sub-account). Before coreb's rules: a sub-account that is
// another live section's house trades only there (contract 3.2 item 2), so it is refused SUB_ACCOUNT_BUSY; this
// section's own house may run a worm (its quotes then keep the house's bounds: SpotKind). Coreb checks the rest against
// the sub-account's view (its peak equity at the mark: the row valued at the mark's cost). Applied: rested = the parts
// it consumed.
TC_UNI void worm_register(Engine* e, wvm::Blobs& blobs, uint32_t signer, const uint8_t body[64], const uint8_t id[32],
                          Outcome* o, Touched* t, uint8_t* head = nullptr) {
  worm_begin(o);
  const uint32_t slot = worm_slot(e);
  worm_stamp(WT_EVENT, 20, slot == NIL ? 0 : e->sections[slot].executed, signer, wvm::rd32(body + 32));
  if (slot == NIL) { worm_close(e, o, BAD_MARKET, wvm::Outcome{0, 0}, 0, id); return; }
  WormMarket view{e, slot, t};
  const uint32_t sub = wvm::rd32(body + 32);
  if (sub < ACCOUNTS) {
    const uint32_t own = owned_slot(e, sub);
#ifndef TC_BREAK_UW_HOUSE_ELSEWHERE
    if (own != NIL && own != slot) {  // (Broken build: another section's house runs a worm here.)
      worm_close(e, o, WORM_REFUSED, wvm::refused(wvm::R_SUB_ACCOUNT_BUSY), 0, id);
      return;
    }
#endif
  }
  const uint32_t live = sub < ACCOUNTS && has_orders(e->sections[slot].agg[sub]) ? 1u : 0u;
  uint64_t worm_id = 0;
  uint32_t parts = 0;
  worm_stamp(WT_ENGINE, 0, 0, live, e->worm.n_worms);
  const wvm::Outcome c = wvm::register_worm(e->worm, blobs, signer, body, view.row(sub), live, &worm_id, &parts,
                                           view.kind().terms);
  if (!wvm::ok(c)) { worm_close(e, o, WORM_REFUSED, c, 0, id); return; }
  o->rested = parts;
  worm_close(e, o, OK, c, worm_position(e, slot, t), id, head);
}

// Kind 21: CONTROL by `signer`. FUNDS_OUT (op 7, AMBA back to Solana from the bank) has no meaning here: the stake is
// the row's (UNSTAKE, then WITHDRAW), so it is malformed (OPERATION). An applied PAUSE (or a STAKE_DELTA that stops
// the worm) cancels its sub-account's resting orders at this position (rested = how many).
TC_UNI void worm_control(Engine* e, wvm::Blobs& blobs, uint32_t signer, const uint8_t body[64], const uint8_t id[32],
                         Outcome* o, Touched* t, uint8_t* head = nullptr) {
  worm_begin(o);
  const uint32_t slot = worm_slot(e);
  worm_stamp(WT_EVENT, 21, slot == NIL ? 0 : e->sections[slot].executed, signer, body[0]);
  if (slot == NIL) { worm_close(e, o, BAD_MARKET, wvm::Outcome{0, 0}, 0, id); return; }
  {
    wvm::Control parsed{};
    if (!wvm::parse_control(body, parsed) && parsed.op == wvm::OP_FUNDS_OUT) {
      worm_close(e, o, WORM_REFUSED, wvm::malformed(wvm::M_OPERATION), 0, id);
      return;
    }
  }
  uint32_t cancel_sub = 0xffffffffu;
  const wvm::Outcome c = wvm::control(e->worm, blobs, signer, body, &cancel_sub);
  if (!wvm::ok(c)) { worm_close(e, o, WORM_REFUSED, c, 0, id); return; }
  const uint64_t position = worm_position(e, slot, t);
  if (cancel_sub != 0xffffffffu) {
    WormMarket view{e, slot, t};
    o->rested = wvm::cancel_all(view, cancel_sub);
  }
  worm_close(e, o, OK, c, position, id, head);
}

// The leader's TICK at the section's next position P (tick id P; `hash` the certified parent hash the row carries,
// `time_ms` its leader-stamped time; units the opening's, margin 10,000: spot takes full margin only). Every admitted
// VM runs here on one thread (the sink's grid runs them a warp each, coreb tick_lanes.cuh). Applied: position P,
// fills = the batch's fill records, filled = their lots, rested = the placements n (at P + 1 .. P + n), notional = the
// clearing tick (0: none); each fill between two accounts joins the ROLL's input at the clearing tick, as a LIMIT's
// fill at the maker's tick does. A provisioning failure in the commit (class 3, unreachable while admission keeps to
// the order pool) is reported as WORM_REFUSED with the state part-written: the caller stops (CORRUPT_STATE).
TC_UNI void worm_tick(Engine* e, wvm::Blobs& blobs, wvm::Work& work, wvm::TickRecord& rec, const uint8_t hash[32],
                      uint64_t time_ms, const uint8_t id[32], Outcome* o, Touched* t, uint8_t* head = nullptr) {
  worm_begin(o);
  const uint32_t slot = worm_slot(e);
  worm_stamp(WT_EVENT, 22, slot == NIL ? 0 : e->sections[slot].executed, time_ms, e->worm.n_worms);
  if (slot == NIL) { worm_close(e, o, BAD_MARKET, wvm::Outcome{0, 0}, 0, id); return; }
  WormMarket view{e, slot, t};
  wvm::TickInput in{};
  in.tick_id = e->sections[slot].executed + 1;
  for (int i = 0; i < 32; ++i) in.block_hash[i] = hash[i];
  in.units = e->worm_units;
  in.margin_bps = 10000;
  in.time_ms = time_ms;
  worm_stamp(WT_PREPARE, 0, 0, in.tick_id, wvm::active_count(e->worm));
  wvm::Outcome c = wvm::tick_prepare(e->worm, blobs, view, in, work);
  if (wvm::ok(c)) {
    // One lane alone on a card (worm_vm.cuh WORM_VM_ONE_LANE_BROADCAST: no warp-wide broadcast with one lane).
    for (uint32_t i = 0; i < work.admitted; ++i) {
      worm_stamp(WT_INVOKE, 0, 0, i, work.admitted);
      wvm::tick_invoke(work, i, ::tc_worm::Workers{0, 1});
    }
    worm_stamp(WT_SETTLE, 0, 0, work.admitted, work.n_tripped);
    c = wvm::tick_settle(e->worm, view, work, rec);
    worm_stamp(WT_COMMIT, 0, 0, uint64_t(c.cls) | uint64_t(c.code) << 8, rec.n_fills);
    if (wvm::ok(c)) c = wvm::tick_commit(e->worm, view, work, rec);
  }
  if (!wvm::ok(c)) { worm_close(e, o, WORM_REFUSED, c, 0, id); return; }
  mark_section(t, slot);
  Section* s = &e->sections[slot];
  uint64_t lots = 0;
  for (uint32_t i = 0; i < rec.n_fills; ++i) {
    lots += rec.fills[i].lots;
#ifndef TC_BREAK_UW_ROLL_INPUT
    // (Broken build: the batch's fills never reach the ROLL's input.)
    if (rec.fills[i].buyer != rec.fills[i].seller) roll_add(s, rec.fills[i].lots, rec.clearing_tick);
#endif
  }
  o->fills = rec.n_fills;
  o->filled = uint32_t(lots);
  o->rested = rec.n_placements;
  o->notional = rec.clearing_tick;
  worm_close(e, o, OK, c, in.tick_id, id, head);
}
