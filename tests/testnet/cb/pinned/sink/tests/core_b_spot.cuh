// The AMBA/USDC spot market's term end on the card (docs/markets.md; a
// TC_SPOT build): the export's market words, the grid's roll, and the market part of the next opening's digest, each
// exactly as pinned/bundle/driver/spot_state.py states them (words, roll, opening_digest), so the term-end statement the
// validators sign names the rolled opening the gateway computes from the same export. Plain functions of a MarketState:
// core_b_live_sink.cu's readback, term end and opening use them, and tests/spot_engine.cu runs them on the host against
// spot_state.py (traffic/spot_fuzz.py).
//
// The roll (section 3, run on committed state at a term's end): the term's volume-weighted fill tick (spot_roll_tick:
// fills between two accounts only, so a self fill moves nothing) prices the roll; above twice the step's reference
// (REFERENCE_STEPS steps) the step doubles, under half of it the step halves (at least 1), once a roll; then, when the
// step changed or the tick is outside KEEP (256..767), the grid is re-centred so that price sits on CENTRE (512), lo
// moving by whole new steps (on the highest tick below 512 that keeps lo >= 0). A grid no market can hold
// (spot_grid_valid) leaves the term's grid. A resting order keeps its cost and its position: placed again on the new
// grid's tick of that cost, or, with none in 0..1023, not placed (its reservation lived only in the sums).
#pragma once
#if !TC_SPOT
#error "core_b_spot.cuh is the spot market's (TC_SPOT)"
#endif

namespace tc::spot_term {
constexpr uint32_t CENTRE = 512, KEEP_LO = 256, KEEP_HI = 767;
constexpr uint64_t REFERENCE_STEPS = 1000;
constexpr uint64_t SPOT_MARK = 0x31544B4D544F5053ull;  // "SPOTMKT1", little-endian
constexpr uint32_t HEADER_WORDS = 10, GRID_WORDS = 3, ROW_WORDS = 6, ORDER_WORDS = 4;
constexpr uint64_t MARKET_WORDS_MAX = HEADER_WORDS + GRID_WORDS + uint64_t(ROW_WORDS) * ACCOUNTS + uint64_t(ORDER_WORDS) * ORDERS;

struct Grid { uint64_t lo, step, lot; };
TC_FN Grid grid_of(const MarketState& m) { return Grid{m.grid_lo, m.grid_step, m.grid_lot}; }
TC_FN bool same_grid(const Grid& a, const Grid& b) { return a.lo == b.lo && a.step == b.step && a.lot == b.lot; }

// The grid after the term's roll (the header's comment). The term's grid when no fill between two accounts happened.
TC_FN Grid roll(const MarketState& m) {
  const Grid g = grid_of(m);
#ifdef TC_BREAK_SPOT_ROLL_KEEP
  return g;  // Broken build: the grid never rolls.
#endif
  const uint32_t at = spot_roll_tick(m.roll_lots, m.roll_ticks);
  if (at == NIL || at >= TICKS) return g;
  const uint64_t price = g.lo + uint64_t(at) * g.step;
  uint64_t step = g.step;
  const unsigned __int128 reference = (unsigned __int128)g.step * REFERENCE_STEPS;
  if ((unsigned __int128)price > 2 * reference) step = g.step * 2;
  else if (2 * (unsigned __int128)price < reference && g.step >= 2) step = g.step / 2;
  if (step == g.step && at >= KEEP_LO && at <= KEEP_HI) return g;
  const uint64_t below = price / step, centre = below < CENTRE ? below : CENTRE;
  const Grid next{price - centre * step, step, g.lot};
  return spot_grid_valid(next.lo, next.step, next.lot) ? next : g;
}
// The tick of `to` whose cost is tick `tick`'s cost on `from`, or NIL when `to` has none in 0..1023.
TC_FN uint32_t moved(const Grid& from, const Grid& to, uint32_t tick) {
  const uint64_t cost = from.lo + uint64_t(tick) * from.step;
  if (cost < to.lo || (cost - to.lo) % to.step) return NIL;
  const uint64_t t = (cost - to.lo) / to.step;
  return t < TICKS ? uint32_t(t) : NIL;
}

// The export's market words (spot_state.words before the authority words): [SPOT_MARK, executed, live, ok, total_base,
// total_quote, roll lots low, high, roll lots x tick low, high], [lo, step, lot], one six-word row per market account,
// then each resting order [side*1024+tick, position, account, remaining] in book order. `ok` is written 1 here when the
// book holds exactly `live` orders (the caller adds its own checks to it). Returns the words written, or 0 when the
// book's lists overrun.
TC_FN uint64_t export_market(const MarketState& m, uint64_t* out) {
  out[0] = SPOT_MARK; out[1] = m.executed; out[2] = m.live; out[3] = 0;
  out[4] = m.total_base; out[5] = m.total_quote;
  out[6] = m.roll_lots[0]; out[7] = m.roll_lots[1]; out[8] = m.roll_ticks[0]; out[9] = m.roll_ticks[1];
  out[10] = m.grid_lo; out[11] = m.grid_step; out[12] = m.grid_lot;
  uint64_t at = HEADER_WORDS + GRID_WORDS;
  for (uint32_t a = 0; a < ACCOUNTS; ++a, at += ROW_WORDS) {
    const Balance& r = m.accounts[a];
    out[at] = uint64_t(r.base); out[at + 1] = uint64_t(r.quote); out[at + 2] = r.base_received;
    out[at + 3] = r.base_sent; out[at + 4] = r.quote_received; out[at + 5] = r.quote_sent;
  }
  uint32_t count = 0;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t tick = 0; tick < TICKS; ++tick)
      for (uint32_t s = m.levels[side][tick].head; s != NIL; s = m.orders[s].next) {
        if (s >= ORDERS || count >= ORDERS) return 0;
        const Order& o = m.orders[s];
        out[at] = side * 1024 + tick; out[at + 1] = o.position; out[at + 2] = o.account; out[at + 3] = o.remaining;
        at += ORDER_WORDS; ++count;
      }
  out[3] = count == m.live;
  return at;
}

// The market part of the next opening's digest (spot_state.opening_digest up to and including the faucet byte): the
// domain, `roots`, the count of orders the rolled grid places, the chain id field, the executed position, the rolled
// grid, each root's six words, each placed order [side*1024+new tick, position, account, remaining] in position order,
// the faucet byte. The caller hashes the rest as the futures opening does (cursors, sessions, bridge recipients, the
// deprecated set) and finishes it. `pairs`: 2 x ORDERS words of scratch. False when the book's lists overrun.
TC_FN bool opening_market(Sha256& h, const MarketState& m, uint32_t roots, const uint8_t chain[32], bool faucet,
                          uint64_t* pairs, Grid* rolled = nullptr) {
  uint32_t live = 0;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t tick = 0; tick < TICKS; ++tick)
      for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next) {
        if (at >= ORDERS || live >= ORDERS) return false;
        const uint64_t position = m.orders[at].position, key = (uint64_t(side * 1024 + tick) << 32) | at;
        uint32_t i = live++;
        while (i && pairs[2 * (i - 1)] > position) {
          pairs[2 * i] = pairs[2 * (i - 1)]; pairs[2 * i + 1] = pairs[2 * i - 1]; --i;
        }
        pairs[2 * i] = position; pairs[2 * i + 1] = key;
      }
  if (live != m.live) return false;
  const Grid from = grid_of(m), to = roll(m);
  if (rolled) *rolled = to;
  uint32_t placed = 0;
  for (uint32_t i = 0; i < live; ++i) placed += moved(from, to, uint32_t(pairs[2 * i + 1] >> 32) % 1024) != NIL;
  uint8_t domain[32];
  {
    const char text[] = "amoeba/dev-service/opening/s1";
    for (uint32_t i = 0; i < 32; ++i) domain[i] = i < sizeof(text) - 1 ? uint8_t(text[i]) : 0;
  }
  sha_update(&h, domain, 32);
  hash_u64(h, roots); hash_u64(h, placed); sha_update(&h, chain, 32); hash_u64(h, m.executed);
  hash_u64(h, to.lo); hash_u64(h, to.step); hash_u64(h, to.lot);
  for (uint32_t a = 0; a < roots; ++a) {
    const Balance& r = m.accounts[a];
    hash_u64(h, uint64_t(r.base)); hash_u64(h, uint64_t(r.quote)); hash_u64(h, r.base_received);
    hash_u64(h, r.base_sent); hash_u64(h, r.quote_received); hash_u64(h, r.quote_sent);
  }
  for (uint32_t i = 0; i < live; ++i) {
    const uint32_t key = uint32_t(pairs[2 * i + 1] >> 32), side = key / 1024;
    const uint32_t tick = moved(from, to, key % 1024);
    if (tick == NIL) continue;
    const Order& o = m.orders[uint32_t(pairs[2 * i + 1])];
    hash_u64(h, side * 1024 + tick); hash_u64(h, pairs[2 * i]);
    hash_u64(h, o.account); hash_u64(h, o.remaining);
  }
  const uint8_t flag = faucet ? 1 : 0;
  sha_update(&h, &flag, 1);
  return true;
}

// A spot market's words of a background checkpoint's layout (core_b_live_sink/checkpoint.cuh
// tc_live_sink_checkpoint_layout; checkpoint_export.py LAYOUT words 2-17 and SPOT_LAYOUT, words 85-92): where the
// snapshot holds the market's fields, byte offsets from `base` (the snapshot's first byte; tests/spot_engine.cu's raw
// dump passes the market's own). Word 7, the futures' total, is NO_COLLATERAL (all ones): a spot market has none; its
// row is the 48-byte SpotBalance (word 14). The block after CHECKPOINT_MARK: each asset's total, the grid's three
// words and the roll input's two u128 ([low, high] each), so the host lays out the export's header (export_market's
// order) and hashes the market root (market-state/s1 or s2) from the snapshot alone.
constexpr uint32_t CHECKPOINT_AT = 85, CHECKPOINT_WORDS = 93;
constexpr uint64_t CHECKPOINT_MARK = 0x31504b43544f5053ull;  // "SPOTCKP1", little-endian
TC_FN void checkpoint_layout(const MarketState& m, const void* base, uint64_t* out) {
  const auto at = [&](const void* field) {
    return uint64_t(reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(base));
  };
  const auto apart = [](const void* a, const void* b) {
    return uint64_t(reinterpret_cast<const char*>(b) - reinterpret_cast<const char*>(a));
  };
  const Order& o = m.orders[0];
  out[2] = at(&m.executed); out[3] = at(&m.live); out[4] = at(&m.levels[0][0]); out[5] = at(&m.orders[0]);
  out[6] = at(&m.accounts[0]); out[7] = ~uint64_t(0);
  out[8] = TICKS; out[9] = ORDERS; out[10] = ACCOUNTS; out[11] = NIL;
  out[12] = apart(&m.levels[0][0], &m.levels[0][1]); out[13] = apart(&m.orders[0], &m.orders[1]);
  out[14] = apart(&m.accounts[0], &m.accounts[1]);
  out[15] = apart(&o, &o.account); out[16] = apart(&o, &o.remaining); out[17] = apart(&o, &o.next);
  out[CHECKPOINT_AT] = CHECKPOINT_MARK;
  out[CHECKPOINT_AT + 1] = at(&m.total_base); out[CHECKPOINT_AT + 2] = at(&m.total_quote);
  out[CHECKPOINT_AT + 3] = at(&m.grid_lo); out[CHECKPOINT_AT + 4] = at(&m.grid_step); out[CHECKPOINT_AT + 5] = at(&m.grid_lot);
  out[CHECKPOINT_AT + 6] = at(&m.roll_lots[0]); out[CHECKPOINT_AT + 7] = at(&m.roll_ticks[0]);
}
}  // namespace tc::spot_term
