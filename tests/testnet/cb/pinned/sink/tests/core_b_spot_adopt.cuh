// The spot chain's side of the adoption (the unified contract 16.3, 16.4; slice U7, step A;
// a TC_SPOT build): the engine part of 14.5's opening digest of the unified opening that adopts this market, computed
// from the spot MarketState as it stands, in 14.5's order (core_b_unified.cuh opening_engine hashes the same words
// over a uni::Engine; unified_adopt.py over the spot export's words):
//   domain "amoeba/dev-service/opening/u1", R, the chain field, E = executed, the faucet byte,
//   R rows [usdc = quote, amba = base, usdc_received = quote_received, usdc_sent = quote_sent,
//           amba_received = base_received, amba_sent = base_sent] (the identity slot map),
//   D = 1 and its entry (market, kind 1 spot, state 1 live, slot 0, a zero root), S = 1,
//   the section's 30 header words (14.4: market, 1, executed E, live, product 0, expiry 0, lo, step, lot, the roll input
//   as it stands (no roll at the cut), rolls 0, the record zero, CREDIT_NONE, credit and oracle words zero, ranges zero),
//   each resting order [side*1024+tick, position, account, remaining] in book order (bids then asks, ticks ascending,
//   FIFO a level).
// The caller (term_end.cuh adoption_digest) hashes the authority after it (cursors, no session, the bridge recipients,
// the deprecated set), finishes U and wraps it with the record (core_b_adoption.cuh).
#pragma once
#if !TC_SPOT
#error "core_b_spot_adopt.cuh is the spot market's (TC_SPOT)"
#endif

namespace tc::spot_adopt {
constexpr uint64_t KIND_SPOT = 1, DIR_LIVE = 1, CREDIT_NONE = 0xFFFFFFFFull;
constexpr uint32_t HEADER_WORDS = 30;

// The adopted section's 30 header words (14.4) of a spot market `market`.
TC_FN void header_words(const MarketState& m, uint32_t market, uint64_t* w) {
  for (uint32_t i = 0; i < HEADER_WORDS; ++i) w[i] = 0;
  w[0] = market; w[1] = KIND_SPOT; w[2] = m.executed; w[3] = m.live; w[4] = 0; w[5] = 0;
  w[6] = m.grid_lo; w[7] = m.grid_step; w[8] = m.grid_lot;
  w[9] = m.roll_lots[0]; w[10] = m.roll_lots[1]; w[11] = m.roll_ticks[0]; w[12] = m.roll_ticks[1]; w[13] = 0;
  w[20] = CREDIT_NONE;
}

// 14.5's engine part of the adoption opening (the header's comment). False when the book's lists overrun or hold
// another count than `live` (no state's book).
TC_FN bool opening_engine(Sha256& h, const MarketState& m, uint32_t roots, const uint8_t chain[32], bool faucet,
                          uint32_t market) {
  uint8_t domain[32];
  {
    const char text[] = "amoeba/dev-service/opening/u1";
    for (uint32_t i = 0; i < 32; ++i) domain[i] = i < sizeof(text) - 1 ? uint8_t(text[i]) : 0;
  }
  sha_update(&h, domain, 32);
  hash_u64(h, roots); sha_update(&h, chain, 32); hash_u64(h, m.executed);
  const uint8_t flag = faucet ? 1 : 0;
  sha_update(&h, &flag, 1);
  for (uint32_t a = 0; a < roots; ++a) {
    const Balance& r = m.accounts[a];
#ifdef TC_BREAK_ADOPT_ROW_SWAP
    hash_u64(h, uint64_t(r.base)); hash_u64(h, uint64_t(r.quote)); hash_u64(h, r.quote_received);   // Broken build
#else
    hash_u64(h, uint64_t(r.quote)); hash_u64(h, uint64_t(r.base)); hash_u64(h, r.quote_received);
#endif
    hash_u64(h, r.quote_sent); hash_u64(h, r.base_received); hash_u64(h, r.base_sent);
  }
  const uint8_t zero[32] = {};
  hash_u64(h, 1);                                                   // D
  hash_u64(h, market); hash_u64(h, KIND_SPOT); hash_u64(h, DIR_LIVE); hash_u64(h, 0); sha_update(&h, zero, 32);
  hash_u64(h, 1);                                                   // S
  uint64_t w[HEADER_WORDS];
  header_words(m, market, w);
  for (uint32_t i = 0; i < HEADER_WORDS; ++i) hash_u64(h, w[i]);
  uint32_t count = 0;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t tick = 0; tick < TICKS; ++tick)
      for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next) {
        if (at >= ORDERS || count >= ORDERS) return false;
        const Order& o = m.orders[at];
        hash_u64(h, side * 1024 + tick); hash_u64(h, o.position); hash_u64(h, o.account); hash_u64(h, o.remaining);
        ++count;
      }
  return count == m.live;
}
}  // namespace tc::spot_adopt
