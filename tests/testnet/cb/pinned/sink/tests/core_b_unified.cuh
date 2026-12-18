// The unified engine's term words on the card (the unified contract section 14; a
// TC_UNIFIED build): the opening economics' engine part (14.2) loaded and checked, the export's market words (14.3,
// 14.4), the engine part of the next opening's digest (14.5) and the background checkpoint's unified block (14.6).
// Plain functions of a uni::Engine: core_b_live_sink.cu's init, readback, term end and checkpoint layout use them.
// The term end does not roll a spot grid (rolls are in-term ROLL imports, contract 4): the opening is the state as
// it stands.
#pragma once
#if !TC_UNIFIED
#error "core_b_unified.cuh is the unified engine's (TC_UNIFIED)"
#endif

namespace tc::uni_term {
using uni::Engine;
using uni::Section;
using uni::DirEntry;
using uni::Row;
constexpr uint64_t ECON_MARK = 0x314f434546494e55ull;        // "UNIFECO1"
constexpr uint64_t EXPORT_MARK = 0x31544b4d46494e55ull;      // "UNIFMKT1"
constexpr uint64_t CHECKPOINT_MARK = 0x31504b4346494e55ull;  // "UNIFCKP1"
#if TC_UNIFIED_SPOT_HOUSE
// Contract 21.6: the header carries the spot house's five words after the ranges' (every section; a futures one's 0).
constexpr uint32_t ECON_HEAD = 5, ROW_WORDS = 6, DIR_WORDS = 8, HEADER_WORDS = 35, EXPORT_HEAD = 10, ORDER_WORDS = 4;
#else
constexpr uint32_t ECON_HEAD = 5, ROW_WORDS = 6, DIR_WORDS = 8, HEADER_WORDS = 30, EXPORT_HEAD = 10, ORDER_WORDS = 4;
#endif
#if TC_UNIFIED_SPOT_HOUSE
// Contract 21.6: the spot house's five offsets after the block, at words 160-164 (checkpoint_layout).
constexpr uint32_t CHECKPOINT_AT = 96, CHECKPOINT_WORDS = 168;
#else
constexpr uint32_t CHECKPOINT_AT = 96, CHECKPOINT_WORDS = 160;
#endif
// The most words an export's market part takes (14.3, 14.9 as contract 18 has it): the driver sizes the book readback
// by it. Only a futures section carries its 2A position words, and at most FUTURE_SLOTS sections are futures ones.
constexpr uint64_t EXPORT_WORDS_MAX = EXPORT_HEAD + uint64_t(ROW_WORDS) * ACCOUNTS + uint64_t(DIR_WORDS) * uni::DIRECTORY +
    uint64_t(uni::SECTIONS) * (HEADER_WORDS + uint64_t(ORDER_WORDS) * ORDERS) + uint64_t(uni::FUTURE_SLOTS) * 2ull * ACCOUNTS;

// ---- 14.4: a section's 30 header words (35 with TC_UNIFIED_SPOT_HOUSE: target, ref, ref_n, ref_t, frozen at 30-34) --
TC_FN void header_words(const Section& s, uint64_t* w) {
  w[0] = s.market; w[1] = s.kind; w[2] = s.executed; w[3] = s.live; w[4] = s.product; w[5] = s.expiry;
  w[6] = s.words[0]; w[7] = s.words[1]; w[8] = s.words[2];
  w[9] = s.roll_lots[0]; w[10] = s.roll_lots[1]; w[11] = s.roll_ticks[0]; w[12] = s.roll_ticks[1]; w[13] = s.rolls;
  w[14] = s.record.phase; w[15] = s.record.source; w[16] = s.record.n; w[17] = s.record.value; w[18] = s.record.k;
  w[19] = s.record.s;
  w[20] = s.credit_owner; w[21] = s.credit_limit; w[22] = s.short_d; w[23] = s.short_r;
  w[24] = s.oracle_in; w[25] = s.oracle_out;
  w[26] = s.range_ed; w[27] = s.range_eu; w[28] = s.range_sigma; w[29] = s.range_spread_bps;
#if TC_UNIFIED_SPOT_HOUSE
  w[30] = s.house_target; w[31] = s.house_ref; w[32] = s.house_ref_n; w[33] = s.house_ref_t; w[34] = s.house_frozen;
#endif
}
// The header's fields from its words (the opening), false when a word does not fit its field. The book, positions and
// sums are the caller's.
TC_FN bool header_from(Section& s, const uint64_t* w) {
  if ((w[0] | w[1] | w[3] | w[4] | w[20] | w[28] | w[29]) >> 32 || (w[14] | w[15]) >> 8) return false;
#if TC_UNIFIED_SPOT_HOUSE
  if (w[34] > 1) return false;  // the breaker is 0 or 1
  s.house_target = w[30]; s.house_ref = w[31]; s.house_ref_n = w[32]; s.house_ref_t = w[33];
  s.house_frozen = uint32_t(w[34]); s.house_pad = 0;
#endif
  s.market = uint32_t(w[0]); s.kind = uint32_t(w[1]); s.executed = w[2];
  s.product = uint32_t(w[4]); s.expiry = w[5];
  s.words[0] = w[6]; s.words[1] = w[7]; s.words[2] = w[8];
  s.roll_lots[0] = w[9]; s.roll_lots[1] = w[10]; s.roll_ticks[0] = w[11]; s.roll_ticks[1] = w[12]; s.rolls = w[13];
  s.record = {};
  s.record.phase = uint8_t(w[14]); s.record.source = uint8_t(w[15]); s.record.n = w[16]; s.record.value = w[17];
  s.record.k = w[18]; s.record.s = w[19];
  s.credit_owner = uint32_t(w[20]); s.credit_pad = 0;
  s.credit_limit = w[21]; s.short_d = w[22]; s.short_r = w[23]; s.oracle_in = w[24]; s.oracle_out = w[25];
  s.range_ed = w[26]; s.range_eu = w[27]; s.range_sigma = uint32_t(w[28]); s.range_spread_bps = uint32_t(w[29]);
  return true;
}
TC_FN void row_words(const Row& r, uint64_t* w) {
  w[0] = uint64_t(r.usdc); w[1] = uint64_t(r.amba); w[2] = r.usdc_received; w[3] = r.usdc_sent;
  w[4] = r.amba_received; w[5] = r.amba_sent;
}
TC_FN void dir_words(const DirEntry& d, uint64_t* w) {
  w[0] = d.market; w[1] = d.kind; w[2] = d.state; w[3] = d.slot;
  for (uint32_t i = 0; i < 4; ++i) w[4 + i] = auth::read64(d.root + 8 * i);
}

// ---- 14.3: the export's market words -------------------------------------------------------------------------------------
// [UNIFMKT1, executed, live orders, ok, total_usdc, total_amba, test_faucet, D, S, W], A rows, D directory entries,
// each live section in directory order (header, a futures section's A net_lots and A range words, its orders in book
// order). `ok` (word 3) is written 1 here when every live book holds exactly its `live` orders and rows and positions
// R..A-1 are zero (the caller adds the state root's). Returns W, or 0 when a book's lists overrun.
static __device__ __noinline__ uint64_t export_engine(const Engine& e, uint32_t roots, uint64_t* out) {
  uint64_t live = 0, sections = 0;
  bool ok = true;
  uint64_t at = EXPORT_HEAD;
  for (uint32_t a = 0; a < ACCOUNTS; ++a, at += ROW_WORDS) {
    row_words(e.rows[a], out + at);
    if (a >= roots && (e.rows[a].usdc || e.rows[a].amba || e.rows[a].usdc_received || e.rows[a].usdc_sent ||
                       e.rows[a].amba_received || e.rows[a].amba_sent)) ok = false;
  }
  for (uint32_t i = 0; i < e.directory_count; ++i, at += DIR_WORDS) dir_words(e.directory[i], out + at);
  for (uint32_t i = 0; i < e.directory_count; ++i) {
    const DirEntry& d = e.directory[i];
    if (d.state != uni::DIR_LIVE) continue;
    if (d.slot >= uni::SECTIONS || e.sections[d.slot].market != d.market) return 0;
    const Section& s = e.sections[d.slot];
    ++sections;
    header_words(s, out + at); at += HEADER_WORDS;
    if (s.kind == uni::KIND_FUTURES) {
      const uni::Positions* p = uni::positions_of(&e, &s);
      if (!p) return 0;
      for (uint32_t a = 0; a < ACCOUNTS; ++a) {
        out[at + a] = uint64_t(p->net_lots[a]);
        out[at + ACCOUNTS + a] = p->range[a];
        if (a >= roots && (p->net_lots[a] || p->range[a])) ok = false;
      }
      at += 2ull * ACCOUNTS;
    }
    uint32_t count = 0;
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t tick = 0; tick < TICKS; ++tick)
        for (uint32_t k = s.levels[side][tick].head; k != NIL; k = s.orders[k].next) {
          if (k >= ORDERS || count >= ORDERS) return 0;
          const Order& o = s.orders[k];
          out[at] = side * 1024 + tick; out[at + 1] = o.position; out[at + 2] = o.account; out[at + 3] = o.remaining;
          at += ORDER_WORDS; ++count;
        }
    ok = ok && count == s.live;
    live += count;
  }
  out[0] = EXPORT_MARK; out[1] = e.executed; out[2] = live; out[3] = ok; out[4] = e.total_usdc;
  out[5] = e.total_amba; out[6] = e.test_faucet; out[7] = e.directory_count; out[8] = sections; out[9] = at;
  return at;
}

// ---- 14.5: the engine part of the opening digest --------------------------------------------------------------------------
// The domain, R, the chain field, E (the engine's executed), the faucet byte, the R rows, the directory, the live
// sections in directory order (header, a futures section's R net_lots and R range words, the orders in book order).
// The caller hashes the authority after it (cursors, sessions, bridge recipients, the deprecated set) and finishes it.
// False when the directory and the slots disagree or a book's lists overrun.
static __device__ __noinline__ bool opening_engine(Sha256& h, const Engine& e, uint32_t roots, const uint8_t chain[32]) {
  uint8_t domain[32];
  {
    const char text[] = "amoeba/dev-service/opening/u1";
    for (uint32_t i = 0; i < 32; ++i) domain[i] = i < sizeof(text) - 1 ? uint8_t(text[i]) : 0;
  }
  sha_update(&h, domain, 32);
  hash_u64(h, roots); sha_update(&h, chain, 32); hash_u64(h, e.executed);
  const uint8_t faucet = e.test_faucet ? 1 : 0;
  sha_update(&h, &faucet, 1);
  uint64_t w[HEADER_WORDS];
  for (uint32_t a = 0; a < roots; ++a) {
    row_words(e.rows[a], w);
    for (uint32_t i = 0; i < ROW_WORDS; ++i) hash_u64(h, w[i]);
  }
  hash_u64(h, e.directory_count);
  uint64_t live_sections = 0;
  for (uint32_t i = 0; i < e.directory_count; ++i) {
    const DirEntry& d = e.directory[i];
    hash_u64(h, d.market); hash_u64(h, d.kind); hash_u64(h, d.state); hash_u64(h, d.slot);
    sha_update(&h, d.root, 32);
    live_sections += d.state == uni::DIR_LIVE;
  }
  hash_u64(h, live_sections);
  for (uint32_t i = 0; i < e.directory_count; ++i) {
    const DirEntry& d = e.directory[i];
    if (d.state != uni::DIR_LIVE) continue;
    if (d.slot >= uni::SECTIONS || e.sections[d.slot].market != d.market) return false;
    const Section& s = e.sections[d.slot];
    header_words(s, w);
    for (uint32_t k = 0; k < HEADER_WORDS; ++k) hash_u64(h, w[k]);
    if (s.kind == uni::KIND_FUTURES) {
      const uni::Positions* p = uni::positions_of(&e, &s);
      if (!p) return false;
      for (uint32_t a = 0; a < roots; ++a) hash_u64(h, uint64_t(p->net_lots[a]));
      for (uint32_t a = 0; a < roots; ++a) hash_u64(h, p->range[a]);
    }
    uint32_t count = 0;
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t tick = 0; tick < TICKS; ++tick)
        for (uint32_t k = s.levels[side][tick].head; k != NIL; k = s.orders[k].next) {
          if (k >= ORDERS || count >= ORDERS) return false;
          const Order& o = s.orders[k];
          hash_u64(h, side * 1024 + tick); hash_u64(h, o.position); hash_u64(h, o.account); hash_u64(h, o.remaining);
          ++count;
        }
    if (count != s.live) return false;
  }
  return true;
}

// ---- 16.4: an adoption term's section (the record's check beside core_b_adoption.cuh record_matches) ------------------
// The opening an adoption record comes with holds exactly the adopted market: one directory entry, live, of kind spot,
// on slot 0, its id `market` (the chain's MARKET), its `executed` the engine's (the chain's count and the section's
// continue the predecessor's from the same E).
TC_FN bool adopted_section_ok(const Engine& e, uint32_t market) {
  if (e.directory_count != 1) return false;
  const DirEntry& d = e.directory[0];
  if (d.market != market || d.kind != uni::KIND_SPOT || d.state != uni::DIR_LIVE || d.slot != 0) return false;
  const Section& s = e.sections[0];
  return s.market == market && s.kind == uni::KIND_SPOT && s.executed == e.executed;
}

// ---- 14.2: the opening economics' engine part ------------------------------------------------------------------------------
// Every section's resting sums from its book and the requirement caches from every section's positions and sums
// (contract 1.4; the engine's own rebuild, as req_match recounts them).
static __device__ __noinline__ void rebuild_caches(Engine& e) {
#if TC_UNIFIED_REQ_CACHE
  for (uint32_t a = 0; a < ACCOUNTS; ++a) e.req_usdc[a] = e.req_amba[a] = 0;
#endif
  for (uint32_t i = 0; i < uni::SECTIONS; ++i) {
    Section& s = e.sections[i];
    if (!s.market) continue;
    for (uint32_t a = 0; a < ACCOUNTS; ++a) s.agg[a] = {};
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t p = 0; p < TICKS; ++p)
        for (uint32_t k = s.levels[side][p].head; k != NIL; k = s.orders[k].next)
          uni::agg_add(s.agg[s.orders[k].account], side, s.orders[k].remaining, p);
#if TC_UNIFIED_REQ_CACHE
    for (uint32_t a = 0; a < ACCOUNTS; ++a)
      if (uni::net_of(&e, &s, a) || uni::has_orders(s.agg[a])) uni::req_add(&e, a, uni::req_of(&e, &s, a), true);
#endif
  }
}
// Whether a section's credit words are ones a state holds (authority.cuh credit_held's rules, per section).
TC_FN bool credit_held(const Section& s) {
  const bool final_ = s.record.phase == uni::PHASE_FINAL;
  if (s.credit_owner == uni::CREDIT_NONE && (s.credit_limit || s.short_d || s.short_r)) return false;
  if (final_ && s.credit_limit) return false;
  return s.short_d ? final_ && s.short_d <= s.short_r : s.short_r == 0;
}
// The engine part of a unified opening (14.2) into `e`, which auth::init left empty (no rows, sections or directory):
// the mark, R, the faucet flag, D, S, the R rows, the directory, the S sections. Returns the words it took (the carried
// part follows them), or 0 with `why` the reason: 20 the head, 21 a row, 22 the directory, 23 a section header, 24 a
// section's book, 25 the totals or a free below zero, 26 the faucet flag.
static __device__ __noinline__ uint64_t open_engine(Engine& e, const uint64_t* econ, uint64_t words, uint32_t roots,
                                                    uint32_t* why) {
  *why = 20;
  if (words < ECON_HEAD || econ[0] != ECON_MARK || econ[1] != roots || econ[2] > 1 || econ[3] > uni::DIRECTORY ||
      econ[4] > uni::SECTIONS || econ[4] > econ[3])
    return 0;
  const uint32_t D = uint32_t(econ[3]), S = uint32_t(econ[4]);
  if (words < ECON_HEAD + uint64_t(ROW_WORDS) * roots + uint64_t(DIR_WORDS) * D) return 0;
  *why = 26;
  if ((econ[2] != 0) != (e.test_faucet != 0)) return 0;   // the genesis flag is the economics' (init sets both)
  uint64_t at = ECON_HEAD;
  *why = 21;
  unsigned __int128 usdc = 0, amba = 0;
  for (uint32_t a = 0; a < roots; ++a, at += ROW_WORDS) {
    const uint64_t* w = econ + at;
    if (int64_t(w[0]) < 0 || int64_t(w[1]) < 0) return 0;
    Row& r = e.rows[a];
    r.usdc = int64_t(w[0]); r.amba = int64_t(w[1]); r.usdc_received = w[2]; r.usdc_sent = w[3];
    r.amba_received = w[4]; r.amba_sent = w[5];
    usdc += w[0]; amba += w[1];
  }
  *why = 25;
  if (usdc > uni::TOTAL_MAX || amba > uni::TOTAL_MAX) return 0;
  e.total_usdc = uint64_t(usdc); e.total_amba = uint64_t(amba);
  // The directory: nonzero unique ids, kinds 0 or 1, live or retired, a slot below SECTIONS (a live entry's unique),
  // a live entry's root zero.
  *why = 22;
  uint64_t live_slots = 0;
  uint32_t live = 0;
  for (uint32_t i = 0; i < D; ++i, at += DIR_WORDS) {
    const uint64_t* w = econ + at;
    if (!w[0] || w[0] >> 32 || w[1] > 1 || (w[2] != uni::DIR_LIVE && w[2] != uni::DIR_RETIRED) || w[3] >= uni::SECTIONS)
      return 0;
    for (uint32_t j = 0; j < i; ++j) if (e.directory[j].market == w[0]) return 0;
    DirEntry& d = e.directory[i];
    d.market = uint32_t(w[0]); d.kind = uint32_t(w[1]); d.state = uint32_t(w[2]); d.slot = uint32_t(w[3]);
    for (uint32_t b = 0; b < 32; ++b) d.root[b] = uint8_t(w[4 + b / 8] >> (8 * (b % 8)));
    if (d.state == uni::DIR_LIVE) {
      if (live_slots >> d.slot & 1) return 0;
      live_slots |= uint64_t(1) << d.slot;
      ++live;
      for (uint32_t b = 0; b < 32; ++b) if (d.root[b]) return 0;
    }
  }
  if (live != S) return 0;
  e.directory_count = D;
  // The sections, in the live entries' order; each futures one takes the next futures slot (contract 18: memory, not
  // committed; more futures sections than the build's futures slots cannot be held, reason 23).
  uint32_t entry = 0, futures = 0;
  for (uint32_t i = 0; i < uni::SECTIONS; ++i) e.sections[i].future = NIL;
  for (uint32_t k = 0; k < S; ++k) {
    while (e.directory[entry].state != uni::DIR_LIVE) ++entry;
    const DirEntry& d = e.directory[entry++];
    *why = 23;
    if (words < at + HEADER_WORDS) return 0;
    const uint64_t* w = econ + at;
    Section& s = e.sections[d.slot];
    uni::book_reset(&s);
    for (uint32_t a = 0; a < ACCOUNTS; ++a) s.agg[a] = {};
    if (!header_from(s, w) || s.market != d.market || s.kind != d.kind) return 0;
    s.future = NIL;
    if (s.kind == uni::KIND_FUTURES) {
      if (futures >= uni::FUTURE_SLOTS) return 0;
      s.future = futures++;
      uni::Positions* p = uni::positions_of(&e, &s);
      for (uint32_t a = 0; a < ACCOUNTS; ++a) { p->net_lots[a] = 0; p->range[a] = 0; }
    }
    const uint64_t L = w[3];
    at += HEADER_WORDS;
    if (s.kind == uni::KIND_FUTURES) {
      if (!s.words[1] || !s.words[2] || s.words[2] > uni::K_MAX) return 0;
      if (s.roll_lots[0] || s.roll_lots[1] || s.roll_ticks[0] || s.roll_ticks[1] || s.rolls) return 0;
    } else {
      if (!uni::grid_valid(s.words[0], s.words[1], s.words[2])) return 0;
#if TC_UNIFIED_SPOT_HOUSE
      // Contract 21: a spot section may hold its house and its line (credit_held and the roots below); no short words.
      if (s.record.phase || s.record.source || s.record.n || s.record.value || s.record.k || s.record.s ||
          s.short_d || s.short_r || s.oracle_in || s.oracle_out) return 0;
#else
      if (s.record.phase || s.record.source || s.record.n || s.record.value || s.record.k || s.record.s ||
          s.credit_owner != uni::CREDIT_NONE || s.credit_limit || s.short_d || s.short_r || s.oracle_in ||
          s.oracle_out) return 0;
#endif
    }
#if TC_UNIFIED_SPOT_HOUSE
    // A futures section's house words are 0 (21.5); a spot one's target and sample lie within 2^62.
    if (s.kind == uni::KIND_FUTURES
            ? (s.house_target || s.house_ref || s.house_ref_n || s.house_ref_t || s.house_frozen)
            : (s.house_target > uni::TOTAL_MAX || s.house_ref > uni::TOTAL_MAX))
      return 0;
#endif
    // The record (settle.cuh's: Open all zero; Closed phase and n with an empty book; Final every field, k the
    // section's, every position paid, an empty book), the credit words, the oracle counters, the ranges (U1: zero).
    const uni::Record& r = s.record;
    if (r.source > settle::SOURCE_COUNCIL || r.phase > uni::PHASE_FINAL) return 0;
    if (r.phase == uni::PHASE_OPEN && (r.source || r.n || r.value || r.k || r.s)) return 0;
    if (r.phase == uni::PHASE_CLOSED && (L || r.source || r.value || r.k || r.s)) return 0;
    if (r.phase == uni::PHASE_FINAL && (L || r.k != s.words[2])) return 0;
    if (s.credit_owner != uni::CREDIT_NONE && s.credit_owner >= roots) return 0;
    if (!credit_held(s) || s.oracle_out > s.oracle_in) return 0;
    if (s.range_ed || s.range_eu || s.range_sigma || s.range_spread_bps) return 0;
    *why = 24;
    if (s.kind == uni::KIND_FUTURES) {
      if (words < at + 2ull * roots) return 0;
      __int128 net = 0;
      uni::Positions* p = uni::positions_of(&e, &s);
      for (uint32_t a = 0; a < roots; ++a) {
        p->net_lots[a] = int64_t(econ[at + a]);
        net += p->net_lots[a];
        if (econ[at + roots + a]) return 0;   // the ranges' words: zero until U1r
        if (r.phase == uni::PHASE_FINAL && p->net_lots[a]) return 0;
      }
      if (net) return 0;
      at += 2ull * roots;
    }
    if (L > ORDERS || words < at + ORDER_WORDS * L) return 0;
    uint64_t before = 0;
    uint32_t level = 0;
    for (uint64_t i = 0; i < L; ++i, at += ORDER_WORDS) {
      const uint64_t* o = econ + at;
      const uint64_t side = o[0] / 1024, tick = o[0] % 1024, position = o[1], account = o[2], remaining = o[3];
      if (side > 1 || tick >= TICKS || !position || position > s.executed || account >= roots || !remaining ||
          remaining > UINT32_MAX) return 0;
      const uint32_t lv_at = uint32_t(side * TICKS + tick);
      if (i && (lv_at < level || (lv_at == level && position <= before))) return 0;
      level = lv_at; before = position;
      const uint32_t slot = uint32_t(i);
      Order& order = s.orders[slot];
      Level& lv = s.levels[side][tick];
      order.position = position; order.account = uint32_t(account); order.remaining = uint32_t(remaining);
      order.next = NIL; order.prev = lv.tail;
      if (lv.tail != NIL) s.orders[lv.tail].next = slot; else lv.head = slot;
      lv.tail = slot;
    }
    s.free_head = L < ORDERS ? uint32_t(L) : NIL;   // book_reset chained every slot to the next
    s.live = uint32_t(L);
    s.best_bid = s.best_ask = NIL;
    for (uint32_t p = 0; p < TICKS; ++p) {
      if (s.levels[BID][p].head != NIL) s.best_bid = p;
      if (s.levels[1 - BID][TICKS - 1 - p].head != NIL) s.best_ask = TICKS - 1 - p;
    }
    if (s.best_bid != NIL && s.best_ask != NIL && s.best_bid >= s.best_ask) return 0;   // a crossed book: no state's
  }
  // At most one live section an account is the credit owner of.
  *why = 23;
  for (uint32_t i = 0; i < uni::SECTIONS; ++i)
    for (uint32_t j = i + 1; j < uni::SECTIONS; ++j)
      if (e.sections[i].market && e.sections[j].market && e.sections[i].credit_owner != uni::CREDIT_NONE &&
          e.sections[i].credit_owner == e.sections[j].credit_owner) return 0;
  rebuild_caches(e);
  *why = 25;
  if (!uni::invariants(&e)) return 0;
  *why = 0;
  return at;
}

// ---- 14.6: the background checkpoint's unified block ------------------------------------------------------------------------
// Words 96..159 of tc_live_sink_checkpoint_layout: where the snapshot (`base`, its first byte) holds the engine's fields,
// and the offsets inside a Section, an Order, a Level and a DirEntry. The caller writes the rest (14.6: words 2-17 and
// 40-45 all ones, the authority's words as today).
TC_FN void checkpoint_layout(const Engine& e, const void* base, uint64_t* out) {
  const auto at = [&](const void* field) {
    return uint64_t(reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(base));
  };
  const auto apart = [](const void* a, const void* b) {
    return uint64_t(reinterpret_cast<const char*>(b) - reinterpret_cast<const char*>(a));
  };
  const Section& s = e.sections[0];
  const Order& o = s.orders[0];
  const DirEntry& d = e.directory[0];
  uint64_t* w = out + CHECKPOINT_AT;
  for (uint32_t i = 0; i < CHECKPOINT_WORDS - CHECKPOINT_AT; ++i) w[i] = 0;
  w[0] = CHECKPOINT_MARK;
  w[1] = at(&e.executed); w[2] = at(&e.total_usdc); w[3] = at(&e.total_amba); w[4] = at(&e.test_faucet);
  w[5] = at(&e.directory_count);
  w[6] = at(&e.directory[0]); w[7] = sizeof(DirEntry); w[8] = uni::DIRECTORY;
  w[9] = at(&e.rows[0]); w[10] = sizeof(Row); w[11] = ACCOUNTS;
  w[12] = at(&e.sections[0]); w[13] = sizeof(Section); w[14] = uni::SECTIONS;
  w[15] = TICKS; w[16] = ORDERS; w[17] = NIL;
  w[18] = apart(&s, &s.market); w[19] = apart(&s, &s.kind); w[20] = apart(&s, &s.executed); w[21] = apart(&s, &s.live);
  w[22] = apart(&s, &s.product); w[23] = apart(&s, &s.expiry); w[24] = apart(&s, &s.words[0]);
  w[25] = apart(&s, &s.roll_lots[0]); w[26] = apart(&s, &s.roll_ticks[0]); w[27] = apart(&s, &s.rolls);
  w[28] = apart(&s, &s.record.n); w[29] = apart(&s, &s.record.value); w[30] = apart(&s, &s.record.k);
  w[31] = apart(&s, &s.record.s); w[32] = apart(&s, &s.record.phase); w[33] = apart(&s, &s.record.source);
  w[34] = apart(&s, &s.credit_owner); w[35] = apart(&s, &s.credit_limit); w[36] = apart(&s, &s.short_d);
  w[37] = apart(&s, &s.short_r); w[38] = apart(&s, &s.oracle_in); w[39] = apart(&s, &s.oracle_out);
  w[40] = apart(&s, &s.range_ed); w[41] = apart(&s, &s.range_eu); w[42] = apart(&s, &s.range_sigma);
  w[43] = apart(&s, &s.range_spread_bps);
  w[44] = apart(&s, &s.levels[0][0]); w[45] = apart(&s.levels[0][0], &s.levels[0][1]);
  w[46] = apart(&s, &s.orders[0]); w[47] = apart(&s.orders[0], &s.orders[1]);
  // Contract 18: a futures section's position words are its futures slot's (`future`, at 159): 144 and 145 are their
  // offsets within a slot of the pool at 156 (bytes from the snapshot's first byte; 0 when the build has none),
  // 157 the slot's stride, 158 the slots.
  w[48] = offsetof(uni::Positions, net_lots); w[49] = offsetof(uni::Positions, range);
  w[50] = apart(&o, &o.position); w[51] = apart(&o, &o.account); w[52] = apart(&o, &o.remaining);
  w[53] = apart(&o, &o.next);
  w[54] = apart(&s.levels[0][0], &s.levels[0][0].head);
  w[55] = apart(&d, &d.market); w[56] = apart(&d, &d.kind); w[57] = apart(&d, &d.state); w[58] = apart(&d, &d.slot);
  w[59] = apart(&d, d.root);
#if TC_UNIFIED_FUTURE_SLOTS
  w[60] = at(&e.positions[0]);
#else
  w[60] = 0;
#endif
  w[61] = sizeof(uni::Positions); w[62] = uni::FUTURE_SLOTS; w[63] = apart(&s, &s.future);
#if TC_UNIFIED_SPOT_HOUSE
  // Contract 21.6: the house's five words inside a Section, at words 160-164 of the layout (past the block; the
  // driver reads checkpoint_export.READ_WORDS, 168).
  w[64] = apart(&s, &s.house_target); w[65] = apart(&s, &s.house_ref); w[66] = apart(&s, &s.house_ref_n);
  w[67] = apart(&s, &s.house_ref_t); w[68] = apart(&s, &s.house_frozen);
#endif
}
}  // namespace tc::uni_term
