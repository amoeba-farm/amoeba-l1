// Part of tc.cuh, included only from there (inside namespace tc) when TC_UNIFIED=1, in place of tc/market.cuh and
// tc/events.cuh. The unified engine's core on the scalar path (slice U1): the exact rules of
// the unified contract ("the contract"; its sections 10 and 11 included), the state of
// the unified engine's design sections 2-3 ("the design").
//
// One Engine holds a row an account (Row: usdc, amba and their bridge counters, 48 bytes, committed), the header
// (executed, total_usdc, total_amba, the faucet flag), up to SECTIONS live sections (one market each: futures, kind 0,
// or spot, kind 1) and a directory of every market id ever listed. A section has its own book, positions (futures),
// resting sums (CoAgg, not committed), terms or grid, settlement record, credit line, oracle counters and the ranges'
// fields (laid out at zero: slice U1r gives them their rules). What an account holds back in a section, req_s(a)
// (contract 1.4), is summed across sections, never netted, into the derived req_usdc[a] and req_amba[a], which every
// rule keeps incrementally (each change of an account's position or resting sums in a section moves its cache by the
// difference of that section's requirement) and the checks rebuild from the books (req_match).
//
// Entry points, shaped for the chain's later wiring (each out of line: they keep a hash state and an outcome on their
// stack, the COMPILER HAZARD of settle/settle.cuh):
//   apply_request(engine, tx, outcome, request, touched)  ops 1 LIMIT, 2 CANCEL, 8 DEPOSIT, 9 WITHDRAW, 10 BRIDGE_IN,
//                                                         11 ORACLE_IN, 14 MOVE (contract 3)
//   apply_import(engine, tx, outcome, request, touched)   ops 3 CLOSE, 4 SETTLE, 5 ORACLE_PRICE, 7 CREDIT,
//                                                         8 ORACLE_OUT, 9 HOUSE_REVENUE, 20 LIST, 21 RETIRE, 22 ROLL
//                                                         (contract 4; a separate op space); with
//                                                         TC_UNIFIED_SPOT_HOUSE also 40 HOUSE_LINE, 41 HOUSE_TARGET
//                                                         (contract 21: the spot house)
//   place(engine, tx, outcome, touched)                   the harness's stand-in for a worm quote (contract 5, R6)
// `request` is the format-B request hash the event leaf binds (null: 32 zero bytes); `touched` (null: none) receives
// the rows, the sections' positions and the sections' levels each event wrote, for the commitments (slice U2).
// Checks (one thread; scratch in the Engine's global memory, never the stack): invariants, sums_match (a section's
// kept sums against a recount of its book), req_match (the caches against a recount), book_sound.
//
// Broken builds (traffic/unified_fuzz.py --mutants; their predictions are in its docstring): TC_BREAK_U_OWN_SECTION,
// TC_BREAK_U_MAKER_REQ, TC_BREAK_U_SPOT_ROW, TC_BREAK_U_HOUSE_ELSEWHERE, TC_BREAK_U_SETTLE_REQ, TC_BREAK_U_MOVE_ROW,
// TC_BREAK_U_CO_K, TC_BREAK_U_HOUSE_WITHDRAW (U1); TC_BREAK_U_CANCEL_MARK, TC_BREAK_U_MAKER_ROW, TC_BREAK_U_SETTLE_WHOLE
// (U2: marks the kept trees miss; commitment/unified.cuh has two more); TC_BREAK_U_ROLL_RULE (the ROLL ruling);
// TC_BREAK_U_FUTURE_FULL, TC_BREAK_U_FUTURE_KEPT, TC_BREAK_U_REQ_SUM (contract 18: the futures slots, the cacheless
// requirement read); TC_BREAK_U_SPOT_HOUSE_CROSS, TC_BREAK_U_SPOT_HOUSE_TARGET_ONLY, TC_BREAK_U_SPOT_HOUSE_AMBA_OUT,
// TC_BREAK_U_SPOT_HOUSE_LINE_RISE, TC_BREAK_U_SPOT_HOUSE_TRIP_KEEPS (contract 21, TC_UNIFIED_SPOT_HOUSE builds only:
// unified_fuzz.py --house --mutants).
//
// The spot house (contract 21, TC_UNIFIED_SPOT_HOUSE; off, none of it is compiled): a spot section's credit owner,
// bound by its first HOUSE_LINE, holds an AMBA-backed USDC line as a futures house does (the row's usdc is cash + L,
// withdrawals above the line only), and a quoting target that each HOUSE_TARGET (a Meteora sample) moves by at most a
// step a window (house_follow). The house only makes (a LIMIT that would cross is CREDIT_OWNER), bids at most
// min(target, ref) and asks at least max(target, ref) (house_inside), bids from its own cash while the breaker holds,
// and no AMBA leaves its row while it has drawn on the line (usdc < L). Users' rules are unchanged.
//
// The commitments (slice U2, contract 13) are commitment/unified.cuh, which every TC_UNIFIED build includes: RETIRE
// keeps the section's final root, hashed there (section_root, declared below).
#if !TC_UNIFIED
#error "tc/unified.cuh is the unified engine's (TC_UNIFIED)"
#endif
// Live section slots (contract 1.3: default 8, at most 64, a bit each in the touched marks) and directory entries
// (every market id ever listed; default 256). Memory bounds the same on every validator, not market rules.
#ifndef TC_UNIFIED_SECTIONS
#define TC_UNIFIED_SECTIONS 8
#endif
#ifndef TC_UNIFIED_DIRECTORY
#define TC_UNIFIED_DIRECTORY 256
#endif
#if TC_UNIFIED_SECTIONS < 1 || TC_UNIFIED_SECTIONS > 64
#error "TC_UNIFIED_SECTIONS: 1 to 64 live sections"
#endif
#if TC_UNIFIED_DIRECTORY < TC_UNIFIED_SECTIONS
#error "TC_UNIFIED_DIRECTORY: at least TC_UNIFIED_SECTIONS entries"
#endif
// Futures slots (contract 18, step A on production's cards): a futures section's per-account words (net_lots, range)
// and its kept positions tree live in a pool of TC_UNIFIED_FUTURE_SLOTS entries beside the sections, one a live futures
// section (the lowest free one at its LIST, given back at its RETIRE); a spot section holds none: its positions are all
// zero and its positions root is the all-zero tree's (commitment/unified.cuh), so the commitments are as before. Default:
// one a section slot (any live section may be a futures one, as before). A futures LIST with no free futures slot is
// SECTION_FULL. Memory, the same on every validator; not a market rule and not committed.
#ifndef TC_UNIFIED_FUTURE_SLOTS
#define TC_UNIFIED_FUTURE_SLOTS TC_UNIFIED_SECTIONS
#endif
#if TC_UNIFIED_FUTURE_SLOTS < 0 || TC_UNIFIED_FUTURE_SLOTS > TC_UNIFIED_SECTIONS
#error "TC_UNIFIED_FUTURE_SLOTS: 0 to TC_UNIFIED_SECTIONS"
#endif
// The derived requirement caches req_usdc[a], req_amba[a] (contract 1.4): kept incrementally beside the rows (1, the
// default), or none (0: each read sums the live sections' requirements, O(SECTIONS); the step-A profile's one section).
// Not committed; the rules read the same numbers either way.
#ifndef TC_UNIFIED_REQ_CACHE
#define TC_UNIFIED_REQ_CACHE 1
#endif

namespace uni {
// The engine's entries are out of line (the hash state and outcome they keep on the stack).
#define TC_UNI static __device__ __noinline__
// Host and device: the reads a harness's host side lays out from an engine it holds (tests/unified_engine.cu emit: a
// section's position, an account's requirements). Plain arithmetic over the engine's arrays, the same code either side.
#define TC_UNI_HD __host__ __device__ inline

// ---- Constants ------------------------------------------------------------------------------------------------------
constexpr uint32_t SECTIONS = TC_UNIFIED_SECTIONS, DIRECTORY = TC_UNIFIED_DIRECTORY;
constexpr uint32_t FUTURE_SLOTS = TC_UNIFIED_FUTURE_SLOTS;
constexpr int64_t T = CO_TOP;                     // 1,023: the top tick
constexpr uint64_t TOTAL_MAX = CO_TOTAL_MAX;      // 2^62: each asset's total (contract 1.2)
constexpr uint64_t K_MAX = uint64_t(1) << 32;     // a futures section's k: 1 to 2^32 (settle.cuh Terms)
constexpr uint64_t OPEN_TRANSFER_MIN = 1000000;   // a MOVE that opens a slot moves at least 1 USDC (shared-usdc 10)
constexpr uint32_t CREDIT_NONE = 0xFFFFFFFFu;
constexpr uint32_t KIND_FUTURES = 0, KIND_SPOT = 1;
constexpr uint8_t PHASE_OPEN = 0, PHASE_CLOSED = 1, PHASE_FINAL = 2;  // settle.cuh's
constexpr uint32_t DIR_LIVE = 1, DIR_RETIRED = 2;
constexpr uint8_t ASSET_USDC = 0, ASSET_AMBA = 1;  // a cash op's side
// Requests (contract 2): OP_LIMIT 1, OP_CANCEL 2, OP_DEPOSIT 8, OP_WITHDRAW 9 and OP_BRIDGE_IN 10 are types.cuh's.
constexpr uint8_t OP_ORACLE_IN = 11, OP_MOVE = 14;
// Imports: their own op space (an import's 8 is ORACLE_OUT, a request's DEPOSIT).
constexpr uint8_t IMP_CLOSE = 3, IMP_SETTLE = 4, IMP_ORACLE_PRICE = 5, IMP_CREDIT = 7, IMP_ORACLE_OUT = 8,
                  IMP_HOUSE_REVENUE = 9, IMP_LIST = 20, IMP_RETIRE = 21, IMP_ROLL = 22;
// Reasons past types.cuh's (14, 16 and 18 are the settlement's, the credit line's and oracle cash's numbers).
constexpr uint8_t MARKET_CLOSED = 14, CREDIT_OWNER = 16, ORACLE_OUT_ORDER = 18, SECTION_FULL = 24,
                  SECTION_BUSY = 25, ROLL_MISMATCH = 26;
// The spot grid's roll (tests/core_b_spot.cuh spot_term::roll, applied in-term by ROLL).
constexpr uint32_t ROLL_CENTRE = 512, ROLL_KEEP_LO = 256, ROLL_KEEP_HI = 767;
constexpr uint64_t ROLL_REFERENCE_STEPS = 1000;
#if TC_UNIFIED_SPOT_HOUSE
// Contract 21: the spot house's imports (their own op numbers in the import space), basis points, and the Meteora
// price's unit (USDC atoms a whole AMBA x 10^6; a whole AMBA is 10^9 atoms, so price x lot / 10^15 is USDC atoms a lot).
constexpr uint8_t IMP_HOUSE_LINE = 40, IMP_HOUSE_TARGET = 41;
constexpr uint64_t HOUSE_BPS = 10000;
constexpr uint64_t METEORA_DIV = 1000000000000000ull;
#endif
#if TC_UNIFIED_WORM_VM
// The engine's worm (docs/worm.md 6.8): requests 15 STAKE and 16 UNSTAKE (row ops on
// AMBA: the owner's worm stake held in its row), and WORM_REFUSED, a worm event the Core B rules refused (its class and
// code in the outcome's pad).
constexpr uint8_t OP_WORM_STAKE = 15, OP_WORM_UNSTAKE = 16;
constexpr uint8_t WORM_REFUSED = 27;
#endif

// ---- State ----------------------------------------------------------------------------------------------------------
// The row (contract 1.1), committed, one an account slot: usdc in 10^-6 USDC, amba in 10^-9 AMBA; *_received the
// bridge's inbound total of that asset (a deposit credits total - received), *_sent the withdrawals' total. Nothing but
// deposits and withdrawals writes the counters.
struct Row {
  int64_t usdc, amba;
  uint64_t usdc_received, usdc_sent, amba_received, amba_sent;
};
static_assert(sizeof(Row) == 48, "the row is 48 bytes");
// The settlement record (settle.cuh Record's 40 bytes): Open all zero; Closed phase and n; Final all.
struct Record {
  uint64_t n, value, k, s;
  uint8_t phase, source, pad[6];
};
static_assert(sizeof(Record) == 40, "Record is 40 bytes");
// One market of the engine (contract 1.3). A free slot has market 0 (ids are nonzero). Committed: the header words,
// the record, credit and oracle words, the ranges' words, the levels and orders (as today), net_lots, range[]. Not
// committed: agg (a function of the book).
struct Section {
  uint32_t market, kind;
  uint64_t executed;                  // the section's own count of events (positions)
  uint32_t live, free_head, best_bid, best_ask;
  uint32_t product;                   // product and expiry: from LIST, never read by the rules
  uint32_t future;                    // the futures slot holding its positions (a futures section's; NIL: a spot
                                      // section's, none): memory, not committed
  uint64_t expiry;
  uint64_t words[3];                  // futures: lo_value, value_per_tick, k; spot: lo, step, lot
  uint64_t roll_lots[2], roll_ticks[2];  // spot: the roll input, u128 as [low, high] each
  uint64_t rolls;                     // spot: ROLLs admitted
  Record record;                      // futures: phase and settlement record; spot: Open, zero
  uint32_t credit_owner, credit_pad;  // futures: the house row (CREDIT_NONE: none); spot: CREDIT_NONE (with
                                      // TC_UNIFIED_SPOT_HOUSE: the house its first HOUSE_LINE binds)
  uint64_t credit_limit, short_d, short_r;
  uint64_t oracle_in, oracle_out;
  uint64_t range_ed, range_eu;         // the ranges (contract 11): the pool's exposure, the terms; zero in U1
  uint32_t range_sigma, range_spread_bps;
#if TC_UNIFIED_SPOT_HOUSE
  // Contract 21 (spot; a futures section's stay 0), committed: the house's quoting target and the last Meteora sample,
  // both USDC atoms a lot of the grid's lot, the sample's number and time (s), and the circuit breaker (0 or 1). Zero
  // until the first HOUSE_TARGET.
  uint64_t house_target, house_ref, house_ref_n, house_ref_t;
  uint32_t house_frozen, house_pad;
#endif
  Level levels[2][TICKS];
  Order orders[ORDERS];
  CoAgg agg[ACCOUNTS];                // not committed: each account's resting sums in this section
};
// A futures slot (the section's `future`): each account's position words, committed through the section's positions
// tree. A spot section has none (all zero).
struct Positions {
  int64_t net_lots[ACCOUNTS];         // each account's position
  uint32_t range[ACCOUNTS];           // each account's range word (lo | (T-hi)<<16); zero in U1
};
// A directory entry (contract 1.3): every market id ever listed, never reused. A retired entry keeps the slot it last
// occupied (R1) and its final root (contract 13: the section's root when RETIRE applied, its leaf in the sections tree
// for good; zero while live).
struct DirEntry {
  uint32_t market, kind, state, slot;
  uint8_t root[32];
};
// What an event wrote (contract 7: the hooks U2's commitments need). Bookkeeping only: no rule reads it, nothing
// hashes it, passing none changes no result. Bits: a row an account; a section's header (any event naming it); a
// section's position words (net_lots, range) by account; a section's levels by side and price; `whole`: every
// position and level of the section (LIST, CLOSE, SETTLE, RETIRE, ROLL).
struct Touched {
  uint64_t rows[ACCOUNTS / 64];
  uint64_t sections, whole;
#if TC_UNIFIED_FUTURE_SLOTS
  uint64_t positions[SECTIONS][ACCOUNTS / 64];  // by section slot (a spot section's never set)
#endif
  uint64_t levels[SECTIONS][2][TICKS / 64];
};
// ROLL's and book_sound's scratch: global memory with the engine (both run on any state the chain builds), never the
// stack. Small: the old levels of one section and a bit an order slot.
struct Scratch {
  uint32_t seen[(ORDERS + 31) / 32];
  Level levels[2][TICKS];
};
// The recount checks' scratch (sums_match, req_match: the harnesses' checkpoint flags): the caller's, one a process,
// never a copy of the engine's.
struct CheckScratch {
  CoAgg agg[ACCOUNTS];
  int64_t req_usdc[ACCOUNTS], req_amba[ACCOUNTS];
};
struct Engine {
  uint64_t executed;                  // the chain's count of applied events (every event, any section)
  // Not committed, read by no rule: the version tag the chain names this state's kept trees by (format B's: auth
  // set_version, as a MarketState's digest), contract 14.8. The harness passes its tags to the kept wrappers itself.
  uint8_t digest[32];
  uint64_t total_usdc, total_amba;    // the rows' sums (each at most TOTAL_MAX)
  uint32_t test_faucet;               // the genesis flag
  uint32_t directory_count;
  DirEntry directory[DIRECTORY];
  Row rows[ACCOUNTS];
#if TC_UNIFIED_REQ_CACHE
  int64_t req_usdc[ACCOUNTS], req_amba[ACCOUNTS];  // derived (contract 1.4): not committed
#endif
  Section sections[SECTIONS];
#if TC_UNIFIED_FUTURE_SLOTS
  Positions positions[FUTURE_SLOTS];  // the futures slots (a section's `future`)
#endif
  Scratch scratch;
#if TC_UNIFIED_WORM_VM
  // The worm bank (tc/unified_worm.cuh; the design's stage 2): one a chain, bound to one spot section by its opening
  // (worm.market, worm_open), copied with the engine. Its staged parts, owners' funds, allocations, registry, mark and
  // tape are Core B's (coreb::Bank); what it holds of a row is held back from that row's AMBA (worm_held). Last, so
  // every other offset is as it was. Not yet in the engine root (the seal's slice).
  tc_worm::coreb::Bank worm;
  uint64_t worm_units;     // the opening's max_tick_compute_units
  uint32_t worm_open, worm_pad;
#endif
};

// The fill records an event hashes, also handed out (the chain's row proofs need each trade's: parallel/walk.cuh sets
// it around its window, contract 14.8): while `records` is set, every fill record do_limit hashes is appended (past
// `capacity`, `overflow` is set and nothing more is written). Read by no rule; the harness never sets it.
struct FillSink {
  FillRecord* records;
  uint32_t count, capacity, overflow, pad;
};
__device__ FillSink fills_out;
// A walk window's fill records (parallel/walk.cuh WalkWork and walk_window, which hand fills_out this many): a fill
// empties a resting order or ends its taker, and a window's trades may empty every live section's book, so a window of
// `count` trades writes at most WINDOW_FILL_BOOKS x ORDERS + count fills (contract 19).
#ifdef TC_BREAK_UNIFIED_WALK_FILLS
constexpr uint32_t WINDOW_FILL_BOOKS = 1;  // Broken build: one book's worth (pinned/sink/tests/unified_import_test.cc).
#else
constexpr uint32_t WINDOW_FILL_BOOKS = SECTIONS;
#endif

// ---- Touched marks --------------------------------------------------------------------------------------------------
TC_FN void mark_row(Touched* t, uint32_t a) { if (t) t->rows[a / 64] |= uint64_t(1) << (a % 64); }
TC_FN void mark_section(Touched* t, uint32_t slot) { if (t) t->sections |= uint64_t(1) << slot; }
TC_FN void mark_whole(Touched* t, uint32_t slot) {
  if (t) { t->sections |= uint64_t(1) << slot; t->whole |= uint64_t(1) << slot; }
}
// A position or level mark also marks its slot dirty, so touched_clear (commitment/unified.cuh) clears only the slots
// an event or a range wrote: a Touched covers every slot, and clearing all of them is most of a scalar event's memory
// writes (the zero-speed-impact rule, traffic/unified_bench_scalar.py).
TC_FN void mark_position(Touched* t, uint32_t slot, uint32_t a) {
#if TC_UNIFIED_FUTURE_SLOTS
  if (t) { t->positions[slot][a / 64] |= uint64_t(1) << (a % 64); t->sections |= uint64_t(1) << slot; }
#else
  (void)t; (void)slot; (void)a;  // no futures section, no position words
#endif
}
TC_FN void mark_level(Touched* t, uint32_t slot, uint32_t side, uint32_t price) {
  if (t) { t->levels[slot][side][price / 64] |= uint64_t(1) << (price % 64); t->sections |= uint64_t(1) << slot; }
}

// ---- Lookups --------------------------------------------------------------------------------------------------------
// The live slot holding `market`, or NIL (market 0 names none).
TC_FN uint32_t slot_of(const Engine* e, uint32_t market) {
  if (market == 0) return NIL;
  for (uint32_t i = 0; i < SECTIONS; ++i)
    if (e->sections[i].market == market) return i;
  return NIL;
}
TC_FN bool listed(const Engine* e, uint32_t market) {
  for (uint32_t i = 0; i < e->directory_count; ++i)
    if (e->directory[i].market == market) return true;
  return false;
}
TC_FN uint32_t free_slot(const Engine* e) {   // R2: the lowest free slot
  for (uint32_t i = 0; i < SECTIONS; ++i)
    if (e->sections[i].market == 0) return i;
  return NIL;
}
// The lowest futures slot no section slot holds, or NIL (none free, or none at all). A slot holds the futures slot its
// futures section took at LIST until RETIRE gives it back (a free or spot slot holds none: NIL).
TC_FN uint32_t free_future(const Engine* e) {
  for (uint32_t f = 0; f < FUTURE_SLOTS; ++f) {
    bool held = false;
    for (uint32_t i = 0; i < SECTIONS; ++i)
      if (e->sections[i].future == f) held = true;
    if (!held) return f;
  }
  return NIL;
}
// A section's position words: its futures slot's (null for a spot section, whose positions are all zero).
TC_UNI_HD Positions* positions_of(Engine* e, const Section* s) {
#if TC_UNIFIED_FUTURE_SLOTS
  return s->future < FUTURE_SLOTS ? &e->positions[s->future] : nullptr;
#else
  (void)e; (void)s;
  return nullptr;
#endif
}
TC_UNI_HD const Positions* positions_of(const Engine* e, const Section* s) {
  return positions_of(const_cast<Engine*>(e), s);
}
TC_UNI_HD int64_t net_of(const Engine* e, const Section* s, uint32_t a) {
  const Positions* p = positions_of(e, s);
  return p ? p->net_lots[a] : 0;
}
TC_FN uint32_t range_of(const Engine* e, const Section* s, uint32_t a) {
  const Positions* p = positions_of(e, s);
  return p ? p->range[a] : 0;
}
// The live section whose credit owner (house row) `account` is, or NIL (R10: live sections only; LIST keeps it to one).
TC_FN uint32_t owned_slot(const Engine* e, uint32_t account) {
  for (uint32_t i = 0; i < SECTIONS; ++i)
    if (e->sections[i].market && e->sections[i].credit_owner == account) return i;
  return NIL;
}

// ---- Requirements (contract 1.4) ------------------------------------------------------------------------------------
// What an account holds back in one section, USDC and AMBA parts, exact in 128 bits.
struct Req {
  __int128 usdc, amba;
};
// A futures section's: k * (T * max(0, -n) + reserve), reserve = max(0, -bid_gain, -ask_gain), bid_gain =
// T * min(B, max(0, -n)) - SB, ask_gain = SA - T * max(0, A - max(0, n)) (today's co_free term, with the section's k).
TC_UNI_HD __int128 futures_req(__int128 n, const CoAgg& g, uint64_t k) {
  const __int128 shortl = n < 0 ? -n : 0, longl = n > 0 ? n : 0;
  const __int128 b = (__int128)g.bid_lots < shortl ? (__int128)g.bid_lots : shortl;
  const __int128 bid_gain = (__int128)T * b - g.bid_cost;
  const __int128 over = (__int128)g.ask_lots - longl;
  const __int128 ask_gain = (__int128)g.ask_cost - (__int128)T * (over > 0 ? over : 0);
  __int128 reserve = 0;
  if (-bid_gain > reserve) reserve = -bid_gain;
  if (-ask_gain > reserve) reserve = -ask_gain;
  return (__int128)k * ((__int128)T * shortl + reserve);
}
// The section's requirement for a position n and resting sums g: futures as above; spot B*lo + SB*step USDC and
// A*lot AMBA (the bids' cost at their own prices, the asks' lots).
TC_UNI_HD Req req_with(const Section* s, __int128 n, const CoAgg& g) {
  Req r{0, 0};
  if (s->kind == KIND_FUTURES) {
    r.usdc = futures_req(n, g, s->words[2]);
  } else {
    r.usdc = (__int128)g.bid_lots * (__int128)s->words[0] + (__int128)g.bid_cost * (__int128)s->words[1];
    r.amba = (__int128)g.ask_lots * (__int128)s->words[2];
  }
  return r;
}
TC_UNI_HD Req req_of(const Engine* e, const Section* s, uint32_t a) { return req_with(s, net_of(e, s, a), s->agg[a]); }
#if TC_UNIFIED_REQ_CACHE
// The caches move by the difference of one section's requirement.
TC_FN void req_move(Engine* e, uint32_t a, const Req& before, const Req& after) {
  e->req_usdc[a] = int64_t((__int128)e->req_usdc[a] - before.usdc + after.usdc);
  e->req_amba[a] = int64_t((__int128)e->req_amba[a] - before.amba + after.amba);
}
TC_UNI_HD __int128 req_usdc_of(const Engine* e, uint32_t a) { return e->req_usdc[a]; }
TC_UNI_HD __int128 req_amba_of(const Engine* e, uint32_t a) { return e->req_amba[a]; }
#else
// No caches (TC_UNIFIED_REQ_CACHE 0): nothing to move; a read sums the live sections' requirements.
TC_FN void req_move(Engine*, uint32_t, const Req&, const Req&) {}
TC_UNI_HD Req req_sum(const Engine* e, uint32_t a) {
  Req r{0, 0};
  for (uint32_t i = 0; i < SECTIONS; ++i) {
    const Section* s = &e->sections[i];
    if (!s->market) continue;
#ifdef TC_BREAK_U_REQ_SUM
    if (s->kind == KIND_SPOT) { r.usdc += req_of(e, s, a).usdc; continue; }  // Broken build: a spot section's AMBA left out.
#endif
    const Req x = req_of(e, s, a);
    r.usdc += x.usdc;
    r.amba += x.amba;
  }
  return r;
}
TC_UNI_HD __int128 req_usdc_of(const Engine* e, uint32_t a) { return req_sum(e, a).usdc; }
TC_UNI_HD __int128 req_amba_of(const Engine* e, uint32_t a) { return req_sum(e, a).amba; }
#endif
TC_FN void req_add(Engine* e, uint32_t a, const Req& r, bool in) {
  const Req zero{0, 0};
  if (in) req_move(e, a, zero, r); else req_move(e, a, r, zero);
}
TC_FN __int128 free_usdc(const Engine* e, uint32_t a) { return (__int128)e->rows[a].usdc - req_usdc_of(e, a); }
#if TC_UNIFIED_WORM_VM
// The AMBA the worm bank holds of row `a` (the design's stage 2, "the stake"): the owner's funds (available and
// unstaking) and the stake of every worm it owns. It stays in the row's amba, held back as a resting ask's lots are.
TC_UNI_HD __int128 worm_held(const Engine* e, uint32_t a) {
  if (!e->worm_open) return 0;
  const tc_worm::coreb::Bank& b = e->worm;
  __int128 held = 0;
  uint32_t at;
  if (tc_worm::coreb::funds_find(b, a, at)) held += (__int128)b.funds[at].available + (__int128)b.funds[at].unstaking;
#ifndef TC_BREAK_UW_STAKE_FREE
  for (uint32_t i = 0; i < b.n_worms && i < tc_worm::coreb::WORMS; ++i)  // (Broken build: a worm's stake not held.)
    if (b.worms[i].owner == a) held += (__int128)b.worms[i].header.staked_amba;
#endif
  return held;
}
TC_FN __int128 free_amba(const Engine* e, uint32_t a) {
  return (__int128)e->rows[a].amba - req_amba_of(e, a) - worm_held(e, a);
}
#else
TC_FN __int128 free_amba(const Engine* e, uint32_t a) { return (__int128)e->rows[a].amba - req_amba_of(e, a); }
#endif
TC_FN __int128 free_of(const Engine* e, uint32_t a, uint8_t asset) {
  return asset == ASSET_AMBA ? free_amba(e, a) : free_usdc(e, a);
}
TC_FN bool has_orders(const CoAgg& g) { return g.bid_lots || g.ask_lots; }
#if TC_UNIFIED_WORM_VM
// The worm's mark on a spot section (the design's stage 2, "the mark"): the tick of the section's grid nearest the last
// committed Meteora sample `ref` (ties up), present only with a sample and on a tick inside the VM's domain (1..1022).
// A pure function of committed words; worm_mark_refresh writes it into the bank whenever they change (the opening,
// HOUSE_TARGET, ROLL).
TC_FN bool worm_mark_of(const Section* s, uint16_t& tick) {
  tick = 0;
  const uint64_t ref = s->house_ref, lo = s->words[0], step = s->words[1];
  if (s->kind != KIND_SPOT || ref == 0 || ref < lo || step == 0) return false;
#ifdef TC_BREAK_UW_MARK_FLOOR
  const unsigned __int128 t = (unsigned __int128)(ref - lo) / step;  // Broken build: rounded down, not to the nearest.
#else
  const unsigned __int128 t = ((unsigned __int128)(ref - lo) * 2 + step) / ((unsigned __int128)step * 2);
#endif
  if (t < tc_worm::coreb::TICK_MIN || t > tc_worm::coreb::TICK_MAX) return false;
  tick = uint16_t(t);
  return true;
}
TC_FN void worm_mark_refresh(Engine* e) {
  if (!e->worm_open) return;
  const uint32_t slot = slot_of(e, e->worm.market);
  uint16_t tick = 0;
  const bool present = slot != NIL && worm_mark_of(&e->sections[slot], tick);
  tc_worm::coreb::set_mark(e->worm, tick, present);
}
// The engine removing a worm's resting order outside a TICK (HOUSE_TARGET's bounds and trip, a ROLL's grid; stage 2b,
// "the known gap"): a cancellation in the worm's ownership index, not a fill. What a LIMIT took of the order since the
// worm's last tick (its index entry's remaining less `remaining`, what the book held at the removal) is settled into the
// worm's average-cost basis now, at `cost` (the order's price when it was taken: its tick's cost on the grid it rested
// on), exactly as the next tick's continuous fills would have read it; the entry then leaves the index, so the next
// tick reads no fill for the lots the engine removed. An order of no bound sub-account, or of none the index names, changes
// nothing. Defined in unified_worm.cuh.
TC_FN void worm_order_gone(Engine* e, uint32_t slot, uint32_t account, uint64_t position, uint32_t remaining,
                           uint32_t side, int64_t cost);
// The same for every order of `account` resting at one level (HOUSE_TARGET removes the house's whole level there).
TC_FN void worm_level_gone(Engine* e, uint32_t slot, uint32_t account, uint32_t side, uint32_t tick);
// After a ROLL moved the grid: each index entry of the bank's section takes its order's new tick (the same cost on the
// new grid), so a later continuous fill is priced as the order rested.
TC_FN void worm_retick(Engine* e, uint32_t slot, uint64_t from_lo, uint64_t from_step, uint64_t to_lo, uint64_t to_step);
#endif

// ---- 128-bit helpers (no compiler 128-bit division on the card) --------------------------------------------------------
// floor(n / d) for d > 0, bit by bit.
TC_FN unsigned __int128 div_u128(unsigned __int128 n, unsigned __int128 d) {
  unsigned __int128 q = 0, r = 0;
  for (int i = 127; i >= 0; --i) {
    r = (r << 1) | ((n >> i) & 1);
    if (r >= d) { r -= d; q |= (unsigned __int128)1 << i; }
  }
  return q;
}
// Terms::per_lot (settle.cuh) with the section's terms: 0 at or below lo_value, else
// min(floor((value - lo_value) * k / value_per_tick), T * k).
TC_FN uint64_t per_lot(const Section* s, uint64_t value) {
  const uint64_t lo = s->words[0], vpt = s->words[1], k = s->words[2];
  if (value <= lo) return 0;
  const unsigned __int128 q = div_u128((unsigned __int128)(value - lo) * k, vpt);
  const uint64_t cap = uint64_t(T) * k;
  return q > (unsigned __int128)cap ? cap : uint64_t(q);
}

// ---- The book (today's helpers, on a section) -------------------------------------------------------------------------
TC_FN void refresh_best(Section* s, uint32_t side) {
  if (side == BID) {
    uint32_t p = s->best_bid;
    while (p != NIL && s->levels[BID][p].head == NIL) p = p == 0 ? NIL : p - 1;
    s->best_bid = p;
  } else {
    uint32_t p = s->best_ask;
    while (p != NIL && s->levels[ASK][p].head == NIL) p = p + 1 == TICKS ? NIL : p + 1;
    s->best_ask = p;
  }
}
TC_FN void unlink_order(Section* s, uint32_t side, uint32_t price, uint32_t slot) {
  Level* lv = &s->levels[side][price];
  Order* o = &s->orders[slot];
  if (o->prev != NIL) s->orders[o->prev].next = o->next; else lv->head = o->next;
  if (o->next != NIL) s->orders[o->next].prev = o->prev; else lv->tail = o->prev;
  o->next = s->free_head;
  s->free_head = slot;
  s->live--;
  if (lv->head == NIL) refresh_best(s, side);
}
TC_FN uint32_t cancel_slot(const Section* s, const TxVector* tx) {
  uint32_t slot = s->levels[tx->side][tx->price].head;
  while (slot != NIL && s->orders[slot].position != tx->target) slot = s->orders[slot].next;
  return slot;
}
TC_FN void agg_add(CoAgg& g, uint32_t side, int64_t lots, int64_t price) {
  if (side == BID) { g.bid_lots += lots; g.bid_cost += lots * price; }
  else { g.ask_lots += lots; g.ask_cost += lots * price; }
}
// A resting order at the level's tail, at the section's current position (a free slot must exist); its lots join the
// owner's sums (the caller moves the caches).
TC_FN void rest_order(Section* s, uint32_t side, uint32_t price, uint32_t account, uint32_t qty) {
  const uint32_t slot = s->free_head;
  Order* order = &s->orders[slot];
  s->free_head = order->next;
  Level* lv = &s->levels[side][price];
  order->position = s->executed;
  order->account = account;
  order->remaining = qty;
  order->next = NIL;
  order->prev = lv->tail;
  if (lv->tail != NIL) s->orders[lv->tail].next = slot; else lv->head = slot;
  lv->tail = slot;
  s->live++;
  agg_add(s->agg[account], side, qty, price);
  if (side == BID) {
    if (s->best_bid == NIL || price > s->best_bid) s->best_bid = price;
  } else {
    if (s->best_ask == NIL || price < s->best_ask) s->best_ask = price;
  }
}
// The empty book, as market_init leaves it (every level empty, every slot free in ascending order, no best prices).
TC_FN void book_reset(Section* s) {
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) s->levels[side][p].head = s->levels[side][p].tail = NIL;
  for (uint32_t i = 0; i < ORDERS; ++i) {
    Order* o = &s->orders[i];
    o->position = 0; o->account = 0; o->remaining = 0; o->prev = NIL;
    o->next = i + 1 < ORDERS ? i + 1 : NIL;
  }
  s->live = 0; s->free_head = 0; s->best_bid = NIL; s->best_ask = NIL;
}

// ---- The spot grid ------------------------------------------------------------------------------------------------------
// A tick p costs lo + p * step USDC units a lot of `lot` AMBA units.
TC_FN __int128 spot_cost(const Section* s, uint32_t price) {
  return (__int128)s->words[0] + (__int128)price * (__int128)s->words[1];
}
// A grid a section can hold (today's spot_grid_valid): step and lot at least 1, lot and lo within 2^62, and every
// tick's cost within 2^62.
TC_FN bool grid_valid(uint64_t lo, uint64_t step, uint64_t lot) {
  return step && lot && lot <= TOTAL_MAX && lo <= TOTAL_MAX && step <= (TOTAL_MAX - lo) / (TICKS - 1);
}
TC_FN void roll_add(Section* s, uint32_t take, uint32_t tick) {
  unsigned __int128 lots = (unsigned __int128)s->roll_lots[1] << 64 | s->roll_lots[0];
  unsigned __int128 ticks = (unsigned __int128)s->roll_ticks[1] << 64 | s->roll_ticks[0];
  lots += take;
  ticks += (unsigned __int128)take * tick;
  s->roll_lots[0] = uint64_t(lots); s->roll_lots[1] = uint64_t(lots >> 64);
  s->roll_ticks[0] = uint64_t(ticks); s->roll_ticks[1] = uint64_t(ticks >> 64);
}
// The roll input's volume-weighted tick, rounded to the nearest (ties up); NIL with no counted fill.
TC_FN uint32_t roll_tick(const Section* s) {
  const unsigned __int128 lots = (unsigned __int128)s->roll_lots[1] << 64 | s->roll_lots[0];
  const unsigned __int128 ticks = (unsigned __int128)s->roll_ticks[1] << 64 | s->roll_ticks[0];
  if (!lots) return NIL;
  return uint32_t(div_u128(2 * ticks + lots, 2 * lots));
}
struct Grid {
  uint64_t lo, step, lot;
};
// spot_term::roll (tests/core_b_spot.cuh), on the section's grid and roll input: above twice the step's reference the
// step doubles, under half of it the step halves (at least 1); when the step changed or the tick is outside 256..767,
// the grid is re-centred so that price sits on 512 (lo by whole new steps, lo >= 0); a grid no section can hold leaves
// the grid. The section's grid when no fill between two accounts happened.
TC_FN Grid roll_grid(const Section* s) {
  const Grid g{s->words[0], s->words[1], s->words[2]};
  const uint32_t at = roll_tick(s);
  if (at == NIL || at >= TICKS) return g;
  const uint64_t price = g.lo + uint64_t(at) * g.step;
  uint64_t step = g.step;
  const unsigned __int128 reference = (unsigned __int128)g.step * ROLL_REFERENCE_STEPS;
  if ((unsigned __int128)price > 2 * reference) step = g.step * 2;
  else if (2 * (unsigned __int128)price < reference && g.step >= 2) step = g.step / 2;
  if (step == g.step && at >= ROLL_KEEP_LO && at <= ROLL_KEEP_HI) return g;
  const uint64_t below = price / step, centre = below < ROLL_CENTRE ? below : ROLL_CENTRE;
  const Grid next{price - centre * step, step, g.lot};
  return grid_valid(next.lo, next.step, next.lot) ? next : g;
}
// The tick of `to` whose cost is tick `tick`'s cost on `from`, or NIL when `to` has none in 0..1023.
TC_FN uint32_t moved(const Grid& from, const Grid& to, uint32_t tick) {
  const uint64_t cost = from.lo + uint64_t(tick) * from.step;
  if (cost < to.lo || (cost - to.lo) % to.step) return NIL;
  const uint64_t t = (cost - to.lo) / to.step;
  return t < TICKS ? uint32_t(t) : NIL;
}

#if TC_UNIFIED_SPOT_HOUSE
// ---- The spot house (contract 21) ---------------------------------------------------------------------------------------
// A house bid costs at most min(target, ref), an ask at least max(target, ref) (21.4): the target lags by design, the
// sample does not, so a Meteora that moves, or is moved, only widens the house's quotes. No target yet: no bids.
TC_FN bool house_inside(const Section* s, uint32_t side, __int128 cost) {
  const __int128 target = s->house_target, ref = s->house_ref;
#ifdef TC_BREAK_U_SPOT_HOUSE_TARGET_ONLY
  // Broken build: bounded by the target alone, the sample left out.
  return side == BID ? cost <= target : cost >= target;
#else
  return side == BID ? cost <= (target < ref ? target : ref) : cost >= (target > ref ? target : ref);
#endif
}
// A Meteora sample P (USDC atoms a whole AMBA x 10^6) as USDC atoms a lot of `lot` AMBA atoms, rounded down.
TC_FN unsigned __int128 house_ref_cost(uint64_t price, uint64_t lot) {
  return div_u128((unsigned __int128)price * lot, METEORA_DIV);
}
// The target rule (21.3, house_follow; u128): from `base` toward `ref` by at most step_bps of base for each window_s
// seconds since the last sample at `last_t` (pro rata, at most one window's worth: quiet time is never banked), rounded
// down; frozen when ref is more than band_bps of the new target away from it. Needs t >= last_t and window_s >= 1.
struct Follow {
  uint64_t target;
  bool frozen;
};
TC_FN Follow house_follow(uint64_t base, uint64_t last_t, uint64_t ref, uint64_t t, uint32_t step_bps,
                          uint64_t window_s, uint32_t band_bps) {
  const uint64_t gap_t = t - last_t, dt = gap_t < window_s ? gap_t : window_s;
  const unsigned __int128 allow =
      div_u128((unsigned __int128)base * step_bps * dt, (unsigned __int128)HOUSE_BPS * window_s);
  uint64_t next;
  if (ref >= base) next = allow < (unsigned __int128)(ref - base) ? uint64_t(base + allow) : ref;  // at most ref
  else next = allow < (unsigned __int128)(base - ref) ? uint64_t(base - allow) : ref;            // at least ref
  const uint64_t gap = ref > next ? ref - next : next - ref;
  return {next, (unsigned __int128)gap * HOUSE_BPS > (unsigned __int128)band_bps * next};
}
#endif

// ---- Section bookkeeping --------------------------------------------------------------------------------------------------
// Every account's requirement in section `slot` out of (in = false) or into (in = true) the caches. CLOSE, SETTLE
// and ROLL take a section's requirements out, change its book, positions or grid, and put them back.
TC_FN void section_req(Engine* e, const Section* s, bool in) {
#if TC_UNIFIED_REQ_CACHE
  for (uint32_t a = 0; a < ACCOUNTS; ++a)
    if (net_of(e, s, a) || has_orders(s->agg[a])) req_add(e, a, req_of(e, s, a), in);
#else
  (void)e; (void)s; (void)in;  // no caches: a read sums the sections as they stand
#endif
}
// Empty the book (contract 4, CLOSE): `rested` the orders, `lots` their remaining lots; every resting sum 0. The
// caller has the section's requirements out of the caches.
TC_FN void drop_book(Section* s, uint32_t& rested, uint64_t& lots) {
  rested = 0; lots = 0;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      uint32_t steps = 0;
      for (uint32_t at = s->levels[side][p].head; at != NIL && steps < ORDERS; at = s->orders[at].next, ++steps) {
        ++rested;
        lots += s->orders[at].remaining;
      }
    }
  book_reset(s);
  for (uint32_t a = 0; a < ACCOUNTS; ++a) s->agg[a] = {};
}
// A new live section in `slot` (LIST): an empty book, the terms or grid, Open, executed 1 (the LIST), the roll input
// 0, no rolls, the line 0, every position, sum and range word 0. `future`: its futures slot (a futures section's), NIL.
TC_UNI void section_open(Engine* e, Section* s, const TxVector* tx, uint32_t future) {
  book_reset(s);
  for (uint32_t a = 0; a < ACCOUNTS; ++a) s->agg[a] = {};
  s->future = future;
  if (Positions* p = positions_of(e, s))
    for (uint32_t a = 0; a < ACCOUNTS; ++a) { p->net_lots[a] = 0; p->range[a] = 0; }
  s->market = tx->market;
  s->kind = tx->side;
  s->executed = 1;
  s->product = tx->price;
  s->expiry = tx->nonce;
  for (int i = 0; i < 3; ++i) s->words[i] = tx->reserved[i];
  s->roll_lots[0] = s->roll_lots[1] = s->roll_ticks[0] = s->roll_ticks[1] = 0;
  s->rolls = 0;
  s->record = {};
  s->credit_owner = s->kind == KIND_FUTURES ? tx->account : CREDIT_NONE;
  s->credit_pad = 0;
  s->credit_limit = s->short_d = s->short_r = 0;
  s->oracle_in = s->oracle_out = 0;
  s->range_ed = s->range_eu = 0;
  s->range_sigma = s->range_spread_bps = 0;
#if TC_UNIFIED_SPOT_HOUSE
  s->house_target = s->house_ref = s->house_ref_n = s->house_ref_t = 0;
  s->house_frozen = s->house_pad = 0;
#endif
}

// ---- The engine ----------------------------------------------------------------------------------------------------------
// An engine with no rows, no sections and nothing listed; the genesis then sets rows (genesis_row) and the faucet flag.
TC_UNI void engine_init(Engine* e, uint32_t test_faucet) {
  e->executed = 0;
  e->total_usdc = e->total_amba = 0;
  e->test_faucet = test_faucet;
  e->directory_count = 0;
  for (uint32_t i = 0; i < DIRECTORY; ++i) e->directory[i] = {};
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    e->rows[a] = {};
#if TC_UNIFIED_REQ_CACHE
    e->req_usdc[a] = e->req_amba[a] = 0;
#endif
  }
  for (uint32_t i = 0; i < SECTIONS; ++i) {
    e->sections[i].market = 0;
    e->sections[i].credit_owner = CREDIT_NONE;
    e->sections[i].future = NIL;
  }
}
// A genesis row: its two assets, counters 0, the totals their sums.
TC_FN void genesis_row(Engine* e, uint32_t a, uint64_t usdc, uint64_t amba) {
  e->rows[a] = {};
  e->rows[a].usdc = int64_t(usdc);
  e->rows[a].amba = int64_t(amba);
  e->total_usdc += usdc;
  e->total_amba += amba;
}

// ---- The event leaf (format B: events.cuh's, which TC_UNIFIED does not compile) ---------------------------------------
TC_CONST char EVENT_LEAF_B1[32] = "amoeba/tensor/event-leaf/b1";
TC_CONST uint8_t ZERO_REQUEST[32] = {};
TC_FN void leaf_begin(Sha256* h, const uint8_t* request) {
  sha_init(h);
  sha_update(h, EVENT_LEAF_B1, 32);
  sha_update(h, request ? request : ZERO_REQUEST, 32);
}
TC_FN void outcome_open(Outcome* o, uint64_t position) {
  o->position = position;
  o->status = STATUS_ACCEPTED;
  o->reason = OK;
  o->pad[0] = o->pad[1] = 0;
  o->fills = o->filled = o->rested = 0;
  o->notional = 0;
}
// The outcome's status and reason (a refusal: status 1, the reason, zeros), then its head into the leaf.
// `h` null: the leaf deferred (apply_request's `leaf` false), its digest left zero for event_leaf.
TC_FN void outcome_close(Outcome* o, uint8_t reason, Sha256* h) {
  if (reason != OK) {
    o->status = STATUS_REJECTED;
    o->reason = reason;
    o->fills = o->filled = o->rested = 0;
    o->notional = 0;
  }
  if (!h) { for (int i = 0; i < 32; ++i) o->digest[i] = 0; return; }
  sha_update(h, o, 32);
  sha_final(h, o->digest);
}
// The event leaf of a request applied with its leaf deferred: the bytes the inline leaf hashes (leaf_begin's label and
// request, the fill records the event wrote, in order, then the outcome's head), so the same digest. The sink's walk
// (parallel/walk.cuh walk_window) applies a window's requests on one lane and hashes their leaves on every lane after,
// as the market walk does (walk_leaf).
TC_FN void event_leaf(const uint8_t* request, const FillRecord* fills, uint32_t n, Outcome* o) {
  Sha256 h;
  leaf_begin(&h, request);
  for (uint32_t j = 0; j < n; ++j) sha_update(&h, &fills[j], sizeof(FillRecord));
  sha_update(&h, o, 32);
  sha_final(&h, o->digest);
}

// ---- Requests (contract 3) -------------------------------------------------------------------------------------------------
TC_FN bool cash_op(uint8_t op) {
#if TC_UNIFIED_WORM_VM
  if (op == OP_WORM_STAKE || op == OP_WORM_UNSTAKE) return true;  // row ops on AMBA, a cash op's form
#endif
  return op == OP_DEPOSIT || op == OP_WITHDRAW || op == OP_BRIDGE_IN || op == OP_ORACLE_IN || op == OP_MOVE;
}
// The form (contract 3.1), in its order; `slot` the live section the market names (NIL: none).
TC_FN uint8_t validate(const Engine* e, const TxVector* tx, uint32_t slot) {
  if (tx->version != VERSION) return BAD_VERSION;
  const uint8_t op = tx->op;
  const bool cash = cash_op(op);
  if (tx->flags || tx->pad ||                                       // pad: a range word, refused until U1r
      (!cash && tx->reserved[0]) ||                                 // R9 (contract 10): unknown ops included
      (op != OP_WITHDRAW && op != OP_MOVE && tx->reserved[1]) ||
      (op != OP_WITHDRAW && tx->reserved[2]) ||
      (cash && (tx->price || tx->qty)) ||
      (cash && op != OP_MOVE && tx->target) ||
      (op == OP_ORACLE_IN && tx->side) ||
      (op == OP_MOVE && (tx->target >> 32)) ||
      (op == OP_MOVE && tx->reserved[1] && (tx->reserved[1] & 7) != 1))
    return BAD_FORMAT;
  if (slot == NIL) return BAD_MARKET;
  if (!(op == OP_LIMIT || op == OP_CANCEL || cash) ||
      (op == OP_ORACLE_IN && e->sections[slot].kind != KIND_FUTURES))
    return UNKNOWN_OP;
  if (tx->account >= ACCOUNTS) return BAD_ACCOUNT;
  if (tx->side > ASK) return BAD_SIDE;
  if (tx->price >= TICKS) return BAD_PRICE;
  if (op == OP_LIMIT && tx->qty == 0) return BAD_QTY;
  return OK;
}

// A futures LIMIT's after-state check (contract 3.2 item 4), read only: today's walk (self fills included, the
// remainder resting iff live - freed < ORDERS) gives n', usdc' = usdc - k * sum(signed lots * price) over the fills
// between two accounts, and agg'; ARITHMETIC_OVERFLOW when n' or usdc' leaves i64, else COLLATERAL_SHORT when
// usdc' - (req_usdc - req_s + req_s') < 0. Makers need no check.
TC_UNI uint8_t futures_admits(const Engine* e, const Section* s, const TxVector* tx) {
  const uint64_t k = s->words[2];
  const uint32_t a = tx->account, opp = tx->side ^ 1;
  uint32_t remaining = tx->qty, freed = 0;
  uint32_t price = opp == ASK ? s->best_ask : s->best_bid;
  __int128 dl = 0, dc = 0;
  int64_t self_lots = 0, self_cost = 0;
  while (remaining && price != NIL && (tx->side == BID ? price <= tx->price : price >= tx->price)) {
    for (uint32_t at = s->levels[opp][price].head; at != NIL && remaining; at = s->orders[at].next) {
      const Order& o = s->orders[at];
      const uint32_t take = remaining < o.remaining ? remaining : o.remaining;
      if (o.account == a) {
        self_lots += take;
        self_cost += (int64_t)take * price;
      } else {
        const __int128 lots = tx->side == BID ? (__int128)take : -(__int128)take;
        dl += lots;
        dc -= lots * (__int128)price * (__int128)k;
      }
      if (take == o.remaining) ++freed;
      remaining -= take;
    }
    price = opp == ASK ? (price + 1 == TICKS ? NIL : price + 1) : (price == 0 ? NIL : price - 1);
  }
  CoAgg g = s->agg[a];
  if (opp == BID) { g.bid_lots -= self_lots; g.bid_cost -= self_cost; }
  else { g.ask_lots -= self_lots; g.ask_cost -= self_cost; }
  if (remaining && s->live - freed < ORDERS) agg_add(g, tx->side, remaining, tx->price);
  const int64_t held = net_of(e, s, a);
  const __int128 n = (__int128)held + dl, c = (__int128)e->rows[a].usdc + dc;
  if (n > INT64_MAX || n < INT64_MIN || c > INT64_MAX || c < INT64_MIN) return ARITHMETIC_OVERFLOW;
  const __int128 was = futures_req(held, s->agg[a], k), now = futures_req(n, g, k);
#ifdef TC_BREAK_U_OWN_SECTION
  (void)was;
  return c - now >= 0 ? OK : COLLATERAL_SHORT;  // Broken build: the order's own section only, the others' ignored.
#else
  return c - (req_usdc_of(e, a) - was + now) >= 0 ? OK : COLLATERAL_SHORT;
#endif
}
// A spot LIMIT's whole-limit rule (contract 3.2 item 5) against the engine's frees: a buy needs q * (lo + p * step)
// <= free_usdc, a sell q * lot <= free_amba, else COLLATERAL_SHORT.
TC_FN uint8_t spot_admits(const Engine* e, const Section* s, const TxVector* tx) {
  if (tx->side == BID) {
    const __int128 need = (__int128)tx->qty * spot_cost(s, tx->price);
#ifdef TC_BREAK_U_SPOT_ROW
    // Broken build: the bid against the row less this section's own reservation, the other sections' left out.
    return need <= (__int128)e->rows[tx->account].usdc - req_of(e, s, tx->account).usdc ? OK : COLLATERAL_SHORT;
#else
    return need <= free_usdc(e, tx->account) ? OK : COLLATERAL_SHORT;
#endif
  }
  return (__int128)tx->qty * (__int128)s->words[2] <= free_amba(e, tx->account) ? OK : COLLATERAL_SHORT;
}
#if TC_UNIFIED_SPOT_HOUSE
// The spot house's own LIMIT (21.4), whatever its line: a maker only (a LIMIT that would cross any resting order is
// CREDIT_OWNER), a bid costing at most min(target, ref) and an ask at least max(target, ref) (else CREDIT_OWNER),
// COLLATERAL_SHORT when a bid's q * cost is above free_usdc (above free_usdc - L while the breaker holds: its own cash
// only) or an ask's q * lot above free_amba. It rests (REMAINDER_DROPPED, status 0, with no free slot) and never fills.
TC_UNI uint8_t house_limit(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Touched* t) {
  Section* s = &e->sections[slot];
  const uint32_t a = tx->account, side = tx->side;
#ifndef TC_BREAK_U_SPOT_HOUSE_CROSS
  // (Broken build: a crossing house order admitted; it rests through the other side.)
  const uint32_t other = side == BID ? s->best_ask : s->best_bid;
  if (other != NIL && (side == BID ? other <= tx->price : other >= tx->price)) return CREDIT_OWNER;
#endif
  const __int128 cost = spot_cost(s, tx->price);
  if (!house_inside(s, side, cost)) return CREDIT_OWNER;
  if (side == BID) {
    const __int128 free = free_usdc(e, a) - (s->house_frozen ? (__int128)s->credit_limit : 0);
    if ((__int128)tx->qty * cost > free) return COLLATERAL_SHORT;
  } else if ((__int128)tx->qty * (__int128)s->words[2] > free_amba(e, a)) {
    return COLLATERAL_SHORT;
  }
  if (s->free_head == NIL) {
    o->reason = REMAINDER_DROPPED;
    return OK;
  }
  const Req before = req_of(e, s, a);
  rest_order(s, side, tx->price, a, tx->qty);
  req_move(e, a, before, req_of(e, s, a));
  o->rested = tx->qty;
  mark_level(t, slot, side, tx->price);
  return OK;
}
#endif
// LIMIT (contract 3.2): the phase, the house rule, the section kind's check, then the walk at the makers' prices. A
// fill between two accounts moves k * take * p_maker USDC from buyer to seller and take lots of position (futures), or
// lot AMBA a lot from seller to buyer and lo + p_maker * step USDC a lot back (spot, the roll input taking the fill);
// a self fill consumes the resting order and moves nothing. The remainder rests if a slot is free, else it is dropped
// (REMAINDER_DROPPED, status 0).
TC_UNI uint8_t do_limit(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Sha256* h, Touched* t) {
  Section* s = &e->sections[slot];
  const uint32_t a = tx->account;
  const bool futures = s->kind == KIND_FUTURES;
  if (futures && s->record.phase != PHASE_OPEN) return MARKET_CLOSED;
  {
    // A house row rests and takes only in its own section, and there only while its line is closed (design 2.3).
    const uint32_t own = owned_slot(e, a);
#if TC_UNIFIED_SPOT_HOUSE
    // A spot section's house: its own rules (21.4), whatever its line.
    if (own == slot && !futures) return house_limit(e, slot, tx, o, t);
#endif
#ifdef TC_BREAK_U_HOUSE_ELSEWHERE
    if (own == slot && s->credit_limit > 0) return CREDIT_OWNER;  // Broken build: a house row takes in any other section.
#else
    if (own != NIL && (own != slot || s->credit_limit > 0)) return CREDIT_OWNER;
#endif
  }
  {
    const uint8_t admitted = futures ? futures_admits(e, s, tx) : spot_admits(e, s, tx);
    if (admitted != OK) return admitted;
  }
#ifdef TC_BREAK_U_CO_K
  const int64_t k = CO_K;  // Broken build: the fills move today's k, not the section's.
#else
  const int64_t k = int64_t(s->words[2]);
#endif
  const uint32_t side = tx->side, opp = side ^ 1;
  uint32_t remaining = tx->qty;
  const Req taker_before = req_of(e, s, a);
  Row* taker = &e->rows[a];
  while (remaining > 0) {
    const uint32_t best = opp == ASK ? s->best_ask : s->best_bid;
    if (best == NIL) break;
    if (side == BID ? best > tx->price : best < tx->price) break;
    const uint32_t at = s->levels[opp][best].head;
    Order* maker_order = &s->orders[at];
    const uint32_t take = remaining < maker_order->remaining ? remaining : maker_order->remaining;
    const uint32_t m = maker_order->account;
    FillRecord f;
    f.maker_position = maker_order->position;
    f.maker_account = m;
    f.price = best;
    f.qty = take;
    f.pad = 0;
    if (h) sha_update(h, &f, sizeof f);
    if (fills_out.records) {
      if (fills_out.count < fills_out.capacity) fills_out.records[fills_out.count++] = f;
      else fills_out.overflow = 1;
    }
    if (m != a) {
      const Req maker_before = req_of(e, s, m);
      Row* maker = &e->rows[m];
      const int64_t lots = side == BID ? (int64_t)take : -(int64_t)take;
      if (futures) {
        const int64_t cash = int64_t((__int128)lots * (__int128)best * (__int128)k);
        Positions* p = positions_of(e, s);
        p->net_lots[a] += lots;
        taker->usdc -= cash;
        p->net_lots[m] -= lots;
        maker->usdc += cash;
        mark_position(t, slot, a);
        mark_position(t, slot, m);
      } else {
        const int64_t amba = int64_t((__int128)lots * (__int128)s->words[2]);
        const int64_t cash = int64_t((__int128)lots * spot_cost(s, best));
        taker->amba += amba;
        taker->usdc -= cash;
        maker->amba -= amba;
        maker->usdc += cash;
        roll_add(s, take, best);  // the roll input: fills between two accounts only
      }
      agg_add(s->agg[m], opp, -(int64_t)take, best);
#ifndef TC_BREAK_U_MAKER_REQ
      req_move(e, m, maker_before, req_of(e, s, m));  // (Broken build: the maker's cache left as it was.)
#endif
      mark_row(t, a);
#ifndef TC_BREAK_U_MAKER_ROW
      mark_row(t, m);  // (Broken build: the maker's row written, its leaf not marked.)
#endif
    } else {
      agg_add(s->agg[a], opp, -(int64_t)take, best);  // a self fill: the taker's own resting lots leave its sums
    }
    mark_level(t, slot, opp, best);
    maker_order->remaining -= take;
    remaining -= take;
    o->fills++;
    o->filled += take;
    o->notional += (uint64_t)take * best;
    if (maker_order->remaining == 0) unlink_order(s, opp, best, at);
  }
  if (remaining) {
    if (s->free_head == NIL) {
      o->reason = REMAINDER_DROPPED;
    } else {
      rest_order(s, side, tx->price, a, remaining);
      o->rested = remaining;
      mark_level(t, slot, side, tx->price);
    }
  }
  req_move(e, a, taker_before, req_of(e, s, a));
  return OK;
}
// CANCEL (contract 3.2): the phase (futures), then today's (NOT_FOUND, NOT_OWNER); its lots leave the owner's sums.
TC_UNI uint8_t do_cancel(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Touched* t) {
  Section* s = &e->sections[slot];
  if (s->kind == KIND_FUTURES && s->record.phase != PHASE_OPEN) return MARKET_CLOSED;
  const uint32_t at = cancel_slot(s, tx);
  if (at == NIL) return NOT_FOUND;
  if (s->orders[at].account != tx->account) return NOT_OWNER;
  const uint32_t a = tx->account;
  const Req before = req_of(e, s, a);
#ifdef TC_BREAK_U_CANCEL_MARK
  // Broken build: a cancel from inside a queue (behind its level's head) leaves its level unmarked.
  const bool head = s->levels[tx->side][tx->price].head == at;
#endif
  o->rested = s->orders[at].remaining;
  agg_add(s->agg[a], tx->side, -(int64_t)o->rested, tx->price);
  unlink_order(s, tx->side, tx->price, at);
  req_move(e, a, before, req_of(e, s, a));
#ifdef TC_BREAK_U_CANCEL_MARK
  if (head)
#endif
  mark_level(t, slot, tx->side, tx->price);
  return OK;
}
// DEPOSIT, BRIDGE_IN and WITHDRAW (contract 3.3): row ops on the asset in `side`; the named section only takes the
// position. A deposit credits total - received (UNKNOWN_OP without the faucet: TC_TEST_FAUCET and the genesis flag);
// a withdraw needs 0 < amount <= the asset's free, and the USDC of a live section's house row whose line is open
// amount <= free - credit_limit (no short-settlement haircut: contract 8, O1); a spot house's AMBA none while it has
// drawn (TC_UNIFIED_SPOT_HOUSE, 21.4).
TC_UNI uint8_t do_cash(Engine* e, const TxVector* tx, Outcome* o, Touched* t) {
  const uint32_t a = tx->account;
  Row* r = &e->rows[a];
  const bool amba = tx->side == ASSET_AMBA;
  int64_t& held = amba ? r->amba : r->usdc;
  uint64_t& received = amba ? r->amba_received : r->usdc_received;
  uint64_t& sent = amba ? r->amba_sent : r->usdc_sent;
  uint64_t& total = amba ? e->total_amba : e->total_usdc;
  const uint64_t amount = tx->reserved[0];
  if (tx->op == OP_WITHDRAW) {
    if (amount == 0) return BAD_QTY;
    if (amount > UINT64_MAX - sent) return ARITHMETIC_OVERFLOW;
    __int128 bound = free_of(e, a, tx->side);
#ifndef TC_BREAK_U_HOUSE_WITHDRAW
    if (!amba) {  // (Broken build: a house row withdraws its line too.)
      const uint32_t own = owned_slot(e, a);
      if (own != NIL && e->sections[own].credit_limit > 0) bound -= (__int128)e->sections[own].credit_limit;
    }
#endif
    if ((__int128)amount > bound) return COLLATERAL_SHORT;
#if TC_UNIFIED_SPOT_HOUSE && !defined(TC_BREAK_U_SPOT_HOUSE_AMBA_OUT)
    // Contract 21.4: no AMBA leaves a spot house while it has drawn on its line (usdc < L). (Broken build: it does.)
    if (amba) {
      const uint32_t own = owned_slot(e, a);
      if (own != NIL && e->sections[own].kind == KIND_SPOT && (__int128)r->usdc < (__int128)e->sections[own].credit_limit)
        return COLLATERAL_SHORT;
    }
#endif
    held -= (int64_t)amount;
    sent += amount;
    total -= amount;
    o->notional = amount;
  } else {
    if (tx->op == OP_DEPOSIT && (!TC_TEST_FAUCET || !e->test_faucet)) return UNKNOWN_OP;
    const uint64_t credit = amount > received ? amount - received : 0;
    if ((unsigned __int128)total + credit > TOTAL_MAX) return COLLATERAL_SHORT;
    if (amount > received) received = amount;
    held += (int64_t)credit;
    total += credit;
    o->notional = credit;
  }
  mark_row(t, a);
  return OK;
}
// MOVE (contract 3.3): the asset from the source row to slot d, both rows' counters and the totals unchanged. Which
// slot a tagged MOVE lands in is auth's: the engine is handed the resolved d.
TC_UNI uint8_t do_move(Engine* e, const TxVector* tx, Outcome* o, Touched* t) {
  const uint32_t a = tx->account;
  const uint64_t amount = tx->reserved[0], tag = tx->reserved[1];
  if (amount == 0) return BAD_QTY;
  if (tx->target >= ACCOUNTS || tx->target == a) return BAD_ACCOUNT;
  const uint32_t d = uint32_t(tx->target);
  if (tag) {
    if (tx->side == ASSET_AMBA) return BAD_SIDE;
    if (amount < OPEN_TRANSFER_MIN) return BAD_QTY;
  }
  if (owned_slot(e, a) != NIL || owned_slot(e, d) != NIL) return CREDIT_OWNER;
  const bool amba = tx->side == ASSET_AMBA;
#ifdef TC_BREAK_U_MOVE_ROW
  // Broken build: bounded by the row, not its free (what positions and resting orders hold back can leave).
  if ((__int128)amount > (__int128)(amba ? e->rows[a].amba : e->rows[a].usdc)) return COLLATERAL_SHORT;
#else
  if ((__int128)amount > free_of(e, a, tx->side)) return COLLATERAL_SHORT;
#endif
  if (amba) { e->rows[a].amba -= (int64_t)amount; e->rows[d].amba += (int64_t)amount; }
  else { e->rows[a].usdc -= (int64_t)amount; e->rows[d].usdc += (int64_t)amount; }
  o->notional = amount;
  mark_row(t, a);
  mark_row(t, d);
  return OK;
}
// ORACLE_IN (contract 3.4): free USDC into the section's oracle counter; a house row moves none.
TC_UNI uint8_t do_oracle_in(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Touched* t) {
  Section* s = &e->sections[slot];
  const uint32_t a = tx->account;
  const uint64_t amount = tx->reserved[0];
  if (s->record.phase != PHASE_OPEN) return MARKET_CLOSED;
  if (amount == 0) return BAD_QTY;
  if (owned_slot(e, a) != NIL) return CREDIT_OWNER;
  if ((__int128)amount > free_usdc(e, a) || s->oracle_in + amount < s->oracle_in) return COLLATERAL_SHORT;
  e->rows[a].usdc -= (int64_t)amount;
  e->total_usdc -= amount;
  s->oracle_in += amount;
  o->notional = amount;
  mark_row(t, a);
  return OK;
}
#if TC_UNIFIED_WORM_VM
// STAKE (15) and UNSTAKE (16), row ops on AMBA (the design's stage 2, "the stake"): `reserved[0]` atoms of the row's
// free AMBA into the owner's worm-stake funds (coreb funds[a].available), or back out of them. The AMBA never leaves the
// row (worm_held holds it back), so the totals, the bridge counters and a spot house's AMBA lock are untouched. In
// order: UNKNOWN_OP with no worm bank open; BAD_SIDE unless AMBA; BAD_QTY for 0; STAKE: COLLATERAL_SHORT above the free
// AMBA, ARITHMETIC_OVERFLOW past u64, WORM_REFUSED when the funds table is full; UNSTAKE: COLLATERAL_SHORT above the
// available funds (stake in a worm comes back by its CONTROL first).
TC_UNI uint8_t do_stake(Engine* e, const TxVector* tx, Outcome* o) {
  if (!e->worm_open) return UNKNOWN_OP;
  if (tx->side != ASSET_AMBA) return BAD_SIDE;
  const uint32_t a = tx->account;
  const uint64_t amount = tx->reserved[0];
  if (amount == 0) return BAD_QTY;
  tc_worm::coreb::Bank& b = e->worm;
  uint32_t at;
  const uint64_t available = tc_worm::coreb::funds_find(b, a, at) ? b.funds[at].available : 0;
  uint64_t next;
  if (tx->op == OP_WORM_STAKE) {
    if ((__int128)amount > free_amba(e, a)) return COLLATERAL_SHORT;
    if (available > UINT64_MAX - amount) return ARITHMETIC_OVERFLOW;
    next = available + amount;
  } else {
    if (amount > available) return COLLATERAL_SHORT;
    next = available - amount;
  }
  if (!tc_worm::coreb::ok(tc_worm::coreb::set_funds(b, a, next))) return WORM_REFUSED;
  o->notional = amount;
  return OK;
}
#endif
// One request (contract 2 and 3). An event naming a live section takes that section's next position whatever its
// reason; every event takes the engine's. `leaf` false: the outcome's digest is left zero, its leaf hashed later by
// event_leaf over the fill records fills_out took (the caller hands fills_out a buffer).
TC_UNI void apply_request(Engine* e, const TxVector* tx, Outcome* out, const uint8_t* request = nullptr,
                          Touched* t = nullptr, bool leaf = true) {
  Sha256 hash;
  Sha256* h = leaf ? &hash : nullptr;
  if (h) leaf_begin(h, request);
  Outcome o;
  ++e->executed;
  const uint32_t slot = slot_of(e, tx->market);
  outcome_open(&o, slot == NIL ? 0 : ++e->sections[slot].executed);
  if (slot != NIL) mark_section(t, slot);
  uint8_t reason = validate(e, tx, slot);
  if (reason == OK) {
    switch (tx->op) {
    case OP_LIMIT: reason = do_limit(e, slot, tx, &o, h, t); break;
    case OP_CANCEL: reason = do_cancel(e, slot, tx, &o, t); break;
    case OP_ORACLE_IN: reason = do_oracle_in(e, slot, tx, &o, t); break;
    case OP_MOVE: reason = do_move(e, tx, &o, t); break;
#if TC_UNIFIED_WORM_VM
    case OP_WORM_STAKE:
    case OP_WORM_UNSTAKE: reason = do_stake(e, tx, &o); break;
#endif
    default: reason = do_cash(e, tx, &o, t); break;
    }
  }
  outcome_close(&o, reason, h);
  *out = o;
}

// ---- Imports (contract 4) ---------------------------------------------------------------------------------------------------
// The fields an import op uses (its table); any other nonzero field is BAD_FORMAT (flags, qty and pad always). A side
// the op's rules check (BAD_SIDE) counts as used. R5: an op outside the table uses none.
TC_FN bool import_form(const TxVector* tx) {
  bool side = false, account = false, price = false, nonce = false, target = false, r0 = false, r1 = false,
       r2 = false;
  switch (tx->op) {
  case IMP_CLOSE: target = true; break;
  case IMP_SETTLE:
  case IMP_ORACLE_PRICE:
  case IMP_CREDIT: side = target = r0 = true; break;
  case IMP_ORACLE_OUT: side = account = target = r0 = true; break;
  case IMP_HOUSE_REVENUE: side = account = price = target = r0 = true; break;
  case IMP_LIST: side = account = price = nonce = r0 = r1 = r2 = true; break;
  case IMP_RETIRE: break;
  case IMP_ROLL: target = true; break;  // the coordinator's ruling of 10 December: the card computes the grid
#if TC_UNIFIED_SPOT_HOUSE
  case IMP_HOUSE_LINE: account = target = r0 = true; break;  // the house, the pool's line n, L*
  case IMP_HOUSE_TARGET:  // step_bps, band_bps, the sample's time, its n, the price, window_s
    account = price = nonce = target = r0 = r1 = true;
    break;
#endif
  default: break;
  }
  return !(tx->flags || tx->qty || tx->pad || (tx->side && !side) || (tx->account && !account) ||
           (tx->price && !price) || (tx->nonce && !nonce) || (tx->target && !target) ||
           (tx->reserved[0] && !r0) || (tx->reserved[1] && !r1) || (tx->reserved[2] && !r2));
}
// An account with a position or a resting order in any live section (LIST refuses it as a house row).
TC_FN bool footprint(const Engine* e, uint32_t a) {
  for (uint32_t i = 0; i < SECTIONS; ++i) {
    const Section* s = &e->sections[i];
    if (s->market && (net_of(e, s, a) || has_orders(s->agg[a]))) return true;
  }
  return false;
}
// What the house earned on its section and has not moved (design 3.7): max(0, usdc - credit_limit -
// max(0, usdc_received - usdc_sent)) of its row; 0 with no house or after a short settlement.
TC_FN uint64_t house_revenue(const Engine* e, const Section* s) {
  if (s->credit_owner == CREDIT_NONE || s->short_d) return 0;
  const Row& o = e->rows[s->credit_owner];
  const __int128 funded = (__int128)o.usdc_received - (__int128)o.usdc_sent;
  const __int128 r = (__int128)o.usdc - (__int128)s->credit_limit - (funded > 0 ? funded : 0);
  return r > 0 ? uint64_t(r) : 0;
}
// The line a CREDIT of target L* sets: L' = max(L*, L - free_usdc(owner)).
TC_FN __int128 credit_target(const Engine* e, const Section* s, uint64_t target) {
  const __int128 keep = (__int128)s->credit_limit - free_usdc(e, s->credit_owner);
  return keep > (__int128)target ? keep : (__int128)target;
}
#if TC_UNIFIED_SPOT_HOUSE
// The line a HOUSE_LINE of target L* for `house` sets (21.3): CREDIT's rule, L' = max(L*, L - free_usdc(house)); while
// the breaker holds the line does not rise: max(min(L*, L), L - free_usdc(house)).
TC_FN __int128 house_line(const Engine* e, const Section* s, uint32_t house, uint64_t target) {
  __int128 wanted = target;
#ifndef TC_BREAK_U_SPOT_HOUSE_LINE_RISE
  if (s->house_frozen && wanted > (__int128)s->credit_limit) wanted = s->credit_limit;  // (Broken build: it rises.)
#endif
  const __int128 keep = (__int128)s->credit_limit - free_usdc(e, house);
  return keep > wanted ? keep : wanted;
}
#endif
// An import's reason before any change (the common form, then the op's own rules, in the table's order).
TC_FN uint8_t import_reason(const Engine* e, const TxVector* tx, uint32_t slot) {
  if (tx->version != VERSION) return BAD_VERSION;
  if (!import_form(tx)) return BAD_FORMAT;  // R4: before BAD_MARKET, LIST included
  const uint8_t op = tx->op;
  if (op == IMP_LIST) {
    if (tx->market == 0 || listed(e, tx->market)) return BAD_MARKET;
    if (tx->side > KIND_SPOT) return BAD_SIDE;
    if (e->directory_count >= DIRECTORY || free_slot(e) == NIL) return SECTION_FULL;
#ifndef TC_BREAK_U_FUTURE_FULL
    if (tx->side == KIND_FUTURES && free_future(e) == NIL) return SECTION_FULL;  // no futures slot free (contract 18)
#endif
    if (tx->side == KIND_FUTURES ? (tx->reserved[1] == 0 || tx->reserved[2] == 0 || tx->reserved[2] > K_MAX)
                                 : !grid_valid(tx->reserved[0], tx->reserved[1], tx->reserved[2]))
      return BAD_PRICE;
    const uint32_t owner = tx->account;
    if (owner != CREDIT_NONE &&
        (owner >= ACCOUNTS || tx->side == KIND_SPOT || owned_slot(e, owner) != NIL || footprint(e, owner)))
      return BAD_ACCOUNT;
#if TC_UNIFIED_WORM_VM
    // A worm's sub-account trades in the bank's section: never another section's house (the design's stage 2).
    if (owner != CREDIT_NONE && e->worm_open && tc_worm::coreb::is_bound(e->worm, owner)) return BAD_ACCOUNT;
#endif
    return OK;
  }
  if (slot == NIL) return BAD_MARKET;
  const Section* s = &e->sections[slot];
  const bool futures = s->kind == KIND_FUTURES;
  const uint8_t phase = s->record.phase;
  const uint64_t amount = tx->reserved[0];
  switch (op) {
  case IMP_CLOSE:
    if (!futures) return UNKNOWN_OP;
    return phase != PHASE_OPEN ? MARKET_CLOSED : uint8_t(OK);
  case IMP_SETTLE:
    if (!futures) return UNKNOWN_OP;
    if (tx->side > 1) return BAD_SIDE;
    return phase == PHASE_FINAL ? MARKET_CLOSED : uint8_t(OK);
  case IMP_ORACLE_PRICE:
    if (!futures) return UNKNOWN_OP;
    if (tx->side) return BAD_SIDE;
    return phase != PHASE_OPEN ? MARKET_CLOSED : uint8_t(OK);
  case IMP_CREDIT: {
    if (!futures) return UNKNOWN_OP;
    if (tx->side) return BAD_SIDE;
    if (phase == PHASE_FINAL) return MARKET_CLOSED;
    if (s->credit_owner == CREDIT_NONE) return BAD_ACCOUNT;
    const __int128 next = credit_target(e, s, amount);
    if (next > (__int128)TOTAL_MAX ||
        (__int128)e->total_usdc + next - (__int128)s->credit_limit > (__int128)TOTAL_MAX)
      return COLLATERAL_SHORT;
    return OK;
  }
  case IMP_ORACLE_OUT:
    if (!futures) return UNKNOWN_OP;
    if (tx->side) return BAD_SIDE;
    if (tx->account >= ACCOUNTS) return BAD_ACCOUNT;
    if (amount == 0) return BAD_QTY;
    if (tx->target < amount || tx->target - amount != s->oracle_out || tx->target > s->oracle_in)
      return ORACLE_OUT_ORDER;
    if ((unsigned __int128)e->total_usdc + amount > TOTAL_MAX) return COLLATERAL_SHORT;
    return OK;
  case IMP_HOUSE_REVENUE: {
    if (!futures) return UNKNOWN_OP;
    if (tx->side) return BAD_SIDE;
    if (s->credit_owner == CREDIT_NONE || tx->account != s->credit_owner) return BAD_ACCOUNT;
    if (amount == 0) return BAD_QTY;
    const uint32_t dest = tx->price == 0 ? slot : slot_of(e, tx->price);
    if (dest == NIL || e->sections[dest].kind != KIND_FUTURES) return BAD_MARKET;
    const uint64_t in = e->sections[dest].oracle_in;
    if (phase != PHASE_FINAL || amount != house_revenue(e, s) || in + amount < in || tx->target != in + amount)
      return ORACLE_OUT_ORDER;
    return OK;
  }
  case IMP_RETIRE:
    if (!futures) return UNKNOWN_OP;
    if (phase != PHASE_FINAL || s->live || s->oracle_in != s->oracle_out || s->credit_limit || s->short_d)
      return SECTION_BUSY;
    return OK;
  case IMP_ROLL:
    // Contract 4 (the ROLL ruling, 10 December): the import names its section and its number; the grid is the rule's on
    // the section's grid and roll input as it applies (roll), so every validator rolls to the same grid.
    if (futures) return UNKNOWN_OP;
    return tx->target == s->rolls + 1 ? OK : ROLL_MISMATCH;
#if TC_UNIFIED_SPOT_HOUSE
  case IMP_HOUSE_LINE: {
    // 21.3: spot only; the first binds its house (LIST's owner checks: not another live section's house, no position
    // or resting order in any live section); later ones name it.
    if (futures) return UNKNOWN_OP;
    const uint32_t house = tx->account;
    if (house >= ACCOUNTS) return BAD_ACCOUNT;
    if (s->credit_owner == CREDIT_NONE ? (owned_slot(e, house) != NIL || footprint(e, house))
                                       : house != s->credit_owner)
      return BAD_ACCOUNT;
#if TC_UNIFIED_WORM_VM
    // The first line binds the house: a worm's sub-account only in the bank's own section (its house may run a worm).
    if (s->credit_owner == CREDIT_NONE && e->worm_open && s->market != e->worm.market &&
        tc_worm::coreb::is_bound(e->worm, house))
      return BAD_ACCOUNT;
#endif
    const __int128 next = house_line(e, s, house, amount);
    if (next > (__int128)TOTAL_MAX ||
        (__int128)e->total_usdc + next - (__int128)s->credit_limit > (__int128)TOTAL_MAX)
      return COLLATERAL_SHORT;
    return OK;
  }
  case IMP_HOUSE_TARGET: {
    // 21.3: spot only; the samples in order (n rising, t never back), then the price and the window.
    if (futures) return UNKNOWN_OP;
    if (tx->target <= s->house_ref_n || tx->nonce < s->house_ref_t) return ORACLE_OUT_ORDER;
    const unsigned __int128 ref = house_ref_cost(amount, s->words[2]);
    if (amount == 0 || ref == 0 || ref > TOTAL_MAX || tx->reserved[1] == 0 || tx->reserved[1] >> 32) return BAD_PRICE;
    return OK;
  }
#endif
  default:
    return UNKNOWN_OP;
  }
}
// CLOSE and SETTLE's book: empty it (rested = the orders, notional = their lots), every account's requirement in the
// section following (a short's lock stays).
TC_UNI void close_book(Engine* e, uint32_t slot, Outcome* o, Touched* t) {
  Section* s = &e->sections[slot];
  uint32_t rested;
  uint64_t lots;
  section_req(e, s, false);
  drop_book(s, rested, lots);
  section_req(e, s, true);
  o->rested = rested;
  o->notional = lots;
  mark_whole(t, slot);
}
// SETTLE (contract 4): the book emptied, s = per_lot(terms, value), every row usdc += net_lots * s and net_lots = 0,
// the record Final; then the credit settlement (the line repaid from the house's row, or the shortfall D recorded
// with R = total_usdc after; D in the outcome's fills (low 32 bits) and filled (high 32)), the line 0.
TC_UNI void settle(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Touched* t) {
  Section* s = &e->sections[slot];
  uint32_t rested;
  uint64_t lots;
#ifndef TC_BREAK_U_SETTLE_REQ
  section_req(e, s, false);  // (Broken build: the settled section's requirements stay in the caches.)
#endif
  drop_book(s, rested, lots);
  o->rested = rested;
  o->notional = lots;
  const uint64_t per = per_lot(s, tx->reserved[0]);
  if (Positions* p = positions_of(e, s))
    for (uint32_t a = 0; a < ACCOUNTS; ++a) {
      if (!p->net_lots[a]) continue;
      e->rows[a].usdc = int64_t((__int128)e->rows[a].usdc + (__int128)p->net_lots[a] * (__int128)per);
      p->net_lots[a] = 0;
      mark_row(t, a);
    }
  s->record.n = tx->target;
  s->record.value = tx->reserved[0];
  s->record.k = s->words[2];
  s->record.s = per;
  s->record.phase = PHASE_FINAL;
  s->record.source = tx->side;
  for (int i = 0; i < 6; ++i) s->record.pad[i] = 0;
  const uint64_t L = s->credit_limit;
  if (s->credit_owner != CREDIT_NONE) {
    Row& owner = e->rows[s->credit_owner];
    const __int128 P = owner.usdc, real = P - (__int128)L;
    if (real >= 0) {
      owner.usdc = int64_t(real);
      e->total_usdc -= L;
    } else {
      owner.usdc = 0;
      e->total_usdc -= uint64_t(P);
      s->short_d = uint64_t(-real);
      s->short_r = e->total_usdc;
      o->fills = uint32_t(s->short_d);
      o->filled = uint32_t(s->short_d >> 32);
    }
    mark_row(t, s->credit_owner);
  }
  s->credit_limit = 0;
#ifdef TC_BREAK_U_SETTLE_WHOLE
  mark_section(t, slot);  // Broken build: the header marked, the positions and levels the settlement wrote not.
#else
  mark_whole(t, slot);
#endif
}
// ROLL (contract 4): the grid becomes the rule's (roll_grid, on the section's grid and roll input now); each resting
// order placed again on the new grid's tick of the same cost, keeping its position and its level's order, or removed
// (its reservation returns: rested = the orders removed, notional = their lots); the roll input zeroes, rolls + 1. The
// grid maps ticks one to one and in order, so whole levels move. A rule that keeps the grid moves nothing.
TC_UNI void roll(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Touched* t) {
  (void)tx;
  Section* s = &e->sections[slot];
  Scratch* x = &e->scratch;
  const Grid from{s->words[0], s->words[1], s->words[2]};
#ifdef TC_BREAK_U_ROLL_RULE
  const Grid to = from;
#else
  const Grid to = roll_grid(s);
#endif
  section_req(e, s, false);
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      x->levels[side][p] = s->levels[side][p];
      s->levels[side][p].head = s->levels[side][p].tail = NIL;
    }
  uint32_t removed = 0;
  uint64_t lots = 0;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      const Level lv = x->levels[side][p];
      if (lv.head == NIL) continue;
      const uint32_t q = moved(from, to, p);
      if (q != NIL) {
        s->levels[side][q] = lv;
        continue;
      }
      uint32_t at = lv.head;
      while (at != NIL) {
        Order* order = &s->orders[at];
        const uint32_t next = order->next;
#if TC_UNIFIED_WORM_VM
#ifndef TC_BREAK_UW_ROLL_GONE
        // A worm's order: a cancellation in its index (Broken build: left there, read as a fill at the next tick).
        worm_order_gone(e, slot, order->account, order->position, order->remaining, side,
                        int64_t(from.lo + uint64_t(p) * from.step));
#endif
#endif
        ++removed;
        lots += order->remaining;
        order->position = 0; order->account = 0; order->remaining = 0; order->prev = NIL;
        order->next = s->free_head;
        s->free_head = at;
        s->live--;
        at = next;
      }
    }
  s->best_bid = s->best_ask = NIL;
  for (uint32_t p = 0; p < TICKS; ++p) {
    if (s->levels[BID][p].head != NIL) s->best_bid = p;
    if (s->best_ask == NIL && s->levels[ASK][p].head != NIL) s->best_ask = p;
  }
  s->words[0] = to.lo; s->words[1] = to.step; s->words[2] = to.lot;
#if TC_UNIFIED_WORM_VM
#ifndef TC_BREAK_UW_ROLL_TICK
  worm_retick(e, slot, from.lo, from.step, to.lo, to.step);  // (Broken build: the index keeps the old grid's ticks.)
#endif
#endif
  for (uint32_t a = 0; a < ACCOUNTS; ++a) s->agg[a] = {};
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p)
      for (uint32_t at = s->levels[side][p].head; at != NIL; at = s->orders[at].next)
        agg_add(s->agg[s->orders[at].account], side, s->orders[at].remaining, p);
  section_req(e, s, true);
  s->roll_lots[0] = s->roll_lots[1] = s->roll_ticks[0] = s->roll_ticks[1] = 0;
  s->rolls += 1;
  o->rested = removed;
  o->notional = lots;
  mark_whole(t, slot);
}
#if TC_UNIFIED_SPOT_HOUSE
// The house's resting orders at one level out of the book (their lots leave its sums; the caller moves its cache):
// rested + 1 and notional + its lots for each.
TC_FN void house_out(Section* s, uint32_t house, uint32_t side, uint32_t price, Outcome* o) {
  uint32_t at = s->levels[side][price].head;
  while (at != NIL) {
    const uint32_t next = s->orders[at].next;
    if (s->orders[at].account == house) {
      const uint32_t lots = s->orders[at].remaining;
      o->rested++;
      o->notional += lots;
      agg_add(s->agg[house], side, -(int64_t)lots, price);
      unlink_order(s, side, price, at);
    }
    at = next;
  }
}
// HOUSE_TARGET (21.3): base = the target (the grid centre's cost before the first), (target', frozen') = house_follow;
// then the house's resting orders outside the new bounds are removed (bids costing more than min(target, ref), asks
// less than max(target, ref)), and when the breaker trips (frozen 0 -> 1) every resting bid of the house: rested = the
// orders removed, notional = their lots; ref, ref_n = n, ref_t = t. The walk visits only the levels beyond the bounds
// (every bid level on a trip), through the book's own remove path.
TC_UNI void house_target(Engine* e, uint32_t slot, const TxVector* tx, Outcome* o, Touched* t) {
  Section* s = &e->sections[slot];
  const uint64_t ref = uint64_t(house_ref_cost(tx->reserved[0], s->words[2]));
  const uint64_t base = s->house_target ? s->house_target : uint64_t(spot_cost(s, ROLL_CENTRE));
  const Follow f = house_follow(base, s->house_ref_t, ref, tx->nonce, tx->account, tx->reserved[1], tx->price);
#ifdef TC_BREAK_U_SPOT_HOUSE_TRIP_KEEPS
  const bool trip = false;  // Broken build: a trip keeps the house's bids inside the bounds.
#else
  const bool trip = f.frozen && !s->house_frozen;
#endif
  s->house_target = f.target;
  s->house_ref = ref;
  s->house_ref_n = tx->target;
  s->house_ref_t = tx->nonce;
  s->house_frozen = f.frozen ? 1 : 0;
  const uint32_t house = s->credit_owner;
  if (house == CREDIT_NONE) return;
  const Req before = req_of(e, s, house);
  for (uint32_t p = s->best_bid; p != NIL; p = p == 0 ? NIL : p - 1) {
    if (!trip && house_inside(s, BID, spot_cost(s, p))) break;  // every lower bid is inside too
    if (s->levels[BID][p].head == NIL) continue;
#if TC_UNIFIED_WORM_VM
#ifndef TC_BREAK_UW_TARGET_GONE
    worm_level_gone(e, slot, house, BID, p);  // the house's worm: cancellations (Broken build: read as fills)
#endif
#endif
    const uint32_t was = o->rested;
    house_out(s, house, BID, p, o);
    if (o->rested != was) mark_level(t, slot, BID, p);
  }
  for (uint32_t p = s->best_ask; p != NIL; p = p + 1 == TICKS ? NIL : p + 1) {
    if (house_inside(s, ASK, spot_cost(s, p))) break;  // every higher ask is inside too
    if (s->levels[ASK][p].head == NIL) continue;
#if TC_UNIFIED_WORM_VM
#ifndef TC_BREAK_UW_TARGET_GONE
    worm_level_gone(e, slot, house, ASK, p);  // the house's worm: cancellations (Broken build: read as fills)
#endif
#endif
    const uint32_t was = o->rested;
    house_out(s, house, ASK, p, o);
    if (o->rested != was) mark_level(t, slot, ASK, p);
  }
  req_move(e, house, before, req_of(e, s, house));
}
#endif
// A section's root (contract 13), hashed whole: RETIRE's final root. commitment/unified.cuh (slice U2) defines it.
static __device__ __noinline__ void section_root(const Engine* e, const Section* s, uint8_t* out);
// One import (contract 2 and 4). LIST takes no position when refused, and position 1 of its new section when
// admitted; RETIRE's outcome takes the section's last position before the section leaves its slot.
TC_UNI void apply_import(Engine* e, const TxVector* tx, Outcome* out, const uint8_t* request = nullptr,
                         Touched* t = nullptr) {
  Sha256 h;
  leaf_begin(&h, request);
  Outcome o;
  ++e->executed;
  const uint32_t slot = tx->op == IMP_LIST ? NIL : slot_of(e, tx->market);
  outcome_open(&o, slot == NIL ? 0 : ++e->sections[slot].executed);
  if (slot != NIL) mark_section(t, slot);
  const uint8_t reason = import_reason(e, tx, slot);
  if (reason == OK) {
    switch (tx->op) {
    case IMP_CLOSE:
      close_book(e, slot, &o, t);
      e->sections[slot].record.phase = PHASE_CLOSED;
      e->sections[slot].record.n = tx->target;
      break;
    case IMP_SETTLE: settle(e, slot, tx, &o, t); break;
    case IMP_ORACLE_PRICE: break;  // the worm's mark is U5's
    case IMP_CREDIT: {
      Section* s = &e->sections[slot];
      const uint64_t next = uint64_t(credit_target(e, s, tx->reserved[0])), was = s->credit_limit;
      e->rows[s->credit_owner].usdc += int64_t(next) - int64_t(was);  // both at most 2^62
      e->total_usdc = e->total_usdc + next - was;
      s->credit_limit = next;
      o.notional = next;
      mark_row(t, s->credit_owner);
      break;
    }
    case IMP_ORACLE_OUT: {
      Section* s = &e->sections[slot];
      e->rows[tx->account].usdc += int64_t(tx->reserved[0]);
      e->total_usdc += tx->reserved[0];
      s->oracle_out = tx->target;
      o.notional = tx->reserved[0];
      mark_row(t, tx->account);
      break;
    }
    case IMP_HOUSE_REVENUE: {
      Section* s = &e->sections[slot];
      const uint32_t dest = tx->price == 0 ? slot : slot_of(e, tx->price);
      e->rows[s->credit_owner].usdc -= int64_t(tx->reserved[0]);
      e->total_usdc -= tx->reserved[0];
      e->sections[dest].oracle_in = tx->target;
      o.notional = tx->reserved[0];
      mark_row(t, s->credit_owner);
      mark_section(t, dest);
      break;
    }
    case IMP_LIST: {
      const uint32_t at = free_slot(e);
      section_open(e, &e->sections[at], tx, tx->side == KIND_FUTURES ? free_future(e) : NIL);
      DirEntry& d = e->directory[e->directory_count++];
      d.market = tx->market; d.kind = tx->side; d.state = DIR_LIVE; d.slot = at;
      for (int i = 0; i < 32; ++i) d.root[i] = 0;
      o.position = 1;
      mark_whole(t, at);
      break;
    }
    case IMP_RETIRE: {
      // The final root: the section as RETIRE leaves it (its last position taken), before it leaves the slot.
      for (uint32_t i = 0; i < e->directory_count; ++i)
        if (e->directory[i].market == tx->market) {
          e->directory[i].state = DIR_RETIRED;
          section_root(e, &e->sections[slot], e->directory[i].root);
        }
      e->sections[slot].market = 0;
      e->sections[slot].credit_owner = CREDIT_NONE;
#ifndef TC_BREAK_U_FUTURE_KEPT
      e->sections[slot].future = NIL;  // its futures slot free again (Broken build: held by the retired section)
#endif
      mark_whole(t, slot);
      break;
    }
    case IMP_ROLL: roll(e, slot, tx, &o, t); break;
#if TC_UNIFIED_SPOT_HOUSE
    case IMP_HOUSE_LINE: {
      // 21.3: the line by house_line; the house bound (the first line), its row and the total moved by L' - L.
      Section* s = &e->sections[slot];
      const uint32_t house = tx->account;
      const uint64_t next = uint64_t(house_line(e, s, house, tx->reserved[0])), was = s->credit_limit;
      s->credit_owner = house;
      e->rows[house].usdc += int64_t(next) - int64_t(was);  // both at most 2^62
      e->total_usdc = e->total_usdc + next - was;
      s->credit_limit = next;
      o.notional = next;
      mark_row(t, house);
      break;
    }
    case IMP_HOUSE_TARGET: house_target(e, slot, tx, &o, t); break;
#endif
    default: break;
    }
#if TC_UNIFIED_WORM_VM
    // A new sample, or the grid moved: the worm's mark is the section grid's tick nearest the sample again.
    if (tx->op == IMP_HOUSE_TARGET || tx->op == IMP_ROLL) worm_mark_refresh(e);
#endif
  }
  outcome_close(&o, reason, &h);
  *out = o;
}

// ---- PLACE (the harness's stand-in for a worm quote; contract 5, R6) -----------------------------------------------------
// The account rests qty at (side, price) in the section with no check and no crossing: BAD_MARKET, BAD_ACCOUNT,
// BAD_SIDE, BAD_PRICE (off the ticks), BAD_QTY, then BAD_PRICE when it would cross; nothing else. Admitted: status 0,
// rested = qty. (With no free slot it is dropped as a LIMIT's remainder would be: the fuzz never sends one.)
TC_UNI void place(Engine* e, const TxVector* tx, Outcome* out, Touched* t = nullptr) {
  Sha256 h;
  leaf_begin(&h, nullptr);
  Outcome o;
  ++e->executed;
  const uint32_t slot = slot_of(e, tx->market);
  outcome_open(&o, slot == NIL ? 0 : ++e->sections[slot].executed);
  uint8_t reason = OK;
  if (slot == NIL) reason = BAD_MARKET;
  else if (tx->account >= ACCOUNTS) reason = BAD_ACCOUNT;
  else if (tx->side > ASK) reason = BAD_SIDE;
  else if (tx->price >= TICKS) reason = BAD_PRICE;
  else if (tx->qty == 0) reason = BAD_QTY;
  else {
    const Section* s = &e->sections[slot];
    if (tx->side == BID ? (s->best_ask != NIL && s->best_ask <= tx->price)
                        : (s->best_bid != NIL && s->best_bid >= tx->price))
      reason = BAD_PRICE;
  }
  if (reason == OK) {
    Section* s = &e->sections[slot];
    mark_section(t, slot);
    if (s->free_head == NIL) {
      o.reason = REMAINDER_DROPPED;
    } else {
      const Req before = req_of(e, s, tx->account);
      rest_order(s, tx->side, tx->price, tx->account, tx->qty);
      req_move(e, tx->account, before, req_of(e, s, tx->account));
      o.rested = tx->qty;
      mark_level(t, slot, tx->side, tx->price);
    }
  } else if (slot != NIL) {
    mark_section(t, slot);
  }
  outcome_close(&o, reason, &h);
  *out = o;
}

// ---- Checks (one thread; the harness's checkpoint flags) ------------------------------------------------------------------
// Contract 1.4: every row's usdc, amba and both frees >= 0; each asset's rows sum to its total (at most 2^62); every
// futures section's positions sum to 0 and a spot section's are 0; the ranges' fields zero (U1); with
// TC_UNIFIED_SPOT_HOUSE, 21.5's (a futures section's house words 0, a spot house's orders inside its bounds).
TC_UNI bool invariants(const Engine* e) {
  __int128 usdc = 0, amba = 0;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    const Row& r = e->rows[a];
    if (r.usdc < 0 || r.amba < 0 || free_usdc(e, a) < 0 || free_amba(e, a) < 0) return false;
    usdc += r.usdc;
    amba += r.amba;
  }
  if (usdc != (__int128)e->total_usdc || amba != (__int128)e->total_amba || e->total_usdc > TOTAL_MAX ||
      e->total_amba > TOTAL_MAX)
    return false;
  for (uint32_t i = 0; i < SECTIONS; ++i) {
    const Section* s = &e->sections[i];
    if (!s->market) continue;
    // A futures section holds a futures slot of its own, a spot section none (contract 18).
    if (s->kind == KIND_SPOT ? s->future != NIL : s->future >= FUTURE_SLOTS) return false;
    for (uint32_t j = 0; j < i; ++j)
      if (e->sections[j].market && s->future != NIL && e->sections[j].future == s->future) return false;
    __int128 net = 0;
    if (const Positions* p = positions_of(e, s))
      for (uint32_t a = 0; a < ACCOUNTS; ++a) {
        if (p->range[a]) return false;
        net += p->net_lots[a];
      }
    if (net != 0 || s->range_ed || s->range_eu || s->range_sigma || s->range_spread_bps) return false;
#if TC_UNIFIED_SPOT_HOUSE
    // Contract 21.5: a futures section's house words are 0; a spot house's resting orders lie inside its bounds.
    if (s->kind == KIND_FUTURES &&
        (s->house_target || s->house_ref || s->house_ref_n || s->house_ref_t || s->house_frozen || s->house_pad))
      return false;
    if (s->kind == KIND_SPOT && s->credit_owner != CREDIT_NONE)
      for (uint32_t side = 0; side < 2; ++side)
        for (uint32_t p = 0; p < TICKS; ++p) {
          uint32_t steps = 0;
          for (uint32_t at = s->levels[side][p].head; at != NIL && steps < ORDERS; at = s->orders[at].next, ++steps)
            if (s->orders[at].account == s->credit_owner && !house_inside(s, side, spot_cost(s, p))) return false;
        }
#endif
  }
  return true;
}
// A section's kept resting sums against a recount of its book: the kept sums copied to scratch, every resting order
// taken out of its owner's, every account must end at zero.
TC_UNI bool sums_match(Engine* e, uint32_t slot, CheckScratch* scratch) {
  const Section* s = &e->sections[slot];
  CoAgg* x = scratch->agg;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) x[a] = s->agg[a];
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      uint32_t steps = 0;
      for (uint32_t at = s->levels[side][p].head; at != NIL && steps < ORDERS; at = s->orders[at].next, ++steps) {
        const Order& o = s->orders[at];
        if (o.account >= ACCOUNTS) return false;
        agg_add(x[o.account], side, -(int64_t)o.remaining, p);
      }
    }
  for (uint32_t a = 0; a < ACCOUNTS; ++a)
    if (x[a].bid_lots || x[a].bid_cost || x[a].ask_lots || x[a].ask_cost) return false;
  return true;
}
// The caches against a recount: each live section's requirement from its positions and a recount of its book, summed.
TC_UNI bool req_match(Engine* e, CheckScratch* x) {
  for (uint32_t a = 0; a < ACCOUNTS; ++a) x->req_usdc[a] = x->req_amba[a] = 0;
  for (uint32_t i = 0; i < SECTIONS; ++i) {
    const Section* s = &e->sections[i];
    if (!s->market) continue;
    for (uint32_t a = 0; a < ACCOUNTS; ++a) x->agg[a] = {};
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t p = 0; p < TICKS; ++p) {
        uint32_t steps = 0;
        for (uint32_t at = s->levels[side][p].head; at != NIL && steps < ORDERS; at = s->orders[at].next, ++steps) {
          const Order& o = s->orders[at];
          if (o.account >= ACCOUNTS) return false;
          agg_add(x->agg[o.account], side, o.remaining, p);
        }
      }
    for (uint32_t a = 0; a < ACCOUNTS; ++a) {
      const Req r = req_with(s, net_of(e, s, a), x->agg[a]);
      const __int128 u = (__int128)x->req_usdc[a] + r.usdc, m = (__int128)x->req_amba[a] + r.amba;
      if (u > INT64_MAX || m > INT64_MAX || u < INT64_MIN || m < INT64_MIN) return false;
      x->req_usdc[a] = int64_t(u);
      x->req_amba[a] = int64_t(m);
    }
  }
  for (uint32_t a = 0; a < ACCOUNTS; ++a)
    if (x->req_usdc[a] != req_usdc_of(e, a) || x->req_amba[a] != req_amba_of(e, a)) return false;
  return true;
}
// A section's book is sound (state_commitment.cuh valid_book_structure's rules): every slot on exactly one list, each
// level's links and tail, positions rising in each level and at most the section's count, live accounts and lots,
// live and the free list adding to ORDERS, the best prices.
TC_UNI bool book_sound(Engine* e, uint32_t slot) {
  const Section* s = &e->sections[slot];
  uint32_t* seen = e->scratch.seen;
  for (uint32_t i = 0; i < (ORDERS + 31) / 32; ++i) seen[i] = 0;
  uint32_t live = 0, best_bid = NIL, best_ask = NIL;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p) {
      const Level& lv = s->levels[side][p];
      uint32_t previous = NIL;
      uint64_t position = 0;
      for (uint32_t at = lv.head; at != NIL; at = s->orders[at].next) {
        if (at >= ORDERS || (seen[at / 32] >> (at % 32) & 1)) return false;
        seen[at / 32] |= 1u << (at % 32);
        const Order& o = s->orders[at];
        if (o.prev != previous || o.account >= ACCOUNTS || !o.remaining || o.position <= position ||
            o.position > s->executed)
          return false;
        previous = at;
        position = o.position;
        ++live;
      }
      if (lv.tail != previous) return false;
      if (lv.head != NIL) {
        if (side == BID) best_bid = p;
        else if (best_ask == NIL) best_ask = p;
      }
    }
  uint32_t free = 0;
  for (uint32_t at = s->free_head; at != NIL; at = s->orders[at].next) {
    if (at >= ORDERS || (seen[at / 32] >> (at % 32) & 1)) return false;
    seen[at / 32] |= 1u << (at % 32);
    ++free;
  }
  return live == s->live && live + free == ORDERS && best_bid == s->best_bid && best_ask == s->best_ask &&
         (best_bid == NIL || best_ask == NIL || best_bid < best_ask);
}
#if TC_UNIFIED_WORM_VM
#include "unified_worm.cuh"
#endif
#undef TC_UNI
}  // namespace uni
