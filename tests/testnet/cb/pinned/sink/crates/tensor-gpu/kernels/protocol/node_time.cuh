// Agreed node time and the prompt carry of due imports, built only with
// -DTC_NODE_TIME=1 (needs TC_FORMAT_B). docs/oracle.md;
// the reference is tests/node_time_model.py.
//
// What lives here: the genesis time parameters; the host's clock ring and its
// reading; the b1t node id (the b1 id with the node's time); the voter's time
// verdict (rules 2 to 4 read a clock, so only the actor calls it, before staging a
// live proposal; rule 1, monotonicity, is check_history's, on every path); the
// carry verdict (reads this validator's own import ring: the actor's, likewise).
//
// COMPILER HAZARD (CUDA 12.8/12.9, slots/bank.cuh): no local scratch buffer in an
// inline helper; the hasher is out of line and uses its output as scratch.
#pragma once

namespace tc::consensus {
// Genesis parameters (section 1.5; decided under the project's
// standing direction). Constants until auth::Genesis carries them (Next edits).
#ifndef TC_TIME_TOLERANCE_MS
#define TC_TIME_TOLERANCE_MS 500
#endif
#ifndef TC_TIME_TRANSIT_MS
#define TC_TIME_TRANSIT_MS 1000
#endif
#ifndef TC_CARRY_ALLOWANCE_MS
#define TC_CARRY_ALLOWANCE_MS 5000
#endif
struct TimeParams {
  uint64_t tolerance_ms, transit_ms, carry_allowance_ms;
};
#ifdef TC_BREAK_NT_REPLAY_CLOCK
// Broken build only: a validator clock check_history reads (replay must never).
__device__ uint64_t tc_nt_local_clock_ms;
#endif
#ifdef TC_NT_TEST_HOOKS
// TEST ONLY (-DTC_NT_TEST_HOOKS, set by the runner's --nt-withhold): validators whose
// bit is set withhold every import row they hold and propose without it (pool_import).
__device__ uint32_t tc_nt_withhold_mask;
// TEST ONLY (--nt-hold-lead): no leader proposes while its clock is below this (ms): a
// stand-in for a leader whose stream holds events but cannot propose (a held execution
// job), so its stamp ages with events in it (record section 4.2, broken build 12).
__device__ uint64_t tc_nt_hold_lead_until_ms;
#endif
TC_FN TimeParams time_params() { return TimeParams{TC_TIME_TOLERANCE_MS, TC_TIME_TRANSIT_MS, TC_CARRY_ALLOWANCE_MS}; }

// ---- The host's clock (section 1.4) ---------------------------------------------------
// The same kind of ring as settle::Ring: the host writes ms[published % CLOCK_ROWS]
// (its UTC clock, ms), fences, then published + 1. Read by the card only. Not
// consensus state: each validator has its own.
constexpr uint32_t CLOCK_ROWS = 16;
struct ClockRing {
  uint64_t published, pad[7];
  uint64_t ms[CLOCK_ROWS];
};
// What the card remembers of the ring: the count it last saw change and when, by
// its own timer (ns). Fresh: the count changed within fresh_ns.
struct ClockView {
  uint64_t published, seen_ns;
};
static __device__ __noinline__ bool clock_now(const ClockRing* ring, ClockView& view, uint64_t card_ns,
                                              uint64_t fresh_ns, uint64_t& ms) {
  ms = 0;
  if (!ring) return false;
  const volatile ClockRing* r = ring;
  uint64_t published = r->published;
  __threadfence();
  if (!published) return false;
  if (published != view.published) { view.published = published; view.seen_ns = card_ns; }
  ms = r->ms[(published - 1) % CLOCK_ROWS];
  return card_ns >= view.seen_ns && card_ns - view.seen_ns <= fresh_ns;
}

// ---- The b1t node id (section 1) ----------------------------------------------------------
TC_CONST char NODE_ID_T_DOMAIN[32] = "amoeba/tensor/prefix/b1t";
// b1's fields with the time after the position. slots may be null. No input may be `out`.
static __device__ __noinline__ void node_id_t(const uint8_t* genesis, uint32_t market, uint64_t view, uint64_t position,
                                              uint64_t time, const uint8_t* parent, const uint8_t* events,
                                              const uint8_t* state, uint32_t sunset, const uint8_t* slots,
                                              uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, reinterpret_cast<const uint8_t*>(NODE_ID_T_DOMAIN), 32); sha_update(&h, genesis, 32);
  merkle::b::put_le(out, market, 4); merkle::b::put_le(out + 4, view, 8); merkle::b::put_le(out + 12, position, 8);
#ifndef TC_BREAK_NT_TIME_UNBOUND
  merkle::b::put_le(out + 20, time, 8); sha_update(&h, out, 28);
#else
  // Broken build: the id does not bind the time (a certified node's time can be swapped).
  (void)time; merkle::b::put_le(out + 20, 0, 8); sha_update(&h, out, 28);
#endif
  sha_update(&h, parent, 32); sha_update(&h, events, 32); sha_update(&h, state, 32);
  if (sunset) {
    sha_update(&h, reinterpret_cast<const uint8_t*>(merkle::b::SUNSET_DOMAIN), 32);
    merkle::b::put_le(out, sunset, 4); sha_update(&h, out, 4);
  }
  if (slots) { sha_update(&h, reinterpret_cast<const uint8_t*>(merkle::b::SLOT_NODE_DOMAIN), 32); sha_update(&h, slots, 32); }
  sha_final(&h, out);
}

// ---- The voter's time rules (section 1.1) -------------------------------------------------
enum TimeVerdict : uint32_t { TIME_OK, TIME_BELOW_PARENT, TIME_NO_CLOCK, TIME_LATE, TIME_EARLY };
// t: the node's time; parent: its parent's; arrival: this validator's clock when the
// proposal first arrived (kept while held); now: its clock now. EARLY = hold and
// retry when the clock advances; NO_CLOCK = no vote; BELOW_PARENT, LATE = refuse.
TC_FN TimeVerdict time_verdict(uint64_t t, uint64_t parent, uint64_t arrival, uint64_t now, bool fresh,
                               const TimeParams& p) {
#ifndef TC_BREAK_NT_MONOTONIC_UNCHECKED
  if (t < parent) return TIME_BELOW_PARENT;
#endif
  if (!fresh) return TIME_NO_CLOCK;
#ifndef TC_BREAK_NT_TOLERANCE_SKIPPED
  if (arrival > t && arrival - t > p.tolerance_ms + p.transit_ms) return TIME_LATE;
  if (t > now && t - now > p.tolerance_ms) return TIME_EARLY;
#endif
  return TIME_OK;
}
// The leader's stamp at its cut: its clock, never below the parent's time.
TC_FN uint64_t leader_stamp(uint64_t clock_ms, uint64_t parent) { return clock_ms < parent ? parent : clock_ms; }

#if TC_SETTLEMENT
// ---- The carry rule (section 3) -------------------------------------------------------------
// A ring row carries, under the switch, posted_ms (the host's clock when it posted
// the row) and due_ms (a close's expiry in ms, else 0): two fields ADDED after the
// 64-byte row (settle::RingRow), so its first 64 bytes keep their layout.
enum CarryVerdict : uint32_t { CARRY_OK, CARRY_OVERDUE };
// What the carry rule reads of the parent's state: its settlement record and terms,
// the last price position imported (settle::Chain::price_n) and the bank's oracle
// reference (maker slots; else absent). Small: made at the call site.
struct CarryParent {
  settle::Record record;
  settle::Terms terms;
  uint64_t price_n;
  uint32_t oracle_present, oracle_tick;
};
TC_FN CarryParent carry_parent(const settle::Chain& c, bool oracle_present, uint32_t oracle_tick) {
  CarryParent q; q.record = c.record; q.terms = c.terms; q.price_n = c.price_n;
  q.oracle_present = oracle_present; q.oracle_tick = oracle_tick; return q;
}
// Refuse (OVERDUE) a node that carries no import when this validator's ring holds a
// row pending in the parent's state with t > max(posted_ms, due_ms) + allowance.
// Pending: a close while Open; the settle of n while Closed at n; with maker slots,
// the NEWEST price row of the market while Open and no close row is in the ring,
// above the last price position imported and with a tick the parent's oracle
// reference does not already hold (what the leader pools: pool_import).
static __device__ __noinline__ CarryVerdict carry_verdict(const settle::Ring* ring, uint32_t market,
                                                          const CarryParent& parent_state, uint64_t t,
                                                          bool carries_import, const TimeParams& p) {
  if (carries_import || !ring) return CARRY_OK;
  const settle::Record& parent = parent_state.record;
  const volatile settle::Ring* r = ring;
  uint64_t published = r->published;
  __threadfence();
  uint64_t first = published > settle::RING_ROWS ? published - settle::RING_ROWS : 0;
  bool close_row = false, price_seen = false;
  for (uint64_t i = published; i > first; --i)
    close_row = close_row || (r->rows[(i - 1) % settle::RING_ROWS].market == market &&
                              r->rows[(i - 1) % settle::RING_ROWS].op == settle::OP_CLOSE);
  for (uint64_t i = published; i > first; --i) {
    const volatile settle::RingRow& row = r->rows[(i - 1) % settle::RING_ROWS];
    if (row.market != market) continue;
    bool pending = (row.op == settle::OP_CLOSE && parent.phase == settle::PHASE_OPEN) ||
                   (row.op == settle::OP_SETTLE && parent.phase == settle::PHASE_CLOSED && row.n == parent.n);
#if TC_MAKER_SLOTS
    if (row.op == settle::OP_ORACLE_PRICE && !price_seen) {
      price_seen = true;  // only the newest price row is ever pooled
      pending = parent.phase == settle::PHASE_OPEN && !close_row && row.n > parent_state.price_n &&
                (!parent_state.oracle_present || settle::oracle_tick(parent_state.terms, row.value) != parent_state.oracle_tick);
    }
#else
    (void)price_seen; (void)close_row;
#endif
    if (!pending) continue;
    uint64_t posted = row.posted_ms, due = row.due_ms;
    uint64_t from = posted > due ? posted : due;
#if defined(TC_BREAK_NT_CARRY_NEVER)
    // Broken build: the carry rule never refuses.
    (void)from; (void)t; (void)p;
#elif defined(TC_BREAK_NT_CARRY_EARLY)
    // Broken build: refuses as soon as the row is due, within the allowance.
    if (t >= from) return CARRY_OVERDUE;
#else
    if (t > from && t - from > p.carry_allowance_ms) return CARRY_OVERDUE;
#endif
  }
  return CARRY_OK;
}
// Whether a node's events carry an import (an import ends its node: the last one).
TC_FN bool carries_import(const auth::Request* events, uint32_t count) {
  return count && settle::is_import(events[count - 1].bytes, events[count - 1].length);
}
#endif
}  // namespace tc::consensus
