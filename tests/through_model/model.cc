// TEST ONLY. A model run of the kernel sources on the VM: not a GPU result and
// not a CPU path of the chain. Built and run by tests/through_model.py.
//
// parallel::through_window (parallel/scan.cuh, parallel/through.cuh) and
// tc::apply_event (tc.cuh) are compiled from the kernel headers themselves
// behind shim.h, and fuzzed against each other: every outcome and the whole
// market, slot for slot, must be equal after every window.
//   honest mode     the scan as written, under a chosen lane order.
//   corruption mode one record the scan wrote is changed between the scan and
//                   the replay; the window must still end as tc ends it, or
//                   fail as a whole. Needs the one-line hook the runner puts
//                   into a copy of scan.cuh (THROUGH_MODEL_HOOKED).
// Written by the second independent reviewer of parallel/through.cuh on
// 10 November 2026. Changes on adoption: it includes the real headers, the
// honest mode fails on any refusal unless ALLOW_REFUSALS is set, and the
// variant with its own fenced copy of scan.cuh is gone.
#include "shim.h"
#include "tc.cuh"
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
static void (*g_hook)(tc::MarketState&, const tc::TxVector*, const uint64_t*, unsigned, void*) = nullptr;
template <class Wk> void model_hook(tc::MarketState& m, const tc::TxVector* ev, const uint64_t* pos, unsigned count, Wk& w) {
  if (g_hook) g_hook(m, ev, pos, count, (void*)&w);
}
#define MODEL_HOOK(m, events, positions, count, w) model_hook(m, events, positions, count, w)
#include "parallel/scan.cuh"

using namespace tc;
using namespace tc::parallel;
#ifndef FILLS
#define FILLS 64
#endif
typedef ScanWork<32, FILLS> Work;

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static unsigned ru(unsigned n) { return n ? (unsigned)(rnd() % n) : 0; }
static bool chance(double p) { return (rnd() >> 11) * (1.0 / 9007199254740992.0) < p; }

struct Regime {
  unsigned center, width, accounts, qmax;
  double p_cancel, p_bad, p_big, p_huge, p_gap, p_oneside;
};
static Regime regime;
static void new_regime() {
  static const unsigned centers[] = {3, 30, 31, 32, 33, 64, 500, 991, 1000, 1020};
  static const unsigned widths[] = {1, 2, 3, 4, 6, 10, 40, 300};
  static const unsigned accts[] = {1, 2, 3, 5, 40};
  static const unsigned qmaxs[] = {1, 2, 5, 20};
  static const double pc[] = {0.0, 0.15, 0.3, 0.5, 0.7};
  regime.center = chance(0.2) ? ru(TICKS) : centers[ru(10)];
  regime.width = widths[ru(8)];
  regime.accounts = accts[ru(5)];
  regime.qmax = qmaxs[ru(4)];
  regime.p_cancel = pc[ru(5)];
  regime.p_bad = chance(0.5) ? 0 : 0.03;
  regime.p_big = chance(0.5) ? 0.05 : 0.3;
  regime.p_huge = chance(0.8) ? 0 : 0.02;
  regime.p_gap = chance(0.5) ? 0 : 0.1;
  regime.p_oneside = chance(0.5) ? 0 : 0.7;
}
static unsigned band_price() {
  int p = (int)regime.center + (int)ru(2 * regime.width + 1) - (int)regime.width;
  if (p < 0) p = 0; if (p >= (int)TICKS) p = TICKS - 1; return (unsigned)p;
}
struct Live { uint32_t side, price, account; uint64_t position; };
static bool pick_live(const MarketState& m, Live& out) {
  // a random resting order near the band, reservoir over a few levels
  unsigned seen = 0; bool got = false;
  for (unsigned tries = 0; tries < 12; ++tries) {
    unsigned side = ru(2), price = band_price();
    for (uint32_t s = m.levels[side][price].head; s != NIL; s = m.orders[s].next)
      if (ru(++seen) == 0) { out = {side, price, m.orders[s].account, m.orders[s].position}; got = true; }
  }
  return got;
}
static unsigned other_account(unsigned a) { return regime.accounts > 1 ? (a + 1 + ru(regime.accounts - 1)) % regime.accounts : (a + 1) % ACCOUNTS; }
static unsigned gen_window(const MarketState& m, TxVector* ev, uint64_t* pos, uint64_t& final_position) {
  unsigned count = chance(0.5) ? 32 : 1 + ru(32);
  uint64_t p = m.executed;
  for (unsigned i = 0; i < count; ++i) { p += 1 + (chance(regime.p_gap) ? ru(4) : 0); pos[i] = p; }
  final_position = p + (chance(regime.p_gap) ? ru(3) : 0);
  unsigned dominant = ru(2);
  for (unsigned i = 0; i < count; ++i) {
    TxVector& t = ev[i]; memset(&t, 0, sizeof t);
    t.version = VERSION; t.market = m.market; t.nonce = rnd();
    t.account = ru(regime.accounts);
    if (!chance(regime.p_cancel)) {
      t.op = OP_LIMIT; t.side = chance(regime.p_oneside) ? dominant : ru(2); t.price = band_price();
      t.qty = 1 + ru(regime.qmax);
      if (chance(regime.p_big)) t.qty *= 1 + ru(12);
      if (chance(regime.p_huge)) t.qty = 0xffffffffu - ru(3);
      if (chance(0.05)) t.target = rnd() % 5; // unused by a limit, still hashed
    } else {
      t.op = OP_CANCEL; t.qty = chance(0.1) ? ru(5) : 0;
      unsigned how = ru(100); Live l;
      if (how < 40 && pick_live(m, l)) {
        t.side = l.side; t.price = l.price; t.account = l.account; t.target = l.position;
      } else if (how < 80 && i) {
        unsigned j = ru(i);
        t.side = ev[j].side; t.price = ev[j].price; t.account = ev[j].account; t.target = pos[j];
        if (ev[j].op == OP_CANCEL && chance(0.8)) t.target = ev[j].target; // repeat an earlier cancel
      } else if (how < 90) {
        unsigned j = ru(count);
        t.side = ru(2); t.price = band_price(); t.target = pos[j];
      } else {
        t.side = ru(2); t.price = band_price(); t.target = m.executed > 3 ? m.executed - ru(4) : ru(4);
      }
      if (chance(0.12)) t.account = other_account(t.account);
      if (chance(0.06)) t.price = band_price();
      if (chance(0.04)) t.side ^= 1;
      if (chance(0.03)) t.target += 1;
    }
    if (chance(regime.p_bad)) {
      switch (ru(8)) {
        case 0: t.version = 1; break; case 1: t.flags = 1; break; case 2: t.market ^= 1; break;
        case 3: t.op = 3; break; case 4: t.account = ACCOUNTS + ru(3); break; case 5: t.side = 2; break;
        case 6: t.price = TICKS + ru(3); break; default: t.qty = 0; break;
      }
    }
  }
  return count;
}

static MarketState *REF, *THR;
static Work* WK;
static Outcome ref_out[32];
static unsigned long long stat_runs[6], stat_windows, stat_events, stat_fills, stat_cut, stat_tc_overflow, stat_dropped, stat_cancel_ok, stat_notowner, stat_notfound;

static void dump_window(const TxVector* ev, const uint64_t* pos, unsigned count) {
  for (unsigned i = 0; i < count; ++i)
    fprintf(stderr, "  [%2u] pos=%llu %s side=%u price=%u acct=%u qty=%u target=%llu v=%u fl=%u mk=%u\n", i,
            (unsigned long long)pos[i], ev[i].op == OP_LIMIT ? "LIMIT " : ev[i].op == OP_CANCEL ? "CANCEL" : "OP?   ",
            ev[i].side, ev[i].price, ev[i].account, ev[i].qty, (unsigned long long)ev[i].target, ev[i].version, ev[i].flags, ev[i].market);
}
static void dump_out(const char* tag, const Outcome& o) {
  fprintf(stderr, "    %s pos=%llu status=%u reason=%u fills=%u filled=%u rested=%u notional=%llu digest=%02x%02x%02x%02x\n", tag,
          (unsigned long long)o.position, o.status, o.reason, o.fills, o.filled, o.rested, (unsigned long long)o.notional,
          o.digest[0], o.digest[1], o.digest[2], o.digest[3]);
}
// 0 equal; otherwise a bit mask of what differs
static unsigned compare(const MarketState& a, const MarketState& b, const Outcome* oa, const Outcome* ob, unsigned count, bool verbose) {
  unsigned d = 0;
  for (unsigned i = 0; i < count; ++i) if (memcmp(&oa[i], &ob[i], 64)) {
    d |= memcmp(&oa[i], &ob[i], 32) ? 1 : 2;
    if (verbose) { fprintf(stderr, "  outcome %u differs\n", i); dump_out("tc     ", oa[i]); dump_out("through", ob[i]); }
  }
  if (memcmp(a.digest, b.digest, 32)) d |= 4;
  if (a.executed != b.executed || a.market != b.market || a.pad != b.pad) d |= 8;
  if (a.free_head != b.free_head || a.live != b.live) d |= 16;
  if (a.best_bid != b.best_bid || a.best_ask != b.best_ask) d |= 32;
  if (memcmp(a.levels, b.levels, sizeof a.levels)) d |= 64;
  if (memcmp(a.orders, b.orders, sizeof a.orders)) d |= 128;
  if (memcmp(a.accounts, b.accounts, sizeof a.accounts)) d |= 256;
  if (memcmp(a.preflight.marked, b.preflight.marked, sizeof a.preflight.marked)) d |= 512;
  return d;
}
static bool run_through(const TxVector* ev, const uint64_t* pos, unsigned count, uint64_t final_position) {
  bool result[32];
  warp::run([&](int lane) { result[lane] = through_window<32, FILLS>(*THR, ev, pos, count, final_position, *WK); });
  for (int i = 1; i < 32; ++i) if (result[i] != result[0]) { fprintf(stderr, "lanes disagree on the window's verdict\n"); abort(); }
  return result[0];
}
static void run_tc(const TxVector* ev, const uint64_t* pos, unsigned count, uint64_t final_position) {
  for (unsigned i = 0; i < count; ++i) {
    REF->executed = pos[i] - 1;
    apply_event(REF, &ev[i], &ref_out[i]);
    if (ref_out[i].reason == ARITHMETIC_OVERFLOW) ++stat_tc_overflow;
    if (ref_out[i].reason == REMAINDER_DROPPED) ++stat_dropped;
    if (ev[i].op == OP_CANCEL && ref_out[i].status == STATUS_ACCEPTED) ++stat_cancel_ok;
    if (ref_out[i].reason == NOT_OWNER) ++stat_notowner;
    if (ref_out[i].reason == NOT_FOUND) ++stat_notfound;
    stat_fills += ref_out[i].fills;
  }
  REF->executed = final_position;
}

static unsigned long long stat_refusals;
// ---- mutate mode ------------------------------------------------------------
static char g_desc[512] = "none";
static int g_mutate_at = -1, g_run_index = 0;
static int g_only_kind = -1;
static void mutate_hook(MarketState& m, const TxVector* ev, const uint64_t* pos, unsigned count, void* wv) {
  Work& w = *(Work*)wv; auto& t = w.run;
  if (t.reason != SCAN || t.full) return;
  if (g_run_index++ != g_mutate_at) return;
  unsigned n = t.end - t.begin, e = t.begin + ru(n);
  // prefer the kind of event the mutation needs
  int kind = g_only_kind >= 0 ? g_only_kind : (int)ru(6);
  auto find = [&](bool want_cancel, bool want_fills) {
    for (unsigned k = 0; k < 64; ++k) { unsigned c = t.begin + ru(n);
      if (want_cancel && ev[c].op != OP_CANCEL) continue;
      if (want_fills && !w.outcomes[c].fills) continue;
      if (!want_cancel && !want_fills && ev[c].op != OP_LIMIT) continue;
      e = c; return true; }
    return false; };
  Outcome& o = w.outcomes[e];
  switch (kind) {
    case 0: { // an outcome field
      unsigned f = ru(9);
      switch (f) { case 0: o.status ^= 1; break; case 1: o.reason = ru(13); break; case 2: o.pad[ru(2)] = 1; break;
        case 3: o.fills += chance(0.5) ? 1 : -1; break; case 4: o.filled += chance(0.5) ? 1 : -1; break;
        case 5: o.rested += chance(0.5) ? 1 : -1; break; case 6: o.rested = 0; break; case 7: o.notional += 1; break; default: o.position += 1; }
      snprintf(g_desc, sizeof g_desc, "outcome field %u of event %u (%s)", f, e, ev[e].op == OP_LIMIT ? "limit" : "cancel");
    } break;
    case 1: { // a fill record
      if (!find(false, true)) { snprintf(g_desc, sizeof g_desc, "no-op (no fills)"); break; }
      Outcome& q = w.outcomes[e]; unsigned f = ru(q.fills), what = ru(6); FillRecord& r = w.fills[e][f];
      switch (what) { case 0: r.maker_position += 1; break; case 1: r.maker_account ^= 1; break; case 2: r.price ^= 1; break;
        case 3: r.qty += 1; break; case 4: r.pad = 1; break; default: if (q.fills > 1) { FillRecord x = w.fills[e][0]; w.fills[e][0] = w.fills[e][1]; w.fills[e][1] = x; } }
      snprintf(g_desc, sizeof g_desc, "fill %u field %u of event %u", f, what, e);
    } break;
    case 2: case 3: { // a cancel pointed at any slot that carries the position it names
      if (!find(true, false)) { snprintf(g_desc, sizeof g_desc, "no-op (no cancel)"); break; }
      Outcome& q = w.outcomes[e]; const TxVector& tx = ev[e];
      uint32_t cand[8]; unsigned nc = 0;
      for (uint32_t s = 0; s < ORDERS; ++s) if (m.orders[s].position == tx.target && nc < 8) cand[nc++] = s;
      if (!nc) { snprintf(g_desc, sizeof g_desc, "no-op (no slot with the position)"); break; }
      uint32_t s = cand[ru(nc)];
      t.removes[e] = s; q.fills = q.filled = 0; q.notional = 0;
      bool as_owner = kind == 2 ? m.orders[s].account == tx.account : chance(0.5);
      if (as_owner) { q.status = STATUS_ACCEPTED; q.reason = OK; q.rested = m.orders[s].remaining; }
      else { q.status = STATUS_REJECTED; q.reason = NOT_OWNER; q.rested = 0; }
      snprintf(g_desc, sizeof g_desc, "cancel event %u (side %u price %u target %llu acct %u) pointed at slot %u (acct %u remaining %u) as %s",
               e, tx.side, tx.price, (unsigned long long)tx.target, tx.account, s, m.orders[s].account, m.orders[s].remaining, as_owner ? "ACCEPTED" : "NOT_OWNER");
    } break;
    case 4: { // a cancel's handle or answer
      if (!find(true, false)) { snprintf(g_desc, sizeof g_desc, "no-op (no cancel)"); break; }
      Outcome& q = w.outcomes[e]; unsigned what = ru(5);
      switch (what) { case 0: t.removes[e] = ru(ORDERS); break; case 1: t.removes[e] = RESTED_IN_RUN | ru(32); break;
        case 2: q.status = STATUS_REJECTED; q.reason = NOT_FOUND; q.rested = 0; break;
        case 3: q.status = STATUS_REJECTED; q.reason = NOT_OWNER; q.rested = 0; break;
        default: q.status = STATUS_ACCEPTED; q.reason = OK; }
      snprintf(g_desc, sizeof g_desc, "cancel event %u handle/answer change %u", e, what);
    } break;
    default: { // a limit: fills dropped or the remainder changed
      if (!find(false, false)) { snprintf(g_desc, sizeof g_desc, "no-op (no limit)"); break; }
      Outcome& q = w.outcomes[e]; unsigned what = ru(4);
      switch (what) { case 0: if (q.fills) { q.fills--; } break; case 1: q.rested = ev[e].qty; q.fills = q.filled = 0; q.notional = 0; break;
        case 2: q.rested = 0; break; default: q.reason = REMAINDER_DROPPED; }
      snprintf(g_desc, sizeof g_desc, "limit event %u change %u", e, what);
    }
  }
}
static unsigned g_scanned;
static void count_hook(MarketState& m, const TxVector* ev, const uint64_t* pos, unsigned count, void* wv) {
  Work& w = *(Work*)wv; if (w.run.reason == SCAN && !w.run.full) ++g_scanned;
}
static void on_fault(int sig) {
  char buf[640]; int n = snprintf(buf, sizeof buf, "CHILD %s after: %s\n", sig == SIGALRM ? "HANG" : "FAULT", g_desc);
  if (write(2, buf, n)) {}
  _exit(sig == SIGALRM ? 4 : 3);
}

int main(int argc, char** argv) {
  unsigned long long windows = argc > 1 ? strtoull(argv[1], 0, 10) : 1000;
  uint64_t seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
  int order_mode = argc > 3 ? atoi(argv[3]) : 0;
  int mutate = argc > 4 ? atoi(argv[4]) : 0;
  if (argc > 5) g_only_kind = atoi(argv[5]);
  int near_bound = argc > 6 ? atoi(argv[6]) : 0;
#ifndef THROUGH_MODEL_HOOKED
  if (mutate) { fprintf(stderr, "corruption mode needs the hooked build (tests/through_model.py makes it)\n"); return 64; }
#endif
  rs = seed * 0x9E3779B97F4A7C15ull + 12345; for (int i = 0; i < 8; ++i) rnd();
  warp::S().order_mode = order_mode; warp::S().rng ^= seed;
  REF = (MarketState*)malloc(sizeof(MarketState)); THR = (MarketState*)malloc(sizeof(MarketState));
  WK = (Work*)malloc(sizeof(Work)); memset(WK, 0xA5, sizeof(Work));
  unsigned long long cls[6] = {}, noop = 0;
  TxVector ev[32]; uint64_t pos[32];
  unsigned long long until_reset = 0;
  for (unsigned long long wi = 0; wi < windows; ++wi) {
    if (!until_reset) {
      new_regime(); memset(REF, 0, sizeof(MarketState)); market_init(REF, 7 + ru(3));
      if (near_bound && chance(0.5)) { // balances a reachable distance from the bounds (pairs keep the sums zero)
        for (unsigned a = 0; a + 1 < regime.accounts && a < 4; a += 2) {
          int64_t lots = INT64_MAX - (int64_t)ru(200), cash = INT64_MAX - (int64_t)ru(200000);
          if (chance(0.5)) lots = -lots; if (chance(0.5)) cash = -cash;
          REF->accounts[a] = {lots, cash}; REF->accounts[a + 1] = {-lots, -cash};
        }
      }
      until_reset = 20 + ru(400);
    }
    --until_reset;
    if (getenv("PROGRESS") && wi % 20000 == 0) fprintf(stderr, "window %llu\n", wi);
    uint64_t final_position; unsigned count = gen_window(*REF, ev, pos, final_position);
    memcpy(THR, REF, sizeof(MarketState));
    if (!mutate) {
      g_hook = nullptr;
      run_tc(ev, pos, count, final_position);
      bool ok = run_through(ev, pos, count, final_position);
      for (int i = 0; i < 6; ++i) stat_runs[i] += WK->runs[i];
      stat_cut += WK->run.cut_short; ++stat_windows; stat_events += count;
      unsigned d = ok ? compare(*REF, *THR, ref_out, WK->outcomes, count, false) : 0x8000;
      if (d) {
        fprintf(stderr, "MISMATCH window %llu seed %llu ok=%d diff=0x%x ORDERS=%u\n", wi, (unsigned long long)seed, ok, d, ORDERS);
        dump_window(ev, pos, count); compare(*REF, *THR, ref_out, WK->outcomes, count, true);
        return 1;
      }
      if (WK->runs[SCAN_UNSUPPORTED]) {
        // A refusal of the scan as written is a defect of the scan, even though the result is right.
        if (getenv("ALLOW_REFUSALS")) ++stat_refusals;
        else {
          fprintf(stderr, "REFUSAL (honest scan) window %llu seed %llu: the result is right, the scan was refused\n", wi, (unsigned long long)seed);
          dump_window(ev, pos, count);
          for (unsigned i = 0; i < count; ++i) dump_out("tc  ", ref_out[i]);
          return 2;
        }
      }
    } else {
      static MarketState* START = (MarketState*)malloc(sizeof(MarketState));
      memcpy(START, REF, sizeof(MarketState));
      g_hook = count_hook; g_scanned = 0; bool ok0 = run_through(ev, pos, count, final_position); (void)ok0;
      run_tc(ev, pos, count, final_position);
      if (!g_scanned) { ++noop; continue; }
      fflush(stdout); fflush(stderr);
      pid_t pid = fork();
      if (!pid) {
        signal(SIGSEGV, on_fault); signal(SIGBUS, on_fault); signal(SIGALRM, on_fault); signal(SIGFPE, on_fault); alarm(10);
        memcpy(THR, START, sizeof(MarketState));
        g_run_index = 0; g_mutate_at = ru(g_scanned); g_hook = mutate_hook;
        bool ok = run_through(ev, pos, count, final_position);
        if (!strncmp(g_desc, "no-op", 5) || !strcmp(g_desc, "none")) _exit(10);
        if (!ok) _exit(1);
        unsigned d = compare(*REF, *THR, ref_out, WK->outcomes, count, false);
        if (!d) _exit(WK->runs[SCAN_UNSUPPORTED] ? 0 : 5);
        fprintf(stderr, "WRONG RESULT ACCEPTED window %llu diff=0x%x after: %s\n", wi, d, g_desc);
        if (getenv("VERBOSE")) { dump_window(ev, pos, count); compare(*REF, *THR, ref_out, WK->outcomes, count, true); }
        _exit(2);
      }
      int status = 0; waitpid(pid, &status, 0);
      int code = WIFEXITED(status) ? WEXITSTATUS(status) : 3;
      if (code == 10) ++noop; else if (code <= 5) ++cls[code]; else ++cls[3];
      for (int k = 0; k < 3; ++k) rnd();
    }
  }
  if (mutate) printf("mutations: refused_then_right=%llu window_failed=%llu WRONG_ACCEPTED=%llu fault=%llu hang=%llu harmless_right=%llu noop=%llu\n",
                     cls[0], cls[1], cls[2], cls[3], cls[4], cls[5], noop);
  if (!mutate) {
    printf("ok windows=%llu events=%llu fills=%llu runs: scan=%llu small=%llu capacity=%llu unsupported=%llu balance=%llu fillrow=%llu cut_short(last)=%llu "
           "tc_overflow=%llu dropped=%llu cancel_ok=%llu not_owner=%llu not_found=%llu rounds=%llu refusals_allowed=%llu\n",
           stat_windows, stat_events, stat_fills, stat_runs[0], stat_runs[1], stat_runs[2], stat_runs[3], stat_runs[4], stat_runs[5], stat_cut,
           stat_tc_overflow, stat_dropped, stat_cancel_ok, stat_notowner, stat_notfound, warp::S().rounds, stat_refusals);
  }
  (void)cls; (void)on_fault; (void)mutate_hook;
  return 0;
}
