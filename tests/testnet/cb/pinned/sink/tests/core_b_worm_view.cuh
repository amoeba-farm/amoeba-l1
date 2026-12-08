// The worm view (tensor/worm/README.md, -DTC_WORM_VIEW=1): a maker model's read of the committed
// market, in place, read-only. Included at the end of core_b_live_sink.cu. Off by default; with the
// switch off this file is not included and nothing in the sink changes.
//
// tc_live_sink_worm_view runs on the model runtime's own stream (one block). It reads the committed
// state bank (live_committed; the public mark's bank while private rows run ahead) between two reads
// of tc_worm_seq (core_b_exec.cuh) and keeps the read only when both are equal and even, so a model
// never sees a state that is being replaced, nor one that is not yet agreed. It writes nothing the
// chain reads. It never waits for the chain: after WORM_VIEW_TRIES torn reads it gives up for this
// evaluation (valid = 0) and the model's mailbox keeps its last output.
#pragma once
#if !TC_CB_TEST_STATE_BANK
#error "worm view: written for the state-bank sink (TC_CB_TEST_STATE_BANK)"
#endif
#if TC_WORM_PROPOSED && !TC_CB_CHAIN_SPEC_EXEC
#error "worm proposed view: needs the speculative result (TC_CB_CHAIN_SPEC_EXEC)"
#endif
// Step 5 (-DTC_WORM_PROPOSED=1, its own switch, off by default; tc_live_sink_worm_proposed turns it on at run time):
// a follower's view reads the proposed state, the result of its speculation of the proposed range (the candidate
// bank, live_bank_next, held in tc_cb_speculative until the next execution job), from the moment it is saved. The
// read is kept only when the execution job's generation, the speculative result and the committed bank are the same
// after it as before (no job wrote the candidate bank meanwhile). Without a saved result it reads the committed
// state as before. applied_position then names the proposed node; valid is 3 (proposed) or 1 (committed); seq
// carries the saved-result count in its high 32 bits so a new proposed state is a fresh input.

namespace worm_view {
// TC/worm-view/v2 (3 December 2026): v1 and the market's oracle mark at the end (worm.cuh Mark, the guard's reference
// while the book is not two-sided). tensor/worm/worm.cu View must match.
constexpr uint32_t VERSION = 2;
constexpr uint32_t LEVELS = 16;          // levels a side, from the touch outward
constexpr uint32_t WALK = 64;            // orders walked a level (lots past them: `truncated`)
constexpr uint32_t TRIES = 64;
struct Level { uint32_t tick, lots, orders, own_lots; };
struct View {
  uint64_t seq, publications, executed, applied_position, time_ns;
  uint32_t version, valid, tries, bank, market, owner, live, truncated;
  uint32_t best_bid, best_ask;           // NIL when that side is empty
  int64_t own_net, own_collateral;
  Level bids[LEVELS], asks[LEVELS];      // tick NIL past the last level on that side
  // The oracle mark as the committed state holds it (TC_WORM_GUARD's table; NIL without one): its tick, its oracle
  // position n and the stream position it was applied at. The guard also asks it be at most max_age positions old.
  uint32_t mark, mark_pad;
  uint64_t mark_n, mark_position;
};
static_assert(sizeof(View) == 632, "TC/worm-view/v2 layout");

TC_FN uint32_t ld(const uint32_t& w) { return __ldcg(&w); }
TC_FN uint64_t ld(const uint64_t& w) { return __ldcg(reinterpret_cast<const unsigned long long*>(&w)); }
TC_FN int64_t ld(const int64_t& w) { return int64_t(__ldcg(reinterpret_cast<const unsigned long long*>(&w))); }
TC_FN uint64_t seq_now() { return *reinterpret_cast<volatile unsigned long long*>(&tc_worm_seq); }

struct Walked { uint32_t level, account, remaining; };
}  // namespace worm_view
TC_FN unsigned long long seq_now_attach() { return worm_view::seq_now(); }
#if TC_WORM_PROPOSED
__device__ uint32_t tc_worm_view_proposed;
extern "C" __global__ void tc_live_sink_worm_proposed(uint32_t on, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  tc_worm_view_proposed = on;
  if (out) { out[0] = 1; out[1] = tc_worm_spec; out[2] = tc_cb[local.role].spec_started; out[3] = tc_cb[local.role].spec_saved; }
}
#endif

// The runtime's pacing word: worm_seq_bump also stores each new tc_worm_seq there (host-mapped memory).
extern "C" __global__ void tc_live_sink_worm_attach(unsigned long long* notice, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  tc_worm_notice = notice;
  if (notice) *reinterpret_cast<volatile unsigned long long*>(notice) = seq_now_attach();
  if (out) out[0] = worm_view::VERSION;
}

// out[0..count): one view per slot; owners[i] is slot i's account (its inventory and own resting lots).
// info (may be null): [0] VERSION, [1] sizeof(View), [2] LEVELS, [3] LIVE_STATE_BANKS, [4] ACCOUNTS.
extern "C" __global__ void __launch_bounds__(256) tc_live_sink_worm_view(worm_view::View* out, const uint32_t* owners,
                                                                        uint32_t count, uint64_t* info) {
  using worm_view::View; using worm_view::Walked; using worm_view::LEVELS; using worm_view::WALK; using worm_view::TRIES;
  using worm_view::ld; using worm_view::seq_now;
  if (blockIdx.x) return;
  if (info && !threadIdx.x) {
    info[0] = worm_view::VERSION; info[1] = sizeof(View); info[2] = LEVELS; info[3] = LIVE_STATE_BANKS; info[4] = ACCOUNTS;
  }
  if (!out || !count) return;
  __shared__ uint64_t s1, s2;
  __shared__ uint32_t bank, ok, best[2], ticks[2][LEVELS], depth[2], walked_n[2 * LEVELS], trunc;
  __shared__ uint32_t lots[2 * LEVELS], orders[2 * LEVELS];
  __shared__ Walked walked[2 * LEVELS][WALK];
  __shared__ uint64_t pubs, executed, position, mark_n, mark_position;
  __shared__ uint32_t live, proposed, mark_tick;
#if TC_WORM_PROPOSED
  __shared__ uint64_t gen1, spec1;
  __shared__ const void* owner1;
#endif
  const uint32_t t = threadIdx.x;
  uint32_t tries = 0;
  const MarketState* m = nullptr;
  for (;;) {
    ++tries;
    if (!t) {
      ok = 0;
      s1 = seq_now();
      __threadfence();
      bank = *reinterpret_cast<volatile uint32_t*>(&live_state_bank);
      pubs = *reinterpret_cast<volatile unsigned long long*>(&live_state_bank_publications);
#if TC_CB_TERM_EAGER_EXEC
      // Committed state only: while private rows run ahead of agreement, the public mark's bank.
      if (local.private_mode) {
        const auto* mark = public_mark();
        bank = mark ? mark->bank : UINT32_MAX;
      }
#endif
      best[0] = 0; best[1] = UINT32_MAX; trunc = 0; proposed = 0;
#if TC_WORM_PROPOSED
      gen1 = *reinterpret_cast<volatile unsigned long long*>(&tc_cb_exec.generation);
      spec1 = *reinterpret_cast<volatile unsigned long long*>(&tc_worm_spec);
      owner1 = *reinterpret_cast<const void* volatile*>(&tc_cb_speculative.owner);
      __threadfence();
      if (*reinterpret_cast<volatile uint32_t*>(&tc_worm_view_proposed) && !local.private_mode && owner1 &&
          *reinterpret_cast<volatile uint32_t*>(&tc_cb_exec.state) == X_FREE && bank < LIVE_STATE_BANKS) {
        proposed = 1;
        bank = live_bank_next(bank);
      }
#endif
    }
    __syncthreads();
    if (!(s1 & 1) && bank < LIVE_STATE_BANKS && local.queue) {
      m = &live_bank(validator, bank).market;
      // The touch on each side: the highest tick with a resting bid, the lowest with an ask.
      for (uint32_t tick = t; tick < TICKS; tick += blockDim.x) {
        if (ld(m->levels[BID][tick].head) != NIL) atomicMax(&best[0], tick + 1);
        if (ld(m->levels[ASK][tick].head) != NIL) atomicMin(&best[1], tick);
      }
      __syncthreads();
      // The first LEVELS occupied ticks outward from the touch: warp 0 the bids, warp 1 the asks.
      if (t < 64 && !(t & 31)) {
        const uint32_t side = t >> 5;
        uint32_t n = 0;
        if (side == BID) {
          for (int32_t tick = int32_t(best[0]) - 1; tick >= 0 && n < LEVELS; --tick)
            if (ld(m->levels[BID][tick].head) != NIL) ticks[BID][n++] = uint32_t(tick);
        } else {
          for (uint32_t tick = best[1]; tick < TICKS && n < LEVELS; ++tick)
            if (ld(m->levels[ASK][tick].head) != NIL) ticks[ASK][n++] = tick;
        }
        depth[side] = n;
      }
      __syncthreads();
      // One thread a level walks its FIFO (at most WALK orders).
      if (t < 2 * LEVELS) {
        const uint32_t side = t / LEVELS, i = t % LEVELS;
        uint32_t n = 0, sum = 0;
        if (i < depth[side]) {
          uint32_t at = ld(m->levels[side][ticks[side][i]].head);
          while (at != NIL && at < ORDERS) {
            if (n == WALK) { atomicOr(&trunc, 1u); break; }
            const Order& o = m->orders[at];
            const uint32_t remaining = ld(o.remaining);
            walked[t][n++] = {t, ld(o.account), remaining};
            sum += remaining;
            at = ld(o.next);
          }
        }
        walked_n[t] = n; lots[t] = sum; orders[t] = n;
      }
      if (!t) {
        executed = ld(m->executed); live = ld(m->live); position = local.applied.position;
        mark_tick = NIL; mark_n = 0; mark_position = 0;
#if TC_WORM_GUARD
        // The mark of the same bank (the state the book above is read from), between the same two seq reads.
        const auto& wm = live_bank(validator, bank).worm.mark;
        const uint64_t word = ld(*reinterpret_cast<const uint64_t*>(&wm.tick));   // tick, present, pad: one 8-byte word
        static_assert(offsetof(::tc::worm::Mark, tick) == 16, "the mark's tick word");
        if ((word >> 16) & 0xFF) { mark_tick = uint32_t(word & 0xFFFF); mark_n = ld(wm.n); mark_position = ld(wm.position); }
#endif
      }
#if TC_WORM_PROPOSED
      if (!t && proposed) position = tc_cb_speculative.input.node.position;
#endif
      __syncthreads();
      if (!t) {
        __threadfence();
        s2 = seq_now();
        ok = s2 == s1;
#if TC_WORM_PROPOSED
        if (proposed)
          ok = ok && gen1 == *reinterpret_cast<volatile unsigned long long*>(&tc_cb_exec.generation) &&
               spec1 == *reinterpret_cast<volatile unsigned long long*>(&tc_worm_spec) &&
               owner1 == *reinterpret_cast<const void* volatile*>(&tc_cb_speculative.owner) &&
               *reinterpret_cast<volatile uint32_t*>(&tc_cb_exec.state) == X_FREE &&
               live_bank_next(*reinterpret_cast<volatile uint32_t*>(&live_state_bank)) == bank;
        if (*reinterpret_cast<volatile uint32_t*>(&tc_worm_view_proposed)) s1 = (spec1 << 32) | (s1 & 0xFFFFFFFFull);
#endif
      }
      __syncthreads();
      if (ok) break;
    }
    if (tries >= TRIES) break;
    __nanosleep(1000);
  }
  // Per slot: the book (the same for every slot) and its owner's own rows.
  for (uint32_t i = t; i < count; i += blockDim.x) {
    View& v = out[i];
    const uint32_t owner = owners ? owners[i] : 0;
    v.version = worm_view::VERSION; v.valid = ok ? (proposed ? 3u : 1u) : 0u; v.tries = tries; v.owner = owner;
    v.market = MARKET;
    v.time_ns = coreb::exec_now();
    if (!ok) continue;
    v.seq = s1; v.publications = pubs; v.bank = bank; v.executed = executed; v.applied_position = position;
    v.live = live; v.truncated = trunc;
    v.mark = mark_tick; v.mark_pad = 0; v.mark_n = mark_n; v.mark_position = mark_position;
    v.best_bid = best[0] ? best[0] - 1 : NIL; v.best_ask = best[1] < TICKS ? best[1] : NIL;
    const bool known = owner < ACCOUNTS;
    v.own_net = known ? ld(m->accounts[owner].net_lots) : 0;
#if TC_COLLATERAL
    v.own_collateral = known ? ld(m->accounts[owner].collateral) : 0;
#else
    v.own_collateral = 0;
#endif
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t l = 0; l < LEVELS; ++l) {
        worm_view::Level& row = side == BID ? v.bids[l] : v.asks[l];
        const uint32_t k = side * LEVELS + l;
        if (l >= depth[side]) { row = {NIL, 0, 0, 0}; continue; }
        uint32_t own = 0;
        for (uint32_t j = 0; j < walked_n[k]; ++j) if (walked[k][j].account == owner) own += walked[k][j].remaining;
        row = {ticks[side][l], lots[k], orders[k], own};
      }
  }
}
