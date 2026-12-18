#pragma once
// The bridge sink's withdraw scan (core_b_bridge_sink.cuh write_facts), apart from the state's types so a host test
// runs this same code (core_b_bridge_facts_test.cc). Security review findings 3 and 4.
//
// Every pass reads the receipts committed since the last one, oldest first, and queues each applied withdraw with
// the account's outbound total right after it: the account's committed `sent` less every later withdraw of the
// account up to the committed end, all of which this pass reads. So a queued withdraw's total never depends on a
// receipt that commits later, and the pass never waits for a fact slot: the facts are written from the queue as slots
// free up, and a release finds a queued withdraw there after its receipt has left the ring.
//
// A withdraw is not queued (and the pass stops before it, to take it on the next pass) only while its paired request
// id is not readable, or the queue is full. The pass writes nothing when a total does not add up. Positions that left
// the ring before any pass read them are counted as gaps: they are lost to the scan (see release/docs/bridge.md 3.2).
#include <stdint.h>

#ifndef TC_FACTS_FN
#if defined(__CUDACC__)
#define TC_FACTS_FN __host__ __device__ inline
#else
#define TC_FACTS_FN inline
#endif
#endif

namespace tc::bridge_facts {
// One queued withdraw: what its fact says (FACT_BYTES, core_b_bridge_sink.cuh).
struct Pending {
  uint64_t position, amount, after;
  uint32_t account, pad;
  uint8_t id[32];
};
// Withdraws scanned and not yet written as facts, in position order: entries head .. tail - 1 (mod QUEUE).
constexpr uint32_t QUEUE = 1u << 16;
struct Queue {
  uint64_t head, tail;
  Pending e[QUEUE];
};
struct Counts {
  uint64_t gaps, held;   // positions lost before a pass read them; passes that wrote nothing (a total did not add up)
};

// One pass. stamp and run: one entry per account (run[a], the account's running total, is this pass's when
// stamp[a] == pass). V: const Receipt* at(uint64_t position) (null when not in the ring), bool withdraw(const Receipt&),
// bool id(const Receipt&, uint8_t out[32]), uint32_t account(const Receipt&), uint64_t amount(const Receipt&),
// uint64_t sent(uint32_t account) (the committed total at `executed`), uint32_t accounts().
// A spot market (TC_SPOT; docs/markets.md) keeps one outbound total an asset, so
// the running totals are per lane, an account's asset (V: uint32_t lane(const Receipt&) = account * 2 + asset,
// uint64_t sent_lane(uint32_t lane), uint32_t lanes() = 2 x accounts; stamp and run one entry a lane): a withdraw's
// total after it is its own asset's, and a withdraw of the other asset never moves it.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable   // V's members are the sink's __device__ ones; only device code instantiates it there
#endif
template<typename V>
TC_FACTS_FN void scan(const V& v, uint64_t executed, uint64_t& scanned, Queue& q, uint32_t* stamp, uint64_t* run,
                      uint32_t& pass, Counts& counts) {
  // The ring keeps the last positions only, so a position no longer in it is at the oldest end of the window.
  while (scanned < executed && !v.at(scanned + 1)) { ++counts.gaps; ++scanned; }
  if (scanned >= executed) return;
  // Forward: how many of the window's withdraws to queue, and the window's end for this pass.
  const uint64_t room = QUEUE - (q.tail - q.head);
  uint64_t end = scanned, n = 0;
  for (uint64_t p = scanned + 1; p <= executed; ++p) {
    const auto* r = v.at(p);
    if (!r) return;
    if (v.withdraw(*r)) {
      uint8_t id[32];
      if (n == room || !v.id(*r, id)) break;
      ++n;
    }
    end = p;
  }
  // Backward over the whole window: each withdraw's total after it.
  if (++pass == 0) {
#if (defined(TC_SPOT) && TC_SPOT) || (defined(TC_UNIFIED) && TC_UNIFIED)
    for (uint32_t a = 0; a < v.lanes(); ++a) stamp[a] = 0;
#else
    for (uint32_t a = 0; a < v.accounts(); ++a) stamp[a] = 0;
#endif
    pass = 1;
  }
  uint64_t k = n;
  for (uint64_t p = executed; p > scanned; --p) {
    const auto* r = v.at(p);
    if (!r) return;
    if (!v.withdraw(*r)) continue;
#if (defined(TC_SPOT) && TC_SPOT) || (defined(TC_UNIFIED) && TC_UNIFIED)
    const uint32_t a = v.lane(*r);
    const uint64_t amount = v.amount(*r);
    if (a >= v.lanes() || v.account(*r) >= v.accounts()) { ++counts.held; return; }
    if (stamp[a] != pass) { stamp[a] = pass; run[a] = v.sent_lane(a); }
    if (run[a] < amount) { ++counts.held; return; }
    if (p <= end) {
      Pending& e = q.e[(q.tail + --k) % QUEUE];
      e.position = p; e.amount = amount; e.after = run[a]; e.account = v.account(*r); e.pad = 0;
#else
    const uint32_t a = v.account(*r);
    const uint64_t amount = v.amount(*r);
    if (a >= v.accounts()) { ++counts.held; return; }
    if (stamp[a] != pass) { stamp[a] = pass; run[a] = v.sent(a); }
    if (run[a] < amount) { ++counts.held; return; }
    if (p <= end) {
      Pending& e = q.e[(q.tail + --k) % QUEUE];
      e.position = p; e.amount = amount; e.after = run[a]; e.account = a; e.pad = 0;
#endif
      if (!v.id(*r, e.id)) { ++counts.held; return; }
    }
    run[a] -= amount;
  }
  q.tail += n;
  scanned = end;
}

// The queued withdraw at `position`, if any (entries are in position order).
TC_FACTS_FN const Pending* find(const Queue& q, uint64_t position) {
  uint64_t lo = q.head, hi = q.tail;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    const Pending& e = q.e[mid % QUEUE];
    if (e.position == position) return &e;
    if (e.position < position) lo = mid + 1; else hi = mid;
  }
  return nullptr;
}
} // namespace tc::bridge_facts
