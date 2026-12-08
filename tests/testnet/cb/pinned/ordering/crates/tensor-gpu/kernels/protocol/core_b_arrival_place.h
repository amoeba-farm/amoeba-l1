#pragma once
// Arrival placement: the leader's card gives each
// admitted request the next stream position, in the order it takes datagrams off its inbound API
// ring and, inside a datagram, in datagram order. One function, compiled for the card (grid receive
// rank 0 and the scalar owner, serialised by rx_lease) and for the host known-answer test
// (pinned/host/arrival_kat.cc). It decides positions only; copying and publication stay with the caller.
#include <stdint.h>

#if defined(__CUDACC__)
#define TC_ARRIVAL_FN __host__ __device__ inline
#else
#define TC_ARRIVAL_FN inline
#endif

namespace tc_arrival {
// The next free position: range k, slot index inside it, and the stream position (0-based).
struct Cursor { uint32_t k, index; uint64_t position; };
// `count` requests of a datagram, starting with its request `from`, go to range k from slot `index`.
struct Segment { uint32_t k, index, count, from; };
constexpr uint32_t MAX_SEGMENTS = 4;

// REFUSED_IMPORT: an import (kind 7) this leader may not place (no ring, its row not in the ring, malformed, or
// already placed); dropped. REFUSED_IMPORT_END: the open range ends with an import; the datagram waits for the next
// range (the caller answers BUSY where it can).
enum Verdict : uint32_t { ADMITTED = 0, REFUSED_CAPACITY = 1, REFUSED_LAYOUT = 2, REFUSED_EMPTY = 3,
                          REFUSED_IMPORT = 4, REFUSED_IMPORT_END = 5 };

// `widths` and `fixed` are indexed by range: a pointer (the host test, the fixed layout) or the card's
// ring array; `fixed` may be nullptr (no range has the fixed layout rule).
template <class F> TC_ARRIVAL_FN bool has_layout(const F&) { return true; }
TC_ARRIVAL_FN bool has_layout(const uint32_t* f) { return f != nullptr; }
TC_ARRIVAL_FN bool has_layout(uint32_t* f) { return f != nullptr; }
TC_ARRIVAL_FN bool has_layout(decltype(nullptr)) { return false; }
template <class F> TC_ARRIVAL_FN bool layout_at(const F& f, uint32_t k) { return f[k] != 0; }
TC_ARRIVAL_FN bool layout_at(decltype(nullptr), uint32_t) { return true; }

// widths[k]: the configured width of range k (stage A: the capacity schedule). `ranges`: how many
// ranges exist; `limit`: the first range the card may not fill yet (stage A: `ranges`; stage D: the
// ring's edge ahead of the COMMIT cursor). `fixed[k]` nonzero: range k uses the fixed TRADE layout
// (only such ranges take batch datagrams). A datagram is admitted whole or refused whole, before
// any position is taken; a refused datagram leaves the cursor where it was.
template <class W, class F>
TC_ARRIVAL_FN uint32_t place(Cursor& c, const W& widths, const F& fixed, uint32_t ranges,
                             uint32_t limit, uint32_t n, bool batch, Segment* out, uint32_t& segments) {
  segments = 0;
  if (!n) return REFUSED_EMPTY;
  if (limit > ranges) limit = ranges;
  // Capacity first: the positions [c.position, c.position + n) must lie inside ranges below limit.
  uint32_t k = c.k, index = c.index, left = n;
  while (left) {
    if (k >= limit) return REFUSED_CAPACITY;
    const uint32_t room = widths[k] - index;
    if (batch && has_layout(fixed) && !layout_at(fixed, k)) return REFUSED_LAYOUT;
    if (segments == MAX_SEGMENTS) return REFUSED_LAYOUT;
    const uint32_t take = left < room ? left : room;
    if (take) { out[segments++] = {k, index, take, n - left}; left -= take; index += take; }
    if (index == widths[k]) { ++k; index = 0; }
  }
#if TC_ARRIVAL_MUTANT_DOUBLE
  // Deliberately broken build (section 7): when a datagram completes a range, its last request is
  // also placed at the head of the next range. The ordering KAT must catch this.
  if (index == 0 && k < limit && k > c.k && segments < MAX_SEGMENTS) {
    out[segments++] = {k, 0, 1, n - 1};
    index = 1;
    if (index == widths[k]) { ++k; index = 0; }
  }
#endif
  uint64_t taken = 0;  // positions consumed (exact with the mutant too)
  for (uint32_t s = 0; s < segments; ++s) taken += out[s].count;
  c.position += taken;
  c.k = k; c.index = index;
  return ADMITTED;
}

// A lease of datagrams placed at once (the grid receive's fast path, docs section 14). When every
// position of the lease lies in ranges below `limit` with the fixed layout and no datagram touches
// more than MAX_SEGMENTS ranges, place() admits every datagram of the lease, so datagram d's first
// position is the cursor's plus the counts of the datagrams before it: a prefix sum, computed in
// parallel. lease_fits() checks the capacity and layout part before anything is placed; span() fills
// one datagram's segments from its offset (false: it would need more than MAX_SEGMENTS, and the
// caller places the whole lease one datagram at a time instead); locate() maps an offset from the
// cursor to its (range, slot). None of them changes the cursor; advance() does, once, at the end.
template <class W, class F>
TC_ARRIVAL_FN bool lease_fits(const Cursor& c, const W& widths, const F& fixed, uint32_t ranges,
                              uint32_t limit, uint64_t total) {
  if (limit > ranges) limit = ranges;
  uint32_t k = c.k;
  uint64_t left = total + c.index;  // positions counted from the start of range c.k
  for (;;) {
#if TC_ARRIVAL_MUTANT_FITS
    // Deliberately broken build (section 14): the lease's layout check is skipped, so a lease running
    // into a range without the fixed layout is placed in parallel. The ordering KAT must catch it.
    if (k >= limit) return false;
#else
    if (k >= limit || (has_layout(fixed) && !layout_at(fixed, k))) return false;
#endif
    if (left <= widths[k]) return true;
    left -= widths[k];
    ++k;
  }
}
template <class W>
TC_ARRIVAL_FN void locate(const Cursor& c, const W& widths, uint32_t ranges, uint64_t offset,
                          uint32_t& k, uint32_t& index) {
  uint64_t at = c.index + offset;
  k = c.k;
  while (k < ranges && at >= widths[k]) { at -= widths[k]; ++k; }
  index = uint32_t(at);
}
template <class W>
TC_ARRIVAL_FN bool span(const Cursor& c, const W& widths, uint32_t ranges, uint64_t offset, uint32_t n,
                        Segment* out, uint32_t& segments) {
  segments = 0;
  uint32_t k, index;
  locate(c, widths, ranges, offset, k, index);
  for (uint32_t left = n; left;) {
    if (k >= ranges || segments == MAX_SEGMENTS) return false;
    const uint32_t room = widths[k] - index, take = left < room ? left : room;
    out[segments++] = {k, index, take, n - left};
    left -= take;
    ++k;
    index = 0;
  }
  return true;
}
// A datagram of the lease that the grid drops (junk: core_b_ingress_junk.h) places nothing: it adds no request to the
// lease's prefix, takes no position and does not end the lease (DROPPED: the host KAT's verdict for it).
constexpr uint32_t DROPPED = 6;
TC_ARRIVAL_FN uint32_t lease_requests(uint32_t n, bool dropped) {
#if TC_ARRIVAL_MUTANT_JUNK_POSITION
  // Deliberately broken build: a dropped datagram still takes a position. The ordering KAT must catch it.
  return dropped ? 1 : n;
#else
  return dropped ? 0 : n;
#endif
}
template <class W>
TC_ARRIVAL_FN void advance(Cursor& c, const W& widths, uint32_t ranges, uint64_t total) {
  uint32_t k, index;
  locate(c, widths, ranges, total, k, index);
  c.k = k; c.index = index; c.position += total;
}

// Stage B (docs section 11): close the open range early, at the requests it holds. Only a range
// holding at least one request closes; its width becomes that count and the cursor moves to the next
// range's first slot. The caller decides when (the pipeline can propose it) and holds the placement
// lease. Returns the closed width, 0 when nothing closed.
template <class W>
TC_ARRIVAL_FN uint32_t close(Cursor& c, W&& widths, uint32_t ranges) {
  if (c.k >= ranges || !c.index) return 0;
  const uint32_t n = c.index;
#if TC_ARRIVAL_MUTANT_LATE_ADMIT
  // Deliberately broken build (section 11): the range is announced closed at n requests but stays
  // open for one more, which then lands inside a range already closed. The ordering KAT must catch it.
  widths[c.k] = n + 1;
  return n;
#else
  widths[c.k] = n;
  ++c.k;
  c.index = 0;
  return n;
#endif
}

// Imports (kind 7, settle/chain.cuh): every validator executes an import only as the last record of its range
// (core_b_exec.cuh), so the leader ends the range with it. `ends` is k + 1 of the open range an import was placed in
// and that must end right after it, 0 for none; it needs no clearing: once the cursor leaves range k (a close, or the
// import filled k) it never names the open range again. While it does, nothing else is placed (import_pending: every
// other placement is refused, REFUSED_IMPORT_END) and the range closes as soon as the pipeline can propose it, with no
// wait and no row minimum (import_close_due). The caller holds the placement lease.
TC_ARRIVAL_FN bool import_pending(const Cursor& c, uint32_t ends) {
#if TC_ARRIVAL_MUTANT_IMPORT_OPEN
  // Deliberately broken build: an import does not end its range (other requests join it). The KAT must catch it.
  (void)c; (void)ends;
  return false;
#else
  return ends != 0 && ends == c.k + 1;
#endif
}
TC_ARRIVAL_FN bool import_close_due(const Cursor& c, uint32_t ends) { return import_pending(c, ends) && c.index != 0; }
// After an import was placed in range k (the cursor now past it): k + 1 when the range must still end with it, 0
// when the import filled k (the cursor has moved on and nothing more is needed).
TC_ARRIVAL_FN uint32_t import_end_after(const Cursor& c, uint32_t k) { return c.k == k ? k + 1 : 0; }
// One import at the cursor: `authorized` is the caller's decision (this validator's ring holds its row, and it was
// not placed before). A second import while one ends the open range waits too (REFUSED_IMPORT_END).
template <class W, class F>
TC_ARRIVAL_FN uint32_t place_import(Cursor& c, const W& widths, const F& fixed, uint32_t ranges, uint32_t limit,
                                    bool authorized, uint32_t& ends, Segment* out, uint32_t& segments) {
  segments = 0;
  if (!authorized) return REFUSED_IMPORT;
  if (import_pending(c, ends)) return REFUSED_IMPORT_END;
  const uint32_t k = c.k;
  const uint32_t verdict = place(c, widths, fixed, ranges, limit, 1, false, out, segments);
  if (verdict == ADMITTED) ends = import_end_after(c, k);
  return verdict;
}
// Any other datagram of n requests: refused whole while an import ends the open range, else place().
template <class W, class F>
TC_ARRIVAL_FN uint32_t place_after_import(Cursor& c, const W& widths, const F& fixed, uint32_t ranges, uint32_t limit,
                                          uint32_t n, bool batch, uint32_t ends, Segment* out, uint32_t& segments) {
  segments = 0;
  if (n && import_pending(c, ends)) return REFUSED_IMPORT_END;
  return place(c, widths, fixed, ranges, limit, n, batch, out, segments);
}
}  // namespace tc_arrival
