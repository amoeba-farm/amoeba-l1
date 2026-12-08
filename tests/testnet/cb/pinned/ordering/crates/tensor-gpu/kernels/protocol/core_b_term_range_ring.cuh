#pragma once
// Ranges as a ring. Included by the stream
// fixture inside namespace stream_fixture, right after MAX_RANGES.
//
// Build switch TC_CB_TERM_RANGE_RING (default 0). Without it RangeArray<T> is the plain array T[MAX_RANGES]
// it replaces, slot() is the identity and every sentinel keeps its old value (RING_NONE(old)), so the
// image is the fixed layout's. With it, the ring is still off until the host calls tc_term_range_ring(R)
// before any configuration; then range k lives in slot(k) of R slots (slot 0: the bootstrap, for good;
// ranges 1, 2, ... cycle through 1..R-1), anchors cycle through anchor slots 1..R, and a term has no
// range count until its end is set (live.count = OPEN_COUNT).
//
// One watermark per endpoint, written only by its owner thread: `retired`, every range below it is finished
// here (committed, released, archived, executed; leader: sent to every follower and its replies released;
// funded::ring_ready() decides). Retiring range r (r >= 1) zeroes slot(r) and configures it at once for
// range r + R - 1 (funded::ring_retire()), so the slots hold exactly the ranges [retired, opened()),
// opened() = max(R, retired + R - 1): a range not reached yet reads as zeros, as in the fixed layout.
// held(k): slot(k) holds range k (k == 0, or retired <= k < opened()); every read or write of range k's
// data from the network or a diagnostic requires it. A forward scan over per-range flags stops at limit().
#ifndef TC_CB_TERM_RANGE_RING
#define TC_CB_TERM_RANGE_RING 0
#endif
#ifndef TC_CB_TERM_RANGE_RING_AHEAD
#define TC_CB_TERM_RANGE_RING_AHEAD 8
#endif
namespace range_ring {
constexpr uint32_t NONE = 0xffffffffu;        // no range (ring builds; the fixed layout keeps its own sentinels)
constexpr uint32_t OPEN_COUNT = 0xf0000000u;  // live.count of a ring term before its end is known
#if TC_CB_TERM_RANGE_RING
__device__ uint32_t on;                  // ring mode (set once, before configuration)
__device__ uint32_t slots = MAX_RANGES;  // R
__device__ uint32_t retired;             // owner-written watermark (above)
__device__ unsigned long long recycled, full_turns, dropped;
// Each slot's configuration as the host gave it (tc_term_funded_source*): a range taking slot s later gets it.
__device__ uint32_t cfg_counts[MAX_RANGES], cfg_sizes[MAX_RANGES], cfg_offsets[MAX_RANGES];
// The owner publishes with a fence before the store; readers fence after the load.
TC_FN uint32_t load(const uint32_t& x) {
  const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(&x);
  __threadfence();
  return v;
}
TC_FN uint32_t slot(uint32_t k) {
  const uint32_t r = slots;
  return k < r ? k : 1u + (k - 1u) % (r - 1u);
}
TC_FN uint32_t anchor_slot(uint32_t k) {
  const uint32_t r = slots;
  return k <= r ? k : 1u + (k - 1u) % r;
}
TC_FN uint32_t opened_after(uint32_t f) { return f > 1u ? f + slots - 1u : slots; }
TC_FN uint32_t opened() { return opened_after(load(retired)); }
// The lowest range other than the bootstrap still held here (0 with the ring off: every range).
TC_FN uint32_t held_from() {
  if (!on) return 0;
  const uint32_t f = load(retired);
  return f > 1u ? f : 1u;
}
TC_FN bool held(uint32_t k) {
  if (!on || !k) return true;
  const uint32_t f = load(retired);
  return k >= f && k < opened_after(f);
}
TC_FN bool writable(uint32_t k) { return held(k); }
// The first range whose slot is not its own yet (placement limit; bound of every forward scan).
TC_FN uint32_t limit(uint32_t count) {
  if (!on) return count;
  const uint32_t o = opened();
  return o < count ? o : count;
}
// Ranges a configuration loop over `count` ranges covers: in ring mode the slots (k < R, slot(k) = k);
// later ranges get their configuration when their slot is reused.
TC_FN uint32_t configured(uint32_t count) { return on && slots < count ? slots : count; }
// Diagnostic exports: ring mode exports the last W = min(c, R - 1) ranges [c - W, c), c = min(count, opened)
// (a range no longer held reads as zero); the fixed layout every range.
TC_FN uint32_t export_count(uint32_t count) { return limit(count); }
TC_FN uint32_t export_base(uint32_t count) {
  const uint32_t c = export_count(count);
  return on && c > slots - 1u ? c - (slots - 1u) : 0u;
}
TC_FN uint32_t export_rows(uint32_t count) { return export_count(count) - export_base(count); }
#else
TC_FN constexpr uint32_t slot(uint32_t k) { return k; }
TC_FN constexpr uint32_t anchor_slot(uint32_t k) { return k; }
TC_FN constexpr uint32_t held_from() { return 0; }
TC_FN constexpr bool held(uint32_t) { return true; }
TC_FN constexpr bool writable(uint32_t) { return true; }
TC_FN constexpr uint32_t limit(uint32_t count) { return count; }
TC_FN constexpr uint32_t configured(uint32_t count) { return count; }
TC_FN constexpr uint32_t export_count(uint32_t count) { return count; }
TC_FN constexpr uint32_t export_base(uint32_t) { return 0; }
TC_FN constexpr uint32_t export_rows(uint32_t count) { return count; }
#endif
}  // namespace range_ring
#if TC_CB_TERM_RANGE_RING
#define RANGE_RING_ON (range_ring::on != 0)
#define RING_NONE(fixed) range_ring::NONE
#else
#define RANGE_RING_ON false
#define RING_NONE(fixed) (fixed)
#endif

#if TC_CB_TERM_RANGE_RING
// A per-range array: element k is range k's (slot(k)). It does not decay to a pointer: a run of ranges may
// wrap, so pointer arithmetic over it goes through range_ring::span().
template <class T>
struct RangeArray {
  T data[MAX_RANGES];
  TC_FN T& operator[](uint32_t k) { return data[range_ring::slot(k)]; }
  TC_FN const T& operator[](uint32_t k) const { return data[range_ring::slot(k)]; }
};
template <class T>
struct AnchorArray {
  T data[MAX_RANGES + 1];
  TC_FN T& operator[](uint32_t k) { return data[range_ring::anchor_slot(k)]; }
  TC_FN const T& operator[](uint32_t k) const { return data[range_ring::anchor_slot(k)]; }
};
namespace range_ring {
// Ranges [from, from + n) contiguously: in place when their slots are consecutive, else copied to scratch.
template <class T>
TC_FN const T* span(const RangeArray<T>& a, uint32_t from, uint32_t n, T* scratch) {
  const uint32_t s = slot(from);
  if (!n || (s + n <= MAX_RANGES && slot(from + n - 1u) == s + n - 1u)) return a.data + s;
  for (uint32_t i = 0; i < n; ++i) scratch[i] = a[from + i];
  return scratch;
}
// Zero range k's element (its slot) with one thread.
template <class T>
TC_FN void clear(RangeArray<T>& a, uint32_t k) {
  auto* p = reinterpret_cast<uint8_t*>(&a[k]);
  uint32_t i = 0;
  if (!(reinterpret_cast<uintptr_t>(p) & 15)) for (; i + 16 <= sizeof(T); i += 16) *reinterpret_cast<uint4*>(p + i) = make_uint4(0, 0, 0, 0);
  for (; i < sizeof(T); ++i) p[i] = 0;
}
}  // namespace range_ring
#else
template <class T> using RangeArray = T[MAX_RANGES];
template <class T> using AnchorArray = T[MAX_RANGES + 1];
namespace range_ring {
template <class T, size_t S>
TC_FN const T* span(const T (&a)[S], uint32_t from, uint32_t, T*) { return a + from; }
}  // namespace range_ring
#endif
