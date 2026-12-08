#pragma once
// S5c stream ring (TC_STREAM_RING, off by default,
// "The stream ring"). Each event a validator stores is written once, into a ring
// of request slots addressed by absolute position (`head` counts every slot ever
// handed out); a Command, a history entry, a led node or a catch-up entry holds
// an EventSpan (where its events start, how many) instead of its own events[H].
// Copying a span shares the events (a node's events are written once whether
// the evidence ring, the tree, the settled ring or the led ring hold it); a
// span is never written after it is shared: every writer first takes a fresh
// span (events_fresh) or stores a run of events by its address (events_store,
// which shares when the run already lies in the ring).
//
// The ring's size is a storage parameter (TC_STREAM_RING_FACTOR x H slots a
// validator), not a protocol bound: nothing waits behind it while it has room.
// When it is full the allocation is REFUSED, never made over held events: the
// ring's `floor` is the oldest slot any held span still reads (the history tree,
// the evidence ring, the pending evidence, the pin, the catch-up tree, the live
// fragment assemblies and the outputs kept for retransmission: the span sets
// each owner registers), recomputed when an allocation would pass it. A refused
// decode refuses its message (the sender sends it again: back-pressure at
// admission of the node, counted in `refused`); a refused local proposal holds
// (the leader proposes when there is room). The settled and led rings are
// caches (a peer's fetch, the pin's bridge): their spans are not held, and a
// read of one the ring has passed finds it gone (EventSpan::live) and treats the
// node as not stored, as it would one past the B newest.
#include "../tc.cuh"
#include "auth_wire.cuh"
#if TC_STREAM_RING
namespace tc::consensus {
struct EventRing;
struct alignas(16) EventSpan {
  auth::Request* at;   // the first event's slot (contiguous: a span never wraps)
  EventRing* ring;
  uint64_t start;      // absolute position of the first event
  uint32_t count, pad; // events the span holds (what was allocated or shared)
  __device__ __forceinline__ bool live() const;
  // The events, as the array they replace; nullptr once the ring has passed
  // them (a read of a passed span faults loudly, it never reads newer events).
  __device__ __forceinline__ operator auth::Request*() const { return live() ? at : nullptr; }
};
static_assert(sizeof(EventSpan) == 32, "the span is 32 bytes (16-byte copies)");
// A set of spans an owner holds: `n_live` of them (or `n_max` when null) at
// base + i * stride. The floor is the oldest start among them.
struct alignas(16) SpanSet { const uint8_t* base; const uint32_t* n_live; uint32_t stride, n_max; uint64_t pad; };
constexpr uint32_t RING_SETS = 24;
struct alignas(16) EventRing {
  uint64_t head, floor, size;
  auth::Request* slots;
  // Counters (diagnostic, tc_runtime_ring_counts): allocations refused, floor
  // recomputations, runs shared instead of copied, events written, the most
  // slots held at once (head - floor at a recomputation), runs copied in.
  uint64_t refused, recomputes, shared, written, held_max, copied;
  // clobbered (TC_STREAM_RING_CHECK): held spans an allocation wrote over (0
  // in every correct build: the floor forbids it).
  uint32_t loose, set_count, clobbered, pad;
  SpanSet sets[RING_SETS];
#if TC_S5C_LEAF_RING
  // S5c: each slot's record leaf (H(BODY_LEAF_DOMAIN || u32 length || body)),
  // tagged with its absolute position + 1 (0: none): computed once, when the
  // event is decoded from a fragment or first planned, and read by every later
  // plan of a node holding it (a peer's or the client's fetch). Hits / misses.
  uint8_t (*leaves)[32];
  uint64_t* leaf_tags;
  uint64_t leaf_hits, leaf_misses;
#endif
};
__device__ __forceinline__ bool EventSpan::live() const {
  return at && ring && ring->head - start <= ring->size;
}
// The owners of rings, by address: [lo, hi) holds spans allocated in `ring`.
// Index: a validator's identity, the client, the loose ring (spans outside any
// owner: a check job's decode; never held, so never refused).
constexpr uint32_t RING_OWNERS = 8, RING_LOOSE = RING_OWNERS - 1;
struct alignas(16) RingOwner { const uint8_t* lo; const uint8_t* hi; EventRing* ring; uint64_t pad; };
__device__ RingOwner tc_ring_owners[RING_OWNERS];
TC_FN void ring_init(EventRing& ring, auth::Request* slots, uint64_t size, bool loose = false) {
  ring.head = ring.floor = 0; ring.size = size; ring.slots = slots;
  ring.refused = ring.recomputes = ring.shared = ring.written = ring.held_max = ring.copied = 0;
  ring.loose = loose ? 1u : 0u; ring.set_count = 0; ring.clobbered = ring.pad = 0;
}
#if TC_S5C_LEAF_RING
TC_FN void ring_leaves(EventRing& ring, uint8_t (*leaves)[32], uint64_t* tags) {
  ring.leaves = leaves; ring.leaf_tags = tags; ring.leaf_hits = ring.leaf_misses = 0;
  for (uint64_t i = 0; i < ring.size; ++i) tags[i] = 0;
}
// The leaf of event i of `span`, if its ring holds it; else null.
TC_FN const uint8_t* leaf_get(const EventSpan& span, uint32_t i) {
  const EventRing* r = span.ring;
  if (!r || !r->leaves || !span.live()) return nullptr;
  const uint64_t at = span.start + i;
  return r->leaf_tags[at % r->size] == at + 1 ? r->leaves[at % r->size] : nullptr;
}
TC_FN void leaf_put(const EventSpan& span, uint32_t i, const uint8_t leaf[32]) {
  EventRing* r = span.ring;
  if (!r || !r->leaves || !span.live() || r->loose) return;
  const uint64_t at = span.start + i;
  for (uint32_t k = 0; k < 32; ++k) r->leaves[at % r->size][k] = leaf[k];
  r->leaf_tags[at % r->size] = at + 1;
}
#endif
TC_FN void ring_add_set(EventRing& ring, const void* first_span, uint32_t stride, uint32_t n_max, const uint32_t* n_live) {
  if (ring.set_count >= RING_SETS) return;
  ring.sets[ring.set_count++] = {reinterpret_cast<const uint8_t*>(first_span), n_live, stride, n_max, 0};
}
TC_FN void ring_register(uint32_t index, const void* lo, size_t bytes, EventRing* ring) {
  if (index >= RING_OWNERS) return;
  auto& o = tc_ring_owners[index];
  o.lo = reinterpret_cast<const uint8_t*>(lo); o.hi = o.lo + bytes; o.ring = ring; o.pad = 0;
}
TC_FN EventRing* ring_for(const void* p) {
  const auto* b = reinterpret_cast<const uint8_t*>(p);
  for (uint32_t i = 0; i < RING_OWNERS; ++i) {
    const auto& o = tc_ring_owners[i];
    if (i != RING_LOOSE && o.ring && b >= o.lo && b < o.hi) return o.ring;
  }
  return tc_ring_owners[RING_LOOSE].ring;
}
// The oldest slot a held span reads (head when none): every registered set,
// its live spans of this ring that the ring has not passed.
static __device__ __noinline__ uint64_t ring_floor(EventRing& ring) {
  uint64_t floor = ring.head;
  for (uint32_t s = 0; s < ring.set_count; ++s) {
    const auto& set = ring.sets[s];
    const uint32_t n = set.n_live ? (*set.n_live < set.n_max ? *set.n_live : set.n_max) : set.n_max;
    for (uint32_t i = 0; i < n; ++i) {
      const auto& span = *reinterpret_cast<const EventSpan*>(set.base + size_t(i) * set.stride);
      if (span.ring == &ring && span.count && span.live() && span.start < floor) floor = span.start;
    }
  }
  ++ring.recomputes;
  if (ring.head - floor > ring.held_max) ring.held_max = ring.head - floor;
  return floor;
}
#if TC_STREAM_RING_CHECK
// The invariant, checked at every allocation (test builds): writing absolute
// positions [at, at + count) overwrites what a span starting at s held iff they
// meet [s + size, s + count_s + size). Counts held spans so overwritten.
static __device__ __noinline__ void ring_check(EventRing& ring, uint64_t at, uint32_t count) {
  for (uint32_t k = 0; k < ring.set_count; ++k) {
    const auto& set = ring.sets[k];
    const uint32_t n = set.n_live ? (*set.n_live < set.n_max ? *set.n_live : set.n_max) : set.n_max;
    for (uint32_t i = 0; i < n; ++i) {
      const auto& span = *reinterpret_cast<const EventSpan*>(set.base + size_t(i) * set.stride);
      if (span.ring != &ring || !span.count || !span.live()) continue;
      const uint64_t lo = span.start + ring.size, hi = lo + span.count;
      if (at < hi && lo < at + count) ++ring.clobbered;
    }
  }
}
#endif
// A fresh span of `count` slots for the span at `s` (its owner's ring). False:
// refused (the ring is full of held events, or there is no ring); `s` is then
// empty (count 0).
static __device__ __noinline__ bool events_fresh(EventSpan& s, uint32_t count) {
  EventRing* ring = ring_for(&s);
  s.at = nullptr; s.ring = ring; s.start = 0; s.count = 0; s.pad = 0;
  if (!ring || count > ring->size) { if (ring) ++ring->refused; return false; }
  uint64_t at = ring->head; const uint64_t off = at % ring->size;
  if (off + count > ring->size) at += ring->size - off; // contiguous: start the next lap
#ifdef TC_BREAK_STREAM_RING_FLOOR
  if (false) { // broken build: the floor is ignored (held events are written over)
#else
  if (!ring->loose && at + count - ring->floor > ring->size) {
#endif
    ring->floor = ring_floor(*ring);
    if (at + count - ring->floor > ring->size) { ++ring->refused; return false; }
  }
#if TC_STREAM_RING_CHECK
  if (!ring->loose) ring_check(*ring, at, count);
#endif
  ring->head = at + count;
  s.at = ring->slots + at % ring->size; s.start = at; s.count = count;
  ring->written += count;
  return true;
}
// `count` events at `src` into the span at `dst`: shared when they are a run the
// ring holds (the ring of dst's owner), else copied into a fresh span. False:
// refused (dst empty).
static __device__ __noinline__ bool events_store(EventSpan& dst, const auth::Request* src, uint32_t count) {
  EventRing* ring = ring_for(&dst);
  if (ring && count && src >= ring->slots && src + count <= ring->slots + ring->size) {
    const uint64_t idx = uint64_t(src - ring->slots), h = ring->head;
    if (h && h - 1 >= idx) {
      // The position of that slot in the live lap: the last one below head.
      const uint64_t at = h - 1 - (h - 1 - idx) % ring->size;
      if (at + count <= h) {
        dst.at = const_cast<auth::Request*>(src); dst.ring = ring; dst.start = at; dst.count = count; dst.pad = 0;
        ++ring->shared; return true;
      }
    }
  }
  if (!events_fresh(dst, count)) return false;
  for (uint32_t i = 0; i < count; ++i) dst.at[i] = src[i];
  if (ring) ++ring->copied;
  return true;
}
// A command (or entry) whose events are all still in its ring: none, or a live span.
template<typename C> TC_FN bool span_held(const C& c) { return !c.count || c.events.live(); }
// A span shared: `dst` reads `src`'s events (no copy).
TC_FN void events_share(EventSpan& dst, const EventSpan& src) { dst = src; if (src.ring) ++src.ring->shared; }
} // namespace tc::consensus
#endif
