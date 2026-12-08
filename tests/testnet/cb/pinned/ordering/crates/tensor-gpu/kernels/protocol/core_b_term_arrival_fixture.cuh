// Arrival sequencing. Included by the stream fixture after
// its state, before the funded fixture. Everything here is inert until the driver calls
// tc_term_arrival_mode(1) (profile TC_TERM_ARRIVAL=1); without TC_CB_TERM_ARRIVAL only body_id()
// remains, and it returns the manifest root exactly as before.
#if TC_CB_TERM_ARRIVAL
#include "core_b_arrival_place.h"
#include "core_b_ingress_junk.h"
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
#include "core_b_mixed_lease_policy.h"
#endif
namespace arrival {
__device__ uint32_t enabled;
#if TC_CB_TERM_ARRIVAL_MIXED
__device__ uint32_t mixed_enabled;
__device__ RangeArray<uint32_t> byte_caps, payload_bytes;
#if TC_CB_TERM_MIXED_LEASE_CLOSE
__device__ uint64_t mixed_last_admitted;
// Bounded wait (tc_mixed_lease::wait_due; tc_term_arrival_close_wait sets it on the leader, 0 ns: off). open_range is
// k + 1 of the range open_since stamps: the placement owner's first readiness check that saw it hold a request.
// wait_close: the last ready answer was the wait's alone (close_ready would have waited); wait_closes counts them.
__device__ uint64_t close_wait_ns;
__device__ uint32_t close_wait_rows = 1, open_range;
__device__ uint64_t open_since;
__device__ bool wait_close;
__device__ unsigned long long wait_closes;
#if TC_CB_TERM_MIXED_RETAIN_HEAD
enum class HeadDisposition : uint32_t { consumed, retained };
__device__ bool retain_head;
__device__ uint32_t held_range;
__device__ uint64_t held_events, released_events, held_sequence;
TC_FN HeadDisposition head_disposition() {
  return held_range ? HeadDisposition::retained : HeadDisposition::consumed;
}
#endif
__device__ uint64_t mixed_drain_turns, mixed_drain_frames;
#endif
TC_FN bool mixed(uint32_t k) { return mixed_enabled && k && (RANGE_RING_ON || k < MAX_RANGES); }
#endif
// anchors[0, anchored) are known on this endpoint: the leader extends the chain at its own body
// verify, a follower when it takes a proposal on top of the anchor it holds. Written by one thread
// at a time (leader: verify rank 0; follower and observer: the owner), read by others after an
// acquire of this counter.
__device__ uint32_t anchored, window_anchored;
__device__ RangeArray<uint8_t[32]> slot_ids;
// Leader placement state, owned by whoever holds rx_lease (grid rank 0 or the scalar owner).
__device__ tc_arrival::Cursor cursor;
__device__ RangeArray<uint32_t> widths;
__device__ RangeArray<uint32_t> scalar_bytes;  // next byte offset in a range without the fixed layout
__device__ unsigned long long admitted, admitted_requests, refused_capacity, refused_layout, refused_requests;
__device__ unsigned long long extended, adopted, early_proposals, bad_ranges, root_mismatch, unknown_targets;
#if TC_CB_TERM_FUNDED_STREAM
// Test only (docs section 7): this follower flips one byte of range `forge_range`'s body in its own
// store once, after the body completed and before its root check, as if the leader had sent it a
// tampered copy. The correct build refuses it (root_mismatch) and fetches the body again.
__device__ uint32_t forge_range = RING_NONE(MAX_RANGES), forge_sent;
#endif

TC_FN uint32_t known_anchors() {
  const uint32_t n = atomicAdd(&anchored, 0u);
  __threadfence();
  return n;
}
// The contents of range k (its root and the anchor after it) are known here.
TC_FN bool known(uint32_t k) { return k + 2 <= known_anchors(); }

TC_FN void truncate_at(uint32_t k);  // stage B, below

// Leader: range k's root was just computed from the bytes the leader placed.
TC_FN bool extend(uint32_t k, const uint8_t* root) {
  if (known_anchors() != k + 1) return false;
  auto& r = live.ranges[k];
  if (r.term != 1 || r.begin != live.anchors[k].position) return false;
  copy32(r.parent, live.anchors[k].id);
  copy32(r.orders, root);
  if (!term_range_anchor(members.genesis, MARKET, live.anchors[k], r, live.anchors[k + 1])) return false;
  __threadfence();
  atomicExch(&anchored, k + 2);
  ++extended;
  truncate_at(k);
  return true;
}

// ---- Root at the leader's ingress (mode bit INGRESS_ROOT; docs section 10) -------------------------
// The order root is RFC 6962-shaped (bottom-up pairs, an odd last node promoted) over body_leaf of
// every record. An aligned complete block of 64 leaves is a subtree of that tree for any width, so
// the leader's ingress hashes each record's leaf when it copies it, reduces every completed 64-leaf
// tile, and at close reduces the last (possibly partial) tile and combines the tile roots: the
// close costs one tree over at most 128 nodes. The root is made from the arena bytes the leader
// holds and fans out; the leader's later verify recomputes it from its wire-slot copy and must
// find the same root (error 31 otherwise), as before.
constexpr uint32_t MODE_ARRIVAL = 1, MODE_INGRESS_ROOT = 2, MODE_CLOSE = 4;
constexpr uint32_t TILE = 64, OPEN = 8, TILES = batch::MAX / TILE;
__device__ uint32_t ingress_root;
__device__ uint8_t open_tiles[OPEN][TILES][32];
__device__ RangeArray<uint32_t> tiles_done, made;
__device__ uint32_t extend_lock;
__device__ RangeArray<uint8_t[32]> made_roots;
__device__ RangeArray<uint64_t> made_at;
__device__ unsigned long long ingress_roots, verify_roots;

// ---- Stage B: close at readiness (mode bit CLOSE; docs section 11) ---------------------------------
// caps[k]: range k's configured width (its arena slot's capacity); widths[k]: its width as known
// here (caps[k] until it closes short). end_position: the stream position that ends the run (set by
// the driver; 0: none). When the range ending there becomes known, live.count drops to cover exactly
// the ranges in use, so spare ranges configured for short closes are not waited for.
// OPEN_END: set, but no end yet; no position equals it.
// Edge admission (which needs a nonzero end when it is configured) starts a service term with it, and
// the term's one real end, a stream position, replaces it later (tc_term_arrival_end).
constexpr uint64_t OPEN_END = UINT64_MAX;
__device__ uint32_t close_mode;
__device__ RangeArray<uint32_t> caps;
__device__ uint64_t end_position;
__device__ unsigned long long closes, short_closes, close_attempts, stale_bodies, close_turns;
// Service mode, the leader's close: the driver
// asks (tc_term_arrival_close) and the placement owner takes the end at its own cursor (take_close), so the end is
// every request the leader placed, whoever sent it. refused_closed: requests that came after it (not placed).
__device__ uint32_t close_requested;
__device__ unsigned long long refused_closed;

// The width a slot id names (bytes 4..7).
TC_FN uint32_t id_width(const uint8_t* id) { return auth::read32(id + 4); }
TC_FN void set_width(uint32_t k, uint32_t w) {
  widths[k] = w;
  auth::write32(slot_ids[k] + 4, w);
}
// Range k now ends at `end` (short): every later range's preset positions move down with it, so
// positions stay monotone and position_index() still finds every known anchor.
// Ring: only the presets of the ranges whose slots are theirs exist (open_count()); a range taking a slot
// later takes its preset from the one before it (funded::ring_retire), under preset_lock as here.
__device__ uint32_t preset_lock;
TC_FN void shift_after(uint32_t k, uint64_t end) {
#if TC_CB_TERM_RANGE_RING
  if (RANGE_RING_ON) { while (atomicCAS(&preset_lock, 0u, 1u)) {} __threadfence(); }
#endif
  const uint32_t top = open_count();
  const uint64_t delta = live.ranges[k].end - end;
  live.ranges[k].end = end;
  if (delta) {
    for (uint32_t j = k + 1; j <= top; ++j) {
      live.anchors[j].position -= delta;
      if (j < top) { live.ranges[j].begin -= delta; live.ranges[j].end -= delta; }
    }
  }
#if TC_CB_TERM_RANGE_RING
  if (RANGE_RING_ON) { __threadfence(); atomicExch(&preset_lock, 0u); }
#endif
}
// Called after anchor k+1 became known here: the run ends at it.
TC_FN void truncate_at(uint32_t k) {
  if (close_mode && end_position && live.anchors[k + 1].position == end_position && k + 1 < live.count) {
    __threadfence();
    atomicExch(&live.count, k + 1);
  }
}

TC_FN void truncate_known() {
  const uint32_t n = known_anchors();
  // Ring: anchors from `retired` on are held, so the scan starts at the range ending there (a range that retired
  // already can end the run).
  const uint32_t from = range_ring::held_from();
  for (uint32_t k = from ? from - 1 : 0; k + 1 < n; ++k) truncate_at(k);
}
// The placement owner (holding rx_lease, so nothing is being placed): a requested close ends the term at the
// cursor. A range left open there closes at readiness at exactly this position (it is the terminal position),
// and nothing more is placed (placement_closed), so the end is a range boundary the followers adopt.
TC_FN void take_close() {
  if (!close_mode || (end_position && end_position != OPEN_END) || !atomicAdd(&close_requested, 0u)) return;
  end_position = cursor.position;
  __threadfence();
  truncate_known();
}
// Every position of the term is taken: a request arriving now is refused, not placed.
TC_FN bool placement_closed() { return end_position && cursor.position >= end_position; }

// Caller holds extend_lock. Extends the chain over every range whose ingress root is made.
TC_FN void advance_locked() {
  for (;;) {
    const uint32_t n = known_anchors();
    if (!n || n - 1 >= open_count() || !atomicAdd(&made[n - 1], 0u)) return;
    __threadfence();
    if (!extend(n - 1, made_roots[n - 1])) { live.error = 123; return; }
    ++ingress_roots;
  }
}
TC_FN void lock() { while (atomicCAS(&extend_lock, 0u, 1u)) {} __threadfence(); }
TC_FN void unlock() { __threadfence(); atomicExch(&extend_lock, 0u); }
// Any thread that may extend (ingress rank 0, the owner) tries; whoever holds the lock advances.
TC_FN void try_advance() {
  if (!ingress_root || atomicCAS(&extend_lock, 0u, 1u)) return;
  __threadfence();
  advance_locked();
  unlock();
}
// The leader's verify of range k computed `root`: extend with it when the ingress did not make k's
// root (a range closed outside the grid lease, or the switch is off). Returns false when the chain
// cannot reach k yet.
TC_FN bool extend_from_verify(uint32_t k, const uint8_t* root) {
  lock();
  advance_locked();
  bool ok = known_anchors() >= k + 2;
  if (!ok && known_anchors() == k + 1) {
    ok = extend(k, root);
    if (ok) ++verify_roots;
  }
  unlock();
  return ok;
}

// Follower or observer: take the range the leader signed for position k on top of the anchor held
// here. take_proposal already checked the leader's signature over `target` and that the one-range
// path from anchors[k] names it. Stage A: the width is the configured one. Stage B: any width from 1
// to the configured one; later ranges' preset positions move with it.
TC_FN bool adopt(uint32_t k, const TermRange& range, const TermAnchor& target) {
  if (known_anchors() != k + 1) return false;
  const auto& preset = live.ranges[k];
  const bool width_ok = close_mode ? range.end > range.begin && range.end - range.begin <= caps[k]
                                   : range.end == preset.end;
  if (range.term != 1 || range.begin != live.anchors[k].position || range.begin != preset.begin ||
      !width_ok || !equal(range.parent, live.anchors[k].id, 32) || target.position != range.end) return false;
  if (close_mode) {
    shift_after(k, range.end);
    set_width(k, uint32_t(range.end - range.begin));
  }
  if (target.position != live.anchors[k + 1].position) return false;
  live.ranges[k] = range;
  live.anchors[k + 1] = target;
  __threadfence();
  atomicExch(&anchored, k + 2);
  ++adopted;
  truncate_at(k);
  return true;
}
// slot id: k and the width (little endian), then the tail of SHA-256("TC/arrival-slot/v1" || genesis ||
// k). A short close changes the width, so a body laid out for another width is another body.
TC_FN void make_slot_id(uint32_t k) {
  const uint8_t domain[32] = "TC/arrival-slot/v1";
  uint8_t message[68];
  for (uint32_t i = 0; i < 32; ++i) { message[i] = domain[i]; message[32 + i] = members.genesis[i]; }
  auth::write32(message + 64, k);
  Sha256 hash;
  sha_init(&hash);
  sha_update(&hash, message, sizeof(message));
  sha_final(&hash, slot_ids[k]);
  auth::write32(slot_ids[k], k);
  auth::write32(slot_ids[k] + 4, widths[k]);
}
}  // namespace arrival
#endif

// A body's identity on the wire: with arrival sequencing its slot (the root is not known while the
// range fills); otherwise the range's manifest root, as before.
#if TC_CB_TERM_ARRIVAL
TC_FN const uint8_t* body_id(uint32_t k) {
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) return arrival::slot_ids[k];
#endif
  return live.ranges[k].orders;
}
#else
// Without the switch the trunk's expression itself, so the default image is the trunk's byte for byte.
#define body_id(k) live.ranges[k].orders
#endif

#if TC_CB_TERM_ARRIVAL
TC_FN bool window();
namespace arrival {
// The leader's vote window and every endpoint's frontier path cover only known anchors; rebuild it
// when more became known. Owner thread only.
TC_FN bool refresh_window() {
  const uint32_t n = known_anchors();
  if (n == window_anchored) return true;
  window_anchored = n;
  return window();
}
}  // namespace arrival

extern "C" __global__ void tc_term_arrival_mode(uint32_t on, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
  // on: MODE_ARRIVAL, optionally with MODE_INGRESS_ROOT (and MODE_CLOSE, stage B).
#if TC_CB_TERM_ARRIVAL_MIXED
  const bool mixed = (on & 8u) != 0;
  on &= ~8u;
  if (mixed && on != 7u) return;
#endif
  if (on > (arrival::MODE_ARRIVAL | arrival::MODE_INGRESS_ROOT | arrival::MODE_CLOSE) ||
      (on && !(on & arrival::MODE_ARRIVAL)) || !live.count || live.published || live.seen || live.verified_commit)
    return;
  // Closing early needs the ingress root (the close's root is the tiles' combine).
  if ((on & arrival::MODE_CLOSE) && !(on & arrival::MODE_INGRESS_ROOT)) return;
  arrival::ingress_root = (on & arrival::MODE_INGRESS_ROOT) != 0;
  arrival::close_mode = (on & arrival::MODE_CLOSE) != 0;
#if TC_CB_TERM_ARRIVAL_MIXED
  arrival::mixed_enabled = mixed;
#endif
  if (on) {
    // Keep positions; forget every precomputed root, parent and anchor id after the base.
    // Ring: the R configured slots; a range taking a slot later is laid out the same way when it does.
    for (uint32_t k = 0; k < range_ring::configured(live.count); ++k) {
      auto& r = live.ranges[k];
      for (uint32_t i = 0; i < 32; ++i) { r.parent[i] = 0; r.orders[i] = 0; live.anchors[k + 1].id[i] = 0; }
      arrival::caps[k] = arrival::widths[k] = uint32_t(r.end - r.begin);
      arrival::make_slot_id(k);
    }
    arrival::cursor = {0, 0, live.anchors[0].position};
    arrival::anchored = 1;
    arrival::window_anchored = 0;
    arrival::enabled = 1;
    if (!arrival::refresh_window()) return;
  }
  out[0] = 0;
  out[1] = arrival::enabled;
}

#if TC_CB_TERM_FUNDED_STREAM
extern "C" __global__ void tc_term_arrival_forge(uint32_t range) {
  if (blockIdx.x || threadIdx.x) return;
  if (!live.who || live.who >= N || !arrival::enabled || range >= live.count || live.seen || RANGE_RING_ON) {
    live.error = 121;
    return;
  }
  arrival::forge_range = range;
}
#endif

extern "C" __global__ void tc_term_arrival_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = arrival::enabled;
  out[1] = arrival::anchored;
  out[2] = arrival::cursor.position;
  out[3] = arrival::admitted;
  out[4] = arrival::admitted_requests;
  out[5] = arrival::refused_capacity;
  out[6] = arrival::refused_layout;
  out[7] = arrival::refused_requests;
  out[8] = arrival::extended;
  out[9] = arrival::adopted;
  out[10] = arrival::early_proposals;
  out[11] = arrival::bad_ranges;
  out[12] = arrival::root_mismatch;
  out[13] = arrival::unknown_targets;
#if TC_CB_TERM_FUNDED_STREAM
  out[14] = arrival::forge_sent;
#else
  out[14] = 0;
#endif
  out[15] = arrival::ingress_root;
  out[16] = arrival::ingress_roots;
  out[17] = arrival::verify_roots;
  out[18] = arrival::close_mode;
  out[19] = arrival::closes;
  out[20] = arrival::short_closes;
  out[21] = arrival::close_attempts;
  out[22] = arrival::stale_bodies;
  out[23] = arrival::close_turns;
  out[24] = live.count;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  out[25] = arrival::mixed_drain_turns;
  out[26] = arrival::mixed_drain_frames;
#endif
  out[27] = arrival::end_position;
  out[28] = arrival::refused_closed;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  out[29] = arrival::wait_closes;
  out[30] = arrival::close_wait_ns;
  out[31] = arrival::close_wait_rows;
#endif
}

// The bounded wait of the mixed close: the
// leader's open range closes once its first request has waited wait_ns and it holds at least rows requests, whether
// or not datagrams are queued (always with an empty flight window). wait_ns 0 turns it off. Leader-local: a follower
// adopts any width 1..cap, as it does for every short close. Before the stream starts (nothing published).
// out[0]: 0 when taken; 1 refused (rows 0 or above 8,192, or the stream has started); 2 not needed (a build without the
// mixed lease close, whose close never waits on the queue).
extern "C" __global__ void tc_term_arrival_close_wait(uint64_t wait_ns, uint32_t rows, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  out[0] = 1;
  if (!rows || rows > batch::MAX || live.published || live.verified_commit) return;
  arrival::close_wait_ns = wait_ns;
  arrival::close_wait_rows = rows;
  out[0] = 0;
#else
  out[0] = 2;
#endif
}

// Stage B: the stream position where the run ends (the driver's expected request count).
// Set once; an open end (OPEN_END) is replaced once by the real end.
extern "C" __global__ void tc_term_arrival_end(uint64_t position) {
  if (blockIdx.x || threadIdx.x || !position ||
      (arrival::end_position && arrival::end_position != arrival::OPEN_END)) return;
  arrival::end_position = position;
  // Service mode sets the end while the term runs, after the range
  // ending there may already be known: cut at it now. A range that becomes known later is cut by its
  // extend (truncate_at reads end_position after this fence).
  __threadfence();
  arrival::truncate_known();
}

// Service mode: end the term where the leader is (the term's end is the
// leader's). Leader only. The first call asks; the placement owner takes the end at its cursor on its next turn.
// out[0]: the end position once taken (0: not yet); out[1]: the ranges in use, once the range ending there is
// known (0: not yet); out[2]: 1 when the request was taken (0: not the leader, or not in close mode). The driver
// hands out[0] to the followers, which cut their ranges there with tc_term_arrival_end.
extern "C" __global__ void tc_term_arrival_close(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = out[1] = out[2] = 0;
  if (live.who || !arrival::enabled || !arrival::close_mode) return;
  out[2] = 1;
  atomicExch(&arrival::close_requested, 1u);
  __threadfence();
  const uint64_t end = *reinterpret_cast<volatile uint64_t*>(&arrival::end_position);
  if (!end || end == arrival::OPEN_END) return;  // not taken yet (an open end is no end)
  out[0] = end;
  const uint32_t n = arrival::known_anchors();
  // Ring: only the anchors from `retired` on are held (a slot below reads a later anchor), so the scan starts there.
  const uint32_t from = range_ring::held_from();
  for (uint32_t k = from > 1 ? from : 1; k < n; ++k)
    if (live.anchors[k].position == end) { out[1] = k; break; }
}

#if TC_CB_EDGE_SIGNATURE
// Finite load-generator stop condition. Each follower requires its own known
// anchor before trimming spare ranges. The published stop marker has no vote.
extern "C" __global__ void tc_term_edge_finish(uint32_t ranges, uint64_t end, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  *out = 0;
  if (!ranges || !end || ranges > live.count || !arrival::close_mode) return;
  if (arrival::known_anchors() != ranges + 1 || live.anchors[ranges].position != end) return;
  atomicMin(&live.count, ranges);
  *out = 1;
}
#endif

// Per range: the card time the leader's ingress made the root (0: made by the verify).
extern "C" __global__ void tc_term_arrival_made_at(uint64_t* out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, k = range_ring::export_base(live.count) + i;
  if (i < range_ring::export_rows(live.count)) out[i] = range_ring::held(k) ? arrival::made_at[k] : 0;
}

// The agreed ranges as this endpoint holds them: per range begin, end and the order root.
extern "C" __global__ void tc_term_arrival_ranges(uint8_t* out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, k = range_ring::export_base(live.count) + i;
  if (i >= range_ring::export_rows(live.count)) return;
  auto* row = out + 48 * i;  // ring: the last ranges (export_base); a range no longer held reads as zero
  const bool held = range_ring::held(k);
  const uint32_t have = held ? arrival::anchored : 0;
  auth::write64(row, held ? live.ranges[k].begin : 0);
  auth::write64(row + 8, held ? live.ranges[k].end : 0);
  for (uint32_t b = 0; b < 32; ++b) row[16 + b] = k + 2 <= have ? live.ranges[k].orders[b] : 0;
}
#endif
