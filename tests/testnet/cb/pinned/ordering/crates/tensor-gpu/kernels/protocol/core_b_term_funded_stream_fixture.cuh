// The funded stream uses the existing batch and batch-want wire encodings on
// the native bridge's second UDP lane. The first lane remains available for
// proposals, votes, and proofs. Only the GPU issuing the load has source bytes.
#include "core_b_body_want_policy.h"
namespace funded {
constexpr uint64_t RETRY_NS = 200000000;
// Follower: when this endpoint took range k's proposal (prompt_body_wants, core_b_body_want_policy.h).
__device__ RangeArray<uint64_t> held_at;
constexpr uint32_t RX_BUDGET = batch::MAX <= 2048 ? 512 : 1024;
struct State {
  // Per-range members are RangeArrays (core_b_term_range_ring.cuh): range k's element lives in slot(k).
  uint32_t configured, count;
  RangeArray<uint32_t> counts, sizes, offsets;
  RangeArray<uint32_t[N]> send_next;
  uint32_t next_archive, verified, bad_ack, root_rejected, wants;
  RangeArray<uint32_t> slot;
  uint32_t verifying, verifying_range, ack_bad;
  RangeArray<uint64_t> generation, verified_at, durable_at, signed_prepare_at;
  RangeArray<uint64_t> first_sent, last_sent, request_at;
  uint64_t taken, frames;
  RangeArray<uint32_t> first_send_mask;
  uint32_t receive_hint, coalesced_rx, first_unsent;
  RangeArray<uint32_t> archive_posted;
  uint32_t parallel_archive, local_delivery, local_next;
  uint32_t reserve_gap, gap_floor, selective_repair, observed_range, observed_count;
  struct Repair { uint32_t range, word; uint64_t missing; } repair[N];
  RangeArray<uint64_t> repair_observed, repair_requested, repair_accepted, repair_sent;
  uint32_t prompt_repair, warp_after_hole;
  RangeArray<uint8_t> gap_deferred;
  uint64_t deferred_frames, prompt_wants, selective_wants, repair_frames;
  uint32_t early_want_mode, first_want_end, second_eligible_end;
  uint64_t early_wants, second_wants, first_early_at;
  RangeArray<uint64_t> initial_fanout_done, received_at;
  const uint8_t* source;
  uint32_t source_slots, source_stride;
#if TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_MAILBOX_BODY_GROUPS
  uint8_t* execution_groups;
  RangeArray<uint64_t> execution_group_generation;
#endif
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  RangeArray<uint32_t> execution_offsets;
  uint32_t execution_max_size;
  uint64_t execution_bytes;
  uint8_t* execution_archive;
  uint32_t spill_slots, spill_stride, spill_retired_item, spill_retired_ranges, spill_produced;
#if TC_CB_TERM_LIVE_MAILBOX
  tc::consensus::coreb::live_mailbox::Queue* spill_queue;
#endif
  TC_FN uint8_t* execution_slot(uint32_t k) const {
    if (!execution_archive) return nullptr;
    if (spill_slots) return execution_archive + uint64_t(k % spill_slots) * spill_stride;
    return execution_archive + execution_offsets[k];
  }
#endif
};
__device__ State state;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
TC_FN void refresh_spill_retired() {
#if TC_CB_TERM_LIVE_MAILBOX
  auto* q = state.spill_queue;
  if (!q || !state.spill_slots) return;
  while (state.spill_retired_item < state.spill_produced) {
    auto& item = q->items[state.spill_retired_item % tc::consensus::coreb::live_mailbox::SLOTS];
    if (atomicAdd(&item.phase, 0u) != tc::consensus::coreb::live_mailbox::APPLIED) break;
    __threadfence();
    state.spill_retired_ranges += item.range_count;
    ++state.spill_retired_item;
  }
#endif
}
TC_FN bool spill_room(uint32_t k) {
  if (!state.spill_slots) return true;
  if (k < state.spill_retired_ranges + state.spill_slots) return true;
  refresh_spill_retired();
  return k < state.spill_retired_ranges + state.spill_slots;
}
#endif
TC_FN bool source_room(uint32_t k);
// A fixed-term range index identifies one immutable source generation for this whole run.
__device__ bool detached_bulk;
__device__ TxEndpoint bulk_endpoint;
__device__ unsigned long long owner_limits;
__device__ uint32_t snapshot_cap, snapshot_published;
#if TC_CB_TERM_MIXED_BULK_LEASE
#include "core_b_mixed_bulk_lease.h"
// Sole writer is the detached bulk stream. All cursors below this high-water
// mark have belonged to a prior immutable source lease, whether or not sent.
__device__ uint32_t mixed_bulk_high;
__device__ uint64_t mixed_stale_rewinds;
#endif
__device__ bool window_credit;
__device__ uint32_t window_mask;
__device__ uint64_t credit_rx_by_peer[N];
__device__ uint32_t granted_right[N], lease_right[N], first_peer[N], advertised_right;
__device__ uint64_t advertised_at, credit_packets, credit_rx, credit_blocked[N];
// Prevention. credit_capacity: on a follower, the datagrams
// its body-lane sockets hold (measured by its bridge); its credit then names only the ranges that
// fit in them, counted from its lowest range not yet complete. On the leader, 1 = capacity-sized
// credit is accepted (rights below the 16-slot store window) and the first grant is one range.
__device__ uint64_t credit_capacity;
__device__ uint32_t capacity_base, capacity_pairs;
// Body stripes: a follower's body lane may read several sockets, each on its own port. The leader
// sends each follower's body datagrams round robin over those ports in runs of STRIPE_RUN, in send
// order, so each socket takes an even share (the bridge's capacity accounts for one run of slack).
constexpr uint32_t STRIPES_MAX = 64, STRIPE_RUN = 16;
__device__ uint16_t stripe_ports[N][STRIPES_MAX];  // network order
__device__ uint32_t stripe_count[N];
__device__ uint64_t stripe_sent[N];
TC_FN uint16_t body_port(uint32_t to, uint16_t ordinary, uint64_t ordinal) {
  const uint32_t s = stripe_count[to];
  return s > 1 ? stripe_ports[to][(ordinal / STRIPE_RUN) % s] : ordinary;
}
extern "C" __global__ void tc_term_body_stripes(uint32_t peer, uint32_t count, const uint16_t* ports) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !peer || peer >= N || !count || count > STRIPES_MAX || live.published) { live.error = 110; return; }
  for (uint32_t i = 0; i < count; ++i) stripe_ports[peer][i] = ports[i];
  stripe_count[peer] = count;
}

extern "C" __global__ void tc_term_window_credit_select(uint32_t mask) {
  if (blockIdx.x || threadIdx.x || live.who>=N) return;
  if ((mask & ~((1u<<N)-2u)) || !state.configured || state.taken || live.published ||
      (live.who ? !state.reserve_gap : !detached_bulk)) { live.error=108; return; }
  window_mask=mask;
  window_credit=live.who ? bool(mask&(1u<<live.who)) : mask!=0;
  // The fixture initially reserves the first slot window on every follower.
  for (unsigned peer=1;peer<N;++peer)
    granted_right[peer]=(mask & (1u<<peer)) ? min(uint32_t(batch::WIRE_SLOTS_),state.count) : state.count;
}
// pairs = 1: the packed fan-out is on, and a range costs one datagram per pair of fragments.
extern "C" __global__ void tc_term_window_capacity(uint64_t datagrams, uint32_t pairs) {
  if (blockIdx.x || threadIdx.x || live.who>=N) return;
  if (!window_credit || !datagrams || pairs>1 || live.published || state.taken) { live.error=109; return; }
  credit_capacity=datagrams;
  capacity_pairs=pairs;
  if (!live.who)
    for (unsigned peer=1;peer<N;++peer) if (window_mask & (1u<<peer)) granted_right[peer]=min(1u,state.count);
}
// Follower: one past the ranges whose datagrams fit in its sockets, counted from the lowest range
// not yet complete here. Ranges below that base are complete: every one of their datagrams left
// the sockets. So what the leader may still have in flight to this follower is at most the
// fragments of [base, right), which is within the capacity except when one range alone is larger
// (then exactly one range is granted, so the stream can still move).
#if TC_CB_TERM_EXTERNAL_API
namespace body_pack { TC_FN bool fixed(uint32_t k); }
#endif
TC_FN uint32_t capacity_right() {
  uint32_t k = max(capacity_base, state.gap_floor);
  while (k < state.count && state.verified_at[k]) ++k;
  capacity_base = k;
  uint32_t right = k;
  for (uint64_t room = credit_capacity; right < state.count; ++right) {
    const uint32_t fragments = transport::count(state.sizes[right]);
#if TC_CB_TERM_EXTERNAL_API
    const bool pairs = capacity_pairs && body_pack::fixed(right);
#else
    const bool pairs = false;
#endif
    const uint64_t cost = pairs ? (fragments + 1) / 2 : fragments;
    if (right > k && cost > room) break;
    room = cost > room ? 0 : room - cost;
  }
  return right;
}
extern "C" __global__ void tc_term_window_credit_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[12]=window_mask;
  for (unsigned peer=0;peer<N;++peer) out[13+peer]=credit_rx_by_peer[peer];
  out[0]=window_credit;out[1]=credit_packets;out[2]=credit_rx;out[3]=advertised_right;
  for (unsigned peer=0;peer<N;++peer) {out[4+peer]=granted_right[peer];out[4+N+peer]=credit_blocked[peer];}
}
enum BulkPhase : uint32_t { BULK_ACTIVE, BULK_DONE, BULK_REQUESTED };
__device__ RangeArray<uint32_t[N]> bulk_phase;
__device__ uint32_t source_claimed;  // highest range k+1 whose circular source slot has been claimed
TC_FN bool source_holds(uint32_t k) {
  if (!state.source_slots) return true;
  return atomicAdd(&source_claimed, 0u) <= uint64_t(k) + state.source_slots;
}
TC_FN bool word_repair_busy(uint32_t peer, uint32_t old);
TC_FN bool source_slot_busy(uint32_t old) {
#if TC_CB_TERM_RANGE_RING
  // Ring: a retired range was released and sent to every follower; its slot may be another range's now.
  if (RANGE_RING_ON && old < range_ring::load(range_ring::retired)) return false;
#endif
  if (atomicAdd(&live.released, 0u) <= old || atomicAdd(&state.next_archive, 0u) <= old) return true;
  for (uint32_t peer = 1; peer < N; ++peer) {
    if (detached_bulk) {
      if (atomicAdd(&bulk_phase[old][peer], 0u) != uint32_t(BULK_DONE)) return true;
    } else if (!state.local_delivery || peer) {
      if (*reinterpret_cast<const volatile uint32_t*>(&state.send_next[old][peer]) <
          transport::count(state.sizes[old])) return true;
    }
    const auto& r = state.repair[peer];
    if (*reinterpret_cast<const volatile uint64_t*>(&r.missing) &&
        *reinterpret_cast<const volatile uint32_t*>(&r.range) == old) return true;
    if (word_repair_busy(peer, old)) return true;
  }
  return false;
}
TC_FN bool open_clients_room(uint32_t k);
TC_FN bool placement_bounded() {
  if (RANGE_RING_ON || state.source_slots) return true;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  if (state.spill_slots) return true;
#endif
#if TC_CB_TERM_EXTERNAL_API && TC_OPEN_CLIENTS
  return true;
#else
  return false;
#endif
}
TC_FN bool source_room(uint32_t k) {
#if TC_CB_TERM_RANGE_RING
  // Ring: the leader places into a range only while its slot is its own (the same backpressure as the
  // source ring's: every placement path asks here).
  if (RANGE_RING_ON && !range_ring::writable(k)) { ++range_ring::full_turns; return false; }
#endif
  if (state.source_slots && k >= state.source_slots && source_slot_busy(k - state.source_slots)) return false;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  if (!spill_room(k)) return false;
#endif
  if (!open_clients_room(k)) return false;
  return true;
}
TC_FN bool source_claim(uint32_t k) {
  if (!source_room(k)) return false;
  if (state.source_slots && k >= state.source_slots && atomicAdd(&source_claimed, 0u) <= k) {
    // Publish the claim before re-checking readers so a concurrent WANT either sees the claim
    // and backs out or makes its bulk/repair state visible here (Dekker pair with receive_frame).
    atomicMax(&source_claimed, k + 1);
    __threadfence();
    if (source_slot_busy(k - state.source_slots)) return false;
  }
  return true;
}
__device__ uint32_t rewind_floor=RING_NONE(MAX_RANGES);
__device__ uint64_t bulk_leases, bulk_rewinds;
#if TC_CB_100K_SCALE && defined(TC_TRAFFIC_ROOTS)
// Shared external Genesis<100k> allocated once per GPU and bound into both ordering and sink.
__device__ auth::Genesis<tc::runtime::ROOTS>* roots_ptr;
TC_FN auth::Genesis<tc::runtime::ROOTS>& roots_ref() { return *roots_ptr; }
extern "C" __global__ void tc_term_funded_bind_genesis(void* ptr, uint64_t bytes, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  const uint64_t need = sizeof(auth::Genesis<tc::runtime::ROOTS>);
  if (!ptr) { out[0] = need; return; }
  out[0] = 0;
  if (hosted_mask || roots_ptr || bytes != need || (reinterpret_cast<uint64_t>(ptr) & 15)) return;
  roots_ptr = static_cast<auth::Genesis<tc::runtime::ROOTS>*>(ptr);
  out[0] = 1;
}
#elif defined(TC_TRAFFIC_ROOTS)
__device__ auth::Genesis<tc::runtime::ROOTS> roots;  // traffic switch (runtime/genesis.cuh)
TC_FN auth::Genesis<tc::runtime::ROOTS>& roots_ref() { return roots; }
#else
__device__ auth::Genesis<2> roots;
TC_FN auth::Genesis<2>& roots_ref() { return roots; }
#endif
// The chain this term's requests sign (auth_wire.cuh signing_chain):
// a term that opens on a carried state names its chain's first genesis id, before any request arrives (the
// leader's edge admission checks the header's genesis field against it). Zero: the term's own genesis id.
extern "C" __global__ void tc_term_set_chain(const uint8_t* chain, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!state.configured) auth::chain_name(chain);
  if (out) out[0] = auth::chain_named;
}
extern "C" __global__ void tc_term_set_market(uint32_t market_id, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!hosted_mask && !state.configured) MARKET = market_id;
  if (out) out[0] = MARKET;
}
__device__ HotScratch hot;
__device__ HotGrant grant;
__device__ batch::FrameLookup lookup;
__device__ uint32_t warp_body_receive, trace_body_receive;
__device__ uint64_t body_rx_fast, body_rx_turns, body_rx_capped, body_rx_visible;
__device__ uint64_t body_rx_service, body_rx_peak_service;
// Diagnostics (counters only, nothing on the card reads them).
// Per receive turn of the body lane: its duration, the records that took the scalar path and their
// time, the slowest single scalar record, and the longest gap between turn starts (an owner that
// did not run). rxd_peak[] is the slowest turn: [0] start (card clock), [1] duration, [2] visible,
// [3] consumed, [4] scalar records, [5] scalar ns, [6] fast records, [7] slowest scalar record ns,
// [8] its kind (1 packed, 2 raw body, 3 want or credit, 4 other; +8 when the range hint missed),
// [9] its range.
__device__ uint64_t rxd_turn_hist[16], rxd_peak[10], rxd_gap_max, rxd_gap_at, rxd_last_start;
__device__ uint64_t rxd_scalar_ns, rxd_scalar_count, rxd_scalar_max, rxd_scalar_kind, rxd_scalar_range;
__device__ uint64_t rxd_turn_scalar, rxd_turn_scalar_ns, rxd_turn_slowest, rxd_turn_slowest_kind, rxd_turn_slowest_range;
__device__ uint32_t body_rx_scalar_limit;
__device__ uint64_t body_rx_scalar_slices;
__device__ uint32_t rxd_kind, rxd_range;  // set by receive_frame for the record it just handled
TC_FN uint32_t log2_bucket(uint64_t ns) {
  uint64_t us = ns / 1000; uint32_t b = 0;
  while (us && b < 15) { us >>= 1; ++b; }
  return b;
}

#include "core_b_term_funded_gap.cuh"
#if TC_CB_TERM_EXTERNAL_API
#include "../../../../tests/core_b_external_api_source.cuh"
#include "core_b_term_funded_pack_fixture.cuh"
#include "core_b_term_funded_archive_projection.cuh"
#if TC_CB_TERM_TAP1_RX
#include "core_b_term_tap1_rx_fixture.cuh"
#endif
#endif
TC_FN bool open_clients_room(uint32_t k) {
#if TC_CB_TERM_EXTERNAL_API && TC_OPEN_CLIENTS
  // open_clients::to[k % SLOTS] (128 slots) holds each placed request's return address until its
  // committed replies leave the outbox; overwriting it early triggers live.error = 140.
  if (k < api_source::open_clients::SLOTS) return true;
  const uint32_t old = k - api_source::open_clients::SLOTS;
  if (atomicAdd(&live.released, 0u) <= old) return false;
  if (api_source::outbox && atomicAdd(&api_source::outbox->released, 0u) <= old) return false;
#else
  (void)k;
#endif
  return true;
}

extern "C" __global__ void tc_term_funded_reserve_gap() {
  if (blockIdx.x || threadIdx.x) return;
  if (!state.configured || state.verified || state.taken || state.local_delivery) { live.error=60; return; }
  state.reserve_gap=1;
}

extern "C" __global__ void tc_term_funded_selective_repair() {
  if (!blockIdx.x && !threadIdx.x && live.who<N && state.configured && !state.taken)
    state.selective_repair=1;
}

extern "C" __global__ void tc_term_funded_repair_options(uint32_t prompt, uint32_t warp) {
  if (!blockIdx.x && !threadIdx.x && state.selective_repair) {
    state.prompt_repair=prompt; state.warp_after_hole=warp;
  }
}

extern "C" __global__ void tc_term_funded_repair_stamps(uint64_t* out) {
  // Ring: n = the exported rows (range_ring::export_base); a range no longer held reads as zero.
  const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x, n=range_ring::export_rows(live.count), k=range_ring::export_base(live.count)+i;
  if (i>=n) return;
  const bool held=range_ring::held(k);
  out[i]=held?state.repair_observed[k]:0; out[n+i]=held?state.repair_requested[k]:0;
  out[2*n+i]=held?state.repair_accepted[k]:0; out[3*n+i]=held?state.repair_sent[k]:0;
}

extern "C" __global__ void tc_term_funded_repair_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=state.selective_repair; out[1]=state.selective_wants;
  out[2]=state.wants-state.selective_wants; out[3]=state.repair_frames;
}

extern "C" __global__ void tc_term_funded_gap_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=state.reserve_gap; out[1]=state.gap_floor; out[2]=state.deferred_frames; out[3]=state.prompt_wants;
}

TC_FN void progress() {
  const uint32_t available = live.who == CLIENT ? range_ring::limit(live.count) : state.next_archive;
  while (live.seen < available && live.got[live.seen]) ++live.seen;
}
#if TC_CB_TERM_ARRIVAL
// Stage B: this endpoint's layout of range k becomes width w (fixed TRADE records: the size follows).
TC_FN void arrival_layout(uint32_t k, uint32_t w) {
  arrival::set_width(k, w);
  if (state.sizes[k] == batch::BODY_HEAD + (8 + api_source::STRIDE) * state.counts[k])
    state.sizes[k] = batch::BODY_HEAD + (8 + api_source::STRIDE) * w;
  __threadfence();
  state.counts[k] = w;
}
#endif
#if TC_CB_TERM_ARRIVAL
// Stage B, follower or observer, owner thread: the proposal fixed range k's width. Lay the range out
// for it and drop any body filed under another width of k (early fanout before a short close, or a
// width learned from a fragment that the proposal does not confirm).
TC_FN void arrival_adopted(uint32_t k) {
  const uint32_t w = arrival::widths[k];
  if (state.counts[k] != w) arrival_layout(k, w);
  // The keyless observer tracks the same width without owning a body store.
  if (live.who >= N) return;
  for (uint32_t s = 0; s < batch::WIRE_SLOTS_; ++s) {
    auto& entry = batch::tc_wire[live.who][s];
    if (entry.state == batch::W_FREE || entry.pins || entry.source || auth::read32(entry.id) != k ||
        !equal(entry.id + 8, arrival::slot_ids[k] + 8, 24) || arrival::id_width(entry.id) == w) continue;
    entry.state = batch::W_FREE;
    ++arrival::stale_bodies;
  }
}
#endif
TC_FN uint32_t find_root(const uint8_t* root) {
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) {  // a slot id carries its range and width in its first two words
    const uint32_t k = auth::read32(root);
    // Ring: a range whose slot is not (or no longer) its own names no body here.
    if (k >= open_count() || !range_ring::writable(k) || !equal(arrival::slot_ids[k] + 8, root + 8, 24)) {
      return RING_NONE(MAX_RANGES);
    }
    const uint32_t w = arrival::id_width(root);
    if (w == arrival::widths[k]) return k;
    // Stage B, follower: a body of an early-closed range can arrive before its proposal. The first
    // short width seen for a range not known yet sets the layout its fragments are filed under; the
    // proposal decides (adoption resets it and drops bodies of any other width). Liveness only: a
    // wrong width here is a body that never matches the proposal's root.
    if (arrival::close_mode && live.who && !arrival::known(k) && w && w < arrival::caps[k] &&
        arrival::widths[k] == arrival::caps[k]) {
      arrival_layout(k, w);
      return k;
    }
    return RING_NONE(MAX_RANGES);
  }
#endif
  for (uint32_t k = 0; k < open_count(); ++k)
    if (equal(body_id(k), root, 32)) return k;
  return RING_NONE(MAX_RANGES);
}
#if TC_CB_TERM_FRAG_TRACE
// Fragment trace (frag_trace.cuh): what this follower asked the leader for, range by range. Range k's
// counters live in its ring slot; frag_want_range says which range they count (reset on reuse).
__device__ RangeArray<uint32_t> frag_want_range, frag_full_wants, frag_mask_wants, frag_mask_fragments,
    frag_extent_wants, frag_extent_fragments;
__device__ RangeArray<uint64_t> frag_first_want, frag_last_want;
TC_FN void frag_trace_want(const uint8_t* bytes, uint32_t size, const uint8_t* root) {
  if (!frag_trace::on || !live.who || live.who>=N) return;
  const uint32_t kind=size==1 && !bytes[0] ? 0u : size>=8 ? auth::read32(bytes) : 99u;
  if (kind==2 || kind==99) return;  // the window credit, or nothing this trace names
  const uint32_t k=auth::read32(root);
  const bool counted=k<open_count() && equal(body_id(k),root,32);
  if (counted) {
    if (frag_want_range[k]!=k+1) {
      frag_want_range[k]=k+1; frag_full_wants[k]=frag_mask_wants[k]=frag_mask_fragments[k]=0;
      frag_extent_wants[k]=frag_extent_fragments[k]=0; frag_first_want[k]=0;
    }
    const uint64_t at=now_ns();
    if (!frag_first_want[k]) frag_first_want[k]=at;
    frag_last_want[k]=at;
  }
  uint32_t fragments=0;
  if (kind==0) {
    if (counted) ++frag_full_wants[k];
    if (frag_trace::on) frag_trace::put_key(frag_trace::key(root),0xffffu,live.who,0,frag_trace::WANT_FULL);
    return;
  }
  if (kind==1 && size>=16) {
    const uint64_t mask=auth::read32(bytes+8)|(uint64_t(auth::read32(bytes+12))<<32);
    fragments=__popcll(mask);
    FRAG_TRACE_MASK(root,auth::read32(bytes+4),mask,live.who,0,frag_trace::WANT_MASK);
  } else if (kind==4 && size>=16) {
    const uint32_t first=auth::read32(bytes+4);
    for (uint32_t j=0;8+8*j+8<=size;++j) {
      const uint64_t mask=auth::read32(bytes+8+8*j)|(uint64_t(auth::read32(bytes+12+8*j))<<32);
      fragments+=__popcll(mask);
      FRAG_TRACE_MASK(root,first+j,mask,live.who,0,frag_trace::WANT_MASK);
    }
  } else if (kind==6 && size>=20) {
    const uint64_t mask=auth::read32(bytes+12)|(uint64_t(auth::read32(bytes+16))<<32);
    if (counted) { ++frag_extent_wants[k]; frag_extent_fragments[k]+=__popcll(mask); }
    FRAG_TRACE_MASK(root,auth::read32(bytes+8),mask,live.who,0,frag_trace::WANT_EXTENT);
    return;
  } else return;
  if (counted) { ++frag_mask_wants[k]; frag_mask_fragments[k]+=fragments; }
}
#endif
TC_FN bool emit(uint32_t to, const uint8_t* bytes, uint32_t size, const uint8_t* root, uint32_t fragment, bool want) {
  auto& e = endpoints[live.who]; const auto& peer = e.wire.peers[to];
  uint32_t length = 0;
  if (!(peer.flags & TC_WIRE_PEER_PRESENT) ||
      !transport::encode(e.frame, bytes, size, root, fragment, live.who + 1, to + 1, length)) return false;
  const uint8_t bd[16] = "TC/batch/v1", wd[16] = "TC/bwant/v1";
  for (uint32_t i = 0; i < 16; ++i) e.frame.bytes[42+i] = want ? wd[i] : bd[i];
#if TC_CB_TERM_FRAG_TRACE
  const bool sent=bridge::put(e.wire,e.produced,e.tail_seen,e.frame,length,1,peer.addr,peer.port[1]);
  if (sent && want && !to) frag_trace_want(bytes,size,root);
  return sent;
#else
  return bridge::put(e.wire,e.produced,e.tail_seen,e.frame,length,1,peer.addr,peer.port[1]);
#endif
}
TC_FN void stamp_bulk_send(uint32_t range, uint32_t finished_peers) {
  const uint64_t stamp = now_ns();
  if (!state.first_sent[range]) state.first_sent[range] = stamp;
  state.last_sent[range] = stamp;
  if (detached_bulk) {
    // Only ACTIVE may transition to DONE. A new unrelated packet must preserve an
    // already pending WANT for a completed destination.
    __threadfence();
    for (unsigned peer=1;peer<N;++peer) if (finished_peers & (1u<<peer))
      atomicCAS(&bulk_phase[range][peer], BULK_ACTIVE, BULK_DONE);
  }
  state.first_send_mask[range] |= finished_peers;
  const uint32_t destinations = ((1u << N) - 1) & ~(state.local_delivery ? 1u : 0u);
  if (!state.initial_fanout_done[range] && (state.first_send_mask[range] & destinations) == destinations)
    state.initial_fanout_done[range] = stamp;
}

TC_FN uint32_t fanout_limit() {
#if TC_CB_TERM_EXTERNAL_API
  if (api_source::early_fanout) {
    uint32_t limit = min(live.verified_commit + flight_limit + api_source::body_lookahead, open_count());
#if TC_CB_TERM_LIVE_MAILBOX
    if (commit_body_bypass || speculative_commit_mailbox) limit=min(limit,retained_body_limit());
#endif
    return limit;
  }
#endif
  return live.published;
}

TC_FN uint32_t sendable_fragments(uint32_t range) {
#if TC_CB_TERM_EXTERNAL_API
  if (api_source::early_fanout) return api_source::sendable(range);
#endif
  return transport::count(state.sizes[range]);
}

TC_FN uint32_t eligible_from(uint32_t start,uint32_t limit,uint32_t peers=(1u<<N)-1u) {
  uint32_t earliest=limit;
  for (uint32_t peer=1;peer<N;++peer) {
    if (!(peers & (1u << peer))) continue;
    auto& first=first_peer[peer];
    const uint32_t right=min(lease_right[peer],limit);
    while (first<right && state.send_next[first][peer]==transport::count(state.sizes[first])) ++first;
    const uint32_t k=max(start,first);
    if (k<right) earliest=min(earliest,k);
  }
  return earliest;
}
// TEST (tc_term_test_pin_first_unsent): hold the leader's first_unsent at a range, as a range that never reads
// complete does (4 December, on the cards: first_unsent stuck at 1 while the ring retired it); keep_retired_cursor 1 keeps
// the rule before (the cursor stays on the retired range).
__device__ uint32_t test_pin_first_unsent, test_keep_retired_cursor;
TC_FN uint32_t first_pending_to(uint32_t limit) {
  if (window_credit) return eligible_from(0,limit);
#if TC_CB_TERM_RANGE_RING
  // The range ring retires a range only once its body went to every follower (range_ring ready(): BULK_DONE of
  // each), and then its slot holds a later range. A cursor left on a retired range (one that never read complete,
  // e.g. its count changed after its last fragment left) made every planner start there: span_tx::seek read the
  // reused slot (not made: nothing sendable), gave up, and the leader sent no body again, rewinds included, so
  // every WANT after it was ignored and the chain stopped.
  // Pending work starts at the oldest range the ring still holds; the bootstrap (0) is never retired.
  if (RANGE_RING_ON && !test_keep_retired_cursor && state.first_unsent) {
    const uint32_t held = range_ring::held_from();
    if (state.first_unsent < held) state.first_unsent = held;
  }
#endif
  while (state.first_unsent < limit) {
    if (test_pin_first_unsent && state.first_unsent >= test_pin_first_unsent &&
        (!RANGE_RING_ON || range_ring::held(state.first_unsent))) break;
    const uint32_t k = state.first_unsent, end = transport::count(state.sizes[k]);
    bool complete = true;
    // At or past the end: a cursor left beyond a count that later shrank (a range laid out again shorter) has
    // nothing more to send either; with == such a range never read complete and held the cursor for good.
    for (uint32_t peer=0; peer<N; ++peer)
      complete &= test_keep_retired_cursor ? state.send_next[k][peer] == end : state.send_next[k][peer] >= end;
    if (!complete) break;
    ++state.first_unsent;
  }
  return state.first_unsent;
}

TC_FN uint32_t first_pending_fanout() { return first_pending_to(fanout_limit()); }
extern "C" __global__ void tc_term_test_pin_first_unsent(uint32_t pin, uint32_t keep_retired_cursor) {
  if (blockIdx.x || threadIdx.x || live.who) return;
  test_pin_first_unsent = pin;
  test_keep_retired_cursor = keep_retired_cursor;
}
TC_FN uint32_t tx_limit() { return detached_bulk ? snapshot_cap : fanout_limit(); }
TC_FN uint32_t tx_sendable(uint32_t k) {
#if TC_CB_TERM_EXTERNAL_API
  if (detached_bulk) return api_source::sendable_at(k,snapshot_published);
#endif
  return sendable_fragments(k);
}
TC_FN TxEndpoint& tx_endpoint() { return detached_bulk ? bulk_endpoint : static_cast<TxEndpoint&>(endpoints[live.who]); }

namespace word_repair {
constexpr unsigned LIMIT=(batch::WIRE_BYTES+transport::FRAGMENT_BYTES-1)/transport::FRAGMENT_BYTES;
constexpr unsigned WORDS=(LIMIT+63)/64;
enum Event { REQUEST, ARRIVE_WANT, SEND, RAW_RX, FILLED, DUPLICATE, REFUSED, PACKED_RX, EVENTS };
struct Trace { uint32_t counts[N][EVENTS][LIMIT];
uint64_t first_want[WORDS],first_sent[N][WORDS],last_sent[N][WORDS],first_fill[WORDS],last_fill[WORDS]; };
__device__ Trace traces[2];
__device__ uint32_t trace_range=RING_NONE(MAX_RANGES);
constexpr uint32_t WIDTH=16;
__device__ uint32_t continuation;
__device__ uint64_t packed_repairs;
TC_FN uint32_t depth() { return continuation>=3 ? WIDTH : 4u; }
TC_FN bool watched(uint32_t k) { return trace_range<RING_NONE(MAX_RANGES) && k-trace_range<2; }
TC_FN Trace& trace(uint32_t k) {return traces[k-trace_range];}
struct Flight {
  uint32_t range,slot,word;
  uint64_t generation,issued;
};
// The oldest partial body and its neighbor have independent transport
// leases. Range, slot, and generation distinguish successive bank users.
struct Observation {
  uint32_t range_end, slot, received;
  uint64_t generation;
  bool requested;
};
__device__ Observation observations[2];
__device__ Flight leases[2*WIDTH];
__device__ State::Repair backlog[N][2*WIDTH];
TC_FN bool adjacent() { return continuation==6; }
TC_FN uint32_t pending_width() { return adjacent() ? 2*WIDTH : depth(); }
TC_FN uint32_t repair_slot(uint32_t k, uint32_t w) {
  return (adjacent() ? (k%2)*WIDTH : 0u) + w%depth();
}
__device__ uint32_t turn[N],ready_peers;
__device__ uint32_t range=RING_NONE(MAX_RANGES),word;
__device__ uint64_t generation,mask,advanced;
TC_FN void record(uint32_t k,uint32_t peer,Event event,uint32_t index) {
  if (!watched(k) || index>=LIMIT) return;
  ++trace(k).counts[peer][event][index];
  if (event==FILLED) {
    const uint32_t w=index/64; const uint64_t stamp=now_ns();
    if (!trace(k).first_fill[w]) trace(k).first_fill[w]=stamp;
    trace(k).last_fill[w]=stamp;
  } else if (event==SEND) trace(k).last_sent[peer][index/64]=now_ns();
}
TC_FN void record_mask(uint32_t k,uint32_t peer,Event event,uint32_t w,uint64_t value) {
  while (value) {
    const uint32_t i=w*64+__ffsll(value)-1;
    if (i<LIMIT) ++trace(k).counts[peer][event][i];
    value&=value-1;
  }
}
TC_FN bool present(uint32_t k,uint32_t i) {
  if (state.verified_at[k]) return true;
  for (uint32_t slot=0;slot<batch::WIRE_SLOTS_;++slot) {
    const auto& e=batch::tc_wire[live.who][slot];
    if (e.state!=batch::W_FREE && e.state!=batch::W_EMPTY && e.total==state.sizes[k] &&
        !e.source && equal(e.id,body_id(k),32)) return e.present[i/64] & (uint64_t(1)<<(i%64));
  }
  return false;
}
extern "C" __global__ void tc_term_word_repair_setup(uint32_t enable,uint32_t trace) {
  if (!threadIdx.x && !blockIdx.x && enable<=6 && trace<state.count) {
    continuation=enable;trace_range=trace;
  }
}
extern "C" __global__ void tc_term_packed_word_repair_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0]=packed_repairs;
}
extern "C" __global__ void tc_term_word_repair_stats(uint64_t* out,uint32_t k) {
  if (!watched(k)) return;
  uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
  if (!i) {out[0]=continuation;out[1]=advanced;out[2]=LIMIT;out[3]=k;}
  constexpr unsigned fields=N*EVENTS*LIMIT;
  if(i<fields) out[4+i]=trace(k).counts[i/(EVENTS*LIMIT)][i/LIMIT%EVENTS][i%LIMIT];
  if(i<WORDS)out[4+fields+i]=trace(k).first_want[i];
  if(i<N*WORDS) {
    out[4+fields+WORDS+i]=trace(k).first_sent[i/WORDS][i%WORDS];
    out[4+fields+(1+N)*WORDS+i]=trace(k).last_sent[i/WORDS][i%WORDS];
  }
  if(i<WORDS) {
    out[4+fields+(1+2*N)*WORDS+i]=trace(k).first_fill[i];
    out[4+fields+(2+2*N)*WORDS+i]=trace(k).last_fill[i];
  }
}
}
TC_FN bool word_repair_busy(uint32_t peer, uint32_t old) {
  if (word_repair::continuation < 2) return false;
  const uint32_t depth = word_repair::pending_width();
  for (uint32_t i = 0; i < depth; ++i) {
    const auto& b = word_repair::backlog[peer][i];
    if (*reinterpret_cast<const volatile uint64_t*>(&b.missing) &&
        *reinterpret_cast<const volatile uint32_t*>(&b.range) == old) return true;
  }
  return false;
}

extern "C" __global__ void tc_term_memo_early_want(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 2 && live.who > 0 && live.who < N && state.configured && !state.taken && !live.seen &&
      state.reserve_gap && word_repair::continuation >= 4)
    state.early_want_mode = mode;
  out[0] = state.early_want_mode;
  out[1] = state.early_wants;
  out[2] = state.second_wants;
}

// The ordinary receiver verifies the original full body after selective delivery.
TC_FN bool request_partial(uint32_t k, uint64_t now) {
  for (uint32_t slot=0; slot<batch::WIRE_SLOTS_; ++slot) {
    const auto& entry=batch::tc_wire[live.who][slot];
    if (entry.state==batch::W_FREE || entry.state==batch::W_EMPTY || entry.source ||
        entry.total!=state.sizes[k] || !equal(entry.id,body_id(k),32)) continue;
    if (state.second_eligible_end == k + 1) state.second_eligible_end = 0;
    if (entry.state!=batch::W_PART) return true;
    const uint32_t frames=transport::count(entry.total), tail=frames-1;
    const bool near_complete=state.prompt_repair && frames-entry.received<=2 &&
        (entry.present[tail/64] & (uint64_t(1)<<(tail%64)));
    if (!state.repair_observed[k]) state.repair_observed[k]=now;
    if (word_repair::continuation>=2) {
      using namespace word_repair;
      uint32_t first; uint64_t first_mask;
      if (!first_missing_word(entry.present,frames,first,first_mask)) return true;
      // Preserve the initial loss-detection delay for a new partial body. On a
      // validated response, independently refill newly unleased word positions.
      auto& observation=observations[k%2];
      const bool same=observation.range_end==k+1 && observation.slot==slot &&
          observation.generation==entry.generation;
      const bool established=adjacent() ? same && observation.requested :
          range==k && generation==entry.generation && mask==slot+1;
      if (!established) {
        const bool changed=adjacent() ? !same || observation.received!=entry.received :
            state.observed_range!=k || state.observed_count!=entry.received;
        if (changed || !state.request_at[k]) {
          if (adjacent()) observation={k+1,slot,entry.received,entry.generation,false};
          else { state.observed_range=k; state.observed_count=entry.received; }
          state.request_at[k]=now;
          if (!near_complete) return true;
        }
        const uint64_t initial=near_complete ? 0 : state.receive_hint>k ?
            (state.prompt_repair ? RETRY_NS/100 : RETRY_NS/8) : RETRY_NS;
        if (now-state.request_at[k]<initial) return true;
      }
      const uint32_t count=min(depth(),(frames+63)/64-first);
      uint64_t missing[WIDTH]{};
      bool any=false;
      for (uint32_t offset=0;offset<count;++offset) {
        const uint32_t w=first+offset;
        Flight& l=leases[repair_slot(k,w)];
        if (l.issued && l.range==k && l.slot==slot && l.generation==entry.generation &&
            l.word==w && now-l.issued<RETRY_NS) continue;
        missing[offset]=repair_word_mask(frames,w)&~entry.present[w];
        any|=missing[offset]!=0;
      }
      if (!any) return true;
      uint8_t request[8+8*WIDTH];
      auth::write32(request,4); auth::write32(request+4,first);
      for (uint32_t j=0;j<count;++j) {
        auth::write32(request+8+8*j,uint32_t(missing[j]));
        auth::write32(request+12+8*j,uint32_t(missing[j]>>32));
      }
      if (emit(0,request,8+8*count,body_id(k),0,true)) {
        if (established) ++advanced;
        if (adjacent()) observation.requested=true;
        else { range=k; generation=entry.generation; mask=slot+1; }
        for (uint32_t j=0;j<count;++j) if (missing[j]) {
          const uint32_t w=first+j;
          leases[repair_slot(k,w)]={k,slot,w,entry.generation,now};
          if (watched(k)) {
            record_mask(k,live.who,REQUEST,w,missing[j]);
            if (!trace(k).first_want[w]) trace(k).first_want[w]=now;
          }
        }
        if (!state.repair_requested[k]) state.repair_requested[k]=now;
        ++state.wants;++state.selective_wants;state.request_at[k]=now;
      }
      return true;
    }
    const bool word_done = word_repair::continuation && word_repair::range==k &&
        word_repair::generation==entry.generation && word_repair::mask &&
        (entry.present[word_repair::word] & word_repair::mask)==word_repair::mask;
    if (state.observed_range!=k || state.observed_count!=entry.received || !state.request_at[k]) {
      state.observed_range=k; state.observed_count=entry.received; state.request_at[k]=now;
      if (!word_done && (!near_complete || state.repair_requested[k])) return true;
    }
    const uint64_t interval=near_complete && !state.repair_requested[k] ? 0 :
        (state.receive_hint>k ? (state.prompt_repair ? RETRY_NS/100 : RETRY_NS/8) : RETRY_NS);
    if (!word_done && now-state.request_at[k]<interval) return true;
    uint32_t word; uint64_t missing;
    if (!first_missing_word(entry.present,transport::count(entry.total),word,missing)) return true;
    uint8_t request[16];
    auth::write32(request,1); auth::write32(request+4,word);
    auth::write32(request+8,uint32_t(missing)); auth::write32(request+12,uint32_t(missing>>32));
    if (emit(0,request,sizeof(request),body_id(k),0,true)) {
      if (word_repair::continuation) {
        word_repair::range=k;word_repair::generation=entry.generation;
        word_repair::word=word;word_repair::mask=missing;word_repair::advanced+=word_done;
      }
      if (word_repair::watched(k)) {
        word_repair::record_mask(k,live.who,word_repair::REQUEST,word,missing);
        if (!word_repair::trace(k).first_want[word]) word_repair::trace(k).first_want[word]=now;
      }
      if (!state.repair_requested[k]) state.repair_requested[k]=now;
      ++state.wants; ++state.selective_wants; state.request_at[k]=now;
    }
    return true;
  }
  return false;
}

// Loss and repair: a body this follower needs is
// asked for as soon as its loss is evident, not only at the archival frontier
// after RETRY_NS. Evidence: a later range's body is already complete here
// (the leader sends each follower's bodies in range order), or the
// certificate cursors stalled (then every range whose proposal is held is due; one with no fragment here only
// once its proposal is old and the body lane is quiet: core_b_body_want_policy.h).
// Locate the same first matching assembly for full or selective repair.
TC_FN const batch::Entry* body_entry(uint32_t k) {
  for (uint32_t slot=0; slot<batch::WIRE_SLOTS_; ++slot) {
    const auto& entry=batch::tc_wire[live.who][slot];
    if (entry.state!=batch::W_FREE && entry.state!=batch::W_EMPTY && !entry.source &&
        entry.total==state.sizes[k] && equal(entry.id,body_id(k),32))
      return &entry;
  }
  return nullptr;
}
#include "core_b_term_archive_serve.cuh"
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
#include "core_b_mixed_extent_repair.cuh"
#endif
// Section 9.7: a partial body beyond the archival frontier and its neighbour (which selective
// repair serves) is asked for whole once it has stopped growing while a later body is complete
// here or the cursors stalled. Its fragments stay; the re-sent copies of them change nothing.
__device__ RangeArray<uint32_t> partial_seen;
__device__ RangeArray<uint64_t> partial_at;
__device__ unsigned long long body_rewants;
__device__ bool sparse_rewant;
__device__ uint64_t sparse_rewants, sparse_rewant_fragments;

extern "C" __global__ void tc_term_funded_sparse_rewant(uint32_t mode,uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  if (mode<=1 && live.who && live.who<N && !state.taken && state.selective_repair &&
      word_repair::adjacent()) sparse_rewant=mode!=0;
  out[0]=sparse_rewant;out[1]=sparse_rewants;out[2]=sparse_rewant_fragments;
}

// An old partial outside the two frontier slots can have just one lost packed
// datagram. Leave those frontier observers and word leases to their owners.
// A dropped/colliding control still has the ordinary retry after RETRY_NS/8.
TC_FN bool try_sparse_rewant(uint32_t k,const batch::Entry& entry,uint64_t now) {
  const uint32_t frames=transport::count(entry.total);
  if (entry.received>=frames || frames-entry.received>4) return false;
  uint32_t word=0;
  uint64_t missing=0;
  if (!first_missing_word(entry.present,frames,word,missing) ||
      uint32_t(__popcll(missing))!=frames-entry.received) return false;
  uint8_t request[16];
  auth::write32(request,4); auth::write32(request+4,word);
  auth::write32(request+8,uint32_t(missing)); auth::write32(request+12,uint32_t(missing>>32));
  if (emit(0,request,sizeof(request),body_id(k),0,true)) {
    recovery::full_want_at[k]=now;
    if (!state.repair_requested[k]) state.repair_requested[k]=now;
    if (word_repair::watched(k)) {
      word_repair::record_mask(k,live.who,word_repair::REQUEST,word,missing);
      if (!word_repair::trace(k).first_want[word]) word_repair::trace(k).first_want[word]=now;
    }
    ++state.wants;++state.selective_wants;++sparse_rewants;
    sparse_rewant_fragments+=frames-entry.received;
  }
  return true;
}
// Section 11: with hold_wants set (TC_TERM_HOLD_WANTS=1), a follower whose own body lane still has
// unread records asks for no whole body and sends no silence fallback: the bytes it would call
// missing may be in that ring (validator 1 asked for ~600 whole bodies a run that were in its own
// backlog, and each answer made the backlog longer). It only removes requests.
__device__ uint32_t hold_wants;
__device__ unsigned long long wants_held;
TC_FN bool body_ring_unread() {
  if (!hold_wants || !state.coalesced_rx || !live.who || live.who>=N) return false;
  return bridge::load_volatile(endpoints[live.who].wire.in_head[1])!=state.taken;
}
extern "C" __global__ void tc_term_funded_hold_wants(uint32_t on, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (on<=1 && !state.taken && !live.published) hold_wants=on;
  out[0]=hold_wants;
}
// An absent body (no fragment here) on stalled evidence alone waits for tc_body_want::absent_due: its proposal held
// for absent_grace and the body lane quiet as long (core_b_body_want_policy.h). held_at[k]: when this endpoint took
// k's proposal (the stream fixture's data()); lane_at: when this owner last saw state.frames move. absent_held counts
// the turns that waited. TC_TERM_TEST_ABSENT_WANT_GRACE_US (tc_term_funded_absent_grace) sets the grace; 0 is the
// rule before.
__device__ uint64_t absent_grace=tc_body_want::GRACE_NS, lane_frames, lane_at;
__device__ unsigned long long absent_held;
extern "C" __global__ void tc_term_funded_absent_grace(uint64_t ns, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (ns<=RETRY_NS && !state.taken && !live.published) absent_grace=ns;
  out[0]=absent_grace;
}
TC_FN void prompt_body_wants(uint64_t now) {
  if (!recovery::enabled || !live.who || live.who>=N || state.local_delivery) return;
  const uint64_t frames=*reinterpret_cast<volatile uint64_t*>(&state.frames);
  if (frames!=lane_frames) { lane_frames=frames; lane_at=now; }
  if (body_ring_unread()) { ++wants_held; return; }
  uint32_t& first=recovery::first_unverified;
  if (first<state.next_archive) first=state.next_archive;
  while (first<open_count() && state.verified_at[first]) ++first;
  const bool stalled=recovery::progress_at && now-recovery::progress_at>=RETRY_NS/8;
  const uint32_t evident=recovery::verified_end ? recovery::verified_end-1 : 0u;
  const uint32_t limit=stalled ? max(evident,recovery::top) : evident;
  for (uint32_t k=first; k<limit && k<first+uint32_t(batch::WIRE_SLOTS_); ++k) {
    if (state.verified_at[k]) continue;
    if (!live.got[k]) break;  // a range is named to the leader only once its proposal is held
    if (state.reserve_gap && !gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k)) break;
    const auto* entry=body_entry(k);
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
    if (!entry) entry=mixed_extent::observed(k);
#endif
    bool partial=false;
    if (entry) {  // partial: its fragments stay
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
      if (entry->state!=batch::W_PART) continue;
      if (k<=state.next_archive+1 && !(mixed_extent::enabled && arrival::mixed(k))) continue;
#else
      if (entry->state!=batch::W_PART || k<=state.next_archive+1) continue;
#endif
      if (partial_seen[k]!=entry->received+1) { partial_seen[k]=entry->received+1; partial_at[k]=now; continue; }
      const bool later=recovery::verified_end>k+1;
      if (!(later || stalled) || now-partial_at[k]<RETRY_NS/100) continue;
      partial=true;
    } else {
      if (!held_at[k]) held_at[k]=now;
      if (!tc_body_want::absent_due(recovery::verified_end>k+1,stalled,now,held_at[k],lane_at,absent_grace)) {
        ++absent_held;
        break;  // bodies come in range order: every later range is absent too
      }
    }
    const uint64_t at=recovery::full_want_at[k];
    if (sparse_rewant && partial && !at && try_sparse_rewant(k,*entry,now)) break;
    if (!at || now-at>=RETRY_NS/8) {
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
      if (mixed_extent::request(k,now)) {
#else
      const uint8_t one=0;
      if (emit(0,&one,1,body_id(k),0,true)) {
#endif
        recovery::full_want_at[k]=now; ++state.wants; ++recovery::body_wants;
        if (partial) ++body_rewants;
      }
    }
    break;  // one body at a time: the next is asked once this one has begun to arrive
  }
}

// Section 11 (diagnostic, read once when a run times out): 256 words. [0] who, [1] next_archive,
// [2] verified, [3] gap_floor, [4] taken, [5] in_head of the body lane, [6] receive_hint,
// [7] frames, [8] wants, [9] wants_held, then for 16 ranges from the first not yet durable (or, on
// the leader, from verified_commit) 14 words each at 16+14*i: k, verified_at, durable_at, got,
// entry state (0 none, 1 partial, 2 whole), fragments held, fragments in the body, first missing
// fragment, gap_deferred, request_at, repair_requested, full_want_at, and on the leader
// bulk_phase and send_next of validators 1-3 packed 8+24 bits each in the last two words.
// [240..251] the leader's pending selective repair per peer (range, word, missing).
extern "C" __global__ void tc_term_funded_stall_dump(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i=0;i<256;++i) out[i]=0;
  out[0]=live.who; out[1]=state.next_archive; out[2]=state.verified; out[3]=state.gap_floor; out[4]=state.taken;
  if (live.who<N) out[5]=bridge::load_volatile(endpoints[live.who].wire.in_head[1]);
  out[6]=state.receive_hint; out[7]=state.frames; out[8]=state.wants; out[9]=wants_held;
  uint32_t first=live.who ? state.next_archive : live.verified_commit;
  for (uint32_t i=0;i<16;++i) {
    const uint32_t k=first+i;
    if (k>=open_count()) break;
    uint64_t* w=out+16+14*i;
    w[0]=k; w[1]=state.verified_at[k]; w[2]=state.durable_at[k]; w[3]=live.got[k];
    if (live.who && live.who<N) {
      for (uint32_t slot=0; slot<batch::WIRE_SLOTS_; ++slot) {
        const auto& entry=batch::tc_wire[live.who][slot];
        if (entry.state==batch::W_FREE || entry.state==batch::W_EMPTY || entry.source ||
            entry.total!=state.sizes[k] || !equal(entry.id,body_id(k),32)) continue;
        const uint32_t total=batch::wire_frames(entry.total);
        uint32_t held=0, missing=total;
        for (uint32_t f=0;f<total;++f) {
          if (entry.present[f/64]&(uint64_t(1)<<(f%64))) ++held; else if (missing==total) missing=f;
        }
        w[4]=entry.state==batch::W_PART ? 1 : 2; w[5]=held; w[6]=total; w[7]=missing;
        break;
      }
    }
    w[8]=state.gap_deferred[k]; w[9]=state.request_at[k]; w[10]=state.repair_requested[k];
    w[11]=recovery::full_want_at[k];
    if (!live.who) {
      w[12]=(uint64_t(bulk_phase[k][1])<<56)|(uint64_t(state.send_next[k][1]&0xffffff)<<32)|
            (uint64_t(bulk_phase[k][2])<<24)|(state.send_next[k][2]&0xffffff);
      w[13]=(uint64_t(bulk_phase[k][3])<<24)|(state.send_next[k][3]&0xffffff);
    }
  }
  for (uint32_t peer=0;peer<N;++peer) {
    out[240+3*peer]=state.repair[peer].range; out[241+3*peer]=state.repair[peer].word;
    out[242+3*peer]=state.repair[peer].missing;
  }
}

TC_FN void send_repairs() {
  for (uint32_t peer=0; peer<N; ++peer) {
    for (uint32_t sent=0; sent<8; ++sent) {
      auto* task=&state.repair[peer];
      if (word_repair::continuation>=2) {
        const uint32_t width=word_repair::pending_width();
        for (uint32_t j=0;j<width;++j) {
          const uint32_t pos=(word_repair::turn[peer]+j)%width;
          if (word_repair::backlog[peer][pos].missing) {
            task=&word_repair::backlog[peer][pos]; word_repair::turn[peer]=(pos+1)%width;break;
          }
        }
      }
      auto& pending=*task;
      if (!pending.missing) break;
      const uint32_t bit=__ffsll(pending.missing)-1, k=pending.range;
      if (!emit(peer,state.source+state.offsets[k],state.sizes[k],body_id(k),
                pending.word*64+bit,false)) return;
      word_repair::record(k,peer,word_repair::SEND,pending.word*64+bit);
      FRAG_TRACE(body_id(k),pending.word*64+bit,0,peer,frag_trace::REPAIR_SEND);
      if (word_repair::watched(k) && !word_repair::trace(k).first_sent[peer][pending.word])
        word_repair::trace(k).first_sent[peer][pending.word]=now_ns();
      if (!state.repair_sent[k]) state.repair_sent[k]=now_ns();
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
      if (mixed_extent::enabled) mixed_extent::sent(k,peer,pending.word*64+bit);
#endif
      pending.missing &= pending.missing-1; ++state.repair_frames;
    }
  }
}

__device__ void transfer(bool send_body) {
  if (live.who == CLIENT) return;
  const uint64_t now = now_ns();
  if (window_credit && live.who && state.next_archive<state.count) {
    uint32_t right=min(state.count,state.gap_floor+uint32_t(batch::WIRE_SLOTS_));
    if (credit_capacity) right=min(right,capacity_right());
    if (right!=advertised_right || now-advertised_at>=RETRY_NS/8) {
      uint8_t credit[8];auth::write32(credit,2);auth::write32(credit+4,right);
      if (emit(0,credit,sizeof(credit),body_id(0),0,true)) {
        advertised_right=right;advertised_at=now;++credit_packets;
      }
    }
  }
  // Only the archival frontier can request a whole body. Repeated wants
  // keep pending repair masks; duplicate fragments have no store effects.
  const uint32_t k = state.next_archive;
  if (!state.local_delivery && k < open_count() && live.got[k] && !state.verified_at[k] &&
      (!state.reserve_gap || gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k)) &&
      !(state.selective_repair && request_partial(k,now))) {
    const bool deferred = state.reserve_gap && state.gap_deferred[k];
    const uint64_t age = now - state.request_at[k];
    const bool early = state.early_want_mode && !deferred && k >= state.first_want_end &&
        state.request_at[k] && age < RETRY_NS &&
        age >= (k + 1 < open_count() && live.got[k+1] ? RETRY_NS/100 : RETRY_NS/8);
    const bool second = state.early_want_mode == 2 && !deferred && !state.repair_observed[k] &&
        state.second_eligible_end == k + 1 && age < RETRY_NS && now - state.first_early_at >= RETRY_NS/8;
    if (!deferred && !state.request_at[k]) state.request_at[k] = now;
    else if (deferred || early || second || age >= RETRY_NS
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
             || mixed_extent::backstop(k,now)
#endif
    ) {
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
      if (mixed_extent::request(k,now)) {
#else
      const uint8_t one = 0;
      if (emit(0,&one,1,body_id(k),0,true)) {
#endif
        ++state.wants;
        if (state.early_want_mode) state.first_want_end = k + 1;
        if (early) {
          ++state.early_wants;
          if (state.early_want_mode == 2) {
            state.first_early_at = now;
            state.second_eligible_end = k + 1;
          }
        } else {
          state.second_eligible_end = 0;
          if (second) ++state.second_wants;
          else state.request_at[k] = now;
        }
        if (deferred) { state.gap_deferred[k]=0; ++state.prompt_wants; }
      }
    }
  }
  // Start selective work for a signed neighbor that already has a
  // matching partial assembly. Durable advancement still uses next_archive.
  const uint32_t sibling=k+1;
  if (word_repair::adjacent() && state.selective_repair && !state.local_delivery &&
      sibling<open_count() && live.got[sibling] && !state.verified_at[sibling] &&
      (!state.reserve_gap || gap_admits(state.gap_floor,batch::WIRE_SLOTS_,sibling)))
    request_partial(sibling,now);
  prompt_body_wants(now);
  if (live.who || !state.source) return;
  archive_serve::turn();
  if (send_body) archive_serve::send_scalar();
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
  if ((state.selective_repair && (word_repair::continuation<4 || send_body)) ||
      (mixed_extent::enabled && mixed_extent::queued)) {
    send_repairs();
    if (mixed_extent::enabled) {
      mixed_extent::queued=false;
      for (uint32_t peer=1; peer<N; ++peer)
        mixed_extent::queued |= state.repair[peer].missing!=0;
    }
  }
#else
  if (state.selective_repair && (word_repair::continuation<4 || send_body)) send_repairs();
#endif
  if (!send_body) return;
  uint32_t budget = 512;
  for (uint32_t range = first_pending_fanout(); range < fanout_limit(); ++range) {
    const uint32_t size = state.sizes[range], fragments = transport::count(size);
    const uint32_t sendable = sendable_fragments(range);
    while (budget) {
      bool sent = false;
      for (uint32_t to = 0; to < N; ++to) {
        auto& index = state.send_next[range][to];
        if (index >= sendable) continue;
        if (!emit(to,state.source + state.offsets[range],size,body_id(range),index,false)) return;
        ++index; sent=true;
        stamp_bulk_send(range, index == fragments ? 1u << to : 0);
        if (!--budget) return;
      }
      if (!sent) break;
    }
  }
}
extern "C" __global__ void tc_term_funded_rx_mode(uint32_t enabled) {
  if (!blockIdx.x && !threadIdx.x && live.who < N) state.coalesced_rx = enabled != 0;
}
#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_NATIVE_RX
__device__ uint32_t mixed_raw_width;
__device__ uint64_t mixed_raw_counts[3];
extern "C" __global__ void tc_term_mixed_raw_rx(uint32_t enable, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if ((enable==1 || enable==8) && live.who && live.who<N && arrival::mixed_enabled && warp_body_receive &&
      state.coalesced_rx && !body_pack::enabled && !state.taken) mixed_raw_width = enable;
  out[0]=mixed_raw_width;
  for (uint32_t i=0;i<3;++i) out[1+i]=mixed_raw_counts[i];
}
#endif
#if TC_CB_TERM_ARRIVAL_INTERIOR
extern "C" __global__ void tc_term_arrival_interior(uint32_t enable, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (enable==1 && live.who<N && arrival::mixed_enabled && arrival::close_mode &&
      !state.taken && !live.published && state.coalesced_rx && !body_pack::enabled &&
      (live.who ? bool(mixed_raw_width && warp_body_receive) : bool(state.local_delivery && api_source::early_fanout)))
    body_pack::arrival_interior=true;
  out[0]=body_pack::arrival_interior;
  out[1]=body_pack::arrival_pair_fast; out[2]=body_pack::arrival_pair_scalar;
  for (uint32_t peer=0;peer<N;++peer) {
    out[3+peer]=body_pack::arrival_pair_tx[peer];
    out[3+N+peer]=stripe_sent[peer];
  }
}
#endif
extern "C" __global__ void tc_term_funded_body_rx_scalar_limit(uint32_t limit) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who && live.who < N && warp_body_receive && !state.taken && limit <= RX_BUDGET)
    body_rx_scalar_limit = limit;
}
extern "C" __global__ void tc_term_funded_body_rx_mode(uint32_t enabled) {
  if (blockIdx.x || threadIdx.x) return;
  if (!live.who || live.who>=N || !state.coalesced_rx || state.taken || enabled>1) {
    live.error=78;
    return;
  }
  warp_body_receive=enabled;
  trace_body_receive=1;
}
extern "C" __global__ void tc_term_funded_body_rx_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=warp_body_receive;
  out[1]=body_rx_fast;
  out[2]=state.taken-body_rx_fast;
  out[3]=body_rx_turns;
  out[4]=body_rx_capped;
  out[5]=body_rx_visible;
  out[6]=body_rx_service;
  out[7]=body_rx_peak_service;
}

TC_FN uint64_t measure_body_rx(uint64_t visible, uint64_t budget) {
  ++body_rx_turns;
  if (visible>budget) ++body_rx_capped;
  body_rx_visible=max(body_rx_visible,visible);
  const uint64_t start=now_ns();
  if (rxd_last_start && start-rxd_last_start>rxd_gap_max) { rxd_gap_max=start-rxd_last_start; rxd_gap_at=rxd_last_start; }
  rxd_last_start=start;
  rxd_turn_scalar=rxd_turn_scalar_ns=rxd_turn_slowest=rxd_turn_slowest_kind=rxd_turn_slowest_range=0;
  return start;
}
// One scalar record, timed around receive_frame (thread 0 only; a diagnostic).
TC_FN void scalar_body_rx(uint64_t start) {
  const uint64_t spent=now_ns()-start;
  ++rxd_turn_scalar; rxd_turn_scalar_ns+=spent; ++rxd_scalar_count; rxd_scalar_ns+=spent;
  if (spent>rxd_turn_slowest) { rxd_turn_slowest=spent; rxd_turn_slowest_kind=rxd_kind; rxd_turn_slowest_range=rxd_range; }
  if (spent>rxd_scalar_max) { rxd_scalar_max=spent; rxd_scalar_kind=rxd_kind; rxd_scalar_range=rxd_range; }
}
TC_FN void finish_body_rx(uint64_t start, uint64_t visible=0, uint64_t consumed=0, uint64_t fast=0) {
  const uint64_t elapsed=now_ns()-start;
  body_rx_service+=elapsed;
  body_rx_peak_service=max(body_rx_peak_service,elapsed);
  ++rxd_turn_hist[log2_bucket(elapsed)];
  if (elapsed>=rxd_peak[1]) {
    rxd_peak[0]=start; rxd_peak[1]=elapsed; rxd_peak[2]=visible; rxd_peak[3]=consumed;
    rxd_peak[4]=rxd_turn_scalar; rxd_peak[5]=rxd_turn_scalar_ns; rxd_peak[6]=fast;
    rxd_peak[7]=rxd_turn_slowest; rxd_peak[8]=rxd_turn_slowest_kind; rxd_peak[9]=rxd_turn_slowest_range;
  }
}
// 48 words: [0..15] turn-duration histogram (bucket b: under 2^b us), [16..25] the slowest turn
// (rxd_peak), [26] longest gap between turn starts (ns), [27] when it began, [28] scalar records,
// [29] their total ns, [30] slowest scalar record (ns), [31] its kind, [32] its range.
extern "C" __global__ void tc_term_funded_body_rx_diag(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i=0;i<48;++i) out[i]=0;
  for (uint32_t i=0;i<16;++i) out[i]=rxd_turn_hist[i];
  for (uint32_t i=0;i<10;++i) out[16+i]=rxd_peak[i];
  out[26]=rxd_gap_max; out[27]=rxd_gap_at; out[28]=rxd_scalar_count; out[29]=rxd_scalar_ns;
  out[30]=rxd_scalar_max; out[31]=rxd_scalar_kind; out[32]=rxd_scalar_range;
  out[35]=body_rx_scalar_limit; out[36]=body_rx_scalar_slices;
  out[33]=wants_held; out[34]=hold_wants;
  out[37]=absent_held; out[38]=absent_grace;
}

// A body-lane frame this endpoint cannot file, whoever sent it and
// whatever it holds (junk, a forged or truncated fragment, a frame from a range whose layout changed
// at run time: a short close), costs liveness only: bodies are root-checked before any vote, so
// nothing dropped here can change what is voted, certified or executed. It is dropped and counted
// instead of stopping the endpoint, on every role and in every mode. The first one is kept for the report.
__device__ unsigned long long rx_dropped;
__device__ uint64_t rx_first_drop[10];
TC_FN void rx_tolerate();
// Fragment trace (frag_trace.cuh): `halves` native fragments from `index` (a packed or interior pair is two).
TC_FN void frag_trace_pair([[maybe_unused]] const uint8_t* id, [[maybe_unused]] uint32_t index,
                           [[maybe_unused]] uint32_t halves, [[maybe_unused]] uint32_t event) {
#if TC_CB_TERM_FRAG_TRACE
  if (!frag_trace::on) return;
  for (uint32_t j=0;j<halves && j<2;++j) frag_trace::put_key(frag_trace::key(id),index+j,0,live.who,event);
#endif
}
// A record receive_frame refused (it returned false): what its header names, and whether its sender
// tuple was the leader's registered one (a relayed or NATed frame stamped with another port is refused).
TC_FN void frag_trace_refused([[maybe_unused]] const tc_wire_record* slot) {
#if TC_CB_TERM_FRAG_TRACE
  if (!frag_trace::on || live.who>=N) return;
  const auto h=__ldcg(reinterpret_cast<const uint4*>(slot));
  if (h.x<transport::FRAME_HEADER+transport::HEADER_BYTES || h.x>TC_WIRE_FRAME_MAX) return;
  uint8_t head[106];
  for (uint32_t i=0;i<106;++i) head[i]=slot->bytes[i];
  const uint8_t bd[16]="TC/batch/v1", wd[16]="TC/bwant/v1", pd[16]="TC/bpack/v1", id[16]="TC/binterior/v1";
  const bool body=equal(head+42,bd,16) || equal(head+42,pd,16) || equal(head+42,id,16);
  if (!body && !equal(head+42,wd,16)) return;
  // The sender's registered tuple: the leader's for a follower, the named follower's for the leader.
  const uint32_t src=net::get32(head+26);
  const uint32_t peer=live.who ? 0u : src-1;
  bool tuple=false;
  if (peer<N) {
    const auto& p=endpoints[live.who].wire.peers[peer];
    tuple=(p.flags&TC_WIRE_PEER_PRESENT) && p.addr==h.z && p.src_port[1]==(h.w&0xffff);
  }
  frag_trace::put_key(frag_trace::key(head+58),auth::read32(head+94),src && src<=15 ? src-1 : 15u,live.who,
                      tuple ? frag_trace::RX_REJECT : frag_trace::RX_REJECT_ADDR);
#endif
}
template<bool CreditOnly=false>
__device__ bool receive_frame(const tc_wire_record* slot, [[maybe_unused]] bool allow_api = true) {
  auto& e = endpoints[live.who];
  const uint8_t bd[16]="TC/batch/v1", wd[16]="TC/bwant/v1", fd[16]="TC/fragment/v1";
  const auto h=__ldcg(reinterpret_cast<const uint4*>(slot));
  if constexpr (CreditOnly) {
    if (!window_credit || live.who || h.x!=transport::FRAME_HEADER+transport::HEADER_BYTES+8) return false;
  } else { rxd_kind=4; rxd_range=RING_NONE(MAX_RANGES); }
  if (h.x<transport::FRAME_HEADER+transport::HEADER_BYTES || h.x>TC_WIRE_FRAME_MAX || (h.y&0xffff)!=1) return false;
  bridge::copy(e.frame,slot,h.x);
  auto* bytes=e.frame.bytes; const uint32_t src=net::get32(bytes+26);
  if constexpr (CreditOnly) {
    if (src<=1 || src>N || !equal(bytes+42,wd,16)) return false;
  }
#if TC_CB_TERM_EXTERNAL_API
  if (src==api_source::api::ID && api_source::ingress) {
    if (!allow_api) return false;
    api_source::receive(h);
    return true;
  }
#if TC_CB_TERM_ARRIVAL_INTERIOR
  if (body_pack::arrival_interior && equal(bytes+42,body_pack::INTERIOR_TAG,16)) {
    const auto& peer=e.wire.peers[0];
    if (!live.who || src!=1 || !(peer.flags&TC_WIRE_PEER_PRESENT) ||
        peer.addr!=h.z || peer.src_port[1]!=(h.w&0xffff)) return false;
    const uint32_t k=auth::read32(bytes+58), total=auth::read32(bytes+90), index=auth::read32(bytes+94);
    if (k>=open_count()) return false;
#if TC_CB_TERM_RANGE_RING
    if (RANGE_RING_ON && k<open_count() && !range_ring::writable(k)) {
      ++range_ring::dropped; frag_trace_pair(bytes+58,index,2,frag_trace::RX_RING_DROP); return true;
    }
#endif
    if (!body_pack::arrival_codec(k) || total<=batch::BODY_HEAD ||
        total>arrival::byte_caps[k]) return false;
    body_pack::Part piece{};
    if (!body_pack::interior_decode(e.frame,h.x,{0,total},index,piece) ||
        !body_pack::zero_padding(e.frame,piece,h.x,0,1)) return false;
    // decode normalizes tag, total and index in scratch. The route ID stays intact.
    if (!equal(body_id(k),bytes+58,32) && find_root(bytes+58)!=k) {
      ++arrival::stale_bodies; frag_trace_pair(bytes+58,index,2,frag_trace::RX_STALE); return true;
    }
    state.receive_hint=k; rxd_range=k; rxd_kind=1;
    const bool traced=word_repair::watched(k);
    if (traced) for (uint32_t j=0;j<2;++j) word_repair::record(k,live.who,word_repair::PACKED_RX,index+j);
    if (!state.verified_at[k]) {
      if (state.reserve_gap && !gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k)) {
        state.gap_deferred[k]=1; ++state.deferred_frames; frag_trace_pair(bytes+58,index,2,frag_trace::RX_DEFERRED);
      } else body_pack::place_native(e.frame,k,index,piece,true,total);
    } else if (total!=state.sizes[k]) {
      ++arrival::stale_bodies; frag_trace_pair(bytes+58,index,2,frag_trace::RX_STALE); return true;
    } else frag_trace_pair(bytes+58,index,2,frag_trace::RX_LATE);
    ++state.frames; ++body_pack::arrival_pair_scalar; return true;
  }
#endif
  const bool interior=body_pack::mixed_interior && equal(bytes+42,body_pack::INTERIOR_TAG,16);
  if (body_pack::enabled && (interior || equal(bytes+42,body_pack::TAG,16))) {
    const auto& p=e.wire.peers[0];
    if (!live.who || src!=1 || !(p.flags&TC_WIRE_PEER_PRESENT) ||
        p.addr!=h.z || p.src_port[1]!=(h.w&0xffff)) return false;
    uint32_t k=state.receive_hint;
    rxd_kind=1;
    if (k>=open_count() || !equal(body_id(k),bytes+58,32)) { k=find_root(bytes+58); rxd_kind=9; }
    rxd_range=k;
#if TC_CB_TERM_RANGE_RING
    if (RANGE_RING_ON && k<open_count() && !range_ring::writable(k)) {
      ++range_ring::dropped; frag_trace_pair(bytes+58,auth::read32(bytes+94),2,frag_trace::RX_RING_DROP); return true;
    }
#endif
#if TC_CB_TERM_ARRIVAL
    // Stage B: a fragment of a body laid out for another width of its range (sent before a short
    // close, or not the width the proposal fixed) names no body here: it is dropped, not an error.
    if (arrival::close_mode && k>=open_count()) {
      ++arrival::stale_bodies; frag_trace_pair(bytes+58,auth::read32(bytes+94),2,frag_trace::RX_STALE); return true;
    }
#endif
    if (k>=state.count || (interior ? body_pack::fixed(k) : !body_pack::fixed(k))) return false;
    const uint32_t index=auth::read32(bytes+94);
    body_pack::Part piece{};
    const body_pack::Layout layout{state.counts[k],state.sizes[k]};
    if (!(interior ? body_pack::interior_decode(e.frame,h.x,layout,index,piece) :
                     body_pack::decode(e.frame,h.x,layout,index,piece)) ||
        !body_pack::zero_padding(e.frame,piece,h.x,0,1)) return false;
    state.receive_hint=k;
    for (uint32_t j=0;word_repair::watched(k) && j<transport::count(piece.size);++j)
      word_repair::record(k,live.who,word_repair::PACKED_RX,index+j);
    if (!state.verified_at[k]) {
      if (state.reserve_gap && !gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k)) {
        state.gap_deferred[k]=1; ++state.deferred_frames;
        frag_trace_pair(bytes+58,index,transport::count(piece.size),frag_trace::RX_DEFERRED);
      } else if (!body_pack::packed_duplicate_bypass ||
                 !body_pack::skip_packed_duplicate(k,index,transport::count(piece.size))) {
        body_pack::place_native(e.frame,k,index,piece,interior);
        if (body_pack::packed_duplicate_bypass) body_pack::remember_duplicate_route(k);
      } else frag_trace_pair(body_id(k),index,transport::count(piece.size),frag_trace::RX_DUP);
    } else frag_trace_pair(body_id(k),index,transport::count(piece.size),frag_trace::RX_LATE);
    ++state.frames;
    ++body_pack::received;
    return true;
  }
#endif
  const bool body=equal(bytes+42,bd,16), want=equal(bytes+42,wd,16);
  if (!src || src>N || !((body && src==1) || (want && !live.who))) return false;
  const auto& p=e.wire.peers[src-1]; transport::Fragment f{};
  // Both bulk tags use the native fragment header. Check the common envelope
  // after restoring its transport tag in the local copy.
  for (uint32_t i=0;i<16;++i) bytes[42+i]=fd[i];
  if (!(p.flags&TC_WIRE_PEER_PRESENT) || p.addr!=h.z || p.src_port[1]!=(h.w&0xffff) ||
      !transport::decode(e.frame,h.x,src,live.who+1,f)) return false;
  if (window_credit && want && f.total==8 && src>1 && !f.index &&
      auth::read32(f.payload)==2 && equal(f.id,body_id(0),32)) {
    const uint32_t right=auth::read32(f.payload+4);
    if (right>state.count || right<(credit_capacity ? min(1u,state.count) : min(state.count,uint32_t(batch::WIRE_SLOTS_))))
      return false;
    if (!(window_mask & (1u<<(src-1)))) return false;
    if constexpr (CreditOnly) { rxd_kind=4; rxd_range=RING_NONE(MAX_RANGES); }
    atomicMax(&granted_right[src-1],right);
    ++credit_rx_by_peer[src-1];
    ++credit_rx;return true;
  }
  if constexpr (CreditOnly) return false;
  rxd_kind=want ? 3 : 2;
  uint32_t k=state.receive_hint;
  if (!state.coalesced_rx || k>=open_count() || !equal(body_id(k),f.id,32)) { k=find_root(f.id); rxd_kind+=8; }
  rxd_range=k;
#if TC_CB_TERM_RANGE_RING
  if (RANGE_RING_ON && k<open_count() && !range_ring::writable(k)) {
    ++range_ring::dropped; if (body) FRAG_TRACE(f.id,f.index,src-1,live.who,frag_trace::RX_RING_DROP); return true;
  }
#endif
  // A WANT for a range the ring retired: its body from the leader's archive (core_b_term_archive_serve.cuh).
  if (want && k>=open_count() && src>1 && !f.index && archive_serve::retired_want(src-1,f.id,f.total,f.payload))
    return true;
#if TC_CB_TERM_ARRIVAL
  if (arrival::close_mode && k>=open_count()) {  // as above (bodies and wants)
    ++arrival::stale_bodies; if (body) FRAG_TRACE(f.id,f.index,src-1,live.who,frag_trace::RX_STALE); return true;
  }
#endif
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
  bool extent_ok = k < open_count() && f.total == state.sizes[k];
  if (k < open_count() && arrival::mixed(k))
    extent_ok = batch::BODY_HEAD < f.total && f.total <= arrival::byte_caps[k];
  // frame_take keys a temporary wire entry by (slot id, byte extent).
  if (body && extent_ok) {
#else
  if (k<open_count() && body && f.total==state.sizes[k]) {
#endif
    const bool traced=word_repair::watched(k);
    const bool before=traced && word_repair::present(k,f.index);
    if (traced) word_repair::record(k,live.who,word_repair::RAW_RX,f.index);
    if (state.coalesced_rx) state.receive_hint=k;
    if (!state.verified_at[k]) {
      if (state.reserve_gap && !gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k)) {
        state.gap_deferred[k]=1; ++state.deferred_frames;
        FRAG_TRACE(f.id,f.index,src-1,live.who,frag_trace::RX_DEFERRED);
      } else {
        batch::frame_take(live.who,src-1,bytes,h.x,&lookup);
#if TC_CB_TERM_EXTERNAL_API
        if (body_pack::packed_duplicate_bypass) body_pack::remember_duplicate_route(k);
#endif
      }
    } else FRAG_TRACE(f.id,f.index,src-1,live.who,frag_trace::RX_LATE);
    if (traced) word_repair::record(k,live.who,before ? word_repair::DUPLICATE :
        word_repair::present(k,f.index) ? word_repair::FILLED : word_repair::REFUSED,f.index);
    ++state.frames;
    return true;
  }
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
  if (mixed_extent::enabled && want && !live.who && src>1 && !f.index &&
      f.total==20 && f.length==20 && auth::read32(f.payload)==mixed_extent::KIND)
    return mixed_extent::accept(k,src-1,f.id,f.payload);
#endif
  if (word_repair::continuation>=2 && state.selective_repair && k<live.published && want &&
      !f.index && f.total==f.length && f.total>=16 && f.total<=8+8*word_repair::depth() &&
      !(f.total%8) && src>1 && auth::read32(f.payload)==4) {
    if (!source_holds(k)) return true;
    using namespace word_repair;
    const uint32_t frames=transport::count(state.sizes[k]),first=auth::read32(f.payload+4);
    const uint32_t n=(f.total-8)/8, words=(frames+63)/64;
    if (first>=words || n>words-first || sendable_fragments(k)<frames) return false;
    uint64_t bits[WIDTH];
    for (uint32_t j=0;j<n;++j) {
      bits[j]=auth::read32(f.payload+8+8*j)|(uint64_t(auth::read32(f.payload+12+8*j))<<32);
      if (bits[j]&~repair_word_mask(frames,first+j)) return false;
    }
    for (uint32_t j=0;j<n;++j) if (bits[j]) {
      const uint32_t w=first+j; auto& task=backlog[src-1][repair_slot(k,w)];
      if (watched(k)) record_mask(k,src-1,ARRIVE_WANT,w,bits[j]);
      FRAG_TRACE_MASK(f.id,w,bits[j],src-1,live.who,frag_trace::MASK_RX);
      // A delayed control never displaces an outstanding different word.
      if (task.missing && (task.range!=k || task.word!=w)) continue;
      const uint64_t prev=task.missing;
      task.range=k;task.word=w;
      __threadfence();
      *reinterpret_cast<volatile uint64_t*>(&task.missing)=prev|bits[j];
      __threadfence();
      if (!prev && !source_holds(k)) { *reinterpret_cast<volatile uint64_t*>(&task.missing)=0; return true; }
      if (continuation>=4) ready_peers|=1u<<(src-1);
      if (!state.repair_accepted[k]) state.repair_accepted[k]=now_ns();
    }
    return true;
  }
  if (state.selective_repair && k<live.published && want && f.total==16 && !f.index &&
      auth::read32(f.payload)==1) {
    if (!source_holds(k)) return true;
    const uint32_t frames=transport::count(state.sizes[k]), word=auth::read32(f.payload+4);
    const uint64_t mask=auth::read32(f.payload+8) | (uint64_t(auth::read32(f.payload+12))<<32);
    if (!mask || (mask & ~repair_word_mask(frames,word)) || sendable_fragments(k)<frames) return false;
    if (word_repair::watched(k)) word_repair::record_mask(k,src-1,word_repair::ARRIVE_WANT,word,mask);
    FRAG_TRACE_MASK(f.id,word,mask,src-1,live.who,frag_trace::MASK_RX);
    auto& pending=state.repair[src-1];
    if (pending.missing && (pending.range!=k || pending.word!=word)) return true;
    const uint64_t prev=pending.missing;
    pending.range=k; pending.word=word;
    __threadfence();
    *reinterpret_cast<volatile uint64_t*>(&pending.missing)=prev|mask;
    __threadfence();
    if (!prev && !source_holds(k)) { *reinterpret_cast<volatile uint64_t*>(&pending.missing)=0; return true; }
    if (!state.repair_accepted[k]) state.repair_accepted[k]=now_ns();
    if (word_repair::continuation>=4) word_repair::ready_peers|=1u<<(src-1);
    return true;
  }
  if (k<live.published && want && f.total==1 && !f.index && !f.payload[0]) {
    if (!source_holds(k)) { archive_serve::want(src-1,k); return true; }
    const uint32_t frames=transport::count(state.sizes[k]);
    if (detached_bulk) {
      if (atomicCAS(&bulk_phase[k][src-1], BULK_DONE, BULK_REQUESTED)==BULK_DONE) {
        // Dekker pair with source_claim: if the source slot was already claimed for k+source_slots,
        // back out instead of serving a newer range's bytes under k's body id.
        __threadfence();
        if (!source_holds(k)) {
          atomicCAS(&bulk_phase[k][src-1], BULK_REQUESTED, BULK_DONE);
          FRAG_TRACE(f.id,0,src-1,live.who,frag_trace::WANT_FULL_RX);
          archive_serve::want(src-1,k);
          return true;
        }
        atomicMin(&rewind_floor,k);
        FRAG_TRACE(f.id,1,src-1,live.who,frag_trace::WANT_FULL_RX);
      } else FRAG_TRACE(f.id,0,src-1,live.who,frag_trace::WANT_FULL_RX);
      return true;
    }
    if (state.send_next[k][src-1]==frames) {
      *reinterpret_cast<volatile uint32_t*>(&state.send_next[k][src-1])=0;
      __threadfence();
      if (!source_holds(k)) {
        *reinterpret_cast<volatile uint32_t*>(&state.send_next[k][src-1])=frames;
        FRAG_TRACE(f.id,0,src-1,live.who,frag_trace::WANT_FULL_RX);
        archive_serve::want(src-1,k);
        return true;
      }
      state.first_unsent=min(state.first_unsent,k);
      FRAG_TRACE(f.id,1,src-1,live.who,frag_trace::WANT_FULL_RX);
      FRAG_TRACE(f.id,frames,0,src-1,frag_trace::REWIND);
    } else FRAG_TRACE(f.id,0,src-1,live.who,frag_trace::WANT_FULL_RX);
    return true;
  }
  return false;
}
__device__ void receive() {
  if (live.who == CLIENT) return;
  if (state.reserve_gap && !gap_reclaim(state,batch::tc_wire[live.who],batch::WIRE_SLOTS_,live.released)) {
    live.error=61; return;
  }
  const auto& wire=endpoints[live.who].wire;
  const uint64_t first=state.taken;
  uint64_t count=RX_BUDGET;
  uint64_t body_rx_started=0;
#if TC_CB_TERM_EXTERNAL_API
  const uint32_t multiplier=api_source::rx_multiplier;
  uint64_t rx_started=0;
  bool rx_backlog=false;
  if (multiplier) count*=multiplier;
#endif
  if (state.coalesced_rx) {
    // The bridge copies all records before posting the new VRAM head. Keep
    // those slots pinned until this owner has consumed the entire snapshot.
    const uint64_t visible=bridge::load_volatile(wire.in_head[1])-first;
    if (!visible) return;
    if (visible>wire.in_capacity[1]) { live.error=29; return; }
    if (trace_body_receive) body_rx_started=measure_body_rx(visible,count);
#if TC_CB_TERM_EXTERNAL_API
    if (multiplier) {
      rx_started=api_source::measure_rx_start(visible,count);
      rx_backlog=visible>count;
    }
#endif
    count=min(visible,count);
    __threadfence();
  }
  for (uint64_t i=0; i<count; ++i) {
    const auto* slot=state.coalesced_rx
      ? reinterpret_cast<const tc_wire_record*>(wire.in_records[1]) + (state.taken & (wire.in_capacity[1]-1))
      : bridge::peek(wire,1,state.taken);
    if (!slot) break;
    const uint64_t scalar_at=body_rx_started ? now_ns() : 0;
    const bool ok=receive_frame(slot);
    if (scalar_at) scalar_body_rx(scalar_at);
    if (!ok) frag_trace_refused(slot);  // before the slot is released
    if (state.coalesced_rx) ++state.taken;
    else bridge::take(wire,1,state.taken);
    if (!ok) { rx_tolerate(); continue; }
  }
  if (state.coalesced_rx && state.taken!=first) {
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1],state.taken);
    if (body_rx_started) finish_body_rx(body_rx_started,count,state.taken-first,0);
#if TC_CB_TERM_EXTERNAL_API
    if (rx_started) api_source::measure_rx_finish(rx_started,rx_backlog);
#endif
  }
}

#if TC_CB_TERM_FRAG_TRACE
// Fragment trace (frag_trace.cuh; read when a run times out, any time it is called): the oldest ranges this
// endpoint has not verified, from the archival frontier (the leader: verified_commit), with what it holds
// of each body. 512 words: [0] 1 (layout), [1] who, [2] next_archive, [3] verified_commit, [4] open_count,
// [5] state.count, [6] state.frames, [7] state.wants, [8] state.selective_wants, [9] rx_dropped,
// [10] arrival stale bodies, [11] ring drops, [12] trace records written, [13] wire slots, [14] ranges in
// this dump (at most 4), [15] bitmap words a range (batch::WIRE_WORDS, at most 64). Range i at 16+96*i: [0] k; [1] got | known << 1 | verified << 2
// | entry found << 3 | mixed << 4; [2] sizes | counts << 32; [3..6] the body id (32 bytes, little-endian
// words); [7] entry slot | state << 32; [8] entry total | received << 32; [9] generation; [10] source | pins << 32;
// [11] entries holding this id; [12] verified_at; [13] request_at; [14] repair_requested; [15] full_want_at;
// [16] full WANTs sent; [17] selective requests sent; [18] fragments named by them; [19] extent hints sent;
// [20] fragments named by those; [21] first want (ns); [22] last want; [23] mixed_extent attempted (all ones:
// it fell back to a full WANT); [24] gap_deferred; [25] entry touched; [32..32+WIRE_WORDS) the entry's present bitmap.
extern "C" __global__ void tc_term_frag_trace_oldest(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i=0;i<512;++i) out[i]=0;
  out[0]=1; out[1]=live.who; out[2]=state.next_archive; out[3]=live.verified_commit; out[4]=open_count();
  out[5]=state.count; out[6]=state.frames; out[7]=state.wants; out[8]=state.selective_wants; out[9]=rx_dropped;
#if TC_CB_TERM_ARRIVAL
  out[10]=arrival::stale_bodies;
#endif
#if TC_CB_TERM_RANGE_RING
  out[11]=range_ring::dropped;
#endif
  constexpr uint32_t words=batch::WIRE_WORDS<64 ? batch::WIRE_WORDS : 64;  // 64 words: 4,096 fragments
  out[12]=frag_trace::head; out[13]=batch::WIRE_SLOTS_; out[15]=words;
  const uint32_t first=live.who ? state.next_archive : live.verified_commit;
  uint32_t ranges=0;
  for (uint32_t k=first;k<open_count() && ranges<4;++k) {
    if (state.verified_at[k]) continue;
    uint64_t* w=out+16+96*ranges++;
    w[0]=k;
    const uint8_t* id=body_id(k);
    for (uint32_t j=0;j<4;++j) {
      uint64_t word=0;
      for (uint32_t b=0;b<8;++b) word|=uint64_t(id[8*j+b])<<(8*b);
      w[3+j]=word;
    }
    w[1]=(live.got[k]?1:0)|(state.verified_at[k]?4:0);
#if TC_CB_TERM_ARRIVAL
    w[1]|=(arrival::known(k)?2:0);
#if TC_CB_TERM_ARRIVAL_MIXED
    w[1]|=(arrival::mixed(k)?16:0);
#endif
#endif
    w[2]=state.sizes[k]|(uint64_t(state.counts[k])<<32);
    uint32_t chosen=batch::WIRE_SLOTS_, matches=0;
    if (live.who<N) for (uint32_t slot=0;slot<batch::WIRE_SLOTS_;++slot) {
      const auto& e=batch::tc_wire[live.who][slot];
      if (e.state==batch::W_FREE || e.state==batch::W_EMPTY || e.source || !equal(e.id,id,32)) continue;
      ++matches;
      if (chosen==batch::WIRE_SLOTS_ || (e.state==batch::W_PART && batch::tc_wire[live.who][chosen].state!=batch::W_PART))
        chosen=slot;
    }
    w[11]=matches;
    if (chosen<batch::WIRE_SLOTS_) {
      const auto& e=batch::tc_wire[live.who][chosen];
      w[1]|=8;
      w[7]=chosen|(uint64_t(e.state)<<32); w[8]=e.total|(uint64_t(e.received)<<32); w[9]=e.generation;
      w[10]=e.source|(uint64_t(e.pins)<<32); w[25]=e.touched;
      for (uint32_t j=0;j<words;++j) w[32+j]=e.present[j];
    }
    w[12]=state.verified_at[k]; w[13]=state.request_at[k]; w[14]=state.repair_requested[k];
    w[15]=recovery::full_want_at[k];
    if (frag_want_range[k]==k+1) {
      w[16]=frag_full_wants[k]; w[17]=frag_mask_wants[k]; w[18]=frag_mask_fragments[k];
      w[19]=frag_extent_wants[k]; w[20]=frag_extent_fragments[k]; w[21]=frag_first_want[k]; w[22]=frag_last_want[k];
    }
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
    w[23]=mixed_extent::attempted[k];
#endif
    w[24]=state.gap_deferred[k];
  }
  out[14]=ranges;
}
#endif
#include "core_b_term_funded_receive_fixture.cuh"

#if TC_CB_TERM_EXTERNAL_API
#include "../../../../tests/core_b_external_api_receive.cuh"
#endif

#if TC_TERM_NODISK
#ifndef TC_TEST_TERM_REFERENCE_KEY
#define TC_TEST_TERM_REFERENCE_KEY 0
#endif
#ifndef TC_TERM_TEST_BUILD
#define TC_TERM_TEST_BUILD 0
#endif
// TC_TERM_NODISK_ISSUED_KEY (production): the fast key is
// derived on this card from the Falcon secret the driver loads once, as without TC_TERM_NODISK. In production that
// secret comes from the validator's key holder (validator_keys.py), which keeps it in its own card's memory and
// issues it once per term configuration: a process that lost its memory cannot get it again for this term, so it
// can never sign again from a forgotten vote state, which is what the stage-1 fresh key (below) gave. The key
// dies with the process either way; only its origin differs. A TEST key file (the recipe validators, the bench
// corpus) is re-readable: its safety is the fixture's, which never restarts a validator into a term (exactly as
// with the synchronous vote file, which no restart reads either). The production profile refuses TEST keys.
#ifndef TC_TERM_NODISK_ISSUED_KEY
#define TC_TERM_NODISK_ISSUED_KEY 0
#endif
#if TC_TEST_TERM_REFERENCE_KEY && TC_TERM_NODISK_ISSUED_KEY
#error "TC_TERM_NODISK_ISSUED_KEY and TC_TEST_TERM_REFERENCE_KEY are two sources of one key: choose one"
#endif
#if TC_TEST_TERM_REFERENCE_KEY && !TC_TERM_TEST_BUILD
#error "TC_TEST_TERM_REFERENCE_KEY derives the fast key from the key file. With TC_TERM_NODISK nothing on the voting path is durable, so a restarted process holding that key would sign again from a forgotten state: allowed in TEST builds only (TC_TERM_TEST_BUILD=1)."
#endif
#if !TC_NODISK && !TC_TERM_NODISK_ISSUED_KEY
#error "TC_TERM_NODISK makes its fast key with hot_fresh (TC_NODISK)"
#endif
#if !TC_TEST_TERM_REFERENCE_KEY && !TC_TERM_NODISK_ISSUED_KEY
// ---- TC_TERM_NODISK: the fast key is made on this card at this start ----
// From 32 bytes of the host's getrandom() (erased here once used), the card's %globaltimer and the Falcon
// key (hot_fresh, the base design's maker). The
// grant (public: key, purposes, Falcon signature over the configuration) goes out; the key stays in keys[who].
// One per process: a second call is refused, and tc_term_funded_identity then takes no key file at all.
__device__ uint32_t nodisk_fresh[N];
extern "C" __global__ void tc_term_nodisk_fresh_grant(uint32_t who, const uint8_t* authority, uint32_t size,
                                                     const uint8_t* falcon_private, uint8_t* seed, uint8_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  auth::write32(out,1);
  const auto base=tc::runtime::genesis_base_length(authority,size);
  HotGrant old;
  // A description with an SLH or a deprecation section (runtime/genesis.cuh description_sections): in the identity signed.
  const uint8_t *slh=nullptr, *deprecation=nullptr, *identity=nullptr;
  const bool sections=authority && tc::runtime::description_sections(authority,size,base,slh,deprecation,identity);
  const bool ok=who<N && !hosted_mask && !nodisk_fresh[0] && !nodisk_fresh[1] && !nodisk_fresh[2] && !nodisk_fresh[3] &&
#if TC_CB_100K_SCALE && defined(TC_TRAFFIC_ROOTS)
      roots_ptr &&
#endif
      falcon_private && seed && base && sections &&
      tc::runtime::genesis_base(authority,uint32_t(base),MARKET,roots_ref(),members,endpoints[who].crypto,nullptr,
          slh,deprecation,identity) &&
      decode_grant(authority+base+uint64_t(who)*HOT_GRANT_BYTES,old);
  if (ok) hot_fresh(falcon_private,members.configuration,who,seed,keys[who],hot);
  if (seed) crypto::ed25519::erase(seed,32);
  if (!ok) return;
  if (!make_hot_grant_for(members,falcon_private,who,old.purposes,keys[who],grant,endpoints[who].crypto,hot)) {
    crypto::ed25519::erase(&keys[who],sizeof(keys[who]));
    return;
  }
  encode_grant(grant,out+4);
  nodisk_fresh[who]=1;
  auth::write32(out,0);
}
#endif
#endif
extern "C" __global__ void tc_term_funded_identity(uint32_t who, const uint8_t* authority, uint32_t size,
                                                   const uint8_t* genesis, const uint8_t* local_key, uint8_t* out) {
  if (blockIdx.x || threadIdx.x || who>=PEERS || hosted_mask) return;
  auth::write32(out,1);
#if TC_CB_100K_SCALE && defined(TC_TRAFFIC_ROOTS)
  if (!roots_ptr) return;
#endif
  hosted_mask=1u<<who;
#if TC_TERM_NODISK && !TC_TEST_TERM_REFERENCE_KEY && !TC_TERM_NODISK_ISSUED_KEY
  // The authority is the one built at this start from the four fresh grants: its genesis id is new. The
  // corpus's requests name the genesis they were signed for (auth.cuh WRONG_GENESIS), so a different one is
  // reported (status 2 and the new id) rather than run.
  if (!tc::runtime::genesis(authority,size,MARKET,roots_ref(),members,endpoints[who].crypto,hot,grant) ||
      !term_fixed_authority(members)) return;
  if (!equal(members.genesis,genesis,32)) { auth::write32(out,2); copy32(out+4,members.genesis); return; }
  if (who<N) {
    if (local_key || !nodisk_fresh[who] || !hot_granted(members,who,HOT_VOTES)) return;
    if (!equal(keys[who].public_key,members.hot[who],32)) return;
#else
  // Why a description is refused, for the driver (cb_term_funded_stream_gpu.identity): 3 its length is not one this
  // cubin takes (tc::runtime::ROOTS root keys, the committee and its grants, then an optional SLH and deprecation
  // section: runtime/genesis.cuh description_sections), 4 its configuration or hot-key grants do not check, 5 its
  // genesis id is not the one the corpus names; 1 anything else.
  {
    const uint8_t *slh, *deprecation, *identity;
    if (!tc::runtime::description_sections(authority,size,tc::runtime::genesis_base_length(authority,size),slh,
                                           deprecation,identity)) { auth::write32(out,3); return; }
  }
  if (!tc::runtime::genesis(authority,size,MARKET,roots_ref(),members,endpoints[who].crypto,hot,grant)) {
    auth::write32(out,4); return;
  }
  if (!equal(members.genesis,genesis,32)) { auth::write32(out,5); return; }
  if (!term_fixed_authority(members)) return;
  if (who<N) {
    if (!local_key || !hot_granted(members,who,HOT_VOTES)) return;
    hot_derive(local_key,members.configuration,who,keys[who],hot);
    if (!equal(keys[who].public_key,members.hot[who],32)) return;
#endif
    copy32(out+4,members.hot[who]);
  } else {
    if (local_key) return;
    for (uint32_t i=0;i<32;++i) out[4+i]=0;
  }
  auth::write32(out,0);
}
// Ring mode: the host configured exactly the R slots; keep each slot's configuration for the ranges that take
// it later (range_ring::configure).
TC_FN bool ring_configured(uint32_t count) {
#if TC_CB_TERM_RANGE_RING
  if (!RANGE_RING_ON) return true;
  if (count != range_ring::slots) return false;
  for (uint32_t k = 0; k < count; ++k) {
    range_ring::cfg_counts[k] = state.counts[k]; range_ring::cfg_sizes[k] = state.sizes[k];
    range_ring::cfg_offsets[k] = state.offsets[k];
  }
#endif
  return true;
}
extern "C" __global__ void tc_term_funded_source(uint32_t who,uint32_t count,const uint32_t* metadata,
                                                const uint8_t* source,uint64_t bytes,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=1;
  if (who>=PEERS || !hosted(who) || !count || count>MAX_RANGES || state.configured || bool(source)!=(who==0)) return;
  uint64_t offset=0;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  uint64_t execution_offset=0;
  uint32_t execution_max=0;
#endif
  for (uint32_t k=0;k<count;++k) {
    const uint32_t n=metadata[2*k], size=metadata[2*k+1];
    if (!n || n>batch::MAX || size<8+8ull*n || size>batch::WIRE_BYTES || offset+size>UINT32_MAX) return;
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
    arrival::byte_caps[k] = size;
#endif
    state.counts[k]=n; state.sizes[k]=size; state.offsets[k]=uint32_t(offset); offset+=size;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    const uint64_t aligned=(uint64_t(size)+15)&~15ull;
    state.execution_offsets[k]=execution_offset<=UINT32_MAX ? uint32_t(execution_offset) : 0u;
    execution_offset+=aligned;
    if (aligned>execution_max) execution_max=uint32_t(aligned);
#endif
  }
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  state.execution_bytes=execution_offset;
  state.execution_max_size=execution_max;
#endif
  if (offset!=bytes) return;
  if (!ring_configured(count)) return;
  state.source=source; state.count=RANGE_RING_ON ? range_ring::OPEN_COUNT : count; state.configured=1; out[0]=0;
}
extern "C" __global__ void tc_term_funded_source_ring(uint32_t who,uint32_t count,const uint32_t* metadata,
                                                      const uint8_t* source,uint64_t bytes,
                                                      uint32_t slots,uint32_t stride,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=1;
  if (who!=0 || !hosted(who) || !count || count>MAX_RANGES || state.configured || !source ||
      slots<32 || (stride&15) || bytes!=uint64_t(slots)*stride ||
      uint64_t(slots)*stride>UINT32_MAX || (reinterpret_cast<uint64_t>(source)&15)) return;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  uint64_t execution_offset=0;
  uint32_t execution_max=0;
#endif
  for (uint32_t k=0;k<count;++k) {
    const uint32_t n=metadata[2*k], size=metadata[2*k+1];
    if (!n || n>batch::MAX || size<8+8ull*n || size>batch::WIRE_BYTES || size>stride) return;
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
    arrival::byte_caps[k] = size;
#endif
    state.counts[k]=n; state.sizes[k]=size;
    state.offsets[k]=uint32_t(uint64_t(k % slots) * stride);
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    const uint64_t aligned=(uint64_t(size)+15)&~15ull;
    state.execution_offsets[k]=execution_offset<=UINT32_MAX ? uint32_t(execution_offset) : 0u;
    execution_offset+=aligned;
    if (aligned>execution_max) execution_max=uint32_t(aligned);
#endif
  }
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  state.execution_bytes=execution_offset;
  state.execution_max_size=execution_max;
#endif
  if (!ring_configured(count)) return;
  state.source=source; state.source_slots=slots; state.source_stride=stride;
  state.count=RANGE_RING_ON ? range_ring::OPEN_COUNT : count; state.configured=1; out[0]=0;
}
extern "C" __global__ void tc_term_funded_local_mode(uint32_t enabled) {
  if (blockIdx.x || threadIdx.x || !state.source || !state.configured) return;
  state.local_delivery = enabled != 0;
  if (state.local_delivery)  // ring: the R slots (a range taking a slot later is laid out then)
    for (uint32_t k = 0; k < range_ring::configured(state.count); ++k) state.send_next[k][0] = transport::count(state.sizes[k]);
}
TC_FN void rx_tolerate() {
  if (!rx_dropped++) {
    const auto* b=endpoints[live.who].frame.bytes;
    const uint32_t k=rxd_range<live.count ? rxd_range : 0;
    rx_first_drop[0]=rxd_kind; rx_first_drop[1]=rxd_range; rx_first_drop[2]=auth::read32(b+42);
    rx_first_drop[3]=auth::read32(b+58); rx_first_drop[4]=auth::read32(b+62); rx_first_drop[5]=auth::read32(b+90);
    rx_first_drop[6]=auth::read32(b+94); rx_first_drop[7]=state.counts[k]; rx_first_drop[8]=state.sizes[k];
#if TC_CB_TERM_ARRIVAL
    rx_first_drop[9]=arrival::widths[k];
#endif
  }
}
// Every mode: [0] body-lane frames dropped, [1] control-lane datagrams dropped.
extern "C" __global__ void tc_term_rx_drops(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=rx_dropped; out[1]=control_rx_dropped;
}
#if TC_CB_TERM_ARRIVAL  // closed by the #endif after the arrival stall dump below
extern "C" __global__ void tc_term_arrival_rx_drops(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=rx_dropped;
  for (uint32_t i=0;i<10;++i) out[1+i]=rx_first_drop[i];
}
// Diagnostic, read once when an endpoint times out (the driver's stall dump; 1,024 words). [0] who,
// [1] known anchors, [2] live.count, [3] published, [4] verified_commit, [5] live.seen, [6] next_archive,
// [7] cursor.k, [8] cursor.index, [9] cursor.position, [10] packed frames received, [11] packed frames
// sent, [12] rx_dropped, [13] stale_bodies, [14] root_rejected, [15] taken, [16] frames, [17] wants,
// [18] short_closes, [19] closes, [20] close_attempts, [21] rewind_floor, [22] first_unsent,
// [23] verified, [24] gap_floor, [25] receive_hint, [26] lookup slot, [27] snapshot_cap.
// From 32: 24 ranges from (first not durable on a follower, verified_commit on the leader) minus 2,
// 8 words each: k; widths | caps << 32; counts | sizes << 32; flags (1 got, 2 known, 4 verified, 8 made,
// 16 durable, 32 fixed layout); arrived | received_prefix << 32 (leader); send_next of validators 1-3
// (21 bits each); bulk_phase of validators 1-3 (8 bits each) | first_sent bit 32; request_at.
// From 256: every wire slot (at most 96), 8 words: state | kind << 32; source | pins << 32; id range |
// id width << 32; total | received << 32; count; generation; held fragments | wire frames << 32; touched.
extern "C" __global__ void tc_term_arrival_stall_dump(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i=0;i<1024;++i) out[i]=0;
  out[0]=live.who; out[1]=arrival::known_anchors(); out[2]=live.count; out[3]=live.published;
  out[4]=live.verified_commit; out[5]=live.seen; out[6]=state.next_archive; out[7]=arrival::cursor.k;
  out[8]=arrival::cursor.index; out[9]=arrival::cursor.position;
#if TC_CB_TERM_EXTERNAL_API
  out[10]=body_pack::received; out[11]=body_pack::sent;
#endif
  out[12]=rx_dropped; out[13]=arrival::stale_bodies; out[14]=state.root_rejected; out[15]=state.taken;
  out[16]=state.frames; out[17]=state.wants; out[18]=arrival::short_closes; out[19]=arrival::closes;
  out[20]=arrival::close_attempts; out[21]=rewind_floor; out[22]=state.first_unsent; out[23]=state.verified;
  out[24]=state.gap_floor; out[25]=state.receive_hint; out[26]=lookup.slot; out[27]=snapshot_cap;
#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_API_GRID_RX
  // The start-up hang: the leader's intake hand-off at the stall. [28] rx_wait |
  // rx_lease << 8 | rx_error << 16 | head disposition << 24; [29] the request ring's visible head; [30] the
  // datagrams the API receiver accepted; [31] the ones it rejected.
  if (!live.who && api_source::ingress) {
    out[28]=uint64_t(atomicAdd(&api_source::rx_wait,0u)) | uint64_t(atomicAdd(&api_source::rx_lease,0u))<<8 |
            uint64_t(atomicAdd(&api_source::rx_error,0u))<<16;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
    out[28]|=uint64_t(arrival::head_disposition())<<24;
#endif
    out[29]=bridge::load_volatile(endpoints[0].wire.in_head[1]);
    out[30]=api_source::received_packets; out[31]=api_source::rejected;
  }
#endif
  const uint32_t base=live.who ? state.next_archive : live.verified_commit;
  const uint32_t first=base>2 ? base-2 : 0;
  for (uint32_t i=0;i<24;++i) {
    const uint32_t k=first+i;
    if (k>=state.count) break;
    uint64_t* w=out+32+8*i;
    w[0]=k; w[1]=arrival::widths[k]|(uint64_t(arrival::caps[k])<<32);
    w[2]=state.counts[k]|(uint64_t(state.sizes[k])<<32);
    w[3]=(live.got[k]?1:0)|(arrival::known(k)?2:0)|(state.verified_at[k]?4:0)|(arrival::made[k]?8:0)|
         (state.durable_at[k]?16:0);
#if TC_CB_TERM_EXTERNAL_API
    w[3]|=api_source::fixed_layout[k]?32:0;
    w[4]=api_source::arrived[k];
#if TC_CB_TERM_API_GRID_RX
    w[4]|=uint64_t(api_source::received_prefix[k])<<32;
#endif
#endif
    w[5]=(state.send_next[k][1]&0x1fffff)|(uint64_t(state.send_next[k][2]&0x1fffff)<<21)|
         (uint64_t(state.send_next[k][3]&0x1fffff)<<42);
    w[6]=(bulk_phase[k][1]&0xff)|((bulk_phase[k][2]&0xff)<<8)|((bulk_phase[k][3]&0xff)<<16)|
         (uint64_t(state.first_sent[k]?1:0)<<32);
    w[7]=state.request_at[k];
  }
  if (live.who>=N) return;
  for (uint32_t s=0;s<batch::WIRE_SLOTS_ && s<96;++s) {
    const auto& e=batch::tc_wire[live.who][s];
    uint64_t* w=out+256+8*s;
    w[0]=e.state|(uint64_t(e.kind)<<32); w[1]=e.source|(uint64_t(e.pins)<<32);
    w[2]=auth::read32(e.id)|(uint64_t(auth::read32(e.id+4))<<32);
    w[3]=e.total|(uint64_t(e.received)<<32); w[4]=e.count; w[5]=e.generation;
    uint32_t held=0;
    for (uint32_t j=0;j<batch::WIRE_WORDS;++j) held+=__popcll(e.present[j]);
    w[6]=held|(uint64_t(batch::wire_frames(e.total))<<32); w[7]=e.touched;
  }
}
#endif
TC_FN void local_body(uint32_t k, uint32_t& slot) {
  if (k >= live.published) {
#if TC_CB_TERM_EXTERNAL_API
    // A complete, immutable API body can be hashed and archived earlier. The
    // signed proposal still gates progress(), PREPARE and execution preview.
#if TC_CB_TERM_ARRIVAL
    // Arrival: this verify is where the leader makes range k's root, so every complete range inside
    // the fanout window is verified whether or not lookahead is on.
    if (!(api_source::body_lookahead || arrival::enabled) || k>=fanout_limit() || !api_source::ready(k)) return;
#else
    if (!api_source::body_lookahead || k>=fanout_limit() || !api_source::ready(k)) return;
#endif
#else
    return;
#endif
  }
  const auto* source = state.source + state.offsets[k];
  if (auth::read32(source) != batch::BODY_KEPT || auth::read32(source + 4) != state.counts[k]) {
    live.error = 30;
    return;
  }
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  if (!spill_room(k)) return;
#endif
#if TC_CBC_LARGE_BODY
  constexpr uint32_t slots = batch::WIRE_SLOTS - 1;
#else
  constexpr uint32_t slots = batch::WIRE_SLOTS;
#endif
  for (uint32_t s = 0; s < slots; ++s) {
    auto& entry = batch::tc_wire[0][s];
    if (entry.pins || entry.generation == UINT64_MAX || (entry.state != batch::W_FREE && entry.state != batch::W_HELD))
      continue;
#if TC_CBC_LARGE_BODY
    entry.catchup_body = nullptr;
#endif
    entry.source = entry.received = entry.admitted = entry.kept_bytes = entry.deferred = 0;
    entry.kind = batch::BODY_KEPT;
    entry.count = state.counts[k];
    entry.total = state.sizes[k];
    entry.state = batch::W_JOB;
    ++entry.generation;
    copy32(entry.id, body_id(k));
    slot = s;
    return;
  }
}
TC_FN void select_body(uint32_t next, uint32_t& slot, uint32_t& k) {
  slot=batch::WIRE_SLOTS;
  if (state.local_delivery) { k=next; local_body(k,slot); return; }
  for (uint32_t s=0;s<batch::WIRE_SLOTS;++s) {
    auto& entry=batch::tc_wire[live.who][s];
    // Discard a malformed header with no verified bytes, permitting a resend.
    if (state.reserve_gap && entry.state==batch::W_EMPTY && !entry.pins) entry.state=batch::W_FREE;
    if (entry.state!=batch::W_DONE) continue;
    k=find_root(entry.id);
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
    bool extent_ok = k < open_count() && entry.total == state.sizes[k];
    if (k < open_count() && arrival::mixed(k))
      extent_ok = entry.total > batch::BODY_HEAD && entry.total <= arrival::byte_caps[k];
#endif
    if (k>=open_count() || entry.kind!=batch::BODY_KEPT ||
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
        !extent_ok ||
#else
        entry.total!=state.sizes[k] ||
#endif
        entry.count!=state.counts[k] || state.verified_at[k]) { entry.state=batch::W_FREE; ++state.root_rejected; continue; }
#if TC_CB_TERM_ARRIVAL
    // A complete body waits for its proposal: its root is checked against the leader's statement.
    if (arrival::enabled && !arrival::known(k)) continue;
    if (arrival::enabled && k==arrival::forge_range && !arrival::forge_sent && entry.total) {
      entry.data()[entry.total-1]^=1;  // test only: tc_term_arrival_forge
      arrival::forge_sent=1;
    }
#endif
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    if (!spill_room(k)) continue;
#endif
    slot=s; entry.state=batch::W_JOB; return;
  }
}
#if TC_CB_TERM_ARRIVAL
// Diagnostic (section 14): the first body whose recomputed root differs from its range's root is kept
// here (range, size, both roots, its first MISMATCH_KEPT bytes) for the stall dump; nothing reads it.
constexpr uint32_t MISMATCH_KEPT=16384;
__device__ uint32_t mismatch_kept, mismatch_range, mismatch_total;
__device__ uint8_t mismatch_roots[2][32], mismatch_body[MISMATCH_KEPT];
extern "C" __global__ void tc_term_arrival_mismatch(uint8_t* out) {
  const uint32_t t=blockIdx.x*blockDim.x+threadIdx.x;
  if (!t) { auth::write32(out,mismatch_kept); auth::write32(out+4,mismatch_range); auth::write32(out+8,mismatch_total); }
  if (t<64) out[16+t]=mismatch_roots[t/32][t%32];
  for (uint32_t i=t;i<MISMATCH_KEPT;i+=blockDim.x*gridDim.x) out[80+i]=mismatch_body[i];
}
#endif
#if TC_CB_PROJECT_SEALED_LEADER
#if !TC_CB_TERM_ACK_LOOKAHEAD || !TC_CB_TERM_ARRIVAL || !TC_CB_TERM_EXTERNAL_API
#error "sealed leader projection needs live arrival and the lookahead mailbox"
#endif
TC_FN void project_sealed_leader_body(uint32_t k);
#endif
TC_FN void install_body(uint32_t k, uint32_t s, uint32_t bad, uint32_t bytes, const uint8_t* root,
                        bool orig_checked_in_leaves = false) {
  auto& entry=batch::tc_wire[live.who][s];
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(k) && !bad) {
    // The orders root binds the signed records. Check the canonical physical index
    // and complete coverage separately before accepting an unknown native extent.
    bad |= uint64_t(batch::BODY_HEAD) + 8ull * entry.count + bytes != entry.total;
    if (!orig_checked_in_leaves)
      for (uint32_t i = 0; i < entry.count && !bad; ++i) bad |= entry.orig[i] != i;
  }
#endif
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) {
    // Leader: the root it just computed from the bytes it placed becomes range k's root, and the
    // anchor chain extends to k+1. Everyone: the root recomputed here must equal range k's root.
    // With the ingress root on, the chain usually already reaches k+1 and this is the leader's own
    // second computation, compared below like a follower's.
    if (!bad && state.local_delivery && !arrival::extend_from_verify(k, root)) { live.error=120; return; }
#if TC_ARRIVAL_MUTANT_NO_ROOT
    // Deliberately broken build (docs section 7): installs without comparing the recomputed root.
    const bool same=!bad && arrival::known(k);
#else
    const bool same=!bad && arrival::known(k) && equal(root,live.ranges[k].orders,32);
#endif
    if (!same) {
      if (!bad && arrival::known(k) && !mismatch_kept) {
        mismatch_kept=1; mismatch_range=k; mismatch_total=entry.total;
        copy32(mismatch_roots[0],root); copy32(mismatch_roots[1],live.ranges[k].orders);
        const auto* data=entry.data();
        for (uint32_t i=0;i<entry.total && i<MISMATCH_KEPT;++i) mismatch_body[i]=data[i];
      }
      entry.state=batch::W_FREE; ++state.root_rejected;
      if (!bad) ++arrival::root_mismatch;
      if (state.local_delivery) live.error=31;
      return;
    }
  } else
#endif
  if (bad || !equal(root,entry.id,32)) {
    entry.state=batch::W_FREE; ++state.root_rejected;
    if (state.local_delivery) live.error=31;
    return;
  }
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
  // Both the signed proposal and the complete independently checked native body
  // are now held. Earlier fragments and archive drafts do not publish this size.
  if (arrival::mixed(k) && !state.local_delivery) state.sizes[k] = entry.total;
#endif
  entry.admitted=entry.count; entry.kept_bytes=bytes; entry.number_base=batch::NO_NUMBER;
  copy32(entry.root,root); entry.state=batch::W_HELD;
  auto& part=live.part[k]; part.admitted=part.count=entry.count; part.bytes=entry.kept_bytes; copy32(part.root,entry.root);
  auto& e=endpoints[live.who];
  if (!term_body::acquire(members,MARKET,live.who,1,live.anchors[k],live.ranges[k],&part,nullptr,1,
                          live.held[k],e.tree,e.crypto) || !term_body::seal(live.held[k],live.ranges[k],live.seals[k])) {
    live.error=22; return;
  }
  state.slot[k]=s; state.generation[k]=entry.generation; state.received_at[k]=entry.pad2;
  state.verified_at[k]=now_ns(); ++state.verified;
#if TC_CB_PROJECT_SEALED_LEADER
  project_sealed_leader_body(k);
#endif
  if (k+1>recovery::verified_end) recovery::verified_end=k+1;
  if (state.local_delivery) ++state.local_next;
}
#if TC_CB_TERM_BATCH_BODY_VERIFY
constexpr uint32_t BODY_JOBS=4;
struct BodyJob {
  uint32_t slot, range, bad, bytes, tiled;
  uint8_t root[32], a[batch::MAX/2+1][32], b[batch::MAX/2+1][32];
};
__device__ BodyJob body_jobs[BODY_JOBS];
__device__ uint32_t body_job_count;
__device__ bool archive_draft_open, leader_archive_drafts;
#if TC_CB_TERM_TAP1_RX
TC_FN void tap1_bind_wait_echo(uint32_t k, uint32_t slot, uint64_t generation,
                               uint32_t bytes, const uint8_t* native);
#include "core_b_term_tap1_draft_fixture.cuh"
#endif

#if TC_CB_TERM_EXTERNAL_API
extern "C" __global__ void tc_term_funded_leader_archive_drafts() {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !state.local_delivery || !state.parallel_archive || !api_source::ingress ||
      state.verified || api_source::accepted) { live.error=54; return; }
  leader_archive_drafts=true;
}
#endif

TC_FN void select_body_wave(uint32_t limit) {
  body_job_count=0;
  for (uint32_t j=0;j<BODY_JOBS && j<limit;++j) {
    auto& check=body_jobs[j];
    select_body(state.local_next+j,check.slot,check.range);
    if (check.slot==batch::WIRE_SLOTS) break;
    bool duplicate=false;
    for (uint32_t h=0;h<j;++h) duplicate |= body_jobs[h].range==check.range;
    if (duplicate) {
      batch::tc_wire[live.who][check.slot].state=batch::W_FREE;
      ++state.root_rejected;
      break;
    }
    check.bad=check.bytes=check.tiled=0;
    ++body_job_count;
  }
}
// A W_JOB slot stays frozen through the asynchronous archive check. The last
// tile promotes unpaired nodes through the same levels as wire_tree.
constexpr uint32_t ROOT_TILE=64, ROOT_TILES_PER_JOB=128;
__device__ uint64_t tiled_bodies;
extern "C" __global__ void tc_term_funded_archive_tiles() {
  const uint32_t j=blockIdx.x/ROOT_TILES_PER_JOB, t=blockIdx.x%ROOT_TILES_PER_JOB, lane=threadIdx.x;
  if (j>=body_job_count || !archive_draft_open || blockDim.x!=ROOT_TILE) return;
  auto& job=body_jobs[j];
  auto& entry=batch::tc_wire[live.who][job.slot];
#if TC_CB_TERM_TAP1_RX
  if (tap1_rx::needs_restore(job.slot,job.range,entry)) {
    if (!lane) atomicOr(&job.bad,1u);
    return;
  }
#endif
  const uint32_t first=t*ROOT_TILE;
  if (entry.state!=batch::W_JOB || entry.count<ROOT_TILE ||
      entry.count>ROOT_TILE*ROOT_TILES_PER_JOB || first>=entry.count) return;
  __shared__ uint8_t tree[2*ROOT_TILE][32];
  __shared__ uint32_t sizes[ROOT_TILE];
  // The leader's draft reads the same immutable ingress body. The archive
  // check still copies those bytes into the wire slot before installing it.
  const auto* body=state.local_delivery ? state.source+state.offsets[job.range] : entry.data();
  const uint32_t count=min(ROOT_TILE,entry.count-first);
  const uint32_t i=first+lane;
  if (!t && !lane) job.tiled=1;
  sizes[lane]=lane<count ? batch::verify_kept_leaf(entry,i,body) : 0;
  if (__syncthreads_count(sizes[lane]!=0)!=count) {
    if (!lane) atomicOr(&job.bad,1u);
    return;
  }
  if (lane<count) proposal::copy(tree[ROOT_TILE+lane],entry.leaves[i],32);
  uint32_t active=count;
  for (uint32_t width=ROOT_TILE/2; width; width/=2) {
    __syncthreads();
    if (lane<width) {
      const uint32_t at=width+lane;
      if (2*lane+1<active) proposal::hash_pair(tree[2*at],tree[2*at+1],tree[at]);
      else if (2*lane<active) proposal::copy(tree[at],tree[2*at],32);
      sizes[lane]+=sizes[lane+width];
    }
    active=(active+1)/2;
  }
#if TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_MAILBOX_BODY_GROUPS
  namespace mb = tc::consensus::coreb::live_mailbox;
  static_assert(ROOT_TILE == 2 * mb::REPLY_ROWS);
  if (state.execution_groups && lane < 2 && lane * mb::REPLY_ROWS < count) {
    uint8_t* group = state.execution_groups + uint64_t(job.range) * mb::REPLY_GROUP_BYTES
                    + 32 * (first / mb::REPLY_ROWS + lane);
    proposal::copy(group, tree[2 + lane], 32);
  }
#endif
  if (!lane) {
    proposal::copy(job.a[t],tree[1],32);
    atomicAdd(&job.bytes,sizes[0]);
  }
}
extern "C" __global__ void tc_term_funded_tiled_count(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out=tiled_bodies;
}
// Only the complete strided walk below owns the original-index predicate.
TC_FN bool check_orig_in_leaves(const BodyJob& job) {
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
  return !job.tiled && arrival::mixed(job.range);
#else
  return false;
#endif
}
// Every selected body is frozen in W_JOB until the owner installs the seal.
__device__ void verify_body_wave(parallel::GridGroup g) {
  const uint32_t jobs=body_job_count;
  if (!jobs) return;
  const uint32_t job_index=g.rank()%jobs, lane=g.rank()/jobs;
  const uint32_t lanes=(g.size()+jobs-1-job_index)/jobs;
  auto& check=body_jobs[job_index];
  auto& entry=batch::tc_wire[live.who][check.slot];
  if (state.local_delivery) {
    const auto* src=state.source+state.offsets[check.range];
    auto* dst=entry.data();
    for (uint32_t i=lane;i<entry.total;i+=lanes) dst[i]=src[i];
    if (!lane) entry.pad2=now_ns();
    g.sync();
  }
#if TC_CB_TERM_TAP1_RX
  if (tap1_rx::needs_restore(check.slot,check.range,entry)) {
    if (!lane) atomicOr(&check.bad,1u);
  } else
#endif
  if (!check.tiled)
    batch::verify_kept_leaves(entry,check.bad,check.bytes,lane,lanes,check_orig_in_leaves(check));
  g.sync();
  if (blockIdx.x<jobs) {
    auto& job=body_jobs[blockIdx.x];
    const auto& body=batch::tc_wire[live.who][job.slot];
    const parallel::BlockGroup block{};
    if (!job.bad) {
      if (job.tiled)
        batch::wire_tree(job.a,(body.count+ROOT_TILE-1)/ROOT_TILE,job.b,job.a,job.root,
                         block.rank(),block.size(),block);
      else batch::wire_tree(body.leaves,body.count,job.a,job.b,job.root,block.rank(),block.size(),block);
    }
  }
  g.sync();
  if (!g.rank()) for (uint32_t j=0;j<jobs && !live.error;++j) {
    const auto& job=body_jobs[j];
    install_body(job.range,job.slot,job.bad,job.bytes,job.root,check_orig_in_leaves(job));
    if (job.tiled && state.verified_at[job.range]) {
      ++tiled_bodies;
#if TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_MAILBOX_BODY_GROUPS
      if (state.execution_groups && state.slot[job.range] == job.slot)
        state.execution_group_generation[job.range] = state.generation[job.range];
#endif
    }
  }
}
#endif
// Rank zero assigns the verified store slot. Followers need the native wire
// path. The origin can copy its immutable source on-device before verification.
extern "C" __global__ void tc_term_funded_verify() {
  parallel::GridGroup g{nullptr};
  if (live.who>=N || live.error) return;
#if TC_CB_TERM_BATCH_BODY_VERIFY
#if TC_CB_TERM_TAP1_RX
  if (tap1_rx::pool) return; // This follower uses only the guarded draft owner.
#endif
  if (archive_draft_open) return;
  if (!g.rank()) select_body_wave(gridDim.x);
  g.sync();
  verify_body_wave(g);
#else
  auto& j=batch::tc_batch;
  if (!g.rank()) {
    select_body(state.local_next,state.verifying,state.verifying_range);
    if (state.verifying!=batch::WIRE_SLOTS) {
      j.wire=&batch::tc_wire[live.who][state.verifying];
      j.wire_bad=j.wire_bytes=0;
    }
  }
  g.sync();
  if (state.verifying==batch::WIRE_SLOTS) return;
  if (state.local_delivery) {
    auto& entry = batch::tc_wire[0][state.verifying];
    auto* dst = entry.data();
    const auto* src = state.source + state.offsets[state.verifying_range];
    for (uint32_t i = g.rank(); i < entry.total; i += g.size()) dst[i] = src[i];
    g.sync();
    if (!g.rank()) entry.pad2 = now_ns();
  }
  batch::run_verify<int>(g);
  if (!g.rank()) install_body(state.verifying_range,state.verifying,j.wire_bad,j.wire_bytes,j.wire_root);
#endif
}
extern "C" __global__ void tc_term_funded_pending(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=0;
  uint32_t k=state.next_archive;
  if (state.parallel_archive) {
    while (k<open_count() && (!state.verified_at[k] || state.archive_posted[k])) ++k;
  }
  if (live.who>=N || k>=open_count() || !state.verified_at[k]) return;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  if (!spill_room(k)) return;
#endif
  const auto& entry=batch::tc_wire[live.who][state.slot[k]];
  if (!term_body::seal(live.held[k],live.ranges[k],live.seals[k])) { live.error=23; return; }
  if (state.parallel_archive) state.archive_posted[k]=1;
  out[0]=k+1; out[1]=state.generation[k]; out[2]=entry.total; out[3]=reinterpret_cast<uint64_t>(entry.data());
}
#if TC_CB_TERM_EXTERNAL_API
// Each comparison uses the immutable bytes named by the GPU archive draft.
struct ArchiveWaitEcho {
  uint64_t ready, index, generation, bytes, verdict;
  uint64_t reserved[11];
};
static_assert(sizeof(ArchiveWaitEcho)==128);

struct ArchiveEchoJob {
  const uint8_t* native;
  uint64_t generation, complete, started_at, checked_at;
  uint32_t slot, bytes, failed;
};

__device__ bool archive_wait_echo;
__device__ RangeArray<ArchiveEchoJob> archive_echo_jobs;

#if TC_CB_TERM_TAP1_RX
TC_FN void tap1_bind_wait_echo(uint32_t k, uint32_t slot, uint64_t generation,
                               uint32_t bytes, const uint8_t* native) {
  if (archive_wait_echo && k) archive_echo_jobs[k]={native,generation,0,0,0,slot,bytes,0};
}
#endif
extern "C" __global__ void tc_term_funded_wait_echo_enable() {
  if (blockIdx.x || threadIdx.x || live.who>=N) return;
  if (state.verified || !state.parallel_archive) { live.error=82; return; }
  archive_wait_echo=true;
}

#endif
#if TC_CB_TERM_BATCH_BODY_VERIFY
extern "C" __global__ void tc_term_funded_archive_drafts(uint64_t* out, uint32_t capacity) {
  if (blockIdx.x || threadIdx.x || !capacity) return;
  out[0] = 0;
  if (live.who >= N || live.error || (state.local_delivery && !leader_archive_drafts) ||
      !state.parallel_archive || archive_draft_open) return;
  select_body_wave(capacity);
  archive_draft_open = body_job_count != 0;
  for (uint32_t j = 0; j < body_job_count; ++j, out += 4) {
    const auto& job = body_jobs[j];
    const auto& entry = batch::tc_wire[live.who][job.slot];
    out[0] = job.range + 1;
    out[1] = entry.generation;
    out[2] = entry.total;
    // The leader freezes the complete ingress body in select_body. The
    // verifier copies it to its own wire slot while the archive reads that
    // same immutable source. body_ack still compares every byte after fsync.
    const auto* source = state.local_delivery ? state.source + state.offsets[job.range] : entry.data();
#if TC_CB_TERM_TAP1_RX
    if (tap1_rx::needs_restore(job.slot,job.range,entry)) { out[3]=0; continue; }
#endif
    out[3] = reinterpret_cast<uint64_t>(source);
#if TC_CB_TERM_EXTERNAL_API
#if TC_CB_TERM_TAP1_RX
    tap1_bind_wait_echo(job.range,job.slot,entry.generation,entry.total,source);
#else
    if (archive_wait_echo && job.range) {
      archive_echo_jobs[job.range]={source,entry.generation,0,0,0,job.slot,entry.total,0};
    }
#endif
#endif
  }
  if (body_job_count < capacity) out[0] = 0;
}
#if TC_TERM_NODISK
__device__ uint32_t nodisk_bodies;  // TC_TERM_NODISK: bodies count from verification (nodisk_advance)
#if TC_CB_TERM_DURABLE_EXEC_SPILL
// The execution module reads each committed body from the spill (live_source, item.body). With the ring
// nothing echoes the archive back, so the verification wave itself copies each body it accepted, from the
// verified slot (native bytes, after any TAP1 restore), before the owner can count the body.
__device__ __noinline__ void nodisk_spill(parallel::GridGroup g) {
  g.sync();
  for (uint32_t j=0;j<body_job_count;++j) {
    const auto& job=body_jobs[j];
    const auto& entry=batch::tc_wire[live.who][job.slot];
    if (live.error || !state.verified_at[job.range] || state.slot[job.range]!=job.slot ||
        state.generation[job.range]!=entry.generation || entry.total!=state.sizes[job.range]) continue;
    const auto* from=entry.data();
    auto* to=state.execution_slot(job.range);
    for (uint32_t i=g.rank();i<entry.total;i+=g.size()) to[i]=from[i];
  }
  g.sync();
}
#endif
#endif
extern "C" __global__ void tc_term_funded_archive_check(uint64_t* accepted) {
  parallel::GridGroup g{nullptr};
  if (!archive_draft_open) {
    if (!g.rank()) *accepted = 0;
    return;
  }
  verify_body_wave(g);
#if TC_TERM_NODISK && TC_CB_TERM_DURABLE_EXEC_SPILL
  if (nodisk_bodies && state.execution_archive) nodisk_spill(g);
#endif
  if (g.rank()) return;
  uint64_t verified = 0;
  for (uint32_t j = 0; j < body_job_count; ++j) {
    const auto& job = body_jobs[j];
    const auto& entry = batch::tc_wire[live.who][job.slot];
    if (!live.error && state.verified_at[job.range] && state.slot[job.range] == job.slot &&
        state.generation[job.range] == entry.generation && !state.archive_posted[job.range]) {
      state.archive_posted[job.range] = 1;
      verified |= uint64_t(1) << j;
    }
  }
  archive_draft_open = false;
  *accepted = verified;
}
#endif
extern "C" __global__ void tc_term_funded_archive_mode(uint32_t enabled) {
  if (!blockIdx.x && !threadIdx.x && state.configured) state.parallel_archive=enabled!=0;
}
#if TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_MAILBOX_BODY_GROUPS
extern "C" __global__ void tc_term_funded_execution_groups(uint8_t* groups, uint64_t bytes,
                                                            uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  namespace mb = tc::consensus::coreb::live_mailbox;
  out[0]=0;
  if (live.who || !state.configured || !state.local_delivery || state.verified ||
      state.execution_groups || !groups || bytes != uint64_t(live.count) * mb::REPLY_GROUP_BYTES) return;
  state.execution_groups=groups;
  out[0]=1;
}
#endif
#if TC_CB_TERM_DURABLE_EXEC_SPILL
extern "C" __global__ void tc_term_funded_execution_archive(uint8_t* archive,uint64_t size) {
  if (blockIdx.x || threadIdx.x || live.who>=N || !state.configured || state.verified || state.execution_archive) return;
  if (!archive || size!=state.execution_bytes || state.execution_bytes>UINT32_MAX || (reinterpret_cast<uint64_t>(archive)&15)) { live.error=55; return; }
  state.execution_archive=archive;
}
extern "C" __global__ void tc_term_funded_execution_archive_ring(uint8_t* archive,uint64_t size,
                                                                 uint32_t slots,uint32_t stride,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (out) out[0]=0;
  if (live.who>=N || !state.configured || state.verified || state.execution_archive) return;
  if (!archive || slots<16 || (stride&15) || stride<state.execution_max_size ||
      size!=uint64_t(slots)*stride || (reinterpret_cast<uint64_t>(archive)&15)) { live.error=55; return; }
  state.execution_archive=archive;
  state.spill_slots=slots;
  state.spill_stride=stride;
  state.spill_retired_item=0;
  state.spill_retired_ranges=0;
  state.spill_produced=0;
  if (out) out[0]=1;
}
#endif
TC_FN bool body_ack_candidate(uint32_t k, uint64_t generation, const uint8_t* restored, uint32_t size) {
  return live.who<N && k<open_count() && state.verified_at[k] && !state.durable_at[k] && restored &&
      (state.parallel_archive ? state.archive_posted[k] : k==state.next_archive) &&
#if TC_CB_TERM_DURABLE_EXEC_SPILL
      spill_room(k) &&
#endif
      generation==state.generation[k] && size==state.sizes[k];
}
TC_FN bool body_ack_sealed(uint32_t k, uint64_t generation) {
  return batch::tc_wire[live.who][state.slot[k]].generation==generation &&
      term_body::seal(live.held[k],live.ranges[k],live.seals[k]);
}

// The exact comparison also checks the offset and original-index tables.
TC_FN uint32_t body_ack_compare(uint32_t rank, uint32_t width, uint32_t k, const uint8_t* restored, uint32_t size) {
  const auto* held=batch::tc_wire[live.who][state.slot[k]].data();
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  auto* saved=state.execution_slot(k);
#endif
  uint32_t bad=0, tail=0;
  if (!((reinterpret_cast<uint64_t>(restored) | reinterpret_cast<uint64_t>(held)) & 15u)) {
    const auto* a=reinterpret_cast<const uint4*>(restored);
    const auto* b=reinterpret_cast<const uint4*>(held);
    for (uint32_t i=rank;i<size/16;i+=width) {
      const uint4 x=a[i], y=b[i];
      bad |= (x.x^y.x) | (x.y^y.y) | (x.z^y.z) | (x.w^y.w);
#if TC_CB_TERM_DURABLE_EXEC_SPILL
      if (saved) reinterpret_cast<uint4*>(saved)[i]=x;
#endif
    }
    tail=size&~15u;
  }
  for (uint32_t i=tail+rank;i<size;i+=width) {
    bad |= restored[i]^held[i];
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    if (saved) saved[i]=restored[i];
#endif
  }
  return bad;
}
#if TC_CB_TERM_ACK_LOOKAHEAD
namespace lookahead = tc::consensus::coreb::ack_lookahead;
__device__ lookahead::Descriptor* lookahead_bodies;

TC_FN void publish_signature_source(uint32_t k, const uint8_t* address) {
  if (!lookahead_bodies || !address || k >= lookahead::DESCRIPTORS) return;
  const auto& range = live.ranges[k];
  const uint32_t count = state.counts[k];
  if (!count || range.end <= range.begin || range.end - range.begin != count) return;
  auto& row = lookahead_bodies[k];
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(row.ready);
  if (ready.load(cuda::memory_order_relaxed)) return;
  row.address = reinterpret_cast<uint64_t>(address);
  row.begin = range.begin;
  row.count = count;
  row.size = state.sizes[k];
  ready.store(1, cuda::memory_order_release);
}

#if TC_CB_PROJECT_SEALED_LEADER
TC_FN bool uses_sealed_leader_source() {
  return !live.who && arrival::enabled && state.local_delivery && api_source::ingress &&
         state.source == api_source::ingress;
}

TC_FN void project_sealed_leader_body(uint32_t k) {
  // Only actual API ingress can supply this extent. install_body already
  // checked the canonical layout and root and sealed the receive slot.
  // The append-only extent is the one local_body reads. Exposing it here
  // lets the sink do signature math; durable_at and voting are untouched.
  if (lookahead_bodies && uses_sealed_leader_source() && api_source::ready(k))
    publish_signature_source(k, state.source + state.offsets[k]);
}
#endif

TC_FN void publish_lookahead_body(uint32_t k) {
#if TC_CB_PROJECT_SEALED_LEADER
  // Exactly one owner publishes each descriptor. The leader uses the
  // sealed ingress path and followers still use the checked disk readback.
  if (uses_sealed_leader_source()) return;
#endif
  if (state.execution_archive)
    publish_signature_source(k, state.execution_slot(k));
}
#endif

TC_FN void body_ack_advance() {
  while (state.next_archive<open_count() && state.durable_at[state.next_archive]) ++state.next_archive;
  progress();
}
#if TC_CB_TERM_EXTERNAL_API
#include "core_b_term_funded_wait_echo.cuh"
#endif
template<typename Group> __device__ void body_ack(Group g, uint32_t k, uint64_t generation, const uint8_t* restored,
                                                uint32_t size, uint64_t* out) {
  if (!g.rank()) { out[0]=0; state.ack_bad=0; }
  g.sync();
  if (!body_ack_candidate(k,generation,restored,size)) { if (!g.rank()) ++state.bad_ack; return; }
  if (!g.rank() && !body_ack_sealed(k,generation)) state.ack_bad=1;
  g.sync();
  if (body_ack_compare(g.rank(),g.size(),k,restored,size)) atomicOr(&state.ack_bad,1u);
  g.sync();
  if (!g.rank()) {
    if (state.ack_bad) { ++state.bad_ack; return; }
    state.durable_at[k]=now_ns();
#if TC_CB_TERM_ACK_LOOKAHEAD
    publish_lookahead_body(k);
#endif
    body_ack_advance(); out[0]=1;
  }
}
extern "C" __global__ void tc_term_funded_body_ack(uint32_t k,uint64_t generation,const uint8_t* restored,
                                                   uint32_t size,uint64_t* out) {
  body_ack(parallel::GridGroup{nullptr},k,generation,restored,size,out);
}
extern "C" __global__ void tc_term_funded_body_ack_block(uint32_t k,uint64_t generation,const uint8_t* restored,
                                                         uint32_t size,uint64_t* out) {
  if (!blockIdx.x) body_ack(parallel::BlockGroup{},k,generation,restored,size,out);
}

// Each mapped readback stays immutable until the owner publishes a verdict.
struct alignas(16) MappedEcho { uint64_t phase, index, generation, size; };
static_assert(sizeof(MappedEcho) == 32);
enum : uint64_t { ECHO_READY=1, ECHO_ACCEPTED=2, ECHO_REJECTED=3 };
constexpr uint32_t MAPPED_ECHO_SHARDS=3;
__device__ uint32_t mapped_echo_count;
__device__ MappedEcho* mapped_echoes[8];
__device__ bool mapped_echo_inline;
__device__ uint64_t mapped_echo_waves, mapped_echo_parallel_slots;

extern "C" __global__ void tc_term_funded_mapped_echo_setup(MappedEcho* const* slots, uint32_t count,
                                                           uint32_t inline_compare) {
  if (blockIdx.x || threadIdx.x || live.who != 0) return;
  if (!slots || !count || count>8 || !state.parallel_archive || mapped_echo_count || inline_compare>1) {
    live.error=82; return;
  }
  for (uint32_t i=0;i<count;++i) {
    if (!slots[i] || (reinterpret_cast<uint64_t>(slots[i]) & 15u)) { live.error=82; return; }
    mapped_echoes[i]=slots[i];
  }
  mapped_echo_count=count;
  mapped_echo_inline=inline_compare!=0;
}

extern "C" __global__ void tc_term_funded_mapped_echo_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=mapped_echo_waves;
  out[1]=mapped_echo_parallel_slots;
}

struct EchoCheck { uint64_t generation; uint32_t k, size, bad; };
__device__ EchoCheck mapped_checks[8];
__device__ uint32_t mapped_mask, mapped_eligible, mapped_covered;

// The first CTA freezes one plan for the lifetime of this cooperative launch.
// Duplicate logical ranges may name the same spill bytes, so use the ordinary
// sequential ACK path for that input.
__device__ __noinline__ bool plan_mapped_echoes(parallel::BlockGroup g, uint32_t mask) {
  __shared__ bool planned;
  if (!g.rank()) {
    bool duplicate=false;
    for (uint32_t bits=mask;bits;bits&=bits-1) {
      const uint32_t i=__ffs(bits)-1;
      const auto& echo=*mapped_echoes[i];
      cuda::atomic_thread_fence(cuda::memory_order_acquire,cuda::thread_scope_system);
      auto& plan=mapped_checks[i];
      plan={echo.generation, echo.index<=UINT32_MAX ? uint32_t(echo.index) : UINT32_MAX,
            echo.size<=UINT32_MAX ? uint32_t(echo.size) : 0u, 0};
      for (uint32_t prev=mask & ((1u<<i)-1);prev;prev&=prev-1) {
        const uint32_t pk=mapped_checks[__ffs(prev)-1].k;
        if (pk==plan.k || (state.spill_slots && pk%state.spill_slots==plan.k%state.spill_slots)) duplicate=true;
      }
    }
    planned=!duplicate;
    if (planned) {
      mapped_eligible=0;
      mapped_covered=0;
      for (uint32_t bits=mask;bits;bits&=bits-1) {
        const uint32_t i=__ffs(bits)-1;
        const auto& plan=mapped_checks[i];
        const auto* restored=reinterpret_cast<const uint8_t*>(mapped_echoes[i]+1);
        if (body_ack_candidate(plan.k,plan.generation,restored,plan.size) &&
            body_ack_sealed(plan.k,plan.generation)) mapped_eligible|=1u<<i;
      }
      mapped_mask=mask;
    }
  }
  g.sync();
  return planned;
}

__device__ __noinline__ void compare_mapped_echo_shard(uint32_t shard) {
  const uint32_t width=blockDim.x*MAPPED_ECHO_SHARDS, rank=shard*blockDim.x+threadIdx.x;
  for (uint32_t bits=mapped_eligible;bits;bits&=bits-1) {
    const uint32_t i=__ffs(bits)-1;
    auto& plan=mapped_checks[i];
    const auto* restored=reinterpret_cast<const uint8_t*>(mapped_echoes[i]+1);
    const uint32_t bad=body_ack_compare(rank,width,plan.k,restored,plan.size);
    if (__any_sync(0xffffffff,bad) && !(threadIdx.x%32)) atomicOr(&plan.bad,1u);
  }
  __syncthreads();
  if (!threadIdx.x) atomicOr(&mapped_covered,1u<<shard);
}

__device__ __noinline__ void finish_mapped_echoes(parallel::BlockGroup g) {
  const uint32_t mask=mapped_mask;
  if (mapped_covered!=(1u<<MAPPED_ECHO_SHARDS)-1) {
    if (!g.rank()) live.error=82;
    g.sync();
    return;
  }
  if (!g.rank()) {
    uint32_t accepted=0;
    for (uint32_t bits=mask;bits;bits&=bits-1) {
      const uint32_t i=__ffs(bits)-1;
      const auto& plan=mapped_checks[i];
      const auto* restored=reinterpret_cast<const uint8_t*>(mapped_echoes[i]+1);
      if (!live.error && (mapped_eligible & (1u<<i)) && !plan.bad &&
          body_ack_candidate(plan.k,plan.generation,restored,plan.size) &&
          body_ack_sealed(plan.k,plan.generation)) {
        state.durable_at[plan.k]=now_ns();
#if TC_CB_TERM_ACK_LOOKAHEAD
        publish_lookahead_body(plan.k);
#endif
        accepted|=1u<<i;
      } else ++state.bad_ack;
    }
    body_ack_advance();
    ++mapped_echo_waves;
    mapped_echo_parallel_slots+=__popc(mask);
    mapped_mask=0;
    for (uint32_t bits=mask;bits;bits&=bits-1) {
      const uint32_t i=__ffs(bits)-1;
      auto& echo=*mapped_echoes[i];
      cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(echo.phase)
          .store(accepted & (1u<<i) ? ECHO_ACCEPTED : ECHO_REJECTED,cuda::memory_order_release);
    }
  }
  g.sync();
}

__device__ __noinline__ void consume_mapped_body_echoes() {
  const parallel::BlockGroup group{};
  constexpr uint32_t warp_width=32;
  __shared__ uint32_t ready_mask, index, size;
  __shared__ uint64_t generation, accepted;
  if (group.rank()<warp_width) {
    bool ready=false;
    if (!live.error && group.rank()<mapped_echo_count) {
      auto& slot=*mapped_echoes[group.rank()];
      ready=cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(slot.phase)
              .load(cuda::memory_order_acquire)==ECHO_READY;
    }
    const uint32_t mask=__ballot_sync(0xffffffff,ready);
    if (!group.rank()) ready_mask=mask;
  }
  group.sync();
  if (mapped_echo_inline && ready_mask && plan_mapped_echoes(group,ready_mask)) return;
  for (uint32_t pending=ready_mask;pending;pending&=pending-1) {
    const uint32_t i=__ffs(pending)-1;
    auto& slot=*mapped_echoes[i];
    if (!group.rank()) {
      cuda::atomic_thread_fence(cuda::memory_order_acquire,cuda::thread_scope_system);
      index=slot.index<=UINT32_MAX ? uint32_t(slot.index) : UINT32_MAX;
      size=slot.size<=UINT32_MAX ? uint32_t(slot.size) : 0u;
      generation=slot.generation;
    }
    group.sync();
    const auto* restored=reinterpret_cast<const uint8_t*>(&slot+1);
    body_ack(group,index,generation,restored,size,&accepted);
    group.sync();
    if (!group.rank()) cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(slot.phase)
        .store(accepted ? ECHO_ACCEPTED : ECHO_REJECTED,cuda::memory_order_release);
  }
}
#if TC_TERM_NODISK
// ---- TC_TERM_NODISK: a body counts once this card verified it ----
// The archival frontier (next_archive, which caps seen and so PREPARE) follows verification, not the host's
// synced readback. durable_at keeps its place as prepare_after_archive's stamp and now records when the owner
// let the body through. The host still writes every posted body, in the background, from its own copy taken
// before the owner can run again (cb_term_funded_stream_gpu.py Bodies.save_available, the no-disk branch).
__device__ uint64_t nodisk_advanced;
TC_FN void nodisk_advance() {
  const uint32_t before=state.next_archive;
  while (state.next_archive<open_count() && state.verified_at[state.next_archive]) {
    if (!state.durable_at[state.next_archive]) state.durable_at[state.next_archive]=now_ns();
#if TC_CB_TERM_ACK_LOOKAHEAD
    publish_lookahead_body(state.next_archive);
#endif
    ++state.next_archive;
  }
  if (state.next_archive!=before) { nodisk_advanced+=state.next_archive-before; progress(); }
}
extern "C" __global__ void tc_term_funded_nodisk_bodies(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=0;
  if (live.who>=N || !state.configured || state.verified || !state.parallel_archive || mapped_echo_count
#if TC_CB_TERM_EXTERNAL_API
      || archive_wait_echo
#endif
      ) return;
  nodisk_bodies=1; out[0]=1;
}
extern "C" __global__ void tc_term_funded_nodisk_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  uint64_t posted=0;  // the ranges this card still holds (the range ring: the bootstrap and the retained ones)
  for (uint32_t k=0;k<open_count();k=k ? k+1 : max(1u,range_ring::held_from()))
    posted+=state.archive_posted[k]!=0;
  out[0]=nodisk_bodies; out[1]=nodisk_advanced; out[2]=state.next_archive; out[3]=posted; out[4]=state.verified;
}
#endif
// The vote writer calls this only after checking the exact journal ACK.
TC_FN bool prepare_after_archive(uint32_t end,uint32_t width) {
  if (!width || width>end || end>state.next_archive) return false;
  const uint64_t stamp=now_ns();
  for (uint32_t k=end-width;k<end;++k)
    if (!state.durable_at[k] || state.durable_at[k]>stamp || state.signed_prepare_at[k]) return false;
  for (uint32_t k=end-width;k<end;++k) state.signed_prepare_at[k]=stamp;
  return true;
}
extern "C" __global__ void tc_term_funded_signed_at(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  // Ring: n = the exported rows (range_ring::export_base); a range no longer held reads as zero.
  const uint32_t n=range_ring::export_rows(live.count), base=range_ring::export_base(live.count);
  for (uint32_t i=0;i<n;++i) {
    const uint32_t k=base+i; const bool held=range_ring::held(k);
    out[i]=held?state.signed_prepare_at[k]:0;
    out[n+i]=held?state.initial_fanout_done[k]:0;
    out[2*n+i]=held?state.received_at[k]:0;
  }
}
extern "C" __global__ void tc_term_funded_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=state.verified; out[1]=state.next_archive; out[2]=state.bad_ack; out[3]=state.root_rejected;
  out[4]=state.frames; out[5]=state.wants; out[6]=state.taken; out[7]=live.error;
  const uint32_t n=range_ring::export_rows(live.count), base=range_ring::export_base(live.count);
  for (uint32_t i=0;i<n;++i) {
    const uint32_t k=base+i; const bool held=range_ring::held(k);
    out[8+4*i]=held?state.first_sent[k]:0; out[9+4*i]=held?state.last_sent[k]:0;
    out[10+4*i]=held?state.verified_at[k]:0; out[11+4*i]=held?state.durable_at[k]:0;
  }
}
} // namespace funded
