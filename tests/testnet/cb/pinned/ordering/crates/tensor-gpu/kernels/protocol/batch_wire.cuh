#pragma once
// The batch path, slice S3: dissemination (TC_BATCH_WIRE). Included at the end
// of batch_intake.cuh. The store's types are batch_wire_store.cuh's.
//
// 1. Batch frames. A batch message travels in frames of the fragment layout under its own domain
//    ("TC/batch/v1"): id, total, index, length, then up to 1,200 payload bytes. transport::receive hands
//    every such frame here (wire_take) as it reads it from the ring, many a call, and reads the next frame
//    at once: the frame is copied into its store entry's body where it lies in the ring. A batch never
//    takes a transport assembly slot and is never hashed whole on the lane. Its requests' receive
//    positions come from the same sequence as single messages' (wire_slot): a batch completed after
//    frame message m takes the next `count` positions. The lane queues one intake job a whole batch
//    (batch_intake.cuh's job, reading the entry's offsets table) in the order batches completed.
// 2. The proposal names batches. The intake job keeps, per entry, its kept requests (kept[p]), their
//    record leaves and the RFC 6962 root over them (the fragments' tree: the same root in every validator
//    whose job kept the same requests). A leader that ordered a whole kept set, in order, sends that run
//    of its node as a reference part (kind 66): the fragment fields of a records part (index, first,
//    count, bytes, path) and, for the records, the root, the batch's id, the leader's first arrival
//    number and the batch's count. Its fragment leaf is the records part's (fragment_leaf over the root
//    as subroot), so the header and every check of it are unchanged. A follower:
//    - checks the reference against the header (fragment leaf and path to the header's root), as a
//      records part is checked; a mismatch refuses the message, as a bad records part is refused;
//    - finds a store entry of its own whose root, count and bytes are the reference's: the run is held,
//      and its events are copied from the entry on the grid (the COPY job) before the node is acted on;
//    - finds none: the part is parked; when the batch is still arriving or in its job here, it waits for
//      it; when this validator holds no batch of that id, or kept another set from it (its pool or
//      nonce state differed: another root), it asks the leader for the leader's kept set by its root (a
//      want frame, "TC/bwant/v1"; one a reference, again only when the leader sends the reference again).
//      The answer (BODY_KEPT, sent as batch frames by the leader's bulk sender, after its ANSWER job
//      gathered the kept requests) is checked by the VERIFY job (record leaves, the root, equal to the
//      named root) and then serves the parked reference as a held batch does.
//    Nothing is voted on before every run of a node is held and copied: the copy job's end makes the node
//    whole, and the node then goes through accept_message as before (its replay checks every event).
// 3. Transport. Frames many a receive call (wire_take loops), large messages without assembly slots (the
//    store), the copies on the grid (COPY, ANSWER, the intake job reads the body in place). Answers leave
//    through a bulk sender that posts the frames the TX ring has room for after the turn's protocol frames.
#include "frag_trace.cuh"
#if TC_BATCH_WIRE
#if TC_CORE_B_CATCHUP
namespace tc::consensus::coreb { TC_FN bool cbc_wanted(uint32_t v, const uint8_t id[32], uint32_t source = UINT32_MAX); }
#if TC_CBC_LARGE_BODY
namespace tc::consensus::coreb { TC_FN bool cbc_wanted_large(uint32_t v, uint32_t source, const uint8_t id[32]); }
#endif
#endif
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
namespace tc::consensus::coreb { TC_FN void lead_order_finished(uint32_t v, uint64_t elapsed); }
#endif
namespace tc::consensus::batch {
// FRAG_REF_KIND (66): declared with the forward declarations at the top of actor.cuh.
TC_CONST char REF_TAG[17] = "TC/proposal-r/v1";
constexpr uint32_t REF_TAIL = 32 + 32 + 8 + 4 + 8;  // root, batch id, the leader's first arrival number, the batch's count, its first receive slot
constexpr uint32_t WIRE_SOURCES = 8, PARK_BYTES = 640, PARKS = 32, WANTS = 32, QUEUE = 8, HOLD = 65536, PART_REFS = 256;
static_assert(56 + 4 + proposal::FRAGMENT_FIXED + 32 * proposal::PATH_HASHES + REF_TAIL <= PARK_BYTES, "a parked reference part");

// ---- counters (host-read: tc_wire_read) ---------------------------------------------------------------
struct WireStats {
  uint64_t frames, frames_dup, frames_bad, partial_evicted, held_evicted, store_full, batches, batches_dup, kept_answers;
  uint64_t intakes, intake_empty, intake_orders, intake_deferred, verified, verify_bad;
  uint64_t nodes_planned, nodes_wire, plan_fallback, plan_stale, ref_parts, ref_orders, record_parts, record_orders;
  uint64_t bytes_wire, bytes_plain, bytes_header;
  uint64_t refs_taken, refs_parked, refs_from_park, refs_park_full, refs_waiting, kept_differs, no_entry;
  uint64_t wants_sent, wants_again, wants_taken, wants_unknown, wants_no_room;
  uint64_t answers, answer_frames, answer_bytes, answers_dropped;
  uint64_t copy_jobs, copy_orders, holds, refeeds, holds_stale, withheld;
  uint64_t lane_frames, lane_ref, lane_plan, lane_step, job_intake, job_copy, job_verify, job_answer;
  uint64_t delivered_batches, delivered_frames, built, build_cycles;
  uint64_t rroots_sent, rroots_taken, rroots_bad, rroots_stale, lead_copies, lead_copy_orders, lead_copy_stale, lead_copy_lane, job_lead_copy, oversize_sent, rcheck_ok, rcheck_bad, rcheck_unchecked, job_rcheck, promise_ns_sum, promise_ns_max, promises, pad[3];
};
__device__ WireStats tc_wire_stats[WIRE_IDS];
TC_FN WireStats& wstats(uint32_t v) { return tc_wire_stats[v & (WIRE_IDS - 1)]; }

// ---- per validator lane state --------------------------------------------------------------------------
#if TC_CORE_B
struct alignas(16) Parked { uint32_t len, source, index, live; uint8_t hash[32]; uint64_t asked, asked_pad; uint8_t msg[PARK_BYTES]; };
#else
struct alignas(16) Parked { uint32_t len, source, index, live; uint8_t hash[32]; uint8_t msg[PARK_BYTES]; };
#endif
struct alignas(16) WireAsm {
  uint32_t runs, hold_len, hold_ready, copying;
  uint8_t hash[32];   // the header the runs belong to
  WireRun run[WIRE_RUNS];
  uint8_t hold[HOLD]; // the message that made the node whole, taken again once its runs are copied
};
struct WireLane {
  uint64_t seq, done_order, touch;
  uint32_t dirty, copy_source, refeed_from, pad;
  uint8_t want_root[WANTS][32]; uint32_t want_live[WANTS]; uint32_t want_next, pad2[3];
  uint32_t q_dest[QUEUE], q_slot[QUEUE]; uint64_t q_gen[QUEUE]; uint32_t q_head, q_tail;
  uint32_t out_active, out_dest, out_frames, out_next, out_total, out_slot; uint64_t out_gen; uint8_t out_id[32];
  uint8_t plan_node[32]; uint32_t plan_refs, plan_valid, plan_count, pad3;
  uint32_t ref_first[WIRE_RUNS], ref_count[WIRE_RUNS], ref_slot[WIRE_RUNS]; uint64_t ref_gen[WIRE_RUNS];
  uint32_t part_ref[PART_REFS];  // the last wire plan: fragment k's reference + 1 (0: records)
  // The leader's last proposal (S4's receipt root goes to the followers once signed) and its parts' slot count.
  uint64_t rr_position, rr_view; uint32_t rr_count, rr_sent, rr_parts, pad4;
  // The leader's proposal events copied on the grid (lead_copy): the span, for which view and count.
  EventSpan lc_span; uint64_t lc_view; uint32_t lc_count, lc_state;
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
  uint8_t lc_root[32];
#endif
  // The arrival number of the oldest request in this validator's pool (NO_NUMBER: empty), set by the lane at each step
  // (wire_queue): a client batch any of whose kept requests is still pooled is never evicted (frame_take).
  uint64_t pool_floor, pool_pad;
#if TC_CORE_B_CATCHUP
  // Wants go in the windowed transfer's ask (core_b_catchup.cuh cbc_ask), not as want frames: each one's peer. The batch
  // ids this validator holds by a fetched kept set (a second copy of one is dropped at its first frame: frame_take).
  uint32_t want_dest[WANTS]; uint32_t fetched_next, pad5[3];
  uint8_t fetched_id[64][32];
#endif
};
__device__ WireLane tc_wire_lane[WIRE_IDS];
#if !TC_CB_SLIM_TERM_ORDERING
__device__ WireAsm tc_wire_asm[WIRE_IDS][WIRE_SOURCES];
#endif
__device__ Parked tc_wire_park[WIRE_IDS][PARKS];
#if !TC_CB_SLIM_TERM_ORDERING
__device__ uint64_t tc_wire_num[WIRE_IDS][MAX];  // the arrival number of each tentative event (UINT64_MAX: not known)
#endif
#if TC_CORE_B && TC_CB_BATCH_LATENCY
__device__ uint64_t tc_wire_admitted_ns[WIRE_IDS][WIRE_SLOTS];
#endif
#if !TC_CB_SLIM_TERM_ORDERING
__device__ uint8_t tc_wire_out[WIRE_IDS][WIRE_BYTES];
#endif
__device__ transport::Frame tc_wire_frame[WIRE_IDS], tc_wire_want_frame[WIRE_IDS];
constexpr uint64_t NO_NUMBER = UINT64_MAX;

// Each held client batch: whether any of its kept requests (arrival numbers number_base .. + admitted - 1) is in the pool
// now (the pool's arrival entries are in number order: a binary search). frame_take never evicts one that is.
template<typename A> __device__ void pool_mark(A& a) {
  const uint32_t v = a.link.identity, n = a.request_count;
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
    auto& E = tc_wire[v][k];
    uint32_t in = 0;
    if (E.kind == BODY_CLIENT && E.state == W_HELD && E.admitted && E.number_base != NO_NUMBER && n) {
      uint32_t lo = 0, hi = n;
      while (lo < hi) { const uint32_t m = (lo + hi) / 2; if (a.arrivals.held[m].number < E.number_base) lo = m + 1; else hi = m; }
      in = lo < n && a.arrivals.held[lo].number < E.number_base + E.admitted;
    }
    E.pad[0] = in;
  }
}
// ---- receive positions: frames and batch requests in one sequence ----------------------------------------
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
__device__ uint64_t wire_slot(const transport::Endpoint<P,B,S,A>& e, uint64_t generation) {
  if (B <= 4096 || e.identity >= WIRE_IDS) return generation;
  return ++tc_wire_lane[e.identity].seq;
}

// ---- batch frames into the store ---------------------------------------------------------------------------
#if TC_CORE_B_CATCHUP
// Duplicate of a previously fetched set or a root still backed by verified bytes. A decided body explicitly
// requested from this source may have to be fetched again if the previously verified bytes were evicted.
TC_FN bool held_copy(uint32_t v, const uint8_t id[32], uint32_t source = UINT32_MAX) {
  const auto& L = tc_wire_lane[v];
  for (uint32_t i = 0; i < 64; ++i) {
    if (!auth::equal(L.fetched_id[i], id, 32)) continue;
    if (source == UINT32_MAX || !coreb::cbc_wanted(v, id, source)) return true;
    break;
  }
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) { const auto& E = tc_wire[v][k]; if (E.state == W_HELD && auth::equal(E.root, id, 32)) return true; }
  return false;
}
TC_FN void fetched_note(uint32_t v, const uint8_t id[32]) {
  auto& L = tc_wire_lane[v];
  for (uint32_t i = 0; i < 64; ++i) if (auth::equal(L.fetched_id[i], id, 32)) return;
  copy32(L.fetched_id[L.fetched_next++ % 64], id);
}
#endif
TC_FN uint32_t wire_frames(uint32_t total) { return total / WIRE_FRAME + (total % WIRE_FRAME != 0); }
// The order ring may provide the entry used by the preceding frame in the
// same drain call. Nothing else can change store ownership during the call.
struct FrameLookup { uint32_t slot = WIRE_SLOTS; uint64_t generation = 0; };
static __device__ __noinline__ void frame_take(uint32_t v, uint32_t source, const uint8_t* f, uint32_t len,
                                              FrameLookup* route = nullptr) {
  auto& st = wstats(v); auto& L = tc_wire_lane[v];
  const uint32_t total = auth::read32(f + 90), index = auth::read32(f + 94), n = auth::read32(f + 98);
  const uint32_t frames = wire_frames(total);
  if (total < BODY_HEAD || total > WIRE_BODY_CAPACITY || index >= frames || auth::read32(f + 102) ||
      n != (total - index * WIRE_FRAME < WIRE_FRAME ? total - index * WIRE_FRAME : WIRE_FRAME) ||
      len != transport::FRAME_HEADER + transport::HEADER_BYTES + n || net::ip_checksum(f + 14)) {
    ++st.frames_bad; FRAG_TRACE(f + 58, index, source, v, frag_trace::RX_BAD); return;
  }
  const uint8_t* id = f + 58;
#if TC_CBC_LARGE_BODY
  const bool large = total > WIRE_BYTES;
#if TC_CBC_LARGE_BODY_SPARSE
  if (large && !tc_wire_cbc_body[v]) return;
#endif
  if (large && !coreb::cbc_wanted_large(v, source, id)) return;
  // One reserved entry owns the large assembly for this validator. Short
  // batches keep the ordinary bounds and never compete for this storage.
  const uint32_t first_slot = large ? WIRE_SLOTS - 1 : 0;
  const uint32_t end_slot = large ? WIRE_SLOTS : WIRE_SLOTS - 1;
#else
  constexpr uint32_t first_slot = 0, end_slot = WIRE_SLOTS;
#endif
  uint32_t at = WIRE_SLOTS, free_at = WIRE_SLOTS, old = WIRE_SLOTS, old_needed = WIRE_SLOTS;
  if (route && first_slot <= route->slot && route->slot < end_slot) {
    const auto& hint = tc_wire[v][route->slot];
    if (hint.state == W_PART && hint.generation == route->generation && hint.total == total &&
        hint.source == source && auth::equal(hint.id, id, 32)) at = route->slot;
  }
#if TC_CORE_B_CATCHUP
  if (at == WIRE_SLOTS && held_copy(v, id, source)) { ++st.frames_dup; FRAG_TRACE(id, index, source, v, frag_trace::RX_DUP); return; }
#endif
  // A client batch any of whose kept requests is still in this validator's pool is needed: a node in flight (or one
  // this validator will propose) names it, and once evicted it can only be fetched again (four cards, 21 November:
  // a follower that evicted the batches of the node it waited on, held_evicted 302 and 962, stayed behind for good).
  // (E.pad[0]: set by the lane at each step, pool_mark: some kept request of it is in the pool now. Not "at or above the
  // pool's oldest": one request that stays pooled made every later batch count as needed, and the store refused
  // everything: four cards, 21 November, m4c-1m: store_full 10,891, stuck at 658,440.)
  auto needed = [&](const Entry& E) { return E.kind == BODY_CLIENT && E.state == W_HELD && E.admitted && E.pad[0]; };
  for (uint32_t k = first_slot; at == WIRE_SLOTS && k < end_slot; ++k) {
    const auto& E = tc_wire[v][k];
    if (E.state == W_FREE) { if (free_at == WIRE_SLOTS) free_at = k; continue; }
    // The same message: its id and size, from its sender (a kept-set answer: from any peer). A batch whose
    // job left requests out for want of pool room (deferred) is not one: a resend is taken again.
    if (E.total == total && !E.deferred && auth::equal(E.id, id, 32) && (E.kind == BODY_KEPT || E.source == source)) { at = k; break; }
    if (E.pins || E.state == W_JOB || E.state == W_DONE) continue;
    if (needed(E)) { if (old_needed == WIRE_SLOTS || E.touched < tc_wire[v][old_needed].touched) old_needed = k; continue; }
    if (old == WIRE_SLOTS || E.touched < tc_wire[v][old].touched) old = k;
  }
  if (at == WIRE_SLOTS) {
    at = free_at != WIRE_SLOTS ? free_at : old;
    if (at == WIRE_SLOTS) {
      // Only needed batches left: a kept set this validator asked for (a live want of this root: a node in flight waits
      // on it) may take the oldest of them; anything else waits (back-pressure: the sender sends it again).
      bool wanted = false;
      for (uint32_t w = 0; w < WANTS && !wanted; ++w) wanted = L.want_live[w] && auth::equal(L.want_root[w], id, 32);
#if TC_CORE_B_CATCHUP
      // So may a decided node's body this validator's catch-up asked for: its pool stays full until those nodes execute
      // (m4c-1m: pool 8,192, store_full 10,556, the oldest body never landed, stuck at 665,608; section 4.6).
      if (!wanted) wanted = coreb::cbc_wanted(v, id);
#endif
      if (wanted) at = old_needed;
    }
    if (at == WIRE_SLOTS) {  // every entry busy or needed: the sender sends again
      ++st.store_full; FRAG_TRACE(id, index, source, v, frag_trace::RX_STORE_FULL); return;
    }
    auto& E = tc_wire[v][at];
    if (E.state == W_PART) { ++st.partial_evicted; FRAG_TRACE(E.id, E.received, source, v, frag_trace::RX_EVICT); }
    else if (E.state != W_FREE) ++st.held_evicted;
    E.state = W_PART; E.kind = 0; E.source = source; E.total = total; E.received = 0; E.count = 0; E.admitted = 0;
    E.kept_bytes = 0; E.deferred = 0; E.pins = 0; ++E.generation; copy32(E.id, id);
#if TC_CBC_LARGE_BODY
    E.catchup_body = large ? tc_wire_cbc_body[v] : nullptr;
#endif
    for (uint32_t w = 0; w < (frames + 63) / 64; ++w) E.present[w] = 0;
  }
  auto& E = tc_wire[v][at];
  if (E.state != W_PART) { ++st.frames_dup; FRAG_TRACE(id, index, source, v, frag_trace::RX_DUP); return; }
  if (route) *route = {at, E.generation};
  const uint64_t bit = uint64_t(1) << (index & 63);
  if (E.present[index >> 6] & bit) { ++st.frames_dup; FRAG_TRACE(id, index, source, v, frag_trace::RX_DUP); return; }
  auto* body = E.data();
#if TC_S5C_WIDE_COPY
  net::wide_copy(body + size_t(index) * WIRE_FRAME, f + transport::FRAME_HEADER + transport::HEADER_BYTES, n);
#else
  for (uint32_t i = 0; i < n; ++i) body[size_t(index) * WIRE_FRAME + i] = f[transport::FRAME_HEADER + transport::HEADER_BYTES + i];
#endif
  E.present[index >> 6] |= bit; ++E.received; E.touched = ++L.touch; ++st.frames;
  FRAG_TRACE(id, index, source, v, frag_trace::RX_PLACED);
  if (E.received < frames) return;
  E.kind = auth::read32(body); E.count = auth::read32(body + 4);
  if ((E.kind != BODY_CLIENT && E.kind != BODY_KEPT) || !E.count || E.count > MAX ||
#if TC_CBC_LARGE_BODY
      (large && E.kind != BODY_KEPT) ||
#endif
      BODY_HEAD + (E.kind == BODY_KEPT ? 8ull : 4ull) * E.count > total) {
#if TC_CBC_LARGE_BODY
    if (large) E.kind = BODY_KEPT;  // report the refused assembly to the requesting catch-up slot
#endif
    E.state = W_EMPTY; ++st.frames_bad; FRAG_TRACE(id, frames, source, v, frag_trace::RX_BODY_BAD); return;
  }
  E.state = W_DONE; E.done_order = ++L.done_order;
  FRAG_TRACE(id, frames, source, v, frag_trace::RX_COMPLETE);
  { uint64_t ns; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns)); E.pad2 = ns; }  // when its last frame came (the promise's start)
  if (E.kind == BODY_CLIENT) { E.slot_base = L.seq + 1; L.seq += E.count; ++st.batches; }
  else ++st.kept_answers;
}
// A want frame: `source` asks for the kept set whose root is the frame's id: queued for the bulk sender.
static __device__ __noinline__ void want_take(uint32_t v, uint32_t source, const uint8_t* f) {
  auto& st = wstats(v); auto& L = tc_wire_lane[v];
  const uint8_t* root = f + 58;
#if defined(TC_TEST_COREB_NO_ANSWER)
  // TEST ONLY (core B's second vote check): nobody answers the withheld validator, so it cannot hold that batch.
#ifndef TC_TEST_BATCH_WITHHOLD_FROM
#define TC_TEST_BATCH_WITHHOLD_FROM 2
#endif
  if (source == TC_TEST_BATCH_WITHHOLD_FROM) { ++st.answers_dropped; return; }
#endif
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
    const auto& E = tc_wire[v][k];
    if (E.state != W_HELD || !auth::equal(E.root, root, 32)) continue;
    ++st.wants_taken;
    if (L.out_active && L.out_dest == source && L.out_slot == k && L.out_gen == E.generation) return;  // being sent now
    for (uint32_t q = L.q_head; q != L.q_tail; ++q)
      if (L.q_dest[q % QUEUE] == source && L.q_slot[q % QUEUE] == k && L.q_gen[q % QUEUE] == E.generation) return;
    if (L.q_tail - L.q_head >= QUEUE) { ++st.answers_dropped; return; }  // asked again with the next sending of the reference
    L.q_dest[L.q_tail % QUEUE] = source; L.q_slot[L.q_tail % QUEUE] = k; L.q_gen[L.q_tail % QUEUE] = E.generation; ++L.q_tail;
    return;
  }
  ++st.wants_unknown;
}
// transport::receive: a frame in the ring that is a batch frame or a want frame is taken here, in place
// (true); any other frame is left to the transport (false).
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
__device__ bool wire_take(transport::Endpoint<P,B,S,A>& e, const net::Batch& b, uint64_t tick) {
  (void)tick;
  if (B <= 4096 || b.count != 1) return false;
  auto& r = e.rx; const auto slot = b.first & r.sdk.wqe_mask;
  if (r.generations[slot] != b.generation + 1) return false;
  const uint32_t len = b.attrs[0].bytes;
  if (len < transport::FRAME_HEADER + transport::HEADER_BYTES || len > sizeof(transport::Frame::bytes)) return false;
  const uint8_t* f = reinterpret_cast<const transport::Frame*>(doca_gpu_dev_eth_rxq_get_pkt_addr(&r.sdk, b.first))->bytes;
  const uint8_t bd[16] = "TC/batch/v1", wd[16] = "TC/bwant/v1";
  const bool frame = auth::equal(f + 42, bd, 16), want = !frame && auth::equal(f + 42, wd, 16);
  if (!frame && !want) return false;
  r.copied = b.generation + 1; ++e.received_frames;
  const uint32_t v = e.identity, address = net::get32(f + 26);
  if (v >= WIRE_IDS) return true;
  const uint64_t t0 = clock64();
  if (!address || address > P || net::get32(f + 30) != v + 1) ++wstats(v).frames_bad;
  else if (frame) frame_take(v, address - 1, f, len);
  else want_take(v, address - 1, f);
  wstats(v).lane_frames += clock64() - t0;
  return true;
}

// ---- the leader: which runs of a node are whole batches ----------------------------------------------------
template<typename A> __device__ void wire_num(const A& a, uint32_t index, uint64_t number) {
  if (a.link.identity < WIRE_IDS && index < MAX) tc_wire_num[a.link.identity][index] = number;
}
template<typename A> __device__ void wire_num_shift(const A& a, uint32_t dropped, uint32_t count) {
  if (a.link.identity >= WIRE_IDS) return;
  auto* n = tc_wire_num[a.link.identity];
  for (uint32_t i = dropped; i < count && i < MAX; ++i) n[i - dropped] = n[i];
}
template<typename A> __device__ void wire_num_clear(const A& a, uint32_t from, uint32_t to) {
  if (a.link.identity >= WIRE_IDS) return;
  for (uint32_t i = from; i < to && i < MAX; ++i) tc_wire_num[a.link.identity][i] = NO_NUMBER;
}
#if TC_S5C_LEAF_RING
// leaf_put for a run, 16 bytes a store (event_ring.cuh's tags and slots; the byte loop where unaligned).
TC_FN void wire_leaves_put(const EventSpan& span, uint32_t first, const uint8_t (*leaves)[32], uint32_t count) {
  EventRing* r = span.ring;
  if (!r || !r->leaves || !span.live() || r->loose) return;
  for (uint32_t q = 0; q < count; ++q) {
    const uint64_t at = span.start + first + q;
    uint8_t* d = r->leaves[at % r->size];
    if (!((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(leaves[q])) & 15)) {
      reinterpret_cast<uint4*>(d)[0] = reinterpret_cast<const uint4*>(leaves[q])[0];
      reinterpret_cast<uint4*>(d)[1] = reinterpret_cast<const uint4*>(leaves[q])[1];
    } else for (uint32_t k = 0; k < 32; ++k) d[k] = leaves[q][k];
    r->leaf_tags[at % r->size] = at + 1;
  }
}
#endif
// At the leader's proposal (drive), once its node id is final: the runs of its events that are a store
// entry's whole kept set, in order (by the events' arrival numbers: an integer pass, no hashing).
template<typename A, typename C> __device__ __noinline__ void wire_plan_node(A& a, const C& command) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return;
  auto& L = tc_wire_lane[v]; auto& st = wstats(v);
  const uint64_t t0 = clock64();
  const uint64_t* num = tc_wire_num[v];
  copy32(L.plan_node, command.node.id); L.plan_refs = 0; L.plan_valid = 1; L.plan_count = command.count;
  L.rr_position = command.node.position; L.rr_view = command.node.view; L.rr_count = command.count; L.rr_sent = 0;
  uint32_t k = WIRE_SLOTS;
  for (uint32_t i = 0; i < command.count && i < MAX;) {
    const uint64_t n = num[i];
    if (n == NO_NUMBER) { ++i; continue; }
    // The entry holding arrival number n (this validator's intake of a client batch).
    if (k == WIRE_SLOTS || n < tc_wire[v][k].number_base || n >= tc_wire[v][k].number_base + tc_wire[v][k].admitted ||
        tc_wire[v][k].state != W_HELD || tc_wire[v][k].kind != BODY_CLIENT) {
      k = WIRE_SLOTS;
      for (uint32_t s = 0; s < WIRE_SLOTS; ++s) {
        const auto& E = tc_wire[v][s];
        if (E.state == W_HELD && E.kind == BODY_CLIENT && n >= E.number_base && n < E.number_base + E.admitted) { k = s; break; }
      }
      if (k == WIRE_SLOTS) { ++i; continue; }
    }
    const auto& E = tc_wire[v][k];
    if (n != E.number_base) { ++i; continue; }  // a run that starts inside a batch: records
    uint32_t len = 1;
    while (len < E.admitted && i + len < command.count && i + len < MAX && num[i + len] == n + len) ++len;
    if (len == E.admitted && L.plan_refs < WIRE_RUNS) {
      const uint32_t r = L.plan_refs++;
      L.ref_first[r] = i; L.ref_count[r] = len; L.ref_slot[r] = k; L.ref_gen[r] = E.generation;
#if TC_S5C_LEAF_RING && !(TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE)
      // The run's record leaves, made by the intake job, into the stream ring's leaf cache: this node's
      // records-only plans (the journal's, a fetch answer's) then hash none of them on the lane.
      wire_leaves_put(command.events, i, E.leaves, len);
#endif
    }
    i += len;
  }
  ++st.nodes_planned;
  st.lane_plan += clock64() - t0;
}
// emit_command (the proposal's slot group): the node's fragments with each planned run as one reference
// part. False: no plan for this node, none of its runs still held, or more fragments than the slots:
// the caller plans records only (frag_plan).
template<typename A, typename C, typename Scratch>
__device__ __noinline__ bool wire_plan(A& a, const C& c, Scratch& s) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return false;
  auto& L = tc_wire_lane[v]; auto& st = wstats(v);
  if (!L.plan_valid || L.plan_count != c.count || !auth::equal(L.plan_node, c.node.id, 32) || !L.plan_refs) return false;
  constexpr uint32_t F = Scratch::F;
  static_assert(F <= PART_REFS, "a reference index per fragment");
  const uint64_t t0 = clock64();
  bool any = false;
  for (uint32_t r = 0; r < L.plan_refs; ++r) {
    const auto& E = tc_wire[v][L.ref_slot[r]];
    if (E.generation == L.ref_gen[r] && E.state == W_HELD && E.admitted == L.ref_count[r]) any = true;
    else L.ref_count[r] = 0, ++st.plan_stale;  // gone from the store since: its run goes as records
  }
  if (!any) { st.lane_plan += clock64() - t0; return false; }
  uint32_t f = 0, first = 0, used = 0, n = 0, total = 0, r = 0, plain_f = 0, plain_used = 0, plain_n = 0;
  uint64_t plain_bytes = 0;
  auto plain_add = [&](uint32_t w) {  // what frag_plan's greedy packing would make (for the count only)
    if (plain_n && plain_used + w > RT_CAPACITY) { plain_bytes += plain_used; ++plain_f; plain_used = plain_n = 0; }
    plain_used += w; ++plain_n;
  };
  for (uint32_t i = 0; i < c.count;) {
    while (r < L.plan_refs && (!L.ref_count[r] || L.ref_first[r] < i)) ++r;
    if (r < L.plan_refs && L.ref_first[r] == i) {
      if (n) { if (f == F) return false; s.first[f] = first; s.count[f] = n; s.bytes[f] = used; L.part_ref[f] = 0; ++f; used = n = 0; }
      if (f == F) return false;
      const auto& E = tc_wire[v][L.ref_slot[r]];
      s.first[f] = i; s.count[f] = E.admitted; s.bytes[f] = E.kept_bytes; L.part_ref[f] = r + 1; ++f;
      total += E.kept_bytes;
      // The records-only count for the run from its kept bytes, at its mean record size (exact when every record
      // is the same size, as the load's trades are): no per-request read here.
      { const uint32_t w = E.kept_bytes / E.admitted; for (uint32_t q = 0; q < E.admitted; ++q) plain_add(w); }
      i += E.admitted; first = i; ++r;
      continue;
    }
    const uint32_t len = c.events[i].length;
    if (len < proposal::REQUEST_MIN || len > proposal::REQUEST_MAX) return false;
#if TC_STREAM_RING && TC_S5C_LEAF_RING
    if (const uint8_t* kept = leaf_get(c.events, i)) { proposal::copy(s.leaves + 32 * size_t(i), kept, 32); ++c.events.ring->leaf_hits; }
    else {
      request_leaf(c.events[i], s.len4, s.leaves + 32 * size_t(i)); leaf_put(c.events, i, s.leaves + 32 * size_t(i));
      if (c.events.ring) ++c.events.ring->leaf_misses;
    }
#else
    request_leaf(c.events[i], s.len4, s.leaves + 32 * size_t(i));
#endif
    const uint32_t w = 4 + len; total += w; plain_add(w);
    if (n && used + w > RT_CAPACITY) {
      if (f == F) return false;
      s.first[f] = first; s.count[f] = n; s.bytes[f] = used; L.part_ref[f] = 0; ++f; first = i; used = n = 0;
    }
    used += w; ++n; ++i;
  }
  if (n) { if (f == F) return false; s.first[f] = first; s.count[f] = n; s.bytes[f] = used; L.part_ref[f] = 0; ++f; }
  if (plain_n) { plain_bytes += plain_used; ++plain_f; }
  s.f = f;
  for (uint32_t k = 0; k < f; ++k) {
    if (L.part_ref[k]) {
      const auto& E = tc_wire[v][L.ref_slot[L.part_ref[k] - 1]];
      proposal::fragment_leaf(k, s.first[k], s.count[k], s.bytes[k], E.root, s.levels + 32 * k);
    } else {
      seq_root(s.leaves + 32 * size_t(s.first[k]), s.count[k], s.a, s.b, s.subroot);
      proposal::fragment_leaf(k, s.first[k], s.count[k], s.bytes[k], s.subroot, s.levels + 32 * k);
    }
  }
  // As frag_plan: the fragment-leaf tree, the header and its hash.
  auto& h = s.h;
  if (!f) proposal::empty_root(h.root);
  else {
    uint32_t off = 0;
    for (uint32_t sz = f; sz > 1;) {
      const uint32_t next = (sz + 1) >> 1;
      for (uint32_t i = 0; i < next; ++i) {
        uint8_t* d = s.levels + 32 * (off + sz + i);
        if (2 * i + 1 < sz) proposal::hash_pair(s.levels + 32 * (off + 2 * i), s.levels + 32 * (off + 2 * i + 1), d);
        else proposal::copy(d, s.levels + 32 * (off + 2 * i), 32);
      }
      off += sz; sz = next;
    }
    proposal::copy(h.root, s.levels + 32 * off, 32);
  }
  const Node& x = c.node;
  h.market = x.market; h.sunset = x.sunset; h.count = c.count; h.total = total; h.fragments = f;
  h.view = x.view; h.position = x.position; h.first = x.position + 1 - c.count;
  proposal::copy(h.parent, x.parent, 32); proposal::copy(h.events, x.history, 32); proposal::copy(h.state, x.state, 32);
  proposal::copy(h.id, x.id, 32);
#if TC_MAKER_SLOTS
  proposal::copy(h.slots, x.slots, 32);
#else
  for (auto& b : h.slots) b = 0;
#endif
#ifdef TC_TEST_WIRE_OVERSIZE
  // TEST ONLY (the bound's targeted check): validator 0's
  // TC_TEST_WIRE_OVERSIZE-th wire node claims one byte more than any node of its count may hold (in_bound's
  // c * (4 + REQUEST_MAX)). Every follower must refuse its header; the view times out and the next leader
  // proposes the same events.
  if (v == 0 && st.nodes_wire + 1 == uint64_t(TC_TEST_WIRE_OVERSIZE)) { h.total = c.count * (4 + proposal::REQUEST_MAX) + 1; ++st.oversize_sent; }
#endif
  proposal::encode_header(h, s.header); proposal::header_hash(s.header, s.hash);
  // What the parts of this node cost on the wire, and what frag_plan's records-only parts would have
  // (message header, part kind, fixed fields, path, records; the header message is the same in both).
  for (uint32_t k = 0; k < plain_f; ++k) plain_bytes += 56 + 4 + proposal::FRAGMENT_FIXED + 32 * proposal::path_length(k, plain_f);
  st.bytes_plain += plain_bytes; ++st.nodes_wire;
  st.lane_plan += clock64() - t0;
  return true;
}
template<typename A> __device__ bool wire_part_ref(const A& a, uint32_t k) {
  return a.link.identity < WIRE_IDS && k < PART_REFS && tc_wire_lane[a.link.identity].part_ref[k] != 0;
}
// A reference part: the records part's fields, then the root, the batch id, the first arrival number, the count.
template<typename A, typename C, typename Scratch>
__device__ __noinline__ void encode_ref(wire::Writer& w, A& a, const C& c, const Scratch& s, uint32_t k) {
  (void)c;
  const uint32_t v = a.link.identity; auto& L = tc_wire_lane[v];
  const auto& E = tc_wire[v][L.ref_slot[L.part_ref[k] - 1]];
  w.u32(FRAG_REF_KIND); w.bytes((const uint8_t*)REF_TAG, 16); w.bytes(s.hash, 32);
  w.u32(k); w.u32(s.first[k]); w.u32(s.count[k]); w.u32(s.bytes[k]);
  w.u32(proposal::path_length(k, s.f));
  uint32_t off = 0, j = k;
  for (uint32_t sz = s.f; sz > 1; off += sz, sz = (sz + 1) >> 1, j >>= 1)
    if ((j ^ 1u) < sz) w.bytes(s.levels + 32 * (off + (j ^ 1u)), 32);
  w.bytes(E.root, 32); w.bytes(E.id, 32); w.u64(E.number_base); w.u32(E.count); w.u64(E.slot_base);
}
// A proposal part queued (first attempt), its message bytes: what the wire plan sends; a node sent as records
// only counts the same bytes as what records alone cost.
template<typename A> __device__ void wire_part_sent(const A& a, uint32_t k, uint32_t bytes, uint32_t orders, bool wired) {
  if (a.link.identity >= WIRE_IDS) return;
  auto& st = wstats(a.link.identity);
  st.bytes_wire += bytes;
  if (!wired) st.bytes_plain += bytes;
  if (wired && wire_part_ref(a, k)) { ++st.ref_parts; st.ref_orders += orders; } else { ++st.record_parts; st.record_orders += orders; }
}

// ---- the follower: a reference part ---------------------------------------------------------------------
// A want frame to `dest` for the kept set with root `root` (posted now; false: no TX room).
template<typename A> __device__ bool want_send(A& a, uint32_t dest, const uint8_t root[32]) {
  auto& e = a.link; auto& fr = tc_wire_want_frame[a.link.identity];
  const uint8_t one = 0; uint32_t length = 0;
  if (e.failed || !net::tx_space(e.tx) || !transport::encode(fr, &one, 1, root, 0, e.identity + 1, dest + 1, length)) {
    ++wstats(a.link.identity).wants_no_room; return false;
  }
  const uint8_t wd[16] = "TC/bwant/v1";
  for (unsigned k = 0; k < 16; ++k) fr.bytes[42 + k] = wd[k];
  if (!net::post(e.tx, fr, length)) { ++wstats(a.link.identity).wants_no_room; return false; }
  net::submit(e.tx); ++e.sent_frames;
  return true;
}
// Ask (once a root; again = the leader sent the reference again, so an answer may have been lost). False: not asked
// now (no TX room for the frame), so the caller asks again at its next call, not only after its clock moves.
template<typename A> __device__ bool want(A& a, uint32_t dest, const uint8_t root[32], bool again) {
  auto& L = tc_wire_lane[a.link.identity]; auto& st = wstats(a.link.identity);
  uint32_t at = WANTS;
  for (uint32_t w = 0; w < WANTS; ++w) if (L.want_live[w] && auth::equal(L.want_root[w], root, 32)) { at = w; break; }
  if (at < WANTS && !again) return true;
#if TC_CORE_B_CATCHUP
  // Asked through the windowed transfer (cbc_ask): the want and its peer are recorded; no want frame.
  if (at < WANTS) { L.want_dest[at] = dest; ++st.wants_again; return true; }
  at = L.want_next++ % WANTS; copy32(L.want_root[at], root); L.want_live[at] = 1; L.want_dest[at] = dest; ++st.wants_sent;
#else
  if (!want_send(a, dest, root)) return false;
  if (at < WANTS) { ++st.wants_again; return true; }
  at = L.want_next++ % WANTS; copy32(L.want_root[at], root); L.want_live[at] = 1; ++st.wants_sent;
#endif
  return true;
}
enum RefResult : uint32_t { REF_HELD, REF_DONE, REF_WAIT, REF_BAD };
// The entry whose kept set the reference names (root, count, bytes): its slot, or WIRE_SLOTS.
TC_FN uint32_t ref_entry(uint32_t v, const uint8_t root[32], uint32_t count, uint32_t bytes) {
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
    const auto& E = tc_wire[v][k];
    if (E.state == W_HELD && E.admitted == count && E.kept_bytes == bytes && auth::equal(E.root, root, 32)) return k;
  }
  return WIRE_SLOTS;
}
#include "core_b_data_preview.cuh"
// A checked reference (its fragment leaf reaches the header's root) taken into the source's assembly from
// entry k: held, its copy pending. REF_DONE when it made the node whole.
template<typename A> __device__ uint32_t ref_hold(A& a, uint32_t source, uint32_t index, uint32_t first, uint32_t count,
                                                  uint32_t bytes, uint32_t k, uint64_t lnum, uint64_t lslot) {
  const uint32_t v = a.link.identity;
  auto& s = a.assembly[source]; auto& W = tc_wire_asm[v][source]; auto& E = tc_wire[v][k];
  if (!auth::equal(W.hash, s.hash, 32)) {  // runs of an older node: let go of
    for (uint32_t r = 0; r < W.runs; ++r) {
      auto& O = tc_wire[v][W.run[r].slot];
      if (O.generation == W.run[r].generation && O.pins) --O.pins;
    }
    W.runs = 0; W.hold_len = W.hold_ready = W.copying = 0; copy32(W.hash, s.hash);
  }
  if (W.runs >= WIRE_RUNS || !s.cmd.events.live()) return REF_WAIT;
  auto& run = W.run[W.runs++];
  run.dst = static_cast<auth::Request*>(s.cmd.events) + first; run.entry = &E; run.from = 0; run.count = count;
  run.slot = k; run.first = first; run.generation = E.generation; run.span = s.cmd.events; run.lnum = lnum; run.lslot = lslot;
  ++E.pins; E.touched = ++tc_wire_lane[v].touch;
  s.held[index] = 1; s.first[index] = first; s.count[index] = count;
  ++s.held_count; s.positions += count; s.body_bytes += bytes;
  ++wstats(v).refs_taken;
#ifdef TC_ROUND_TIMING
  ::tc::trace::log(::tc::trace::REF_TAKEN, v, s.held_count, 0, s.cmd.node.view);
#endif
  if (s.held_count == s.h.fragments && s.positions == s.h.count && s.body_bytes == s.h.total) {
    s.live = 0; s.done = 1; s.last = index; return REF_DONE;
  }
  return REF_HELD;
}
// Park a reference part that names no held kept set (the whole message, to be resolved from the store).
template<typename A> __device__ void park(A& a, uint32_t source, uint32_t index, const uint8_t* msg, uint32_t length, bool& seen) {
  const uint32_t v = a.link.identity; auto& s = a.assembly[source]; auto& st = wstats(v);
  seen = false;
  uint32_t at = PARKS;
  for (uint32_t p = 0; p < PARKS; ++p) {
    auto& q = tc_wire_park[v][p];
    if (q.live && q.source == source && q.index == index && auth::equal(q.hash, s.hash, 32)) { seen = true; return; }
    if (!q.live && at == PARKS) at = p;
  }
  if (at == PARKS || length > PARK_BYTES) { ++st.refs_park_full; return; }  // the leader sends it again
  auto& q = tc_wire_park[v][at];
  q.live = 1; q.source = source; q.index = index; q.len = length; copy32(q.hash, s.hash);
#if TC_CORE_B
  q.asked = 0; q.asked_pad = 0;
#endif
  for (uint32_t i = 0; i < length; ++i) q.msg[i] = msg[i];
  ++st.refs_parked;
}
// Whether this validator holds or is taking in a client batch of this id, and its state.
TC_FN uint32_t id_state(uint32_t v, const uint8_t id[32]) {
  uint32_t best = W_FREE;
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
    const auto& E = tc_wire[v][k];
    if (E.state != W_FREE && E.kind != BODY_KEPT && auth::equal(E.id, id, 32)) {
      if (E.state == W_PART || E.state == W_DONE || E.state == W_JOB) return W_PART;  // still coming: wait
      best = E.state;
    }
  }
  return best;
}
// A reference part (after its u32 kind: `p`, `len`) from `source`, whose whole message is msg/length.
// FEED_HELD: held (or parked); FEED_COMPLETE: the node is whole (its copies may still be pending);
// FEED_REFUSED: it does not match its header (refused as a bad records part is).
template<typename A>
__device__ __noinline__ uint32_t feed_ref(A& a, uint32_t source, const uint8_t* p, uint32_t len, const uint8_t* msg, uint32_t length) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS || source >= WIRE_SOURCES) return FEED_REFUSED;
  auto& s = a.assembly[source]; auto& x = a.scratch.frag; auto& st = wstats(v);
  const uint64_t t0 = clock64();
  struct Lap { WireStats& st; uint64_t t0; __device__ ~Lap() { st.lane_ref += clock64() - t0; } } lap{st, t0};
  p += 4; len -= 4;
  if (len < proposal::FRAGMENT_FIXED + REF_TAIL || !proposal::same(p, (const uint8_t*)REF_TAG, 16)) return FEED_REFUSED;
  const uint32_t index = auth::read32(p + 48);
  if (!proposal::same(p + 16, s.hash, 32)) { ++s.unknown; return FEED_REFUSED; }
  if (!s.live) { if (s.done && index == s.last) return FEED_COMPLETE; ++s.unknown; return FEED_REFUSED; }
  const auto& h = s.h;
  const uint32_t first = auth::read32(p + 52), count = auth::read32(p + 56), bytes = auth::read32(p + 60), plen = auth::read32(p + 64);
  if (plen > proposal::PATH_HASHES || len != proposal::FRAGMENT_FIXED + 32 * plen + REF_TAIL || index >= h.fragments || !count ||
      uint64_t(first) + count > h.count || plen != proposal::path_length(index, h.fragments) ||
      uint64_t(bytes) < uint64_t(count) * (4 + proposal::REQUEST_MIN) || uint64_t(bytes) > uint64_t(count) * (4 + proposal::REQUEST_MAX))
    return FEED_REFUSED;
  const uint8_t* root = p + proposal::FRAGMENT_FIXED + 32 * plen;
  const uint8_t* id = root + 32;
  const uint64_t lnum = auth::read64(root + 64), lslot = auth::read64(root + 76);
  // The fragment leaf over the named root, up the path, must be the header's root (the records part's check).
  proposal::fragment_leaf(index, first, count, bytes, root, x.walk);
  {
    const uint8_t* path = p + proposal::FRAGMENT_FIXED; uint32_t k = index, j = 0;
    for (uint32_t sz = h.fragments; sz > 1; sz = (sz + 1) >> 1, k >>= 1) {
      if (k & 1) { proposal::hash_pair(path + 32 * j++, x.walk, x.tmp); proposal::copy(x.walk, x.tmp, 32); }
      else if (k + 1 < sz) { proposal::hash_pair(x.walk, path + 32 * j++, x.tmp); proposal::copy(x.walk, x.tmp, 32); }
    }
  }
  if (!proposal::same(x.walk, h.root, 32)) return FEED_REFUSED;
  if (s.held[index]) return FEED_HELD;
  const uint64_t a0 = first, a1 = uint64_t(first) + count;
  for (uint32_t j = 0; j < h.fragments; ++j)
    if (s.held[j] && a0 < uint64_t(s.first[j]) + s.count[j] && s.first[j] < a1) return FEED_REFUSED;
  const uint32_t k = ref_entry(v, root, count, bytes);
  if (k < WIRE_SLOTS) {
#if TC_CORE_B_CATCHUP
    if (tc_wire[v][k].kind == BODY_KEPT) fetched_note(v, id);
#endif
    const uint32_t res = ref_hold(a, source, index, first, count, bytes, k, lnum, lslot);
    if (res == REF_WAIT) return FEED_HELD;  // no room for the run now: the leader sends it again
    // Taken: a parked copy of it (an earlier sending) goes.
    for (uint32_t q = 0; q < PARKS; ++q) {
      auto& pk = tc_wire_park[v][q];
      if (pk.live && pk.source == source && pk.index == index && auth::equal(pk.hash, s.hash, 32)) pk.live = 0;
    }
    return res == REF_DONE ? FEED_COMPLETE : FEED_HELD;
  }
  bool seen = false; park(a, source, index, msg, length, seen);
  const uint32_t ids = id_state(v, id);
  if (ids == W_PART) { ++st.refs_waiting; return FEED_HELD; }   // its batch is still coming or in its job here
  if (ids == W_HELD || ids == W_EMPTY) ++st.kept_differs; else ++st.no_entry;
  want(a, source, root, seen);
  return FEED_HELD;
}
// accept_message: a node made whole whose reference runs are not copied yet is held (its message kept),
// and taken again once the copy job ran (wire_refeed).
template<typename A> __device__ bool wire_copies_pending(const A& a, uint32_t source) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS || source >= WIRE_SOURCES) return false;
  const auto& W = tc_wire_asm[v][source];
  return W.runs && auth::equal(W.hash, a.assembly[source].hash, 32);
}
template<typename A> __device__ void wire_hold(A& a, uint32_t source, const uint8_t* bytes, uint32_t length) {
  const uint32_t v = a.link.identity; auto& W = tc_wire_asm[v][source];
  if (W.hold_len || length > HOLD) return;  // held already (a later copy of the same message)
  for (uint32_t i = 0; i < length; ++i) W.hold[i] = bytes[i];
  W.hold_len = length; W.hold_ready = 0; ++wstats(v).holds;
}
// drive: a held message whose copies are done, to take again (accept_message).
template<typename A> __device__ bool wire_refeed(A& a, uint32_t& source, const uint8_t*& bytes, uint32_t& length) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return false;
  for (uint32_t s = 0; s < WIRE_SOURCES; ++s) {
    auto& W = tc_wire_asm[v][s];
    if (!W.hold_ready) continue;
    W.hold_ready = 0; source = s; bytes = W.hold; length = W.hold_len; W.hold_len = 0; ++wstats(v).refeeds;
    return true;
  }
  return false;
}
// Parked references against the store (after a batch was taken in or a kept set checked): each one now
// held is taken into its assembly; one that made its node whole becomes that node's held message.
template<typename A> __device__ __noinline__ void park_retry(A& a) {
  const uint32_t v = a.link.identity; auto& st = wstats(v);
  for (uint32_t q = 0; q < PARKS; ++q) {
    auto& pk = tc_wire_park[v][q];
    if (!pk.live) continue;
    auto& s = a.assembly[pk.source];
    if (!s.live || !auth::equal(s.hash, pk.hash, 32) || s.held[pk.index]) { pk.live = 0; continue; }
    // The part's fields (its header message is 56 bytes, then u32 66).
    const uint8_t* p = pk.msg + 56 + 4;
    const uint32_t first = auth::read32(p + 52), count = auth::read32(p + 56), bytes = auth::read32(p + 60), plen = auth::read32(p + 64);
    const uint8_t* root = p + proposal::FRAGMENT_FIXED + 32 * plen;
    const uint32_t k = ref_entry(v, root, count, bytes);
    if (k == WIRE_SLOTS) {
      // Its batch here was taken in with another kept set since (or nothing came): ask the leader now.
      const uint32_t ids = id_state(v, root + 32);
      if (ids == W_HELD || ids == W_EMPTY) want(a, pk.source, root, false);
      continue;
    }
#if TC_CORE_B_CATCHUP
    if (tc_wire[v][k].kind == BODY_KEPT) fetched_note(v, root + 32);
#endif
    const uint32_t res = ref_hold(a, pk.source, pk.index, first, count, bytes, k, auth::read64(root + 64), auth::read64(root + 76));
    if (res == REF_WAIT) continue;
    ++st.refs_from_park;
    if (res == REF_DONE) wire_hold(a, pk.source, pk.msg, pk.len);
    pk.live = 0;
  }
}

#if TC_CORE_B
// Core B (section 13): every drive, each parked reference whose batch is not arriving here asks its sender for the kept
// set: at once if no want of that root is live (the first want found no TX room: wants_no_room), and again each time
// this validator's decided position has moved since it last asked (the chain went on without it: an answer was
// lost). Event-driven: no timer. One H 16,384 follower stalled for good without it (four cards, 21 November).
template<typename A> __device__ __noinline__ void park_ask(A& a) {
  const uint32_t v = a.link.identity;
  // The clock of "asked again": the newest decision this validator verified (its view). Its own decided position, the
  // old one, never moves while it waits on the batch of the node after it (four cards, 21 November: wants_sent 1-2,
  // answers 0, stuck for good). Chained: or the newest certificate seen here, whichever is newer (a validator that lacks
  // the batch of the node above its decided one decides nothing more itself). Event-driven: no timer.
  uint64_t now = a.learned_commit.count ? a.learned_commit.statement.view : 0;
#if TC_CORE_B_CHAIN
  if (a.learned_prepare.count && a.learned_prepare.statement.view > now) now = a.learned_prepare.statement.view;
#endif
  for (uint32_t q = 0; q < PARKS; ++q) {
    auto& pk = tc_wire_park[v][q];
    if (!pk.live) continue;
    const uint8_t* p = pk.msg + 56 + 4;
    const uint32_t plen = auth::read32(p + 64);
    if (plen > proposal::PATH_HASHES) continue;
    const uint8_t* root = p + proposal::FRAGMENT_FIXED + 32 * plen;
    const bool again = pk.asked && now > pk.asked;
    // Its batch still arriving here (or in its job): wait, but only until the chain decides on without it (a batch whose
    // frames stopped coming never completes; refs_waiting 4 for good on the rig and on four cards).
    if (id_state(v, root + 32) == W_PART && !again) { if (!pk.asked) pk.asked = now ? now : 1; continue; }
    auto& L = tc_wire_lane[v]; bool live = false;
    for (uint32_t w = 0; w < WANTS && !live; ++w) live = L.want_live[w] && auth::equal(L.want_root[w], root, 32);
    if (live && !again) continue;
    // First the leader that sent the reference; each time again, the next validator in turn: any validator holding the
    // kept set answers (want_take), and one leader may never answer (it moved on, or the answer's frames are lost).
    uint32_t dest = pk.source;
    if (again) {
      ++pk.asked_pad;
      for (uint32_t t = 0; t < A::N_; ++t) {
        const uint32_t d = uint32_t((pk.source + pk.asked_pad + t) % A::N_);
        if (d != v) { dest = d; break; }
      }
    }
    // Not sent (no TX room): asked again at the next drive. Before, the clock was set anyway and the want waited for the
    // next decision: wants_no_room 2 of 3 at the stuck validator of p4-1m #2 (cb-catchup note 4.5).
    if (!want(a, dest, root, again)) { if (again) --pk.asked_pad; continue; }
    pk.asked = now ? now : 1;
  }
}
#endif
// ---- the answer: a kept set gathered into one body, sent as batch frames ----------------------------------
template<typename A> __device__ void bulk_send(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return;
#if TC_CORE_B_CATCHUP
  struct After { A& a; __device__ ~After() { coreb::cbc_send(a); } } after{a};  // core B's catch-up windows, after the answer's frames
#endif
  auto& L = tc_wire_lane[v]; auto& st = wstats(v); auto& e = a.link;
  if (!L.out_active || e.failed) return;
  auto& fr = tc_wire_frame[v];
  const uint8_t bd[16] = "TC/batch/v1";
  while (L.out_next < L.out_frames && net::tx_space(e.tx)) {
    uint32_t length = 0;
    if (!transport::encode(fr, tc_wire_out[v], L.out_total, L.out_id, L.out_next, e.identity + 1, L.out_dest + 1, length)) { L.out_active = 0; break; }
    for (unsigned k = 0; k < 16; ++k) fr.bytes[42 + k] = bd[k];
    if (!net::post(e.tx, fr, length)) break;
    net::submit(e.tx); ++e.sent_frames; ++L.out_next; ++st.answer_frames;
  }
  if (!L.out_active || L.out_next == L.out_frames) {
    if (L.out_next == L.out_frames) { ++st.answers; st.answer_bytes += L.out_total; }
    auto& E = tc_wire[v][L.out_slot];
    if (E.generation == L.out_gen && E.pins) --E.pins;
    L.out_active = 0;
  }
}

// ---- the leader's proposal events, copied on the grid (drive's proposal) ------------------------------------
// Before: events_store copied every event of the node (888 bytes each) into the stream ring on the lane (batch2's
// section 9: `stage` 75 us an order at the leader). Now drive asks here: the first time a span is taken and the
// LEADCOPY job queued (drive returns and is called again after the job); the next time, if the node is still the
// same size in the same view, the copied span is the command's events. A node that grew meanwhile (the pass ran
// on) is copied again. With the job slot busy (never in a turn of this validator, but kept safe) the lane copies.
template<typename A> __device__ void wire_job(A& a, Kind kind);
enum LeadCopy : uint32_t { LC_DONE, LC_QUEUED, LC_REFUSED };
template<typename A, typename C> __device__ __noinline__ uint32_t lead_copy(A& a, C& command, uint64_t view) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS || !command.count) return events_store(command.events, a.tentative_events, command.count) ? LC_DONE : LC_REFUSED;
  auto& L = tc_wire_lane[v]; auto& st = wstats(v);
  const uint64_t t0 = clock64();
  struct Lap { WireStats& st; uint64_t t0; __device__ ~Lap() { st.lead_copy_lane += clock64() - t0; } } lap{st, t0};
  if (L.lc_state == 2) {
    L.lc_state = 0;
    if (L.lc_view == view && L.lc_count == command.count && L.lc_span.live() && L.lc_span.count == command.count) {
      command.events = L.lc_span; ++st.lead_copies; st.lead_copy_orders += command.count;
      return LC_DONE;
    }
    ++st.lead_copy_stale;
  }
  L.lc_state = 0;
  if (tc_batch.phase != EMPTY) return events_store(command.events, a.tentative_events, command.count) ? LC_DONE : LC_REFUSED;
  if (!events_fresh(command.events, command.count)) return LC_REFUSED;
  L.lc_span = command.events; L.lc_view = view; L.lc_count = command.count; L.lc_state = 1;
  auto& j = tc_batch;
  j.wire_src_req = a.tentative_events; j.wire_dst_req = L.lc_span.at; j.count = command.count;
  wire_job(a, LEADCOPY); j.wire = nullptr; TC_POST(j);
  return LC_QUEUED;
}
template<typename A> __device__ __noinline__ void run_leadcopy(parallel::GridGroup g) {
  auto& j = tc_batch; const uint32_t R0 = g.rank(), G = g.size();
  static_assert(sizeof(auth::Request) % 4 == 0, "a request copied a word at a time");
  constexpr uint32_t W = sizeof(auth::Request) / 4;
  const uint32_t* src = reinterpret_cast<const uint32_t*>(j.wire_src_req); uint32_t* dst = reinterpret_cast<uint32_t*>(j.wire_dst_req);
  if (!R0) j.t[0] = clock_now();
  const uint64_t total = uint64_t(j.count) * W;
#if TC_CORE_B_CHAIN || TC_CORE_B_AVAIL
  // Chained, or with availability promises: the node's events are runs of pool positions (core_b.cuh propose): gathered.
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
  if (blockDim.x % 32 == 0) {
    // Resolve the pool position once per request. All lanes copy its
    // consecutive words, and the next warp starts the next request.
    const uint32_t lane = R0 % 32;
    for (uint32_t i = R0 / 32; i < j.count; i += G / 32) {
      const uint32_t slot = __shfl_sync(0xffffffffu, lane ? 0 : cbc_run_src(j.identity, i), 0);
      const uint64_t from = uint64_t(slot) * W, to = uint64_t(i) * W;
      for (uint32_t word = lane; word < W; word += 32) dst[to + word] = src[from + word];
    }
  } else
#endif
  for (uint64_t t = R0; t < total; t += G) dst[t] = src[uint64_t(cbc_run_src(j.identity, uint32_t(t / W))) * W + t % W];
#else
  for (uint64_t t = R0; t < total; t += G) dst[t] = src[t];
#endif
#if TC_CORE_B
  // Core B: the leader proposes pool positions [0, count): each event's arrival number for the wire plan.
  { const A& a = *static_cast<const A*>(j.owner);
    const uint32_t v = j.identity & (WIRE_IDS - 1); const uint64_t start = j.cb_span.start;
#if TC_CORE_B_CHAIN || TC_CORE_B_AVAIL
    for (uint32_t i = R0; i < j.count && i < MAX; i += G) {  // chained / promises: the runs' pool positions
      const auto& arrival = a.arrivals.held[cbc_run_src(v, i)];
      const uint64_t n = arrival.number; tc_wire_num[v][i] = n;
#else
    for (uint32_t i = R0; i < j.count && i < MAX; i += G) {
      const uint64_t n = a.arrivals.held[i].number; tc_wire_num[v][i] = n;
#endif
      // the key this validator's intake verified it with (its entry by arrival number; grants by frame: none)
      for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
        const auto& E = tc_wire[v][k];
        if (E.state == W_HELD && E.kind == BODY_CLIENT && n >= E.number_base && n < E.number_base + E.admitted) {
          const uint32_t p = uint32_t(n - E.number_base);
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
          // Reuse the intake record only when its absolute receive slot matches the gathered request.
          if (arrival.slot != E.slot_base + E.kept[p]) { tc_wire_num[v][i] = NO_NUMBER; break; }
          leaf_put(j.cb_span, i, E.leaves[p]);
#endif
          coreb::verified_put(v, start + i, E.vkeys[E.kept[p]]); break;
        }
      }
    } }
#endif
  g.sync();
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
  if (j.count <= MAX) {  // the same order scratch bound as order_queue
    if (!R0) j.t[2] = clock_now() - j.t[0];
    coreb::run_order<A>(g);  // completes this LEADCOPY after the root is ready
    return;
  }
#endif
  if (!R0) { j.t[1] = clock_now(); TC_JOB_READY(j); }
  g.sync();
}
#if TC_BATCH_RECEIPTS
template<typename A> __device__ __noinline__ void run_rcheck(parallel::GridGroup g) {
  auto& j = tc_batch; A& a = *static_cast<A*>(j.owner); const uint32_t R0 = g.rank(), G = g.size(), n = j.count;
  const auto& state = a.replica.history.entries[j.rc_entry].execution;
  if (!R0) j.t[0] = clock_now();
  for (uint32_t t = R0; t < n; t += G) {
    uint32_t r = 0;
    while (r + 1 < j.wire_runs && j.run_start[r + 1] <= t) ++r;
    const auto& run = j.runs[r]; const uint32_t p = t - j.run_start[r];
    const auto* kept = auth::receipt_at(state, j.rc_first + t);
    if (!kept) { atomicOr(&j.rc_bad, 1u); continue; }
    merkle::b::receipt_leaf(kept->result.history, run.lnum + p, uint32_t(run.lslot + run.entry->orig[p]), j.kept_leaf[t]);
  }
  g.sync();
  for (uint32_t level = 1; (n >> level) != 0; ++level) { window_level(j.kept_leaf, j.nodes, n, level, R0, G); g.sync(); }
  if (!R0) { window_range(j.kept_leaf, j.nodes, n, 0, n, j.wire_root); j.t[1] = clock_now(); TC_JOB_READY(j); }
  g.sync();
}
#endif
#if TC_BATCH_RECEIPTS
// ---- S4's receipt root to the followers ---------------------------------------------------------------------
// Once the leader's one receipt signature of its node is made (tc_rcpt_signed) and the node's parts are queued,
// one small message (COMMAND_MESSAGE, payload u32 67: view, position, count, root, signature) goes to every
// follower in the last slot of the proposal's slot group (a node uses fewer parts than the group has slots; one
// that uses them all sends none). The follower checks the signature with the leader's hot key under the receipts
// purpose and keeps the root (tc_wire_rroot), for its one compare of its own tree's root.
constexpr uint32_t RROOT_KIND = 67, RROOT_KEPT = 64;
struct RRoot { uint64_t position, count, view; uint32_t signer, ok; uint8_t root[32]; };
__device__ RRoot tc_wire_rroot[WIRE_IDS][RROOT_KEPT];
__device__ HotScratch tc_wire_hot[WIRE_IDS];
template<typename A> __device__ void wire_emitted(A& a, uint64_t position, uint32_t parts) {
  if (a.link.identity >= WIRE_IDS) return;
  auto& L = tc_wire_lane[a.link.identity];
  if (position == L.rr_position) { L.rr_parts = parts; L.rr_sent = L.rr_sent ? L.rr_sent : 2; }  // 2: queued parts, root not sent
}
template<typename A> __device__ __noinline__ void rroot_send(A& a) {
  const uint32_t v = a.link.identity; auto& L = tc_wire_lane[v]; auto& st = wstats(v);
  if (L.rr_sent != 2 || !L.rr_count) return;
  const auto& k = tc_rcpt_signed[v & (IDS - 1)][L.rr_position % RCPT_KEPT];
  if (k.position != L.rr_position || k.count != L.rr_count || k.view != L.rr_view) return;  // not signed yet
  L.rr_sent = 1;
  if (L.rr_parts >= A::FRAG_SLOTS) { ++st.rroots_stale; return; }
  auto w = start_message(a, COMMAND_MESSAGE);
  w.u32(RROOT_KIND); w.u64(k.view); w.u64(k.position); w.u32(uint32_t(k.count)); w.bytes(k.root, 32); w.bytes(k.signature, 64);
  if (emit(a, A::FRAG_BASE + A::FRAG_SLOTS - 1, w, validator_destinations(a) & ~(uint64_t(1) << v))) ++st.rroots_sent;
}
// accept_message: a receipt root from `source` (after the message header: u32 67, ...). True if taken.
template<typename A> __device__ __noinline__ bool rroot_take(A& a, uint32_t source, const uint8_t* p, uint32_t len) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS || source >= A::N_ || len != 4 + 8 + 8 + 4 + 32 + 64) return false;
  auto& st = wstats(v);
  const uint64_t view = auth::read64(p + 4), position = auth::read64(p + 12); const uint32_t count = auth::read32(p + 20);
  const uint8_t* root = p + 24; const uint8_t* signature = p + 56;
  uint8_t m[RCPT_MESSAGE]; const uint8_t domain[32] = TC_NODE_RECEIPTS_DOMAIN;
  copy32(m, domain); copy32(m + 32, a.genesis.id); auth::write32(m + 64, a.replica.stable.safety.market); auth::write32(m + 68, source);
  auth::write64(m + 72, view); auth::write64(m + 80, position); auth::write64(m + 88, count); copy32(m + 96, root);
#if TC_NODISK
  const bool ok = hot_verify(a.committee, source, HOT_RECEIPTS, m, RCPT_MESSAGE, signature, tc_wire_hot[v], view);
#else
  const bool ok = hot_verify(a.committee, source, HOT_RECEIPTS, m, RCPT_MESSAGE, signature, tc_wire_hot[v]);
#endif
  if (!ok) { ++st.rroots_bad; return false; }
  auto& k = tc_wire_rroot[v][position % RROOT_KEPT];
  k.position = position; k.count = count; k.view = view; k.signer = source; k.ok = 1; copy32(k.root, root);
  ++st.rroots_taken;
  return true;
}
// The follower's own receipt tree of a node, against the leader's signed root. When a node whose runs were all
// references is made whole (COPY), its runs are kept as its plan: per run, its positions in the node, its entry,
// and the leader's first arrival number and its batch's first receive slot (the reference part carries both). Once
// the node is staged here (its history entry holds the replayed results) and the leader's root for it is here
// (kind 67), the RCHECK job makes each event's leaf as the leader's window job made it (format B: the replayed
// result's event leaf, the leader's arrival number, its receive slot = its batch's first slot + the request's
// index in that batch) and the tree over them (window_level/window_range, as receipts_run); the lane compares one
// root. A node with a records part (no arrival data here) is counted unchecked.
constexpr uint32_t RPLANS = 8;
struct RPlan { uint32_t live, covered, runs, checked; uint64_t position, count, first, view; uint8_t id[32]; WireRun run[WIRE_RUNS]; };
__device__ RPlan tc_wire_rplan[WIRE_IDS][RPLANS];
__device__ uint32_t tc_wire_rplan_next[WIRE_IDS], tc_wire_rplan_busy[WIRE_IDS];
#ifdef TC_TEST_RROOT_FLIP
__device__ uint32_t tc_rr_flip_count;
#endif
template<typename A> __device__ void rplan_save(A& a, uint32_t source) {
  const uint32_t v = a.link.identity; auto& W = tc_wire_asm[v][source]; const auto& s = a.assembly[source];
  if (!auth::equal(W.hash, s.hash, 32) || !W.runs) return;
  auto& P = tc_wire_rplan[v][tc_wire_rplan_next[v]++ % RPLANS];
  P.live = 1; P.checked = 0; P.position = s.h.position; P.count = s.h.count; P.first = s.h.first; P.view = s.h.view; copy32(P.id, s.h.id);
  // In node order (a few runs: insertion). Not pinned: a run whose entry was reused before the check leaves the node unchecked.
  P.runs = 0; uint64_t covered = 0;
  for (uint32_t r = 0; r < W.runs; ++r) {
    uint32_t at = P.runs++;
    while (at && P.run[at - 1].first > W.run[r].first) { P.run[at] = P.run[at - 1]; --at; }
    P.run[at] = W.run[r]; covered += W.run[r].count;
  }
  P.covered = covered == s.h.count;
}
TC_FN void rcheck_release(uint32_t v, bool done) {
  const uint32_t k = tc_wire_rplan_busy[v];
  if (!k) return;
  auto& P = tc_wire_rplan[v][k - 1];
  if (done) { P.checked = 1; P.live = 0; }
  tc_wire_rplan_busy[v] = 0;
}
template<typename A> __device__ __noinline__ bool rcheck_queue(A& a) {
  const uint32_t v = a.link.identity; auto& st = wstats(v);
  for (uint32_t k = 0; k < RPLANS; ++k) {
    auto& P = tc_wire_rplan[v][k];
    if (!P.live || P.checked) continue;
    const auto& R = tc_wire_rroot[v][P.position % RROOT_KEPT];
    // The leader's root of this node: its position, count and view (another view's node at the same position is another node).
    if (!R.ok || R.position != P.position || R.count != P.count || R.view != P.view) continue;
    const auto at = find(a.replica.history, P.id);
    if (at >= A::BRANCHES_) continue;                                         // not staged here yet
    bool alive = P.covered && P.count <= MAX;
    for (uint32_t r = 0; r < P.runs && alive; ++r) alive = tc_wire[v][P.run[r].slot].generation == P.run[r].generation;
    if (!alive) { ++st.rcheck_unchecked; P.checked = 1; tc_wire_rplan_busy[v] = k + 1; rcheck_release(v, true); continue; }
    auto& j = tc_batch;
    j.wire_runs = P.runs; uint32_t total = 0;
    for (uint32_t r = 0; r < P.runs; ++r) { j.runs[r] = P.run[r]; j.run_start[r] = total; total += P.run[r].count; }
    j.run_start[P.runs] = total; j.rc_first = P.first; j.rc_entry = at; j.rc_bad = 0; j.count = uint32_t(P.count);
    tc_wire_rplan_busy[v] = k + 1;
    wire_job(a, RCHECK); j.wire = nullptr; TC_POST(j);
    return true;
  }
  return false;
}
template<typename A> __device__ void rcheck_finish(A& a) {
  auto& j = tc_batch; const uint32_t v = a.link.identity; auto& st = wstats(v);
  st.job_rcheck += j.t[1] - j.t[0];
  const uint32_t k = tc_wire_rplan_busy[v];
  if (k) {
    const auto& P = tc_wire_rplan[v][k - 1]; const auto& R = tc_wire_rroot[v][P.position % RROOT_KEPT];
    if (j.rc_bad) ++st.rcheck_unchecked;
    else if (R.position == P.position && R.view == P.view && auth::equal(R.root, j.wire_root, 32)) ++st.rcheck_ok;
    else ++st.rcheck_bad;  // the leader's signed receipts are not what this validator's replay gives: refused (kept as evidence)
  }
  rcheck_release(v, true);
}
#endif
// ---- the lane's queueing and finishing of the wire jobs (batch::step) ---------------------------------------
template<typename A> __device__ void wire_job(A& a, Kind kind) {
  auto& j = tc_batch;
#if TC_JOBS_SLOTS
  // Section 9: posted by the caller after its own fields (TC_POST).
  j.kind = kind; j.owner = &a; j.identity = a.link.identity; j.wire_bytes = j.wire_bad = j.wire_total = 0; j.beside = beside_now(kind);
#else
  j.kind = kind; j.owner = &a; j.identity = a.link.identity; j.wire_bytes = j.wire_bad = j.wire_total = 0; j.phase = QUEUED;
#endif
}
// The next job this validator's wire work wants (copies first: they hold a vote), queued; false if one was.
template<typename A> __device__ __noinline__ bool wire_queue(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return true;
  auto& L = tc_wire_lane[v]; auto& j = tc_batch;
  const uint64_t t0 = clock64();
  struct Lap { WireStats& st; uint64_t t0; __device__ ~Lap() { st.lane_step += clock64() - t0; } } lap{wstats(v), t0};
  L.pool_floor = a.request_count ? a.arrivals.held[0].number : NO_NUMBER; pool_mark(a);
  if (L.dirty) { L.dirty = 0; park_retry(a); }
#if TC_CORE_B
  park_ask(a);  // core B: a parked reference's kept set asked for again (no TX room before, or the answer lost)
#endif
  // COPY: a node made whole whose runs are not copied yet.
  for (uint32_t s = 0; s < WIRE_SOURCES; ++s) {
    auto& W = tc_wire_asm[v][s];
    if (!W.runs || !W.hold_len || W.copying) continue;
    uint32_t total = 0;
    j.wire_runs = 0;
    for (uint32_t r = 0; r < W.runs; ++r) {
      const auto& run = W.run[r];
      const auto& E = tc_wire[v][run.slot];
      if (E.generation != run.generation || E.state != W_HELD) { a.error = ACTOR_STATE; atomicOr(&tc_batch_error, 32ull); return true; }  // pinned: never
      j.runs[j.wire_runs] = run; j.run_start[j.wire_runs] = total; total += run.count; ++j.wire_runs;
    }
    j.run_start[j.wire_runs] = total;
    W.copying = 1; L.copy_source = s;
    wire_job(a, COPY); j.wire = nullptr; TC_POST(j);
    return false;
  }
#if TC_CORE_B_CATCHUP
  if (coreb::cbc_queue(a)) return false;  // core B's catch-up: a fetched body into its span
#endif
#if TC_CORE_B
  // Core B: the next decided node's execution (after copies: they hold votes; before intakes).
  if (coreb::exec_queue(a)) return false;
#endif
  // VERIFY: a kept set that came whole; INTAKE: a client batch that came whole (oldest first each).
  uint32_t kv = WIRE_SLOTS, ki = WIRE_SLOTS;
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
    const auto& E = tc_wire[v][k];
    if (E.state != W_DONE) continue;
    if (E.kind == BODY_KEPT) { if (kv == WIRE_SLOTS || E.done_order < tc_wire[v][kv].done_order) kv = k; }
    else if (ki == WIRE_SLOTS || E.done_order < tc_wire[v][ki].done_order) ki = k;
  }
  if (kv < WIRE_SLOTS) {
    auto& E = tc_wire[v][kv]; E.state = W_JOB;
    wire_job(a, VERIFY); j.wire = &E; j.count = E.count; TC_POST(j);
    return false;
  }
  if (ki < WIRE_SLOTS) {
    auto& E = tc_wire[v][ki]; E.state = W_JOB;
    In in{}; in.count = E.count;
    intake_queue(a, in);
    j.wire = &E; j.wire_bytes = 0; j.slot_base = E.slot_base;
    return false;
  }
#if TC_BATCH_RECEIPTS
  rroot_send(a);
  if (rcheck_queue(a)) return false;
#endif
  // ANSWER: the oldest want queued, when the sender is free.
  while (!L.out_active && L.q_head != L.q_tail) {
    const uint32_t q = L.q_head++ % QUEUE, k = L.q_slot[q];
    auto& E = tc_wire[v][k];
    if (E.generation != L.q_gen[q] || E.state != W_HELD) { ++wstats(v).answers_dropped; continue; }
    ++E.pins; L.out_slot = k; L.out_gen = E.generation; L.out_dest = L.q_dest[q]; copy32(L.out_id, E.root);
    wire_job(a, ANSWER); j.wire = &E; j.wire_out = tc_wire_out[v]; j.count = E.admitted; TC_POST(j);
    return false;
  }
#if TC_CORE_B_CATCHUP
  if (coreb::cbc_serve_queue(a)) return false;  // core B's catch-up: a decided node's body for a peer
#endif
  return true;
}
#if TC_JOBS_SLOTS
// Section 9: wire_queue's order and choices, one job a slot: g the other slot's kinds (COPY, CBEXEC unless exec_ok is
// false, VERIFY, RCHECK, ANSWER), i an INTAKE into the intake slot. False: one was queued.
template<typename A> __device__ __noinline__ bool wire_queue_slots(A& a, bool g, bool exec_ok, bool i, bool preverify = false) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return true;
  auto& L = tc_wire_lane[v]; auto& j = tc_batch;
  const uint64_t t0 = clock64();
  struct Lap { WireStats& st; uint64_t t0; __device__ ~Lap() { st.lane_step += clock64() - t0; } } lap{wstats(v), t0};
  L.pool_floor = a.request_count ? a.arrivals.held[0].number : NO_NUMBER; pool_mark(a);
  if (g) {
    if (L.dirty) { L.dirty = 0; park_retry(a); }
#if TC_CORE_B
    park_ask(a);
#endif
    for (uint32_t s = 0; s < WIRE_SOURCES; ++s) {
      auto& W = tc_wire_asm[v][s];
      if (!W.runs || !W.hold_len || W.copying) continue;
      uint32_t total = 0;
      j.wire_runs = 0;
      for (uint32_t r = 0; r < W.runs; ++r) {
        const auto& run = W.run[r];
        const auto& E = tc_wire[v][run.slot];
        if (E.generation != run.generation || E.state != W_HELD) { a.error = ACTOR_STATE; atomicOr(&tc_batch_error, 32ull); return true; }
        j.runs[j.wire_runs] = run; j.run_start[j.wire_runs] = total; total += run.count; ++j.wire_runs;
      }
      j.run_start[j.wire_runs] = total;
      W.copying = 1; L.copy_source = s;
      wire_job(a, COPY); j.wire = nullptr;
#if TC_JOBS_CHAIN && TC_CORE_B
      {  // section 10: the node's ORDER root right after its copy, in the same claim (its events are whole then)
        const auto& S = a.assembly[s];
        j.chain_order = S.h.count <= MAX && S.cmd.events.live() ? 1u : 0u; j.chain_count = S.h.count;
        j.chain_span = S.cmd.events; copy32(j.chain_node, S.cmd.node.id);
#if TC_CB_DATA_PREVIEW
        if (j.chain_order && preview_matches(a, s, S, W, j.wire_root)) j.chain_order = 2;
#endif
      }
#endif
      TC_POST(j);
      return false;
    }
#if TC_CORE_B_CATCHUP
    if (coreb::cbc_queue(a)) return false;  // core B's catch-up: a fetched body into its span
#endif
#if TC_CORE_B
    if (exec_ok && coreb::exec_queue(a)) return false;
#endif
  }
  uint32_t kv = WIRE_SLOTS, ki = WIRE_SLOTS;
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
    const auto& E = tc_wire[v][k];
    if (E.state != W_DONE) continue;
    if (E.kind == BODY_KEPT) { if (kv == WIRE_SLOTS || E.done_order < tc_wire[v][kv].done_order) kv = k; }
    else if (ki == WIRE_SLOTS || E.done_order < tc_wire[v][ki].done_order) ki = k;
  }
  if (g && kv < WIRE_SLOTS) {
    auto& E = tc_wire[v][kv]; E.state = W_JOB;
    wire_job(a, VERIFY); j.wire = &E; j.count = E.count; TC_POST(j);
    return false;
  }
  if (i && ki < WIRE_SLOTS) {
    auto& I = tc_batch_i;
    auto& E = tc_wire[v][ki];
#if TC_CB_INTAKE_PREVERIFY
    if (preverify) {
      if (!beside_now(INTAKE) || E.count > MAX || intake_preverified(E)) return true;
      E.state = W_JOB;
      I.owner = &a; I.identity = v; I.kind = INTAKE; I.count = E.count;
      I.wire = &E; I.beside = 1; I.preverify = 1; post(I);
      return false;
    }
    I.preverify = 0;
#else
    (void)preverify;
#endif
    E.state = W_JOB;
    In in{}; in.count = E.count;
    intake_queue(a, in);
    I.wire = &E; I.wire_bytes = 0; I.slot_base = E.slot_base; post(I);
    return false;
  }
  if (!g) return true;
#if TC_BATCH_RECEIPTS
  rroot_send(a);
  if (rcheck_queue(a)) return false;
#endif
  while (!L.out_active && L.q_head != L.q_tail) {
    const uint32_t q = L.q_head++ % QUEUE, k = L.q_slot[q];
    auto& E = tc_wire[v][k];
    if (E.generation != L.q_gen[q] || E.state != W_HELD) { ++wstats(v).answers_dropped; continue; }
    ++E.pins; L.out_slot = k; L.out_gen = E.generation; L.out_dest = L.q_dest[q]; copy32(L.out_id, E.root);
    wire_job(a, ANSWER); j.wire = &E; j.wire_out = tc_wire_out[v]; j.count = E.admitted; TC_POST(j);
    return false;
  }
#if TC_CORE_B_CATCHUP
  if (coreb::cbc_serve_queue(a)) return false;  // core B's catch-up: a decided node's body for a peer
#endif
  return true;
}
#endif
// A wire job's answer (j.phase READY, this validator's).
template<typename A> __device__ void wire_finish_intake(A& a) {
  auto& j = TC_ISLOT; const uint32_t v = a.link.identity;
  auto& L = tc_wire_lane[v]; auto& st = wstats(v);
  {
    auto& E = *static_cast<Entry*>(j.wire);
#if TC_CB_INTAKE_PREVERIFY
    if (j.preverify) { E.state = W_DONE; j.preverify = 0; j.phase = EMPTY; return; }
#endif
    In in{}; intake_finish(a, in);
    st.job_intake += j.t[5] - j.t[0];
    if (a.error) return;
    const uint32_t taken = j.first_root < j.count ? j.first_root : j.count;
    E.admitted = j.admitted; E.kept_bytes = j.wire_bytes; copy32(E.root, j.wire_root); E.number_base = j.number_base;
    E.deferred = j.fate_counts[F_DEFERRED] + (j.count - taken);
    E.state = j.admitted ? W_HELD : W_EMPTY;
    // The early promise: from the batch's last frame to its root known here and its signature queued (intake_finish).
    if (j.admitted && E.kind == BODY_CLIENT && E.pad2) {
      uint64_t ns; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
      const uint64_t d = ns > E.pad2 ? ns - E.pad2 : 0; st.promise_ns_sum += d; if (d > st.promise_ns_max) st.promise_ns_max = d; ++st.promises;
#if TC_CORE_B && TC_CB_BATCH_LATENCY
      tc_wire_admitted_ns[v][&E - tc_wire[v]] = ns;
#endif
    }
    ++st.intakes; st.intake_orders += j.admitted; st.intake_deferred += E.deferred; if (!j.admitted) ++st.intake_empty;
    L.dirty = 1;
  }
}
#if TC_JOBS_CHAIN && TC_CORE_B
template<typename A> __device__ void chain_order_put(A& a, const uint8_t* node, const uint8_t* root);  // after core_b.cuh
#if TC_CORE_B_CHAIN && TC_CB_FOREIGN_RANGES
TC_FN void chain_reference_ranges(const Job& j, const uint8_t order_root[32]);
#endif
#endif
template<typename A> __device__ __noinline__ void wire_finish(A& a) {
  auto& j = tc_batch; const uint32_t v = a.link.identity;
  auto& L = tc_wire_lane[v]; auto& st = wstats(v);
  if (j.kind == INTAKE) { wire_finish_intake(a); return; }
  j.phase = EMPTY;
  if (j.kind == VERIFY) {
    auto& E = *static_cast<Entry*>(j.wire);
    st.job_verify += j.t[1] - j.t[0];
    if (!j.wire_bad && auth::equal(j.wire_root, E.id, 32)) {
      E.admitted = E.count; E.kept_bytes = j.wire_bytes; copy32(E.root, E.id); E.number_base = NO_NUMBER; E.state = W_HELD;
      ++st.verified; L.dirty = 1;
    } else { E.state = W_EMPTY; ++st.verify_bad; }
    return;
  }
  if (j.kind == COPY) {
    st.job_copy += j.t[1] - j.t[0]; ++st.copy_jobs; st.copy_orders += j.run_start[j.wire_runs];
    auto& W = tc_wire_asm[v][L.copy_source];
    for (uint32_t r = 0; r < W.runs; ++r) {
      auto& E = tc_wire[v][W.run[r].slot];
      if (E.generation == W.run[r].generation && E.pins) --E.pins;
    }
#if TC_BATCH_RECEIPTS
    rplan_save(a, L.copy_source);
#endif
    W.runs = 0; W.copying = 0;
#if TC_JOBS_CHAIN && TC_CORE_B
    // Section 10: the ORDER root the chained job made over the node's events, cached for its vote check (follow_gate),
    // only while the assembly it was made from is the one this copy filled.
    if (j.chain_order && auth::equal(W.hash, a.assembly[L.copy_source].hash, 32)) {
      chain_order_put(a, j.chain_node, j.wire_root);
#if TC_CORE_B_CHAIN && TC_CB_FOREIGN_RANGES
      chain_reference_ranges(j, a.assembly[L.copy_source].cmd.node.history);
#endif
    }
    j.chain_order = 0;
#endif
    // The node is whole now: its held message is taken again (wire_refeed), unless its assembly moved on.
    if (auth::equal(W.hash, a.assembly[L.copy_source].hash, 32) && W.hold_len) W.hold_ready = 1;
    else { W.hold_len = 0; ++st.holds_stale; }
    return;
  }
#if TC_CORE_B
  if (j.kind == CBORDER) { coreb::order_finish(a); return; }
  if (j.kind == CBEXEC) { coreb::exec_take(a); return; }
#endif
#if TC_CORE_B_CATCHUP
  if (j.kind == CBCOPY) { coreb::cbc_copy_finish(a); return; }
  if (j.kind == CBGATHER || j.kind == CBANSWER) { coreb::cbc_gather_finish(a); return; }
#endif
  if (j.kind == LEADCOPY) {
#if TC_CORE_B_CHAIN && TC_CB_LEAD_FUSE
    if (j.count <= MAX) {
      st.job_lead_copy += j.t[2];
      coreb::lead_order_finished(v, j.t[1] - j.t[0]);
      if (L.lc_state == 1) { copy32(L.lc_root, j.wire_root); L.lc_state = 2; }
      return;
    }
#endif
    st.job_lead_copy += j.t[1] - j.t[0];
    if (L.lc_state == 1) L.lc_state = 2;
    return;
  }
#if TC_BATCH_RECEIPTS
  if (j.kind == RCHECK) { rcheck_finish(a); return; }
#endif
  if (j.kind == ANSWER) {
    st.job_answer += j.t[1] - j.t[0];
    L.out_total = j.wire_total; L.out_frames = wire_frames(j.wire_total); L.out_next = 0; L.out_active = j.wire_total != 0;
    if (!L.out_active) { auto& E = tc_wire[v][L.out_slot]; if (E.generation == L.out_gen && E.pins) --E.pins; }
    return;
  }
}
// actor_init: nothing held, parked, owed or planned (a store entry's arrival numbers are the old log's).
template<typename A> __device__ void wire_cleared(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS) return;
  for (uint32_t k = 0; k < WIRE_SLOTS; ++k) { auto& E = tc_wire[v][k]; E.state = W_FREE; E.pins = 0; ++E.generation; }
  for (uint32_t s = 0; s < WIRE_SOURCES; ++s) { auto& W = tc_wire_asm[v][s]; W.runs = W.hold_len = W.hold_ready = W.copying = 0; }
  for (uint32_t q = 0; q < PARKS; ++q) tc_wire_park[v][q].live = 0;
  auto& L = tc_wire_lane[v];
  const uint64_t seq = L.seq;
  static_assert(sizeof(WireLane) % 8 == 0, "cleared a word at a time");
  for (uint32_t w = 0; w < sizeof(WireLane) / 8; ++w) reinterpret_cast<uint64_t*>(&L)[w] = 0;
  L.seq = seq;  // receive positions keep rising
  if (tc_batch.owner == &a && tc_batch.phase != EMPTY && tc_batch.kind != INTAKE && tc_batch.kind != SETTLE) tc_batch.phase = EMPTY;
}
// Another validator's wire job left READY (its drive did not take it): undone, so it runs again.
TC_FN void wire_abandon() {
  auto& j = tc_batch; const uint32_t v = j.identity & (WIRE_IDS - 1);
  if (j.kind == INTAKE && j.wire) static_cast<Entry*>(j.wire)->state = W_DONE;
  else if (j.kind == VERIFY) static_cast<Entry*>(j.wire)->state = W_DONE;
#if !TC_CB_SLIM_TERM_ORDERING
  else if (j.kind == COPY) tc_wire_asm[v][tc_wire_lane[v].copy_source].copying = 0;
#endif
  else if (j.kind == ANSWER) { auto& E = tc_wire[v][tc_wire_lane[v].out_slot]; if (E.pins) --E.pins; }
  else if (j.kind == LEADCOPY) tc_wire_lane[v].lc_state = 0;
#if TC_CORE_B
  else if (j.kind == CBORDER) coreb::order_abandon(v);
  else if (j.kind == CBEXEC) coreb::exec_abandon(v);
#endif
#if TC_CORE_B_CATCHUP
  else if (j.kind == CBCOPY) coreb::cbc_copy_abandon(v);
  else if (j.kind == CBGATHER || j.kind == CBANSWER) coreb::cbc_gather_abandon(v);
#endif
#if TC_BATCH_RECEIPTS
  else if (j.kind == RCHECK) rcheck_release(v, false);
#endif
}

// ---- the grid jobs ---------------------------------------------------------------------------------------------
template<typename A> __device__ __noinline__ void run_copy(parallel::GridGroup g) {
  auto& j = tc_batch; const uint32_t R0 = g.rank(), G = g.size(), total = j.run_start[j.wire_runs];
  if (!R0) j.t[0] = clock_now();
  for (uint32_t t = R0; t < total; t += G) {
    uint32_t r = 0;
    while (r + 1 < j.wire_runs && j.run_start[r + 1] <= t) ++r;
    const auto& run = j.runs[r]; const uint32_t i = t - j.run_start[r], p = run.from + i;
    const Entry& E = *run.entry;
    const uint8_t* body = E.data();
    const uint8_t* rec = body + auth::read32(body + BODY_HEAD + 4 * E.kept[p]);
    auth::Request& q = run.dst[i];
    uint32_t len = auth::read32(rec); if (len > sizeof(q.bytes)) len = 0;
    q.length = len;
    for (uint32_t b = 0; b < len; ++b) q.bytes[b] = rec[4 + b];
#if TC_S5C_LEAF_RING
    leaf_put(run.span, run.first + i, E.leaves[p]);
#endif
#if TC_CORE_B
    // Core B: a kept set this validator's own intake verified: its key, for the execution job (a fetched one: none).
    if (E.kind == BODY_CLIENT) coreb::verified_put(j.identity & (WIRE_IDS - 1), run.span.start + run.first + i, E.vkeys[E.kept[p]]);
#endif
  }
  g.sync();
  if (!R0) { j.t[1] = clock_now(); TC_JOB_READY(j); }
  g.sync();
}
// Returns the validated encoded length, zero for a malformed record.
TC_FN uint32_t verify_kept_leaf(Entry& E, uint32_t i, const uint8_t* body, bool canonical_orig = false) {
  const uint32_t n=E.count, lo=BODY_HEAD+8*n;
  const uint32_t off=auth::read32(body+BODY_HEAD+4*i);
  const uint32_t end=i+1<n ? auth::read32(body+BODY_HEAD+4*(i+1)) : E.total;
  if (off<lo || end>E.total || off>end || end-off<4) return 0;
  const uint32_t len=auth::read32(body+off);
  if (len<proposal::REQUEST_MIN || len>proposal::REQUEST_MAX || 4+len!=end-off) return 0;
  proposal::body_leaf(body+off,E.leaves[i]);
  E.kept[i]=i;
  const uint32_t orig = auth::read32(body + BODY_HEAD + 4*n + 4*i);
  E.orig[i] = orig;
  return canonical_orig && orig != i ? 0 : end-off;
}
__device__ inline void verify_kept_leaves(Entry& E, uint32_t& bad, uint32_t& bytes,
                                                  uint32_t R0, uint32_t G, bool canonical_orig = false) {
  uint32_t total=0, invalid=0;
  for (uint32_t i=R0; i<E.count; i+=G) {
    const uint32_t encoded=verify_kept_leaf(E,i,E.data(),canonical_orig);
    invalid |= !encoded;
    total += encoded;
  }
  if (invalid) atomicOr(&bad, 1u);
  if (total) atomicAdd(&bytes, total);
}
template<typename A> __device__ __noinline__ void run_verify(parallel::GridGroup g) {
  auto& j = tc_batch; const uint32_t R0 = g.rank(), G = g.size();
  auto& E = *static_cast<Entry*>(j.wire);
  if (!R0) j.t[0] = clock_now();
  verify_kept_leaves(E, j.wire_bad, j.wire_bytes, R0, G);
  g.sync();
  wire_tree(E.leaves, E.count, j.wire_a, j.wire_b, j.wire_root, R0, G, g);
  if (!R0) { j.t[1] = clock_now(); TC_JOB_READY(j); }
  g.sync();
}
// Block 0: exclusive prefix sums of value(i), i < n, into pos[i]; the total into *total.
template<typename Value>
__device__ void block_sums(uint32_t n, Value value, uint32_t* pos, uint32_t* sums, uint32_t* total) {
  if (blockIdx.x) return;
  const uint32_t T = blockDim.x <= 1024 ? blockDim.x : 1024, t = threadIdx.x;
  const uint32_t c = (n + T - 1) / T, lo = t < T ? (t * c < n ? t * c : n) : n, hi = lo + c < n ? lo + c : n;
  uint32_t s = 0;
  if (t < T) for (uint32_t i = lo; i < hi; ++i) s += value(i);
  if (t < T) sums[t] = s;
  __syncthreads();
  for (uint32_t d = 1; d < T; d <<= 1) {
    const uint32_t x = t < T && t >= d ? sums[t - d] : 0;
    __syncthreads();
    if (t < T) sums[t] += x;
    __syncthreads();
  }
  if (t < T) {
    uint32_t run = sums[t] - s;
    for (uint32_t i = lo; i < hi; ++i) { pos[i] = run; run += value(i); }
    if (t == T - 1) *total = sums[T - 1];
  }
  __syncthreads();
}
template<typename A> __device__ __noinline__ void run_answer(parallel::GridGroup g) {
  auto& j = tc_batch; const uint32_t R0 = g.rank(), G = g.size();
  const auto& E = *static_cast<const Entry*>(j.wire);
  const uint8_t* body = E.data();
  const uint32_t k = E.admitted, head = BODY_HEAD + 8 * k;
  if (!R0) j.t[0] = clock_now();
  auto size = [&](uint32_t p) -> uint32_t {
    const uint32_t i = E.kept[p], off = auth::read32(body + BODY_HEAD + 4 * i);
    return 4 + auth::read32(body + off);
  };
  block_sums(k, size, j.pos, j.sums, &j.wire_total);
  g.sync();
  uint8_t* out = j.wire_out;
  uint32_t capacity = WIRE_BYTES;
#if TC_CBC_LARGE_BODY
  if (j.kind == CBANSWER) capacity = WIRE_BODY_CAPACITY;
#endif
  const bool fits = head + j.wire_total <= capacity;
  for (uint32_t p = R0; fits && p < k; p += G) {
    const uint32_t i = E.kept[p], off = auth::read32(body + BODY_HEAD + 4 * i), w = 4 + auth::read32(body + off);
    auth::write32(out + BODY_HEAD + 4 * p, head + j.pos[p]); auth::write32(out + BODY_HEAD + 4 * k + 4 * p, E.orig[p]);
    for (uint32_t b = 0; b < w; ++b) out[head + j.pos[p] + b] = body[off + b];
  }
  g.sync();
  if (!R0) {
    auth::write32(out, BODY_KEPT); auth::write32(out + 4, k);
    j.wire_total = fits ? head + j.wire_total : 0;
    j.t[1] = clock_now(); TC_JOB_READY(j);
  }
  g.sync();
}
} // namespace tc::consensus::batch
#if TC_CORE_B
#include "core_b.cuh"
#if TC_JOBS_CHAIN && TC_CORE_B
namespace tc::consensus::batch {
template<typename A> __device__ void chain_order_put(A& a, const uint8_t* node, const uint8_t* root) {
  coreb::order_put(coreb::lane_of(a.link.identity), node, root);
}
#if TC_CORE_B_CHAIN && TC_CB_FOREIGN_RANGES
TC_FN void chain_reference_ranges(const Job& j, const uint8_t order_root[32]) {
  // Fragments already passed the assembly bounds and overlap checks. A COPY
  // covering all positions exclusively by verified local kept sets supplies
  // exact local arrival ranges for the node.
  if (!j.chain_count || j.run_start[j.wire_runs] != j.chain_count ||
      j.wire_runs > CBC_RUNS || !equal(j.wire_root, order_root, 32)) return;
  const uint32_t v = j.identity & (WIRE_IDS - 1);
  if (coreb::foreign_find(v, j.chain_node)) return;
  coreb::CbcOwn ranges{};
  for (uint32_t r = 0; r < j.wire_runs; ++r) {
    const auto& run = j.runs[r];
    const auto& entry = *run.entry;
    if (entry.generation != run.generation || entry.state != W_HELD ||
        entry.kind != BODY_CLIENT || entry.number_base == NO_NUMBER ||
        !run.count || uint64_t(run.from) + run.count > entry.admitted ||
        entry.number_base >= NO_NUMBER - run.from - (run.count - 1)) return;
    ranges.lo[r] = entry.number_base + run.from;
    ranges.hi[r] = ranges.lo[r] + run.count - 1;
    ++ranges.nr;
  }
  copy32(ranges.node, j.chain_node);
  ranges.valid = 1;
  auto& slot = coreb::tc_cbc_foreign[v][coreb::tc_cbc_foreign_next[v]++ % coreb::CBC_FOREIGN];
  if (slot.ranges.valid && slot.ranges.decided && slot.position > coreb::tc_cbc_foreign_pos[v])
    coreb::tc_cbc_foreign_pos[v] = slot.position;
  slot = {ranges, 0};
}
#endif
}
#endif
#endif
#endif
