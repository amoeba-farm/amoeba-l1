// Included by the funded fixture after the scalar receiver.
namespace api_source {

#if TC_CB_EDGE_SIGNATURE
#include "core_b_external_api_edge.cuh"
#endif

__device__ uint32_t warp_receive;
__device__ uint32_t warp_duplicates;
__device__ uint64_t rx_fast_frames, rx_duplicate_frames;

#if TC_CB_TERM_ARRIVAL && TC_SETTLEMENT
// Imports (kind 7, settle/chain.cuh: an oracle close or settle row, unsigned). What authorizes one is this validator's
// checked-value ring: the sink module's `imports` (core_b_live_sink.cu), the rows the oracle service posts from
// note-accepted batches; every validator's sink executes an import only when its own ring holds the same row. The
// driver hands the leader's ordering module that ring's address (tc_term_import_ring_attach; bundle/driver/
// oracle_ring.py attach_ordering). The leader places a kind-7 request only when it parses as an import, the ring
// holds exactly its row (settle::ring_check, the sink's own check) and this term has not placed that (market, op, n)
// yet; any other kind-7 request is dropped with no reply, counted by reason. No ring attached: every kind-7 request is
// dropped. A placed import must be the last record of its range (core_b_exec.cuh), so it ends its range
// (tc_arrival::import_pending): until the range closes every other placement waits (BUSY with the range ring, else
// refused as for capacity), and the range closes as soon as the pipeline can propose it (arrival_close_ready).
namespace imports {
__device__ const ::tc::settle::Ring* ring;
__device__ uint32_t ends;  // tc_arrival::import_pending: k + 1 of the open range an import ends, 0 none
// (market, op, n) of the imports placed this term, the last DONE of them. A row stays in a ring of RING_ROWS (16) only
// while at most 15 rows are posted after it, so while it is there at most 31 other rows can have been placed: a row
// still in the ring is still in this list, and a copy of a placed import (any client can send one) is dropped.
constexpr uint32_t DONE = 2 * ::tc::settle::RING_ROWS;
__device__ uint64_t done_n[DONE];
__device__ uint32_t done_market[DONE], done_op[DONE], done_count;
__device__ unsigned long long placed, ending, filled, no_ring, malformed, absent, mismatch, repeated, waited,
                              end_refused, end_requests, closes;
TC_FN bool pending() { return tc_arrival::import_pending(arrival::cursor, ends); }
// Why this kind-7 request may not be placed: 0 it may; else 1 not an import's form, 2 no ring, 3 its row not in the
// ring, 4 another row in the ring, 5 placed before (tc_junk's IMPORT_* reasons, in that order). Reads only: asked by
// the scalar owner (authorized) and by the grid receive's warps for the junk they drop, both holding the placement
// lease (nothing writes done_* meanwhile).
TC_FN uint32_t refusal(const uint8_t* request, uint32_t bytes, ::tc::TxVector& tx, uint32_t& market) {
  if (!::tc::settle::parse_import(request, bytes, tx, market)) return 1;
  const ::tc::settle::Ring* r = *reinterpret_cast<const ::tc::settle::Ring* const volatile*>(&ring);  // set by its kernel
  if (!r) return 2;
#if TC_UNIFIED_INGRESS
  // The unified chain (contract 14.7): every import's ring row is its body field for field; HOUSE_REVENUE (9) is
  // ringless (the sink checks its amount against its section).
  if (tx.op != 9) {
    const auto check = ::tc::settle::ring_check_unified(r, tx);
    if (check == ::tc::settle::RING_ABSENT) return 3;
    if (check != ::tc::settle::RING_MATCH) return 4;
  }
#else
#if TC_CREDIT && TC_ORACLE_CASH
  // The house's revenue (settle/chain.cuh OP_HOUSE_REVENUE): no ring row; the sink checks its amount against the
  // market's state. Placed once per (market, op, n) as any import.
  if (tx.op != ::tc::settle::OP_HOUSE_REVENUE) {
#endif
  const auto check = ::tc::settle::ring_check(r, market, tx.op, tx.target, ::tc::settle::row_value(tx),
                                              ::tc::settle::row_source(tx), tx.account);
  if (check == ::tc::settle::RING_ABSENT) return 3;
  if (check != ::tc::settle::RING_MATCH) return 4;
#if TC_CREDIT && TC_ORACLE_CASH
  }
#endif
#endif  // TC_UNIFIED_INGRESS
  const uint32_t known = done_count < DONE ? done_count : DONE;
  for (uint32_t i = 0; i < known; ++i)
    if (done_market[i] == market && done_op[i] == tx.op && done_n[i] == tx.target) return 5;
  return 0;
}
// A refused kind-7 request, counted by its reason (refusal's code). The grid's warps count with atomics.
TC_FN void count_refused(uint32_t why, bool atomic = false) {
  unsigned long long* const counter[5] = {&malformed, &no_ring, &absent, &mismatch, &repeated};
  if (!why || why > 5) return;
  if (atomic) atomicAdd(counter[why - 1], 1ull);
  else ++*counter[why - 1];
}
// May this kind-7 request be placed? Holding the placement lease. A refusal is counted by its reason.
TC_FN bool authorized(const uint8_t* request, uint32_t bytes, ::tc::TxVector& tx, uint32_t& market) {
  const uint32_t why = refusal(request, bytes, tx, market);
  count_refused(why);
  return !why;
}
// The import was just placed in range k: remember it, and end k with it unless it filled k.
TC_FN void placed_in(uint32_t k, const ::tc::TxVector& tx, uint32_t market) {
  const uint32_t i = done_count++ % DONE;
  done_market[i] = market; done_op[i] = tx.op; done_n[i] = tx.target;
  ends = tc_arrival::import_end_after(arrival::cursor, k);
  ++placed;
  if (ends) ++ending; else ++filled;
}
// A datagram of `requests` that must wait: the open range ends with an import. As the range ring's refusal
// (assemble_arrival): BUSY to its client, who sends it again; without the ring, refused as for capacity.
TC_FN void wait_for_end(const transport::Fragment& frame, uint32_t requests) {
  ++end_refused; end_requests += requests;
  ++arrival::refused_capacity; arrival::refused_requests += requests;
#if TC_CB_TERM_RANGE_RING
  if (RANGE_RING_ON) {
#if TC_OPEN_CLIENTS
    busy::push(frame.id, open_clients::sender, arrival::cursor.k, requests);
#else
    busy::push(frame.id, 0, arrival::cursor.k, requests);
#endif
  }
#else
  (void)frame;
#endif
}
}  // namespace imports
// The sink module's import ring (its device address, same context), or 0 for none: then no kind-7 request is placed.
extern "C" __global__ void tc_term_import_ring_attach(uint64_t address) {
  if (blockIdx.x || threadIdx.x) return;
  imports::ring = reinterpret_cast<const ::tc::settle::Ring*>(address);
  __threadfence();
}
// out[0] attached, [1] placed, [2] of them ending their range, [3] filling it, refused kind-7 requests: [4] no ring,
// [5] not an import's form, [6] row not in the ring, [7] another row in the ring, [8] placed before (all dropped, no
// reply); [9] authorized imports that waited because another import ends the open range (BUSY; also in [10]);
// [10] datagrams and [11] requests that waited for an import's range to end; [12] ranges closed for an import.
extern "C" __global__ void tc_term_import_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  namespace i = imports;
  out[0] = i::ring != nullptr; out[1] = i::placed; out[2] = i::ending; out[3] = i::filled;
  out[4] = i::no_ring; out[5] = i::malformed; out[6] = i::absent; out[7] = i::mismatch; out[8] = i::repeated;
  out[9] = i::waited; out[10] = i::end_refused; out[11] = i::end_requests; out[12] = i::closes;
}
#endif

#if TC_CB_TERM_API_GRID_RX
__device__ uint32_t rx_lease, rx_wait, rx_error;
#if TC_CB_TERM_MIXED_GRID_PREFIX
#if !TC_CB_TERM_ARRIVAL_MIXED || !TC_CB_TERM_MIXED_LEASE_CLOSE || !TC_CB_TERM_MIXED_API_GRID_RX
#error TC_CB_TERM_MIXED_GRID_PREFIX requires mixed arrival grid with lease close
#endif
__device__ unsigned mixed_prefix_mode;
__device__ unsigned long long prefix_metrics[14];
__device__ uint64_t wait_began, sampled_head, sampled_position;
constexpr unsigned PREFIX_SAMPLE_CAP=2048;
__device__ uint64_t prefix_samples[PREFIX_SAMPLE_CAP][8];
TC_FN void sample_prefix(uint64_t start,uint64_t end,uint64_t first,uint64_t head,uint64_t taken,
                         uint64_t from,uint64_t to,uint64_t kind){
 const auto index=prefix_metrics[13]++;
 if(index>=PREFIX_SAMPLE_CAP)return;
 auto*v=prefix_samples[index];v[0]=start;v[1]=end;v[2]=first;v[3]=head;v[4]=taken;v[5]=from;v[6]=to;v[7]=kind;
}
extern "C" __global__ void tc_term_mixed_grid_prefix_samples(uint64_t* out,unsigned n){
 const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n*8&&i<PREFIX_SAMPLE_CAP*8)out[i]=prefix_samples[i/8][i%8];
}
#endif
__device__ unsigned long long rx_published_taken;
constexpr uint32_t REPAIR_RX_RING = 2;
__device__ bool separate_repair_rx;
__device__ uint64_t repair_rx_taken;

extern "C" __global__ void tc_term_funded_separate_repair_rx(uint32_t enable, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (enable) {
    const auto& wire=endpoints[0].wire;
    if (live.who || !grid_rx_enabled || accepted || live.published ||
        wire.in_rings <= REPAIR_RX_RING || !wire.in_capacity[REPAIR_RX_RING]) {
      live.error=94;
      return;
    }
    separate_repair_rx=true;
  }
  *out=repair_rx_taken;
}

#if TC_CB_EDGE_RELIABLE_DENIAL
extern "C" __global__ void tc_term_edge_delivery_config(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (edge::enabled() && separate_repair_rx && !state.taken && (mode == 1 || mode == 2)) {
    edge::reliable = true;
    edge::test_drop = mode == 2;
  }
  out[0] = edge::reliable;
}
extern "C" __global__ void tc_term_edge_delivery_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = edge::Counter(edge::acked).load(cuda::memory_order_acquire);
  out[1] = edge::Counter(edge::retired).load(cuda::memory_order_acquire);
  out[2] = edge::Counter(edge::retries).load(cuda::memory_order_acquire);
  out[3] = edge::Counter(edge::dropped).load(cuda::memory_order_acquire);
  out[4] = edge::Counter(edge::ack_bad).load(cuda::memory_order_acquire);
}

// This parser exists only on the separate repair ring, whose physical cursor
// advances independently of the retained ordered-input head.
TC_FN bool receive_edge_ack(const tc_wire_record* slot) {
  constexpr uint8_t tag[16] = "TC/api-dack/v1";
  constexpr uint32_t ack_bytes = 64;
  constexpr auto offset = transport::FRAME_HEADER + transport::HEADER_BYTES;
  const auto header = __ldcg(reinterpret_cast<const uint4*>(slot));
  if (header.x != offset + ack_bytes || (header.y & 0xffff) != 1) return false;
  auto& e = endpoints[0];
  const auto& peer = e.wire.peers[api::ID - 1];
  if (!(peer.flags & TC_WIRE_PEER_PRESENT) || peer.addr != header.z ||
      peer.src_port[1] != (header.w & 0xffff)) return false;
  // Copy published bytes through the same cache-global path as normal RX
  // before inspecting the tag. A ring slot may carry a previous generation.
  bridge::copy(e.frame, slot, header.x);
  if (!auth::equal(e.frame.bytes + offset, tag, sizeof(tag))) return false;
  transport::Fragment fragment{};
  if (transport::decode(e.frame, header.x, api::ID, 1, fragment) && !fragment.index &&
      fragment.total == ack_bytes && fragment.length == ack_bytes) {
    uint8_t id[32];
    transport::message_id(fragment.payload, ack_bytes, id);
    if (auth::equal(id, fragment.id, 32)) {
      edge::Refusal ack{auth::read64(fragment.payload + 24), {}};
      copy32(ack.request, fragment.payload + 32);
      if (edge::acknowledge(auth::read64(fragment.payload + 16), ack)) return true;
    }
  }
  edge::Counter(edge::ack_bad).fetch_add(1, cuda::memory_order_relaxed);
  return true;
}
#endif

TC_FN void receive_repair_ring() {
  if (!separate_repair_rx || live.error) return;
  const auto& wire=endpoints[0].wire;
  const auto* records=reinterpret_cast<const tc_wire_record*>(wire.in_records[REPAIR_RX_RING]);
  const uint64_t capacity=wire.in_capacity[REPAIR_RX_RING];
  const uint64_t available=bridge::load_volatile(wire.in_head[REPAIR_RX_RING])-repair_rx_taken;
  if (!available) return;
  if (available>capacity) { live.error=29; return; }
  __threadfence();
  const uint64_t end=repair_rx_taken+min(available,uint64_t(RX_BUDGET));
  while (repair_rx_taken<end) {
    const auto* slot=records+(repair_rx_taken++ & (capacity-1));
#if TC_CB_EDGE_RELIABLE_DENIAL
    if (edge::reliable && receive_edge_ack(slot)) continue;
#endif
    if (!receive_frame(slot,false)) { frag_trace_refused(slot); rx_tolerate(); }  // Dropped, counted
  }
  __threadfence_system();
  bridge::store_volatile(wire.in_tail[REPAIR_RX_RING],repair_rx_taken);
}

#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
extern "C" __global__ void tc_term_mixed_retain_head(uint32_t enable, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (enable && !live.who && arrival::mixed_enabled && arrival::close_mode &&
      grid_rx_enabled && separate_repair_rx && !state.taken)
    arrival::retain_head = true;
  out[0] = arrival::retain_head;
  out[1] = uint32_t(arrival::head_disposition());
  out[2] = arrival::held_events;
  out[3] = arrival::released_events;
  out[4] = arrival::held_sequence;
  out[5] = arrival::held_range;
}
#if TC_CB_TERM_RANGE_RING
// Ring: the open range has no room yet (its slot or its source slot is still an
// older range's). The request is dropped, as when the source ring is full, and the client sends it again. It is
// not held at the head of the ring: the followers' body requests share that ring, and the slot may be waiting
// on exactly them (card run load4c, R = 4, stalled that way).
__device__ unsigned long long ring_refused;
// (Its BUSY reply: busy::push, core_b_external_api_source.cuh.)
#endif
// Exactly one available fresh slot prefix can serve any suffix of one legal API
// datagram. A physical byte overflow therefore belongs to its occupied opening
// slot. A different slot or an empty opening is a genuine invariant failure.
TC_FN bool retain_overflow(uint32_t k, uint32_t rows, uint32_t bytes) {
  if (!arrival::retain_head) return false;
  // Do not close or consume an impossible packet. Check all segments of a retry
  // at a fresh successor before changing either the position or the ring tail.
  if (k != arrival::cursor.k || !arrival::cursor.index) { live.error=125; return true; }
  tc_arrival::Cursor retry{k+1,0,arrival::cursor.position};
  tc_arrival::Segment segments[tc_arrival::MAX_SEGMENTS];
  uint32_t n=0;
#if TC_CB_TERM_RANGE_RING
  // Ring: the successor's slot is not its own yet. Keep the packet at the head as for a successor that fits;
  // after the close it waits for the slot like any request (source_room).
  if (RANGE_RING_ON && !range_ring::writable(k+1)) {
    arrival::held_sequence = state.taken; arrival::held_range = k; ++arrival::held_events; ++range_ring::full_turns;
    return true;
  }
#endif
  const auto result=tc_arrival::place(retry,arrival::widths,nullptr,state.count,range_ring::limit(state.count),
                                       rows,rows>1,segments,n);
  if (result != tc_arrival::ADMITTED) {
    live.error=result==tc_arrival::REFUSED_CAPACITY ? 126 : 125;
    return true;
  }
  for (uint32_t i=0;i<n;++i) {
    const uint32_t r=segments[i].k;
    if (!arrival::mixed(r) || arrival::payload_bytes[r] ||
        batch::BODY_HEAD+8ull*arrival::caps[r]+uint64_t(segments[i].count)*(4ull+bytes) >
          arrival::byte_caps[r]) { live.error=125; return true; }
  }
  arrival::held_sequence = state.taken;
  arrival::held_range = k;
  ++arrival::held_events;
  return true;
}
#endif

extern "C" __global__ void tc_term_funded_api_grid_rx_enable() {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !warp_receive || !state.local_delivery || state.reserve_gap ||
      rx_multiplier>1 || accepted || live.published) { live.error=85; return; }
  grid_rx_enabled=1;
}

constexpr uint32_t CONTROL_DRAIN_LIMIT=16;
__device__ bool drain_peer_credits;
__device__ uint64_t drain_credit_leases,drain_credit_records,drain_extra_credits,drain_credit_caps;

extern "C" __global__ void tc_term_funded_api_credit_drain(uint32_t mode,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode<=1 && !live.who && grid_rx_enabled && !state.taken)
    drain_peer_credits=bool(mode);
  out[0]=drain_peer_credits;
  out[1]=drain_credit_leases;
  out[2]=drain_credit_records;
  out[3]=drain_extra_credits;
  out[4]=drain_credit_caps;
}

#if TC_CB_EDGE_SIGNATURE
#if TC_CB_EDGE_DIRECT_DENIAL
TC_FN bool edge_prepared_all_keep(uint64_t position);
#endif
// Runs under rx_lease on the protocol owner. receive_frame uses its scratch,
// also shared with repair RX; the independent input graph never enters it.
TC_FN void receive_edge_control(const tc_wire_record* records, uint64_t capacity, const tc_wire_attach& wire) {
  const uint64_t first = state.taken, head = bridge::load_volatile(wire.in_head[1]);
  if (head < first || head - first > capacity) { live.error = 29; return; }
  if (edge::wave_first > first || edge::wave_count > head - edge::wave_first ||
      first - edge::wave_first > edge::wave_count) { live.error = 29; return; }
  const uint64_t wave_end = edge::wave_first + edge::wave_count;
#if TC_CB_EDGE_GRID_PREFIX && !TC_CB_EDGE_DIRECT_DENIAL
  // An exceptional frame stays ordered on the owner. Resume the still
  // owned, checked suffix in the grid without rereading or reverifying it.
  const uint64_t end = min(wave_end, first + 1);
#else
  const uint64_t end = wave_end;
#endif
  const uint32_t initial_range = arrival::cursor.k;
  const auto initial_position = arrival::cursor.position;
  while (state.taken < end && !live.error &&
         arrival::head_disposition() != arrival::HeadDisposition::retained) {
    edge::blocked = false;
    if (!receive_frame(records + (state.taken & (capacity - 1)))) { frag_trace_refused(records + (state.taken & (capacity - 1))); rx_tolerate(); }
    if (edge::blocked || live.error || arrival::head_disposition() == arrival::HeadDisposition::retained) break;
    ++state.taken;
    if (arrival::cursor.k - initial_range >= arrival::OPEN - tc_arrival::MAX_SEGMENTS) break;
#if TC_CB_EDGE_DIRECT_DENIAL
    if (state.taken < end && edge_prepared_all_keep(state.taken)) break;
#endif
  }
  if (arrival::cursor.position != initial_position) arrival::mixed_last_admitted = now_ns();
}
#endif

// Only the protocol owner handles non-batch controls and ambiguous frames.
TC_FN void receive_grid_control() {
  if (!atomicAdd(&rx_wait,0u) || atomicCAS(&rx_lease,0u,1u)!=0) return;
  __threadfence();
  const auto& wire=endpoints[0].wire;
  const auto* records=reinterpret_cast<const tc_wire_record*>(wire.in_records[1]);
  const auto capacity=wire.in_capacity[1];
#if TC_CB_EDGE_SIGNATURE
  if (edge::enabled()) {
    receive_edge_control(records, capacity, wire);
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1], state.taken);
    atomicExch(&rx_published_taken, state.taken);
    atomicExch(&rx_wait, 0u);
    atomicExch(&rx_lease, 0u);
    return;
  }
#endif
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  // A snapshot of the visible ring belongs to this single rx_lease owner until
  // its tail is published. Keep the existing per-frame parser, order and checks.
  if (arrival::mixed(arrival::cursor.k)) {
    const uint64_t first = state.taken;
#if TC_CB_TERM_MIXED_GRID_PREFIX
    const uint64_t owner_at=mixed_prefix_mode?now_ns():0,from=arrival::cursor.position;
    if(mixed_prefix_mode && wait_began){const uint64_t elapsed=owner_at-wait_began;++prefix_metrics[8];
      prefix_metrics[9]+=elapsed;prefix_metrics[10]=max(uint64_t(prefix_metrics[10]),elapsed);wait_began=0;}
#endif
    const uint64_t head = bridge::load_volatile(wire.in_head[1]);
    const uint32_t first_range = arrival::cursor.k;
    if (head < first || head - first > capacity) {
      live.error = 29;
    } else {
      const uint64_t end = first + min(head-first, uint64_t(tc_mixed_lease::MAX_DATAGRAMS));
      const uint64_t before = arrival::cursor.position;
#if TC_SETTLEMENT
      const unsigned long long endings = imports::ending;
#endif
      while (state.taken < end && !live.error) {
        if (!receive_frame(records + (state.taken & (capacity-1)))) { frag_trace_refused(records + (state.taken & (capacity-1))); rx_tolerate(); }  // fix-junk: dropped, counted
#if TC_CB_TERM_MIXED_RETAIN_HEAD
        if (arrival::retain_head && (live.error==125 || live.error==126 ||
            arrival::head_disposition() == arrival::HeadDisposition::retained)) break;
#endif
        ++state.taken;
        if (tc_mixed_lease::exhausted(arrival::cursor.k, state.count, arrival::cursor.position,
                                     arrival::end_position)) live.error = 126;
#if TC_SETTLEMENT
        // An import now ends the open range: stop here, so the grid's next turn can close it (arrival_close_ready)
        // before the datagrams behind it are taken (each would only wait).
        if (imports::ending != endings) break;
#endif
        // Leave room for all segments of the next packet in the eight-slot
        // root ring. The ordinary input graph finishes prior generations.
        if (arrival::cursor.k - first_range >= arrival::OPEN - tc_arrival::MAX_SEGMENTS) break;
      }
      if (before != arrival::cursor.position) arrival::mixed_last_admitted = now_ns();
      ++arrival::mixed_drain_turns;
      arrival::mixed_drain_frames += state.taken - first;
#if TC_CB_TERM_MIXED_GRID_PREFIX
      if(mixed_prefix_mode){const uint64_t finish=now_ns();prefix_metrics[11]+=finish-owner_at;
        sample_prefix(owner_at,finish,first,head,state.taken,from,arrival::cursor.position,2);}
#endif
    }
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1], state.taken);
    atomicExch(&rx_published_taken, state.taken);
    atomicExch(&rx_wait, 0u);
    atomicExch(&rx_lease, 0u);
    return;
  }
#endif
  const auto credits_before=drain_peer_credits ? credit_rx : 0;
  if (!receive_frame(records+(state.taken&(capacity-1)))) { frag_trace_refused(records+(state.taken&(capacity-1))); rx_tolerate(); }  // fix-junk: dropped, counted
  ++state.taken;
  if (drain_peer_credits && !live.error && credit_rx!=credits_before) {
    // Snapshot only after claiming the lease. Unconsumed, malformed and non-credit heads
    // stay on the ring for normal grid planning and the ordinary scalar error policy.
    const uint64_t head=bridge::load_volatile(wire.in_head[1]);
    const uint64_t visible=head-state.taken;
    uint32_t credits=1;
    if (visible<capacity) {
      __threadfence();
      while (state.taken<head && credits<CONTROL_DRAIN_LIMIT) {
        if (!receive_frame<true>(records+(state.taken&(capacity-1)))) break;
        ++state.taken; ++credits;
      }
      if (credits==CONTROL_DRAIN_LIMIT && state.taken<head) ++drain_credit_caps;
    }
    ++drain_credit_leases;
    drain_credit_records+=credits;
    drain_extra_credits+=credits-1;
  }
  __threadfence_system();
  bridge::store_volatile(wire.in_tail[1],state.taken);
  atomicExch(&rx_published_taken,state.taken);
  atomicExch(&rx_wait,0u);
  atomicExch(&rx_lease,0u);
}

TC_FN void check_grid_receive_error() {
  if (threadIdx.x || !grid_rx_enabled) return;
  if (live.error) atomicCAS(&rx_error,0u,live.error);
  else live.error=atomicAdd(&rx_error,0u);
}

extern "C" __global__ void tc_term_funded_api_sync_receive_error() {
  if (!blockIdx.x) check_grid_receive_error();
}
#endif

extern "C" __global__ void tc_term_funded_api_warp_receive() {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !ingress || !outbox || !state.coalesced_rx || accepted || live.published) {
    live.error=77;
    return;
  }
  warp_receive=1;
}

extern "C" __global__ void tc_term_funded_api_warp_duplicates() {
  if (!blockIdx.x && !threadIdx.x && warp_receive && !accepted && !live.published) warp_duplicates=1;
}

extern "C" __global__ void tc_term_funded_api_rx_work_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=rx_fast_frames;
  out[1]=state.taken-rx_fast_frames;
  out[2]=rx_peak_service_ns;
  out[3]=rx_peak_backlog_gap_ns;
}

extern "C" __global__ void tc_term_funded_api_rx_duplicates(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out=rx_duplicate_frames;
}

struct BatchPlan { uint32_t range, first, count, offset; bool repeated, compact; };
constexpr uint32_t COMPACT_MAX = (transport::FRAGMENT_BYTES-COMPACT_HEADER)/body_pack::RETAINED;
__device__ bool compact_groups;
__device__ uint32_t compact_map[TRADE_BYTES/2];

extern "C" __global__ void tc_term_funded_api_compact_groups() {
  if (blockIdx.x) return;
  if (live.who || !ingress || !early_fanout || accepted || live.published) {
    if (!threadIdx.x) live.error=93;
    return;
  }
  const uint32_t word = threadIdx.x;
  if (word < TRADE_BYTES / 2) {
    const body_pack::Layout example{1, batch::BODY_HEAD + 8 + STRIDE};
    const uint32_t field = 4 + 2 * word;
    compact_map[word] = body_pack::selector(field, example) |
                        (body_pack::selector(field + 1, example) << body_pack::SELECTOR_BITS);
  }
  __syncthreads();
  if (!threadIdx.x) compact_groups = true;
}

TC_FN uint16_t compact_word(const uint8_t* packed, uint32_t word, bool mapped=false) {
  constexpr uint32_t mask = (1u << body_pack::SELECTOR_BITS)-1;
  const uint32_t plan = compact_map[word], low = plan & mask, high = plan >> body_pack::SELECTOR_BITS;
  if (mapped && low<body_pack::LITERAL && !(low&1) && high==low+1)
    return __ldcg(reinterpret_cast<const uint16_t*>(packed+low));
  const uint8_t a = low>=body_pack::LITERAL ? uint8_t(low) : mapped ? __ldcg(packed+low) : packed[low];
  const uint8_t b = high>=body_pack::LITERAL ? uint8_t(high) : mapped ? __ldcg(packed+high) : packed[high];
  return a | (uint16_t(b)<<8);
}

TC_FN bool compact_extent(const uint8_t* message, uint32_t length, uint32_t count) {
  return compact_groups && count && count<=COMPACT_MAX && length==COMPACT_HEADER+count*body_pack::RETAINED &&
         auth::equal(message+BATCH_HEADER, members.genesis, 32);
}

TC_FN bool assemble_compact(const transport::Fragment& frame) {
  const auto* p = frame.payload;
  const uint32_t k=auth::read32(p+16), at=auth::read32(p+20);
  const uint32_t first=at&0xffff, count=at>>16, offset=auth::read32(p+24);
  if (!compact_extent(p, frame.length, count) || k>=state.count || first+count>state.counts[k])
    return false;
  uint8_t native[TRADE_BYTES];
  for (uint32_t row=0; row<count; ++row) {
    const auto* packed=p+COMPACT_HEADER+row*body_pack::RETAINED;
    for (uint32_t word=0; word<TRADE_BYTES/2; ++word) {
      const uint16_t value=compact_word(packed, word);
      native[word*2]=uint8_t(value);
      native[word*2+1]=uint8_t(value>>8);
    }
    if (!assemble_order(k, first+row, offset+row*STRIDE, native, TRADE_BYTES)) return false;
  }
  return true;
}

template<bool Repeats, bool Mixed=false> TC_FN BatchPlan plan_batch(const transport::Frame& frame, uint32_t length) {
  transport::Fragment fragment{};
  if (!transport::decode(frame,length,api::ID,1,fragment) || fragment.index ||
      fragment.total!=fragment.length || fragment.length<BATCH_HEADER) return {};
  const auto* message=fragment.payload;
  const uint8_t tag[16]="TC/api-batch/v1";
  const bool compact = compact_groups && equal(message, COMPACT_TAG, sizeof(COMPACT_TAG));
  if (!compact && !equal(message,tag,sizeof(tag))) return {};
  const uint32_t k=auth::read32(message+16), at=auth::read32(message+20);
  const uint32_t first=at&0xffff, count=at>>16, offset=auth::read32(message+24);
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) {
    // The client's range, slot and offset are not read: grid rank 0 places the datagram later.
    if (compact ? !compact_extent(message, fragment.length, count) :
        (!count || count>BATCH_MAX || fragment.length!=BATCH_HEADER+count*TRADE_BYTES)) return {};
    for (uint32_t i=0; !compact && i<count; ++i)
      if (auth::read32(message+BATCH_HEADER+i*TRADE_BYTES+64)!=auth::TRADE) return {};
    return {RING_NONE(MAX_RANGES),0,count,0,false,compact};
  }
#endif
  if (k>=state.count || (!Mixed && !fixed_layout[k])) return {};
  if (compact ? !compact_extent(message, fragment.length, count) :
      (!count || count>BATCH_MAX || fragment.length!=BATCH_HEADER+count*TRADE_BYTES)) return {};
  const uint32_t width=state.counts[k], header=batch::BODY_HEAD+8*width;
  const uint64_t end=uint64_t(offset)+count*STRIDE;
  if (first+count>width || offset<header || end>state.sizes[k]) return {};
  if (fixed_layout[k]) {
    if (offset!=header+first*STRIDE) return {};
  } else if ((!first && offset!=header) || (first+count==width && end!=state.sizes[k])) return {};

  const bool repeated=Repeats && fixed_layout[k] && (present[k][first/32] & (1u<<(first%32)));
  for (uint32_t i=0; i<count; ++i) {
    const uint32_t index=first+i;
    if (bool(present[k][index/32] & (1u<<(index%32))) != repeated) return {};
    if (!compact && auth::read32(message+BATCH_HEADER+i*TRADE_BYTES+64)!=auth::TRADE) return {};
  }
  return {k,first,count,offset,repeated,compact};
}

constexpr uint32_t BATCH_PAYLOAD=transport::FRAME_HEADER+transport::HEADER_BYTES+BATCH_HEADER;
constexpr uint32_t COMPACT_PAYLOAD=transport::FRAME_HEADER+transport::HEADER_BYTES+COMPACT_HEADER;
static_assert(COMPACT_PAYLOAD%2==0 && body_pack::RETAINED%2==0);

TC_FN void copy_compact_batch(const BatchPlan& batch, const uint8_t* frame, uint32_t lane, bool mapped) {
  auto* native=ingress+state.offsets[batch.range]+batch.offset;
  const bool aligned=(reinterpret_cast<uintptr_t>(native)&1)==0;
  for (uint32_t j=0; j<batch.count; ++j) {
    const auto* packed=frame+COMPACT_PAYLOAD+j*body_pack::RETAINED;
    auto* row=native+j*STRIDE;
    if (!lane) auth::write32(row, TRADE_BYTES);
    for (uint32_t word=lane; word<TRADE_BYTES/2; word+=32) {
      const auto value=compact_word(packed, word, mapped);
      if (aligned) reinterpret_cast<uint16_t*>(row+4)[word]=value;
      else {
        row[4+word*2]=uint8_t(value);
        row[5+word*2]=uint8_t(value>>8);
      }
    }
#if TC_CB_TERM_API_GRID_RX
    if (body_pack::ingress_tiles && mapped && fixed_layout[batch.range]) {
      auto* cache=body_pack::transmit_cache + body_pack::cache_offsets[batch.range] +
                  (batch.first+j)*body_pack::RETAINED;
      for (uint32_t i=lane; i<body_pack::RETAINED/2; i+=32)
        reinterpret_cast<uint16_t*>(cache)[i]=__ldcg(reinterpret_cast<const uint16_t*>(packed)+i);
      if (!lane) body_pack::ingress_projection_ready[batch.range][batch.first+j]=1;
    }
#endif
  }
}


TC_FN void copy_batch(const BatchPlan& batch, const transport::Frame& frame, uint32_t lane) {
  if (batch.compact) { copy_compact_batch(batch, frame.bytes, lane, false); return; }
  const auto* requests=frame.bytes+BATCH_PAYLOAD;
  auto* body=ingress+state.offsets[batch.range]+batch.offset;
  for (uint32_t j=0; j<batch.count; ++j) {
    if (!lane) auth::write32(body+j*STRIDE,TRADE_BYTES);
    for (uint32_t i=lane; i<TRADE_BYTES; i+=32)
      body[j*STRIDE+4+i]=requests[j*TRADE_BYTES+i];
  }
}

__device__ bool matches_stored_batch(const BatchPlan& batch, const transport::Frame& frame, uint32_t lane) {
  const auto* requests=frame.bytes+BATCH_PAYLOAD;
  const auto* body=ingress+state.offsets[batch.range]+batch.offset;
  bool same=true;
  for (uint32_t j=0; j<batch.count; ++j) {
    if (!lane) same &= auth::read32(body+j*STRIDE)==TRADE_BYTES;
    if (batch.compact) {
      const auto* packed = frame.bytes+COMPACT_PAYLOAD+j*body_pack::RETAINED;
      for (uint32_t w=lane; w<TRADE_BYTES/2; w+=32) {
        const auto value=compact_word(packed,w);
        same &= body[j*STRIDE+4+w*2]==uint8_t(value);
        same &= body[j*STRIDE+5+w*2]==uint8_t(value>>8);
      }
    } else {
      for (uint32_t i=lane; i<TRADE_BYTES; i+=32)
        same &= body[j*STRIDE+4+i]==requests[j*TRADE_BYTES+i];
    }
  }
  return __all_sync(0xffffffffu,same);
}

template<bool Repeats> TC_FN void publish_batches(const BatchPlan* batches, uint32_t count) {
  const uint32_t k=batches[0].range, width=state.counts[k];
  auto& have=present[k];
  uint32_t orders=0;
  for (uint32_t j=0; j<count; ++j) {
    const auto& batch=batches[j];
    if (Repeats && batch.repeated) {
      duplicate+=batch.count;
      ++rx_duplicate_frames;
      continue;
    }
    for (uint32_t i=batch.first; i<batch.first+batch.count; ++i) have[i/32] |= 1u<<(i%32);
    orders+=batch.count;
  }
  auto& next=prefix[k];
  while (next<width && (have[next/32] & (1u<<(next%32)))) ++next;
  arrived[k]+=orders;
  if (orders && arrived[k]==width && timing) ingress_ready_at[k]=now_ns();
  accepted+=orders;
  received_packets+=count;
  rx_fast_frames+=count;
}

// The leader owns this lane for the entire turn. Each warp validates and
// stages one immutable frame. The scalar path handles a packet at the head
// whenever it cannot join the ordered, disjoint run of fresh or exact repeat
// batches. Keep that fallback for mixed or conflicting repeats so the
// scalar receiver still accounts for the valid prefix of such a datagram.
template<bool Repeats, uint32_t Warps> __device__ void receive_batches(transport::Frame (&frames)[Warps]) {
  __shared__ BatchPlan batches[Warps];
  __shared__ uint32_t remaining, chosen;
  const auto& wire=endpoints[0].wire;
  const auto& peer=wire.peers[api::ID-1];
  const auto* records=reinterpret_cast<const tc_wire_record*>(wire.in_records[1]);
  const uint64_t capacity=wire.in_capacity[1];
  uint64_t started=0;
  bool backlog=false;
  if (!threadIdx.x) {
    remaining=0;
    if (!live.error) {
      const uint64_t visible=bridge::load_volatile(wire.in_head[1])-state.taken;
      if (visible>capacity) live.error=29;
      else if (visible) {
        const uint64_t budget=RX_BUDGET*(rx_multiplier ? rx_multiplier : 1u);
        started=measure_rx_start(visible,budget);
        backlog=visible>budget;
        remaining=uint32_t(min(visible,budget));
        __threadfence();
      }
    }
  }
  __syncthreads();
  if (!remaining) return;

  const uint32_t warp=threadIdx.x/32, lane=threadIdx.x%32;
  while (remaining) {
    const uint32_t wave=min(Warps,remaining);
    if (warp<wave) {
      const auto* slot=records+((state.taken+warp)&(capacity-1));
      const auto h=__ldcg(reinterpret_cast<const uint4*>(slot));
      const bool allowed=h.x>transport::FRAME_HEADER+transport::HEADER_BYTES &&
          h.x<=transport::FRAME_HEADER+transport::HEADER_BYTES+transport::FRAGMENT_BYTES &&
          (h.y&0xffff)==1 && api_sender(peer,h.z,h.w);
      auto& frame=frames[warp];
      if (allowed) {
        auto* dst=reinterpret_cast<uint4*>(frame.bytes);
        const auto* src=reinterpret_cast<const uint4*>(slot->bytes);
        for (uint32_t i=lane; i<(h.x+15)/16; i+=32) dst[i]=__ldcg(src+i);
      }
      __syncwarp();
      if (!lane) batches[warp]=allowed ? plan_batch<Repeats>(frame,h.x) : BatchPlan{};
      if constexpr (Repeats) {
        __syncwarp();
        auto& batch=batches[warp];
        if (batch.repeated && !matches_stored_batch(batch,frame,lane) && !lane) batch.count=0;
      }
    }
    __syncthreads();

    if (!threadIdx.x) {
      chosen=0;
      uint32_t end=0;
      while (chosen<wave) {
        const auto& batch=batches[chosen];
        if (!batch.count || batch.range!=batches[0].range || batch.first<end) break;
        end=batch.first+batch.count;
        ++chosen;
      }
    }
    __syncthreads();
    if (warp<chosen && (!Repeats || !batches[warp].repeated)) {
      copy_batch(batches[warp],frames[warp],lane);
#if TC_OPEN_CLIENTS
      const auto h=__ldcg(reinterpret_cast<const uint4*>(records+((state.taken+warp)&(capacity-1))));
      open_clients::note_lanes(batches[warp].range,batches[warp].first,batches[warp].count,
                               open_clients::client(h.z,h.w),lane);
#endif
    }
    __syncthreads();

    if (!threadIdx.x) {
      if (chosen) publish_batches<Repeats>(batches,chosen);
      else if (!receive_frame(records+(state.taken&(capacity-1)))) { frag_trace_refused(records+(state.taken&(capacity-1))); rx_tolerate(); }  // fix-junk: dropped, counted
      const uint32_t consumed=max(chosen,1u);
      state.taken+=consumed;
      remaining=live.error ? 0 : remaining-consumed;
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1],state.taken);
    measure_rx_finish(started,backlog);
  }
}

template<uint32_t Warps> __device__ void receive_cooperative(transport::Frame (&frames)[Warps]) {
#if TC_CB_TERM_API_GRID_RX
  if (grid_rx_enabled) {
    if (!threadIdx.x && !live.error) {
      receive_grid_control();
      receive_repair_ring();
    }
    return;
  }
#endif
  if (warp_duplicates) receive_batches<true>(frames);
  else receive_batches<false>(frames);
}

#if TC_CB_TERM_ARRIVAL
// Arrival sequencing, scalar path: the owner holds rx_lease,
// so it owns the cursor as grid rank 0 does. One request at slot (k, index).
// The capacity layout of every range's arena slot, captured once by the first holder of rx_lease
// (stage B moves a short body's start at close; its records stay where ingress put them).
__device__ uint32_t arrival_arena_ready;
__device__ RangeArray<uint32_t> arrival_caps;
__device__ RangeArray<uint64_t> arrival_arena_offsets;
TC_FN void arrival_arena_init() {
  if (arrival_arena_ready) return;
  // Ring: the R slots; a range taking a slot later gets its arena layout then (funded::ring_retire).
  for (uint32_t k=0; k<range_ring::configured(state.count); ++k) { arrival_caps[k]=state.counts[k]; arrival_arena_offsets[k]=state.offsets[k]; }
  arrival_arena_ready=1;
}
TC_FN uint64_t arrival_record_base(uint32_t k) {
  return arrival_arena_offsets[k]+batch::BODY_HEAD+8ull*arrival_caps[k];
}
TC_FN bool arrival_fits(uint32_t k, uint32_t index, uint32_t bytes) {
  if (!source_room(k)) return false;
#if TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(k)) {
    return bytes >= auth::HEADER_BYTES && bytes <= auth::MAX_REQUEST_BYTES &&
           uint64_t(batch::BODY_HEAD) + 8ull * arrival::caps[k] + arrival::payload_bytes[k] +
               4ull + bytes <= arrival::byte_caps[k];
  }
#endif
  if (fixed_layout[k]) return bytes==TRADE_BYTES;
  const uint32_t count=state.counts[k], header=batch::BODY_HEAD+8*count;
  const uint64_t end=uint64_t(index ? arrival::scalar_bytes[k] : header)+4+bytes;
  return bytes>=auth::HEADER_BYTES && bytes<=auth::MAX_REQUEST_BYTES && end<=state.sizes[k] &&
         (index+1<count || end==state.sizes[k]);
}
TC_FN void arrival_store(uint32_t k, uint32_t index, const uint8_t* request, uint32_t bytes) {
  const uint32_t count=state.counts[k];
  auto* body=ingress+state.offsets[k];
  uint32_t offset=batch::BODY_HEAD+8*count+index*STRIDE;
#if TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(k)) {
    // Open scratch offsets grow backwards into the eventual ordinal table.
    // The record payload and the close-time destination offsets are disjoint.
    const uint32_t head = batch::BODY_HEAD + 8 * arrival::caps[k];
    const uint32_t used = arrival::payload_bytes[k];
    auth::write32(body + head - 4 * (index + 1), used);
    offset = head + used;
    arrival::payload_bytes[k] = used + 4 + bytes;
  } else
#endif
  if (!fixed_layout[k]) {
    offset=index ? arrival::scalar_bytes[k] : batch::BODY_HEAD+8*count;
    auth::write32(body+batch::BODY_HEAD+4*index,offset);
    auth::write32(body+batch::BODY_HEAD+4*(count+index),index);
    arrival::scalar_bytes[k]=offset+4+bytes;
  }
  auth::write32(body+offset,bytes);
  net::wide_copy(body+offset+4,request,bytes);
#if TC_OPEN_CLIENTS
  open_clients::note(k,index,open_clients::sender);
#endif
  prefix[k]=++arrived[k];
  if (arrived[k]==count && timing) ingress_ready_at[k]=now_ns();
  ++accepted;
#if TC_CB_TERM_API_GRID_RX
  if (grid_rx_enabled) publish_arrivals(k);
#endif
}
#if TC_CB_EDGE_SIGNATURE
#include "core_b_external_api_edge_auth.cuh"
#include "core_b_external_api_edge_receive.cuh"
#endif
#if TC_WORM_GUARD
__device__ unsigned long long worm_groups, worm_rows_placed, worm_refused, worm_superseded, worm_forced, worm_natural;
#if TC_OPEN_CLIENTS
// The operator: worm rows are the validators' own events, no client's
// request, so an open leader records the operator as their client (its gateway, whose replay applies them in position
// order), never 0 (a row with no client stops the leader, put_replies' error 140). The driver sets it from
// TC_TERM_OPERATOR_IPV4 / TC_TERM_OPERATOR_PORT (default: the gateway's own socket, --api-port). Unset, the leader
// refuses every worm section (counted in worm_no_operator) and goes on.
__device__ uint64_t worm_operator;
__device__ unsigned long long worm_no_operator;
extern "C" __global__ void tc_term_worm_operator(uint32_t addr, uint32_t port) {  // network order, as the bridge's
  if (blockIdx.x || threadIdx.x) return;
  worm_operator = open_clients::client(addr, port);
}
#endif
enum WormPlaced : uint32_t { WORM_PLACED, WORM_REFUSED, WORM_HELD };
// The WORM_PLACE rows being written: global, not the stack (2 KB a thread of the receive kernels otherwise), and
// only ever used by the holder of the placement lease.
__device__ uint8_t worm_places[worm::QUOTES][worm::HEAD_BYTES + worm::PLACE_BODY + 2];
constexpr uint32_t WORM_ANY_RANGE = 0xFFFFFFFFu;
// A worm section's group: the WORM row and one WORM_PLACE row per
// quote of its section with a size, written by the leader from the section's own bytes (nothing to choose), placed
// together at the next positions of the stream. With `only` a range, the group goes in whole there or is held for
// the next one (WORM_HELD, nothing taken); with WORM_ANY_RANGE it may cross a range boundary. Called holding the
// placement lease (rx_lease). A group that cannot be placed at all is refused whole (counted).
TC_FN uint32_t assemble_worm(const uint8_t* row, uint32_t bytes, uint32_t only = WORM_ANY_RANGE) {
  worm::Parsed w;
  if (!worm::parse(row, bytes, w) || w.kind != worm::WORM_KIND) { ++worm_refused; return WORM_REFUSED; }
  // After the term's end is taken nothing more is placed (assemble_arrival's rule): the section is dropped.
  if (arrival::placement_closed()) { ++worm_refused; return WORM_REFUSED; }
#if TC_SETTLEMENT
  // The open range ends with an import: a held section waits for the next range (a datagram's never gets here).
  if (imports::pending()) {
    if (only != WORM_ANY_RANGE) return WORM_HELD;
    ++worm_refused; return WORM_REFUSED;
  }
#endif
#if TC_OPEN_CLIENTS
  if (!worm_operator) { ++worm_refused; ++worm_no_operator; return WORM_REFUSED; }   // no client to answer: refused
#endif
  const uint32_t levels = w.body[3];
  const bool withdraw = w.body[2] & 1;
  auto& places = worm_places;
  uint32_t n = 0;
  for (uint32_t i = 0; !withdraw && i < 2 * levels; ++i) {
    const uint8_t* q = w.body + worm::WORM_FIXED + worm::QUOTE_BYTES * i;
    if (!worm::le32w(q + 2)) continue;
    uint8_t* p = places[n++];
    for (uint32_t b = 0; b < worm::HEAD_BYTES; ++b) p[b] = 0;
    for (uint32_t b = 0; b < 64; ++b) p[b] = row[b];            // domain, genesis
    auth::write32(p + 64, worm::PLACE_KIND); auth::write32(p + 68, w.market); auth::write32(p + 72, w.account);
    auth::write32(p + 96, worm::PLACE_BODY);
    uint8_t* body = p + worm::HEAD_BYTES;
    for (uint32_t b = 0; b < worm::PLACE_BODY; ++b) body[b] = 0;
    body[0] = w.body[0]; body[1] = w.body[1]; body[2] = uint8_t(i);
    auth::write64(body + 4, w.seq);
    p[worm::HEAD_BYTES + worm::PLACE_BODY] = p[worm::HEAD_BYTES + worm::PLACE_BODY + 1] = 0;
  }
  const uint32_t place_bytes = worm::HEAD_BYTES + worm::PLACE_BODY + 2, rows = 1 + n;
  auto cursor = arrival::cursor;
  tc_arrival::Segment seg[tc_arrival::MAX_SEGMENTS];
  uint32_t segments = 0;
  if (tc_arrival::place(cursor, arrival::widths, nullptr, state.count, state.count, rows, false, seg, segments) !=
      tc_arrival::ADMITTED) {
    if (only != WORM_ANY_RANGE) return WORM_HELD;
    ++worm_refused; return WORM_REFUSED;
  }
  if (only != WORM_ANY_RANGE && (segments != 1 || seg[0].k != only)) return WORM_HELD;
  // Every segment's range must take its rows (mixed layout, row room, byte room) before anything is stored.
  for (uint32_t s = 0; s < segments; ++s) {
    const uint32_t k = seg[s].k;
    uint64_t add = 4ull * seg[s].count;
    for (uint32_t j = 0; j < seg[s].count; ++j) add += seg[s].from + j == 0 ? bytes : place_bytes;
    if (!arrival::mixed(k) || !source_room(k) ||
        uint64_t(batch::BODY_HEAD) + 8ull * arrival::caps[k] + arrival::payload_bytes[k] + add > arrival::byte_caps[k]) {
      if (only != WORM_ANY_RANGE) return WORM_HELD;
      ++worm_refused; return WORM_REFUSED;
    }
  }
  for (uint32_t s = 0; s < segments; ++s) {
    if (!source_claim(seg[s].k)) {
      if (only != WORM_ANY_RANGE) return WORM_HELD;
      ++worm_refused; return WORM_REFUSED;
    }
  }
  arrival::cursor = cursor;
#if TC_OPEN_CLIENTS
  // A worm group's rows are no client's request (a follower's vote carried the section): they are recorded as the
  // operator's (worm_operator), whoever's datagram is in hand. Both receive paths place them here (the scalar
  // receiver's assemble_arrival, and the grid receiver's close through worm_vote::drain).
  const uint64_t sender = open_clients::sender;
  open_clients::sender = worm_operator;
#endif
  for (uint32_t s = 0; s < segments; ++s)
    for (uint32_t j = 0; j < seg[s].count; ++j) {
      const uint32_t r = seg[s].from + j;
      if (!r) arrival_store(seg[s].k, seg[s].index + j, row, bytes);
      else arrival_store(seg[s].k, seg[s].index + j, places[r - 1], place_bytes);
    }
#if TC_OPEN_CLIENTS
  open_clients::sender = sender;
#endif
  ++arrival::admitted; arrival::admitted_requests += rows;
  ++worm_groups; worm_rows_placed += rows;
  return WORM_PLACED;
}
// Slice 4: sections that arrived on followers' votes (core_b_term_stream_fixture.cuh dispatch_frame), held for
// placement. The vote handler pushes; the holder of the placement lease drains them all into range `k` at its
// close (core_b_external_api_grid_receive.cuh arrival_close_ready_worm), so worm sections never close a range of
// their own while other traffic flows (outside review, 11-30, item 2). A held section a newer held section of the
// same slot replaces is skipped (counted): the guard would cancel its quotes at the next event anyway.
namespace worm_vote {
using namespace ::tc::worm::inbox;
TC_FN bool pending() { return *reinterpret_cast<volatile uint32_t*>(&head) != *reinterpret_cast<volatile uint32_t*>(&tail); }
TC_FN bool superseded(uint32_t h, uint32_t t) {
  const uint32_t slot = ::tc::worm::le16(rows[h % INBOX] + ::tc::worm::HEAD_BYTES);
  for (uint32_t j = h + 1; j != t; ++j)
    if (::tc::worm::le16(rows[j % INBOX] + ::tc::worm::HEAD_BYTES) == slot) return true;
  return false;
}
TC_FN uint32_t drain(uint32_t k) {   // holding rx_lease; returns the sections placed
  uint32_t h = *reinterpret_cast<volatile uint32_t*>(&head), placed = 0;
  const uint32_t t = *reinterpret_cast<volatile uint32_t*>(&tail);
  __threadfence();
  while (h != t) {
    if (superseded(h, t)) {
      ++worm_superseded; ++drained; ++h;
      *reinterpret_cast<volatile uint32_t*>(&head) = h;
      continue;
    }
    const uint64_t at = now_ns();
    const uint32_t r = assemble_worm(rows[h % INBOX], lengths[h % INBOX], k);
    if (r == WORM_HELD) break;   // the next range takes it
    const uint64_t wait = at - received_ns[h % INBOX], card = card_ns[h % INBOX];
    if (r == WORM_REFUSED) { ++drained; ++h; *reinterpret_cast<volatile uint32_t*>(&head) = h; continue; }
    place_wait_ns_sum += wait; if (wait > place_wait_ns_max) place_wait_ns_max = wait;
    if (card && card <= received_ns[h % INBOX]) {
      const uint64_t a = received_ns[h % INBOX] - card, b = at - card;
      age_receive_sum += a; if (a > age_receive_max) age_receive_max = a;
      age_place_sum += b; if (b > age_place_max) age_place_max = b;
      ++age_count;
    }
    ++placed; ++drained; ++h;
    *reinterpret_cast<volatile uint32_t*>(&head) = h;
  }
  return placed;
}
}  // namespace worm_vote
extern "C" __global__ void tc_term_worm_placement_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = worm_groups; out[1] = worm_rows_placed; out[2] = worm_refused;
  using namespace ::tc::worm::inbox;
  out[3] = received; out[4] = duplicates; out[5] = dropped;
  out[6] = drained; out[7] = place_wait_ns_sum; out[8] = place_wait_ns_max;
  out[9] = age_receive_sum; out[10] = age_receive_max; out[11] = age_place_sum;
  out[12] = age_place_max; out[13] = age_count;
  out[14] = worm_superseded; out[15] = worm_natural; out[16] = worm_forced;
#if TC_OPEN_CLIENTS
  out[17] = worm_no_operator;
#else
  out[17] = 0;
#endif
}
#endif
#if TC_WORM_VM && TC_OPEN_CLIENTS && !TC_WORM_GUARD
// The operator, as the guard's above: an open leader records it as the client of the v2 tick groups' rows (the
// leader's own events, no client's request), never 0 (a row with no client stops the leader: put_replies' error 140;
// the 8 December card run). The driver sets it (cb_term_bridge_process_gpu.py: TC_TERM_OPERATOR_IPV4 / _PORT, default
// the gateway's own socket); unset, the leader places no groups (counted in worm_vm_no_operator) and goes on.
__device__ uint64_t worm_operator;
extern "C" __global__ void tc_term_worm_operator(uint32_t addr, uint32_t port) {  // network order, as the bridge's
  if (blockIdx.x || threadIdx.x) return;
  worm_operator = open_clients::client(addr, port);
}
#endif
#if TC_WORM_VM
// Worm VM v2's ticks (docs/worm.md, section 6; one certified tick, step 1; Slice 2; 9 December: no slot rows):
// at a range's natural close the leader places one WORM_TICK row, the range's last. It carries nothing to choose:
// kind, market, the tick's number (nonce: unique rows) and the leader-stamped time. The tick's id, its block hash and
// every placement are the validators' own (worm_vm_auth.cuh), and its placements rest inside the TICK's own event, each
// at its own position after the TICK's. So the range keeps room for them: a TICK goes in only when the closing range
// still has room for 1 + worm_vm_room rows (the sink's walk refuses a TICK whose worst case does not fit its node);
// otherwise it is held, that range closes without one and the next takes it. worm_vm_room = the most orders one tick
// can place (coreb placement_bound: 8 x floor(the market's max_tick_compute_units / 65,536), at most 8 x the registry),
// set by the opening (tc_term_worm_vm_ticks); 0: no ticks (v2 off in this market).
__device__ uint32_t worm_vm_room;
__device__ unsigned long long worm_vm_groups, worm_vm_rows, worm_vm_held, worm_vm_client_rows, worm_vm_number,
    worm_vm_no_operator;
constexpr uint32_t WORM_VM_ROW = auth::HEADER_BYTES + 64 + 2, WORM_VM_MAX_ROOM = 1024;
__device__ uint8_t worm_vm_row_bytes[WORM_VM_ROW];
// Ticks on an idle market (core_b_external_api_grid_receive.cuh arrival_close_ready_vm; leader-local, not consensus:
// validators decide every row themselves). With the open range empty and nothing else coming, the leader forces a range
// holding only a TICK, at most once per worm_vm_idle_ns (the leader's setting, tc_term_worm_vm_ticks; default 1 s:
// an idle tick only lets time pass, every external row already brings one; 0: none), and only while armed:
// worm_vm_idle_from_ms is the leader-stamped time (the TICK row's clock, ms) from which a tick does something. The
// driver arms it from its own sink's v2 bank (tc_term_worm_vm_arm; worm_vm_host.py Arm): 1 while a worm is active, the
// time withdrawn stake comes due while none is, 0 (disarmed) otherwise, where every TICK would be refused.
__device__ uint64_t worm_vm_idle_ns = 1000000000ull;
__device__ unsigned long long worm_vm_idle_from_ms, worm_vm_idle_groups;
// out[0] the room, out[1] the ticks placed, out[2] their rows (one a tick), out[3] the ticks held, out[4] the leader rows
// clients sent (dropped), out[5] the ticks not placed for want of an operator; out[6] the forced idle ticks, out[7]
// the idle interval (ns), out[8] the arming time (0: disarmed).
TC_FN void worm_vm_readback(uint64_t* out) {
  out[0] = worm_vm_room; out[1] = worm_vm_groups; out[2] = worm_vm_rows; out[3] = worm_vm_held;
  out[4] = worm_vm_client_rows; out[5] = worm_vm_no_operator; out[6] = worm_vm_idle_groups; out[7] = worm_vm_idle_ns;
  out[8] = atomicAdd(&worm_vm_idle_from_ms, 0ull);
}
extern "C" __global__ void tc_term_worm_vm_ticks(uint32_t room, uint64_t idle_ns, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (room <= WORM_VM_MAX_ROOM) worm_vm_room = room;
  worm_vm_idle_ns = idle_ns;
  worm_vm_readback(out);
}
// The driver's arming (worm_vm_host.py Arm): from_ms as above. A stale value costs only refused rows or a late tick.
extern "C" __global__ void tc_term_worm_vm_arm(uint64_t from_ms, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  atomicExch(&worm_vm_idle_from_ms, static_cast<unsigned long long>(from_ms));
  worm_vm_readback(out);
}
// The TICK row of tick `number` into worm_vm_row_bytes.
TC_FN void worm_vm_row_write(uint64_t number) {
  uint8_t* p = worm_vm_row_bytes;
  for (uint32_t b = 0; b < WORM_VM_ROW; ++b) p[b] = 0;
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  const auto& genesis_roots = roots_ref();
  const uint8_t* chain = auth::signing_chain(genesis_roots.id);
  for (uint32_t b = 0; b < 32; ++b) { p[b] = domain[b]; p[32 + b] = chain[b]; }
  auth::write32(p + 64, auth::WORM_TICK); auth::write32(p + 68, MARKET);
  auth::write64(p + 80, number); auth::write32(p + 96, 64);
  // The TICK's leader-stamped time (milliseconds of the card's global timer, the driver's wall clock): validators only
  // require it never to go back; it ends stake epochs (worm_vm_auth.cuh).
  auth::write64(p + auth::HEADER_BYTES, now_ns() / 1000000u);
}
// Holding the placement lease, at range k's close (or into an empty range k the leader then closes: an idle tick):
// true when a TICK went in.
TC_FN bool worm_vm_place_group(uint32_t k) {
  if (!worm_vm_room || arrival::placement_closed()) return false;
#if TC_OPEN_CLIENTS
  if (!worm_operator) { ++worm_vm_no_operator; return false; }   // no client to answer the rows: none placed
#endif
#if TC_SETTLEMENT
  if (imports::pending()) return false;   // a range that ends with an import takes nothing more
#endif
  tc_arrival::Segment seg[tc_arrival::MAX_SEGMENTS];
  uint32_t segments = 0;
  {
    // The range's room for the tick's worst case: its TICK and worm_vm_room placed positions, all in range k (a trial
    // on a copy of the cursor; the range then closes with the TICK as its last row).
    auto trial = arrival::cursor;
    if (tc_arrival::place(trial, arrival::widths, nullptr, state.count, state.count, 1 + worm_vm_room, false, seg,
                          segments) != tc_arrival::ADMITTED || segments != 1 || seg[0].k != k) {
      ++worm_vm_held; return false;
    }
  }
  const uint32_t rows = 1;
  auto cursor = arrival::cursor;
  segments = 0;
  if (tc_arrival::place(cursor, arrival::widths, nullptr, state.count, state.count, rows, false, seg, segments) !=
          tc_arrival::ADMITTED || segments != 1 || seg[0].k != k) { ++worm_vm_held; return false; }
  const uint64_t add = 4ull * rows + uint64_t(rows) * WORM_VM_ROW;
  if (!arrival::mixed(k) || !source_room(k) ||
      uint64_t(batch::BODY_HEAD) + 8ull * arrival::caps[k] + arrival::payload_bytes[k] + add > arrival::byte_caps[k] ||
      !source_claim(k)) { ++worm_vm_held; return false; }
  arrival::cursor = cursor;
  const uint64_t number = ++worm_vm_number;
#if TC_OPEN_CLIENTS
  const uint64_t sender = open_clients::sender;
  open_clients::sender = worm_operator;   // the leader's own rows: the operator's (never 0: error 140)
#endif
  worm_vm_row_write(number);
  arrival_store(k, seg[0].index, worm_vm_row_bytes, WORM_VM_ROW);
#if TC_OPEN_CLIENTS
  open_clients::sender = sender;
#endif
  ++arrival::admitted; arrival::admitted_requests += rows;
  ++worm_vm_groups; worm_vm_rows += rows;
  return true;
}
#endif
TC_FN void refuse_source_busy(const transport::Fragment& frame, uint32_t k, uint32_t requests) {
  const uint32_t n = requests ? requests : 1u;
#if TC_CB_TERM_RANGE_RING
  ++ring_refused;
#endif
  ++arrival::refused_capacity;
  arrival::refused_requests += n;
#if TC_CB_TERM_RANGE_RING
#if TC_OPEN_CLIENTS
  busy::push(frame.id, open_clients::sender, k, n);
#else
  busy::push(frame.id, 0, k, n);
#endif
#else
  (void)frame; (void)k;
#endif
}
TC_FN bool assemble_arrival(const transport::Fragment& frame) {
  arrival_arena_init();
#if TC_CB_EDGE_SIGNATURE
  if (edge::enabled()) return assemble_edge_arrival(frame);
#endif
  const uint8_t order[16]="TC/api-order/v1", batch_tag[16]="TC/api-batch/v1";
  const auto* message=frame.payload;
  tc_arrival::Segment seg[tc_arrival::MAX_SEGMENTS];
  uint32_t segments=0;
  // Backpressure whenever any bounded ingress ring (range ring, source arena, spill, or open-client table) is full.
  if (placement_bounded() && arrival::cursor.k < state.count && !source_room(arrival::cursor.k)) {
    const uint32_t requests=frame.length>=BATCH_HEADER && (auth::equal(message,batch_tag,16) ||
                                                           auth::equal(message,COMPACT_TAG,sizeof(COMPACT_TAG)))
        ? auth::read32(message+20)>>16 : 1;
    refuse_source_busy(frame, arrival::cursor.k, requests);
    return true;
  }
  if (auth::equal(message,order,sizeof(order))) {
    if (frame.length<api::HEADER || auth::read32(message+28)!=frame.length-api::HEADER) return false;
    const uint32_t bytes=frame.length-api::HEADER, k=arrival::cursor.k;
    // After the term's end is taken (the leader's close, or the run's end reached) nothing more is placed.
    if (arrival::placement_closed()) { ++arrival::refused_closed; ++arrival::refused_requests; return true; }
#if TC_SETTLEMENT
    // A kind-7 request is placed only as an authorized import (imports::authorized), and then ends its range; while
    // a range ends with an import nothing else joins it, a worm section or a second import included.
    const bool import = ::tc::settle::is_import(message+api::HEADER, bytes);
    ::tc::TxVector import_tx{};
    uint32_t import_market = 0;
    if (import && !imports::authorized(message+api::HEADER, bytes, import_tx, import_market)) return true;  // dropped
    if (imports::pending()) {
      if (import) ++imports::waited;
      imports::wait_for_end(frame, 1);
      return true;
    }
#endif
#if TC_WORM_GUARD
    if (bytes >= auth::HEADER_BYTES && worm::is_worm(message+api::HEADER, bytes)) {
      assemble_worm(message+api::HEADER, bytes);   // a gateway-signed section (HOUSE_WORM_GATEWAY_SIGNS): placed now
      return true;
    }
#endif
#if TC_MARKET_TRANSFER
    if (auth::transfer_request(message+api::HEADER, bytes) && (k>=state.count || !arrival::mixed(k))) {
      ++arrival::refused_layout; ++arrival::refused_requests; return true;
    }
#endif
#if TC_WORM_VM
    // A v2 TICK row is the leader's alone (worm_vm_place_group): one a client sends is dropped.
    if (bytes == auth::HEADER_BYTES + 64 + 2 && auth::worm_vm_row(auth::read32(message+api::HEADER+64))) {
      ++worm_vm_client_rows; return true;
    }
#endif
    // Checked before a position is taken: a request that cannot be stored is refused whole.
#if TC_CB_TERM_ARRIVAL_MIXED
    if (k < state.count && arrival::mixed(k) && bytes >= auth::HEADER_BYTES &&
        bytes <= auth::MAX_REQUEST_BYTES && !arrival_fits(k,arrival::cursor.index,bytes)) {
#if TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
      if (retain_overflow(k,1,bytes)) return true;
#endif
      live.error = 125;  // A range reached its byte capacity before its row-count limit.
      return true;
    }
#endif
    if (k>=state.count || !arrival_fits(k,arrival::cursor.index,bytes) ||
        (fixed_layout[k] && auth::read32(message+api::HEADER+64)!=auth::TRADE)) {
      ++arrival::refused_layout; ++arrival::refused_requests; return true;
    }
    auto cursor = arrival::cursor;
    if (tc_arrival::place(cursor,arrival::widths,fixed_layout,state.count,range_ring::limit(state.count),1,false,seg,segments)!=
        tc_arrival::ADMITTED) { ++arrival::refused_capacity; ++arrival::refused_requests; return true; }
    if (!source_claim(seg[0].k)) { refuse_source_busy(frame, seg[0].k, 1); return true; }
    arrival::cursor = cursor;
    ++arrival::admitted; ++arrival::admitted_requests;
    arrival_store(seg[0].k,seg[0].index,message+api::HEADER,bytes);
#if TC_SETTLEMENT
    if (import) imports::placed_in(seg[0].k, import_tx, import_market);
#endif
    return true;
  }
  const bool compact=compact_groups && auth::equal(message,COMPACT_TAG,sizeof(COMPACT_TAG));
  if (!compact && !auth::equal(message,batch_tag,sizeof(batch_tag))) return false;
  const uint32_t count=auth::read32(message+20)>>16;
  if (compact ? !compact_extent(message,frame.length,count) :
      (!count || count>BATCH_MAX || frame.length!=BATCH_HEADER+count*TRADE_BYTES)) return false;
  for (uint32_t i=0; !compact && i<count; ++i)
    if (auth::read32(message+BATCH_HEADER+i*TRADE_BYTES+64)!=auth::TRADE) return false;
  if (arrival::placement_closed()) { ++arrival::refused_closed; arrival::refused_requests+=count; return true; }
#if TC_SETTLEMENT
  if (imports::pending()) { imports::wait_for_end(frame, count); return true; }  // the open range ends with an import
#endif
  auto cursor = arrival::cursor;
  bool fixed = true;
#if TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(cursor.k)) fixed = false;
#endif
  const uint32_t verdict=fixed ?
      tc_arrival::place(cursor,arrival::widths,fixed_layout,state.count,range_ring::limit(state.count),count,true,seg,segments) :
      tc_arrival::place(cursor,arrival::widths,nullptr,state.count,range_ring::limit(state.count),count,true,seg,segments);
  // Every segment's target range (including a successor crossed into by a multi-order batch) must
  // own its source slot before any cursor move or arena write.
  if (verdict == tc_arrival::ADMITTED) {
    for (uint32_t s = 0; s < segments; ++s) {
      if (!source_room(seg[s].k)) {
        refuse_source_busy(frame, seg[s].k, count);
        return true;
      }
    }
  }
#if TC_CB_TERM_ARRIVAL_MIXED
  if (verdict == tc_arrival::ADMITTED && arrival::mixed(arrival::cursor.k)) {
    for (uint32_t s = 0; s < segments; ++s) {
      const uint32_t k = seg[s].k;
      if (uint64_t(batch::BODY_HEAD) + 8ull * arrival::caps[k] + arrival::payload_bytes[k] +
          uint64_t(seg[s].count) * STRIDE > arrival::byte_caps[k]) {
#if TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
        if (retain_overflow(k,count,TRADE_BYTES)) return true;
#endif
        live.error = 125;  // The complete datagram and cursor remain untouched.
        return true;
      }
    }
  }
#endif
  if (verdict == tc_arrival::ADMITTED) {
    for (uint32_t s = 0; s < segments; ++s) {
      if (!source_claim(seg[s].k)) {
        refuse_source_busy(frame, seg[s].k, count);
        return true;
      }
    }
    arrival::cursor = cursor;
  }
  if (verdict!=tc_arrival::ADMITTED) {
    if (verdict==tc_arrival::REFUSED_CAPACITY) ++arrival::refused_capacity; else ++arrival::refused_layout;
    arrival::refused_requests+=count;
    return true;
  }
  ++arrival::admitted; arrival::admitted_requests+=count;
  uint8_t native[TRADE_BYTES];
  for (uint32_t s=0; s<segments; ++s)
    for (uint32_t j=0; j<seg[s].count; ++j) {
      const uint32_t row=seg[s].from+j;
      const uint8_t* request=message+BATCH_HEADER+row*TRADE_BYTES;
      if (compact) {
        const auto* packed=message+COMPACT_HEADER+row*body_pack::RETAINED;
        for (uint32_t word=0; word<TRADE_BYTES/2; ++word) {
          const uint16_t value=compact_word(packed,word);
          native[2*word]=uint8_t(value); native[2*word+1]=uint8_t(value>>8);
        }
        request=native;
      }
      arrival_store(seg[s].k,seg[s].index+j,request,TRADE_BYTES);
    }
  return true;
}
#endif

#if TC_CB_TERM_API_GRID_RX
#include "core_b_external_api_grid_receive.cuh"
#endif
} // namespace api_source
