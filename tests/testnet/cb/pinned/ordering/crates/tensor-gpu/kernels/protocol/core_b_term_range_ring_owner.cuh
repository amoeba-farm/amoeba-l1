// Ranges as a ring, the owner's part. Included by the stream fixture inside
// namespace stream_fixture after the funded, tx and live source fixtures, so every per-range array is in
// scope. Only the endpoint's owner thread retires (ring_turn(), once per pump turn).
#if TC_CB_TERM_RANGE_RING
#if !(TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_ARRIVAL && TC_CB_TERM_LIVE_MAILBOX && \
      TC_CB_TERM_DURABLE_EXEC_SPILL)
#error "the range ring needs the funded external API with arrival, the execution mailbox and its spill ring"
#endif
namespace range_ring {
__device__ uint32_t checked;  // the endpoint's modes were checked against what the ring supports
__device__ uint32_t unsupported;

// Ring mode runs only the service profile. Anything else is refused at the first turn (error 130,
// unsupported[0] names the first mode found).
TC_FN uint32_t unsupported_mode() {
  if (!arrival::enabled || !arrival::close_mode || (!live.who && !arrival::ingress_root)) return 1;
  if (!recovery::enabled) return 2;
  if (live.who < N && !funded::state.spill_slots) return 3;  // validators execute from the spill ring
  if (funded::window_credit) return 4;
#if TC_TERM_NODISK
  // The no-disk vote ring is circular here (native_wal::ring_slot); bodies count from the held ack
  // (cb_term_funded_stream_gpu.py Bodies.nodisk_held_save), which keeps every spill and retire rule. The
  // drafts path's nodisk_advance skips the spill ring's room check, so it stays refused.
  if (funded::nodisk_bodies) return 6;
#endif
  if (!live.who && (!funded::state.source_slots || !funded::api_source::repair_slots)) return 7;
  if (!live.who && funded::body_pack::transmit_cache) return 8;
  return 0;
}

// Range r is finished on this endpoint (ring_retire may reuse its slot).
TC_FN bool ready(uint32_t r) {
  if (r >= live.verified_commit) return false;
  if (live.who >= N) return true;  // the observer holds no bodies and executes nothing
  if (r >= live.released || r >= funded::state.next_archive) return false;
  // Followers' gap reservation: gap_reclaim walks ranges [gap_floor, released) and frees their wire slots.
  if (funded::state.reserve_gap && r >= funded::state.gap_floor) return false;
  // This validator's own journal names anchors at or above its locked tip: keep them resolvable.
  const auto& votes = endpoints[live.who].wal.stable.votes;
  const uint32_t locked = height(votes.locked);
  if (locked == NONE || r >= locked) return false;
  if (endpoints[live.who].wal.log.pending) {
    const uint32_t pending = height(endpoints[live.who].wal.pending.votes.locked);
    if (pending == NONE || r >= pending) return false;
  }
  funded::refresh_spill_retired();
  if (r >= funded::state.spill_retired_ranges) return false;  // executed: its mailbox item APPLIED
  // Result certificates (prod-line decision 3): this validator signed the range's result, which needs its anchor
  // (result_cert::next_to_sign). A validator that diverged signs nothing more and does not hold ranges for it.
  if (result_cert::enabled && !result_cert::diverged && r >= result_cert::signed_next) return false;
  if (live.who) return true;
  // Leader: its body went to every follower (the source ring's rule), its replies are released, and no
  // repair of it is under way.
  for (uint32_t p = 1; p < N; ++p) {
    if (funded::detached_bulk) {
      if (atomicAdd(&funded::bulk_phase[r][p], 0u) != uint32_t(funded::BULK_DONE)) return false;
    } else if (!funded::state.local_delivery || p) {
      if (funded::state.send_next[r][p] < transport::count(funded::state.sizes[r])) return false;
    }
    if (funded::state.repair[p].missing && funded::state.repair[p].range == r) return false;
  }
  if (funded::api_source::outbox && r >= atomicAdd(&funded::api_source::outbox->released, 0u)) return false;
  return true;
}

// Zero every per-range element of range r's slot (generated list: tests/range_ring_scrub_check.py checks
// that it names every RangeArray of the ordering tree).
TC_FN void scrub(uint32_t r) {
  using namespace funded;
  // stream fixture
  clear(prepare_trace, r); clear(prepare_shares, r);
  clear(live.publish, r); clear(live.prepare_at, r); clear(live.commit_at, r);
  clear(live.formed_prepare, r); clear(live.formed_commit, r);
  clear(live.got, r); clear(live.signature, r);
  clear(live.ranges, r); clear(live.seals, r); clear(live.part, r); clear(live.held, r);
  clear(recovery::full_want_at, r);
#if TC_CB_TERM_API_GRID_RX
  clear(proposal_signatures, r);
#endif
  clear(recovery::proposal_signature, r);
  clear(peer_prepare::local_at, r);
  // arrival
#if TC_CB_TERM_ARRIVAL_MIXED
  clear(arrival::byte_caps, r); clear(arrival::payload_bytes, r);
#endif
  clear(arrival::slot_ids, r); clear(arrival::widths, r); clear(arrival::scalar_bytes, r);
  clear(arrival::tiles_done, r); clear(arrival::made, r); clear(arrival::made_roots, r); clear(arrival::made_at, r);
  clear(arrival::caps, r);
  // funded state
  clear(state.counts, r); clear(state.sizes, r); clear(state.offsets, r); clear(state.send_next, r);
  clear(state.slot, r); clear(state.generation, r); clear(state.verified_at, r); clear(state.durable_at, r);
  clear(state.signed_prepare_at, r); clear(state.first_sent, r); clear(state.last_sent, r); clear(state.request_at, r);
  clear(state.first_send_mask, r); clear(state.archive_posted, r);
  clear(state.repair_observed, r); clear(state.repair_requested, r); clear(state.repair_accepted, r); clear(state.repair_sent, r);
  clear(state.gap_deferred, r); clear(state.initial_fanout_done, r); clear(state.received_at, r);
#if TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_MAILBOX_BODY_GROUPS
  clear(state.execution_group_generation, r);
#endif
  clear(state.execution_offsets, r);
  clear(bulk_phase, r); clear(partial_seen, r); clear(partial_at, r); clear(held_at, r);
  clear(archive_echo_jobs, r);
  clear(tx_peer, r); clear(checked_pairs, r); clear(packed_pairs, r);
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
  clear(mixed_extent::by_range, r); clear(mixed_extent::attempted, r);
#endif
  // body pack
  clear(body_pack::cache_offsets, r);
#if TC_CB_TERM_API_GRID_RX
  clear(body_pack::ingress_projection_ready, r); clear(body_pack::ingress_projection_reused, r);
#endif
  clear(body_pack::duplicate_slot, r); clear(body_pack::duplicate_generation, r);
  // external API
  clear(api_source::arrived, r); clear(api_source::fixed_layout, r); clear(api_source::prefix, r);
#if TC_CB_TERM_API_GRID_RX
  clear(api_source::received_count, r); clear(api_source::received_prefix, r);
#if TC_CB_INGRESS_AUTH
  clear(api_source::ingress_auth_start, r); clear(api_source::ingress_auth_closed, r);
  clear(api_source::ingress_auth_last, r); clear(api_source::ingress_auth_checked, r);
#endif
#endif
  clear(api_source::present, r);
  clear(api_source::ingress_ready_at, r); clear(api_source::first_response_at, r); clear(api_source::last_response_at, r);
  clear(api_source::arrival_caps, r); clear(api_source::arrival_arena_offsets, r);
}

// Lay slot(k) out for range k exactly as configuration lays out a spare range (k >= R; the slot is zero).
TC_FN void configure(uint32_t k) {
  using namespace funded;
  const uint32_t s = slot(k), n = cfg_counts[s], size = cfg_sizes[s];
  // Funded configuration (tc_term_funded_source / _source_ring).
  state.counts[k] = n; state.sizes[k] = size;
  state.offsets[k] = state.source_slots ? uint32_t(uint64_t(k % state.source_slots) * state.source_stride) : cfg_offsets[s];
  if (state.local_delivery) state.send_next[k][0] = transport::count(size);
#if TC_CB_TERM_ARRIVAL_MIXED
  arrival::byte_caps[k] = size;
#endif
  // Preset positions (tc_term_stream_init), laid out by tc_term_arrival_mode: no root, parent or anchor id.
  // The caller holds arrival::preset_lock (shift_after moves presets up to open_count()).
  auto& r = live.ranges[k];
  r.term = 1; r.begin = live.ranges[k - 1].end; r.end = r.begin + n;
  auto& a = live.anchors[k + 1];
  a = live.anchors[k];
  a.position = r.end;
  for (uint32_t i = 0; i < 32; ++i) a.id[i] = 0;
  arrival::caps[k] = arrival::widths[k] = n;
  arrival::make_slot_id(k);
  // External API (tc_term_funded_api_mode, tc_term_funded_api_early_fanout, arrival_arena_init).
  if (!live.who && api_source::ingress) {
    const uint32_t header = batch::BODY_HEAD + 8 * n;
    const bool fixed = api_source::early_fanout && size == header + n * api_source::STRIDE;
    api_source::fixed_layout[k] = fixed;
    if (k < state.source_slots) {  // slots past the source ring's first lap are laid out at placement
      auto* body = api_source::ingress + state.offsets[k];
      auth::write32(body, batch::BODY_KEPT);
      auth::write32(body + 4, n);
      if (fixed) {
        auto* offsets = body + batch::BODY_HEAD;
        for (uint32_t i = 0; i < n; ++i) { auth::write32(offsets + 4 * i, header + i * api_source::STRIDE); auth::write32(offsets + 4 * (n + i), i); }
      }
    }
  }
  if (api_source::arrival_arena_ready) {
    api_source::arrival_caps[k] = n;
    api_source::arrival_arena_offsets[k] = state.offsets[k];
  }
}

// The leader with catch-up from its archive (core_b_term_archive_serve.cuh): before range r's slot is scrubbed, keep
// what serving r to a follower behind needs (its body's id and size, its proposal). Written once, read by index.
TC_FN void keep_header(uint32_t r) {
  namespace as = funded::archive_serve;
  if (live.who || !as::box || r >= live.published) return;
  auto& h = as::headers[r % as::HEADERS];
  *reinterpret_cast<volatile uint32_t*>(&h.k1) = 0;
  __threadfence();
  h.size = funded::state.sizes[r];
  copy32(h.id, body_id(r));
  h.anchor = live.anchors[r + 1];
  h.range = live.ranges[r];
  for (uint32_t i = 0; i < 64; ++i) h.signature[i] = recovery::proposal_signature[r][i];
  __threadfence();
  *reinterpret_cast<volatile uint32_t*>(&h.k1) = r + 1;
  ++as::headers_kept;
}

// Owner thread, every pump turn: retire what is finished, reusing each retired slot at once.
TC_FN void turn() {
  if (!on || live.error) return;
  if (!checked) {
    checked = 1;
    unsupported = unsupported_mode();
    if (unsupported) { live.error = 130; return; }
  }
  for (uint32_t budget = 0; budget < 4; ++budget) {  // a few per turn: the owner has other work
    const uint32_t r = retired;
    if (!ready(r)) return;
    while (atomicCAS(&arrival::preset_lock, 0u, 1u)) {}
    __threadfence();
    if (r) {
      keep_header(r);
      scrub(r);
      configure(r + slots - 1);
      ++recycled;
    }
    __threadfence();
    atomicExch(&retired, r + 1);
    __threadfence();
    atomicExch(&arrival::preset_lock, 0u);
  }
}
}  // namespace range_ring

extern "C" __global__ void tc_term_range_ring(uint32_t slots, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
  // R - 1 reusable slots hold up to MAX_FLIGHT proposed ranges, the open range and one retiring: below that the
  // pipeline can wedge (card run load4d, R = 4, stalled under 12 accounts sending at once).
  if (range_ring::on || slots < MAX_FLIGHT + 3 || slots > MAX_RANGES || live.count || funded::state.configured) return;
#if TC_OPEN_CLIENTS
  // Open clients keep each placed request's return address by range, k % open_clients::SLOTS (128), until its
  // replies leave: the R - 1 reusable slots must not hold two ranges that share one (R = 129, the production
  // size, is the largest that fits).
  if (slots > funded::api_source::open_clients::SLOTS + 1) return;
#endif
  range_ring::slots = slots;
  range_ring::retired = 0;
  __threadfence();
  range_ring::on = 1;
  out[0] = 0;
}
extern "C" __global__ void tc_term_range_ring_stats(uint64_t* out) {
  using namespace range_ring;
  if (blockIdx.x || threadIdx.x) return;
  out[0] = on; out[1] = slots; out[2] = retired; out[3] = on ? opened() : live.count;
  out[4] = recycled; out[5] = full_turns; out[6] = live.count; out[7] = arrival::known_anchors();
  out[8] = held_from(); out[9] = dropped; out[10] = unsupported;
}
#else
extern "C" __global__ void tc_term_range_ring(uint32_t, uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0] = 1;  // this build has the fixed layout only
}
#endif
