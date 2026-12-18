// Included by core_b_external_api_receive.cuh inside api_source.
struct GridReceive {
  static constexpr uint32_t WARPS=8, MAX_FRAMES=RX_BUDGET;
  BatchPlan jobs[MAX_FRAMES];
  uint64_t first, started;
  uint32_t count, limit;
  bool backlog;
};
// The dedicated input stream serializes leases that use this scratch.
__device__ GridReceive rx_grid;
#if TC_CB_TERM_ARRIVAL
// Arrival placement of each job of the current lease (grid rank 0 writes, all warps read).
struct ArrivalJob { uint32_t segments; tc_arrival::Segment seg[tc_arrival::MAX_SEGMENTS]; };
__device__ ArrivalJob rx_arrival[GridReceive::MAX_FRAMES];
__device__ uint32_t rx_arrival_first, rx_close_only;
// The cursor before this lease and the positions it placed: the lease's admitted requests hold the
// positions [rx_arrival_start.position, + rx_arrival_placed), in ring order.
__device__ tc_arrival::Cursor rx_arrival_start;
__device__ uint64_t rx_arrival_placed;
__device__ unsigned long long rx_parallel_leases, rx_serial_leases;
// Junk dropped inside the lease (core_b_ingress_junk.h; junk at the leader's
// ingress). A datagram the grid cannot plan used to end the lease and wait at the ring's head for the scalar owner;
// now the warp that planned it asks what the scalar owner would do with it, and when that is a discard the grid
// drops it itself: no position, no reply, counted by reason, and the lease goes on.
namespace junk {
// drop[i]: job i's tc_junk reason (KEEP: planned, or the scalar owner's). lease_dropped: the jobs the current lease
// dropped, below its limit (grid rank 0 writes it in place_lease).
__device__ uint8_t drop[GridReceive::MAX_FRAMES];
__device__ uint32_t lease_dropped;
// dropped[0]: every datagram dropped; [reason]: by tc_junk reason. leases: leases that dropped any.
__device__ unsigned long long dropped[tc_junk::REASONS], leases;
static_assert(tc_junk::FRAME_HEADER == transport::FRAME_HEADER && tc_junk::TRANSPORT_HEADER == transport::HEADER_BYTES &&
              tc_junk::FRAGMENT_BYTES == transport::FRAGMENT_BYTES && tc_junk::API_HEADER == api::HEADER &&
              tc_junk::BATCH_HEADER == BATCH_HEADER && tc_junk::REQUEST_HEADER == auth::HEADER_BYTES &&
              tc_junk::MAX_REQUEST == auth::MAX_REQUEST_BYTES, "the wire sizes tc_junk decides by");
TC_FN bool dropped_job(uint32_t i) { return drop[i] != tc_junk::KEEP; }
// Lane 0 of the warp that planned job i and found no request in it. `frame` holds the datagram: all of it when
// `whole`, else (a record the grid does not plan) its first 64 bytes. The leader only; arrival only.
__device__ __noinline__ uint8_t classify(const transport::Frame& frame, const uint4& h, bool whole) {
  if (!arrival::enabled || live.who) return tc_junk::KEEP;
  const auto& wire = endpoints[0].wire;
  tc_junk::Record r{};
  r.length = h.x; r.lane = h.y & 0xffff; r.frame = frame.bytes; r.whole = whole; r.frame_max = TC_WIRE_FRAME_MAX;
  r.api_id = api::ID; r.validators = N;
  for (uint32_t s = 1; s <= N; ++s) {
    const auto& p = wire.peers[s - 1];
    if ((p.flags & TC_WIRE_PEER_PRESENT) && p.addr == h.z && p.src_port[1] == (h.w & 0xffff)) r.peers |= 1u << s;
  }
  r.api_sender = api_sender(wire.peers[api::ID - 1], h.z, h.w);
  r.repair_ring = repair_records != nullptr;
  r.compact_groups = compact_groups;
  transport::Fragment fragment{};
  if (whole && h.x >= tc_junk::PAYLOAD && h.x <= tc_junk::PAYLOAD + tc_junk::FRAGMENT_BYTES) {
    r.decoded = transport::decode(frame, h.x, api::ID, 1, fragment);
    r.index = fragment.index; r.total = fragment.total; r.fragment_length = fragment.length; r.message = fragment.payload;
  }
  uint32_t bytes = 0;
  const uint8_t verdict = tc_junk::envelope(r, bytes);
  if (verdict != tc_junk::SINGLE) return verdict;
  const uint8_t* request = r.message + api::HEADER;
#if TC_MARKET_TRANSFER
  if (auth::transfer_request(request, bytes)) {
    const bool mixed = arrival::cursor.k < state.count && arrival::mixed(arrival::cursor.k);
    return tc_junk::single(bytes, tc_junk::NOT_IMPORT, tc_junk::NOT_WORM, mixed);
  }
#endif
  uint8_t import = tc_junk::NOT_IMPORT;
#if TC_SETTLEMENT
  if (::tc::settle::is_import(request, bytes)) {
    ::tc::TxVector tx{};
    uint32_t market = 0;
    const uint32_t why = imports::refusal(request, bytes, tx, market);
    import = why ? uint8_t(tc_junk::IMPORT_FORM + why - 1) : uint8_t(tc_junk::KEEP);
  }
#endif
  // A worm row (assemble_arrival's rule, then assemble_worm's refusals that hold whatever the state): a section that
  // parses is the scalar owner's; a WORM_PLACE, a section that does not parse, or no operator to answer: refused.
  uint8_t worm_row = tc_junk::NOT_WORM;
#if TC_WORM_VM
  // A v2 TICK row is the leader's alone (worm_vm_place_group): one a client sends is refused.
  if (bytes == auth::HEADER_BYTES + 64 + 2 && auth::worm_vm_row(auth::read32(request + 64))) worm_row = tc_junk::WORM_REFUSED;
#endif
#if TC_WORM_GUARD
  if (bytes >= auth::HEADER_BYTES && worm::is_worm(request, bytes)) {
    worm::Parsed w;
    worm_row = worm::parse(request, bytes, w) && w.kind == worm::WORM_KIND ? tc_junk::WORM_SECTION : tc_junk::WORM_REFUSED;
#if TC_OPEN_CLIENTS
    if (!worm_operator) worm_row = tc_junk::WORM_REFUSED;
#endif
  }
#endif
  bool mixed = false;
#if TC_CB_TERM_ARRIVAL_MIXED
  mixed = arrival::cursor.k < state.count && arrival::mixed(arrival::cursor.k);
#endif
  return tc_junk::single(bytes, import, worm_row, mixed);
}
// Job i of the lease's taken part was dropped: count it (each job once, by any rank). A kind-7 or worm one is also
// counted where the scalar owner counts its refusals (tc_term_import_stats, tc_term_worm_placement_stats).
TC_FN void consume(uint32_t i) {
  const uint8_t why = drop[i];
  if (why == tc_junk::KEEP || why >= tc_junk::REASONS) return;
  atomicAdd(&dropped[0], 1ull);
  atomicAdd(&dropped[why], 1ull);
#if TC_SETTLEMENT
  if (why >= tc_junk::IMPORT_FORM && why <= tc_junk::IMPORT_REPEATED)
    imports::count_refused(why - tc_junk::IMPORT_FORM + 1, true);
#endif
#if TC_WORM_GUARD
  if (why == tc_junk::WORM) atomicAdd(&worm_refused, 1ull);   // where assemble_worm counts its refusals
#endif
}
}  // namespace junk
// out[0] datagrams the grid dropped inside its leases, out[1..12] by tc_junk reason (RECORD, SOURCE, TRANSPORT, TAG,
// ORDER, BATCH, IMPORT_FORM, IMPORT_NO_RING, IMPORT_ABSENT, IMPORT_MISMATCH, IMPORT_REPEATED, WORM), out[13] leases
// that dropped any.
extern "C" __global__ void tc_term_ingress_junk_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i = 0; i < tc_junk::REASONS; ++i) out[i] = junk::dropped[i];
  out[tc_junk::REASONS] = junk::leases;
}
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_API_GRID_RX
__device__ uint32_t rx_mixed_grid;
__device__ uint32_t rx_mixed_range, rx_mixed_payload;

extern "C" __global__ void tc_term_funded_api_mixed_grid(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 1 && grid_rx_enabled && arrival::enabled && arrival::close_mode &&
      arrival::mixed_enabled && !state.taken && !live.published)
    rx_mixed_grid = mode;
  *out = rx_mixed_grid;
}

#if TC_CB_TERM_MIXED_GRID_PREFIX
#include "core_b_mixed_grid_prefix_fixture.cuh"
#endif
// All jobs in work.limit were decoded as complete TRADE batches or are junk the
// grid drops (junk::drop: no request, no position). Admit only the prefix that fits
// this open range, including its byte budget. Return a whole crossing datagram to
// the scalar owner rather than splitting ownership.
TC_FN void place_mixed_lease(GridReceive& work, uint32_t lane, tc_arrival::Cursor start,
                            uint32_t budget = UINT32_MAX) {
  constexpr uint32_t FULL = 0xffffffffu;
  const uint32_t k = start.k;
  if (!__shfl_sync(FULL, lane ? 0u : uint32_t(source_room(k)), 0)) {
    if (!lane) work.limit = 0;
    return;
  }
  const uint32_t used = arrival::payload_bytes[k];
  const uint64_t head = batch::BODY_HEAD + 8ull * arrival::caps[k];
  const uint64_t cap = arrival::byte_caps[k];
  const uint32_t byte_room = cap >= head + used ? uint32_t((cap - head - used) / STRIDE) : 0;
  const uint32_t room = min(min(arrival::widths[k] - start.index, byte_room), budget);
  uint32_t filled = 0, frames = 0, dropped = 0;
  for (uint32_t c = 0; c < work.limit; c += 32) {
    const uint32_t i = c + lane;
    const bool drop = i < work.limit && junk::dropped_job(i);
    const uint32_t n = i < work.limit ? tc_arrival::lease_requests(work.jobs[i].count, drop) : 0;
    uint32_t inclusive = n;
    for (uint32_t distance = 1; distance < 32; distance <<= 1) {
      const uint32_t previous = __shfl_up_sync(FULL, inclusive, distance);
      if (lane >= distance) inclusive += previous;
    }
    // The prefix sums only grow, so `keep` holds for a prefix of the lanes; a dropped job adds nothing to it.
    const bool keep = (n || drop) && filled + inclusive <= room;
    const uint32_t count = __popc(__ballot_sync(FULL, keep));
    dropped += __popc(__ballot_sync(FULL, keep && drop));
    if (keep) {
      auto& job = rx_arrival[i];
      job.segments = n ? 1 : 0;
      job.seg[0] = {k, start.index + filled + inclusive - n, n, 0};
    }
    filled += __shfl_sync(FULL, inclusive, count ? count - 1 : 0) * uint32_t(count != 0);
    frames += count;
    if (count < 32) break;
  }
  __syncwarp();
  if (lane) return;
  if (frames && filled && !source_claim(k)) {
    frames = 0; filled = 0; dropped = 0;
  }
  work.limit = frames;
  junk::lease_dropped = dropped;
  rx_arrival_first = k;
  rx_arrival_start = start;
  rx_arrival_placed = filled;
  rx_mixed_range = k;
  rx_mixed_payload = used;
  if (!frames) return;
  tc_arrival::advance(arrival::cursor, arrival::widths, state.count, filled);
  arrival::payload_bytes[k] = used + filled * STRIDE;
  arrival::admitted += frames - dropped;
  arrival::admitted_requests += filled;
  ++rx_parallel_leases;
}
#endif
// Grid ranks 0-31 (one warp), ring order: positions by a prefix over the lease's admitted datagrams.
// When the whole lease fits in fixed-layout ranges below the capacity edge (every lease under load),
// no datagram can be refused and the prefix is a warp scan (section 14; the host KAT runs the same
// functions against place() and the reference). Otherwise lane 0 places the lease one datagram at a
// time with place(): a refused datagram is consumed without a position (counted; stage C answers it).
TC_FN void place_lease(GridReceive& work, uint32_t lane) {
  constexpr uint32_t FULL=0xffffffffu;
  if (!lane) arrival_arena_init();
  __syncwarp();  // (it only reads state set up before the run)
  const tc_arrival::Cursor start=arrival::cursor;
  if (!lane) junk::lease_dropped=0;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_API_GRID_RX
  if (!lane) rx_mixed_range = RING_NONE(MAX_RANGES);
#endif
  if (arrival::placement_closed()) {
    // The term's end is taken: nothing more is placed. The lease stays on the ring for the scalar owner, which
    // consumes each datagram as refused (assemble_arrival).
    if (!lane) { work.limit=0; rx_arrival_first=start.k; rx_arrival_start=start; rx_arrival_placed=0; }
    return;
  }
#if TC_SETTLEMENT
  if (tc_arrival::import_pending(start, imports::ends)) {
    // The open range ends with an import (core_b_external_api_receive.cuh imports): no lease goes into it. The lease
    // stays on the ring; this turn's close check closes the range when the pipeline can propose it, else the scalar
    // owner answers each datagram BUSY (assemble_arrival).
    if (!lane) { work.limit=0; rx_arrival_first=start.k; rx_arrival_start=start; rx_arrival_placed=0; }
    return;
  }
#endif
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_API_GRID_RX
  if (rx_mixed_grid && start.k < state.count && arrival::mixed(start.k)) {
#if TC_CB_TERM_MIXED_GRID_PREFIX
    if(mixed_prefix_mode==2){place_mixed_window(work,lane,start);return;}
#endif
    place_mixed_lease(work, lane, start);
    return;
  }
#endif
  // Cap placement at the first range whose bounded ring slot is still in use.
  const uint32_t ring_limit = range_ring::limit(state.count);
  uint32_t place_limit = ring_limit;
  if (!lane && placement_bounded()) {
    const uint32_t scan_end = min(ring_limit, start.k + arrival::OPEN);
    uint32_t r = start.k;
    while (r < scan_end && source_room(r)) ++r;
    place_limit = r;
  }
  place_limit = __shfl_sync(FULL, place_limit, 0);
  if (place_limit <= start.k && start.k < ring_limit) {
    if (!lane) { work.limit=0; rx_arrival_first=start.k; rx_arrival_start=start; rx_arrival_placed=0; }
    return;
  }
  // A dropped job (junk::drop) takes no position: it adds nothing to the lease's prefix.
  uint32_t total=0, dropped=0;
  for (uint32_t i=lane; i<work.limit; i+=32) {
    total+=tc_arrival::lease_requests(work.jobs[i].count,junk::dropped_job(i));
    dropped+=junk::dropped_job(i);
  }
  total=__reduce_add_sync(FULL,total);
  dropped=__reduce_add_sync(FULL,dropped);
  bool parallel=tc_arrival::lease_fits(start,arrival::widths,fixed_layout,state.count,place_limit,total);
  if (parallel) {
    uint32_t base=0;
    bool ok=true;
    for (uint32_t c=0; c<work.limit; c+=32) {
      const uint32_t i=c+lane, n=i<work.limit ? tc_arrival::lease_requests(work.jobs[i].count,junk::dropped_job(i)) : 0;
      uint32_t x=n;
      for (uint32_t d=1; d<32; d<<=1) { const uint32_t y=__shfl_up_sync(FULL,x,d); if (lane>=d) x+=y; }
      if (i<work.limit) ok&=tc_arrival::span(start,arrival::widths,state.count,base+x-n,n,rx_arrival[i].seg,rx_arrival[i].segments);
      base+=__shfl_sync(FULL,x,31);
    }
    parallel=__all_sync(FULL,ok);
  }
  if (lane) return;  // the caller's grid sync orders lane 0's writes before every reader
  rx_arrival_first=start.k;
  rx_arrival_start=start;
  junk::lease_dropped=dropped;
  if (parallel) {
    auto next_cursor = start;
    tc_arrival::advance(next_cursor,arrival::widths,state.count,total);
    const uint32_t end_k = next_cursor.k + uint32_t(next_cursor.index != 0);
    bool claimed = true;
    for (uint32_t r = start.k; r < end_k && r < state.count; ++r) {
      if (!source_claim(r)) { claimed = false; break; }
    }
    if (!claimed) {
      work.limit = 0; junk::lease_dropped = 0; rx_arrival_placed = 0;
      return;
    }
    arrival::cursor = next_cursor;
    arrival::admitted+=work.limit-dropped; arrival::admitted_requests+=total;
    ++rx_parallel_leases;
  } else {
    ++rx_serial_leases;
    uint32_t kept_dropped = 0;
    for (uint32_t i=0; i<work.limit; ++i) {
      auto& placed=rx_arrival[i];
      const auto& job=work.jobs[i];
      if (junk::dropped_job(i)) { placed.segments=0; ++kept_dropped; continue; }  // junk: no position
      auto cursor = arrival::cursor;
      const uint32_t verdict=tc_arrival::place(cursor,arrival::widths,fixed_layout,state.count,place_limit,
                                               job.count,true,placed.seg,placed.segments);
      if (verdict==tc_arrival::ADMITTED) {
        bool claimed = true;
        for (uint32_t s = 0; s < placed.segments; ++s) {
          if (!source_claim(placed.seg[s].k)) { claimed = false; break; }
        }
        if (!claimed) { work.limit = i; junk::lease_dropped = kept_dropped; break; }
        arrival::cursor = cursor;
        ++arrival::admitted; arrival::admitted_requests+=job.count; continue;
      }
      if (verdict==tc_arrival::REFUSED_CAPACITY && place_limit < ring_limit) {
        // Leave remaining datagrams for assemble_arrival so it sends BUSY backpressure.
        work.limit = i; junk::lease_dropped = kept_dropped; break;
      }
      placed.segments=0;
      if (verdict==tc_arrival::REFUSED_CAPACITY) ++arrival::refused_capacity; else ++arrival::refused_layout;
      arrival::refused_requests+=job.count;
    }
  }
  rx_arrival_placed=arrival::cursor.position-start.position;
  if (arrival::ingress_root && arrival::cursor.k>=rx_arrival_first+arrival::OPEN) live.error=124;  // leaf ring
}

extern "C" __global__ void tc_term_arrival_lease_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=rx_parallel_leases; out[1]=rx_serial_leases;
}

// ---- Root at ingress (arrival mode bit INGRESS_ROOT; docs/arrival-sequencing sections 10 and 14) ----
// The lease places, copies and counts only. Three small kernels the input graph runs after every
// lease make the roots (section 14: hashing inside the cooperative lease kernel grew it from 61 to 105
// registers, 0 to 192 bytes of stack and 12 to 28 KB of shared memory, and leases of 17-54 ms
// appeared even with arrival off):
//   tc_term_arrival_tile_plan   one thread: which 64-leaf tiles of which open ranges are complete now
//   tc_term_arrival_tiles       a warp per tile: the 64 leaves (two per lane) and their subtree root
//   tc_term_arrival_close_roots one warp: every range now complete or closed combines its tile roots,
//                               a short close gets its table, and the root is published for the chain
// The order root is RFC 6962-shaped (pairs bottom-up, an odd last node promoted; wire_tree's shape); an
// aligned complete tile of 64 leaves is a subtree of it for any width (pinned/host/arrival_tile_root_check.py).
constexpr uint32_t FULL_MASK=0xffffffffu, PLAN_MAX=arrival::OPEN;
__device__ uint32_t root_first, plan_count, plan_jobs;
__device__ uint32_t plan_range[PLAN_MAX], plan_tile[PLAN_MAX], plan_end[PLAN_MAX], plan_have[PLAN_MAX], plan_closed[PLAN_MAX];
__device__ uint8_t close_scratch[64][32];
// Nodes 0..m-1 (m <= 32) held by lanes 0..m-1 as 8 words: the root ends in lane 0.
TC_FN void warp_root(uint32_t (&node)[8], uint32_t m, uint32_t lane) {
  while (m>1) {
    const uint32_t next=(m+1)/2;
    uint32_t left[8], right[8];
    for (uint32_t i=0; i<8; ++i) {
      left[i]=__shfl_sync(FULL_MASK,node[i],(2*lane)&31);
      right[i]=__shfl_sync(FULL_MASK,node[i],(2*lane+1)&31);
    }
    if (lane<next) {
      if (2*lane+1<m) proposal::hash_pair(reinterpret_cast<const uint8_t*>(left),reinterpret_cast<const uint8_t*>(right),
                                          reinterpret_cast<uint8_t*>(node));
      else for (uint32_t i=0; i<8; ++i) node[i]=left[i];
    }
    m=next;
  }
}
// Lane `lane` folds nodes 2*lane and 2*lane+1 of a level of `m` nodes into node `lane` of the next.
TC_FN uint32_t warp_pairs(const uint8_t (*src)[32], uint32_t m, uint32_t (&node)[8], uint32_t lane) {
  const uint32_t i=2*lane;
  if (i+1<m) proposal::hash_pair(src[i],src[i+1],reinterpret_cast<uint8_t*>(node));
  else if (i<m) for (uint32_t w=0; w<8; ++w) node[w]=auth::read32(src[i]+4*w);
  return (m+1)/2;
}
extern "C" __global__ void tc_term_arrival_tile_plan() {
  if (blockIdx.x || threadIdx.x || !arrival::ingress_root || !grid_rx_enabled) return;
  const uint32_t first=root_first, open=atomicAdd(&arrival::cursor.k,0u);
  const uint32_t limit = range_ring::limit(state.count);
  uint32_t count=0, jobs=0;
  for (uint32_t r=first; r<limit && r<=open && r<first+PLAN_MAX; ++r) {
    if ((!fixed_layout[r]
#if TC_CB_TERM_ARRIVAL_MIXED
         && !arrival::mixed(r)
#endif
        ) || atomicAdd(&arrival::made[r],0u)) continue;
    const uint32_t have=atomicAdd(&received_count[r],0u);
    __threadfence();
    const uint32_t closed=have && have==arrival::widths[r];
    const uint32_t end=closed ? (have+arrival::TILE-1)/arrival::TILE : have/arrival::TILE;
    if (end==arrival::tiles_done[r] && !closed) continue;
    plan_range[count]=r; plan_tile[count]=arrival::tiles_done[r]; plan_end[count]=end;
    plan_have[count]=have; plan_closed[count]=closed;
    jobs+=end-arrival::tiles_done[r];
    ++count;
  }
  plan_count=count; plan_jobs=jobs;
}
#if TC_CB_INGRESS_AUTH
static_assert(TRADE_BYTES == ia::TRADE_BYTES);
__device__ __noinline__ uint32_t verify_ingress_row(uint32_t range, uint64_t position,
                                                   const uint8_t* bytes, uint32_t length) {
  if (length != ia::TRADE_BYTES) return 0;
  auth::Parsed parsed;
  if (!auth::parse(bytes, length, parsed) || parsed.kind != auth::TRADE) return 0;
  using Signal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  const ia::Key* entry = ia::lookup(*ingress_keys, parsed.account, parsed.session);
  if (!entry) return 2;
  const auto& key = *entry;
  // A malformed/mismatched table is an unavailable optimization, not a refusal.
#if !TC_CB_LAZY_KEY_TABLES
  if (!crypto::ed25519::fast::matches(key.key, 32, key.table)) return 2;
#endif
  auto& memo = ingress_facts[position & (ia::CAP - 1)];
  Signal state(memo.state);
  uint32_t old = state.load(cuda::memory_order_relaxed);
  if ((old != ia::FREE && old != ia::READY) ||
      !state.compare_exchange_strong(old, ia::WRITING, cuda::memory_order_acquire))
    return 3;
  if (old == ia::READY && memo.position >= position) {
    state.store(ia::READY, cuda::memory_order_release);
    return 3;
  }
  // Verify the same owned bytes that a later reader will compare.
  for (uint32_t i = 0; i < ia::TRADE_BYTES; ++i) memo.bytes[i] = bytes[i];
  for (uint32_t i = 0; i < 32; ++i) memo.key[i] = key.key[i];
  const auto* signature = memo.bytes + (parsed.signature - bytes);
  crypto::ed25519::VerifyScratch scratch;
#if TC_CB_LAZY_KEY_TABLES
  const uint32_t hot = key.hot_slot;
  const bool valid = (hot < ia::HOT_CAP && crypto::ed25519::fast::matches(memo.key, 32, ingress_keys->hot_tables[hot]))
      ? crypto::ed25519::fast::verify_prepared<ia::TABLE_GEOMETRY>(
            memo.key, 32, ingress_keys->hot_tables[hot], memo.bytes, parsed.signed_len, signature, parsed.signature_len, scratch)
      : crypto::ed25519::verify_valid_key(
            memo.key, 32, memo.bytes, parsed.signed_len, signature, parsed.signature_len, scratch);
#else
  const bool valid = crypto::ed25519::fast::verify_prepared<ia::TABLE_GEOMETRY>(
      memo.key, 32, key.table, memo.bytes, parsed.signed_len, signature, parsed.signature_len, scratch);
#endif
  memo.position = position;
  memo.closed_at = &ingress_auth_closed[range];
  memo.checked_ns = now_ns();
  memo.answer = valid ? 2 : 1;
  state.store(ia::READY, cuda::memory_order_release);
  return valid ? 1 : 4;
}
#include "core_b_external_api_ingress_worker.cuh"
#endif

extern "C" __global__ void tc_term_arrival_tiles() {
  if (!arrival::ingress_root || !grid_rx_enabled) return;
  const uint32_t lane=threadIdx.x%32, warp=(blockIdx.x*blockDim.x+threadIdx.x)/32, warps=gridDim.x*blockDim.x/32;
  const uint32_t count=plan_count, jobs=plan_jobs;
  for (uint32_t job=warp; job<jobs; job+=warps) {
    uint32_t i=0, j=job;
    while (i<count && j>=plan_end[i]-plan_tile[i]) { j-=plan_end[i]-plan_tile[i]; ++i; }
    if (i==count) break;
    const uint32_t r=plan_range[i], t=plan_tile[i]+j, have=plan_have[i];
    const uint32_t c=min(arrival::TILE,have-t*arrival::TILE), at=t*arrival::TILE+2*lane;
    const uint8_t* records=ingress+arrival_record_base(r);
    uint32_t a[8], b[8], node[8];
    auto record = [&](uint32_t i) {
#if TC_CB_TERM_ARRIVAL_MIXED
      if (arrival::mixed(r)) return records + auth::read32(records - 4 * (i + 1));
#endif
      return records + uint64_t(i) * STRIDE;
    };
    if (2*lane<c) proposal::body_leaf(record(at),reinterpret_cast<uint8_t*>(a));
    if (2*lane+1<c) proposal::body_leaf(record(at+1),reinterpret_cast<uint8_t*>(b));
    if (2*lane+1<c) proposal::hash_pair(reinterpret_cast<const uint8_t*>(a),reinterpret_cast<const uint8_t*>(b),
                                        reinterpret_cast<uint8_t*>(node));
    else for (uint32_t w=0; w<8; ++w) node[w]=a[w];
    warp_root(node,(c+1)/2,lane);
    if (!lane) for (uint32_t w=0; w<8; ++w) auth::write32(arrival::open_tiles[r%arrival::OPEN][t]+4*w,node[w]);
#if TC_CB_INGRESS_AUTH
    const bool after_close = ingress_auth_enabled == 3;
    uint64_t tagged_start = 0;
    if (!lane && r && ingress_auth_enabled &&
#if TC_CB_EDGE_SIGNATURE
        !edge::enabled() &&
#endif
        (after_close || !plan_closed[i])) {
      tagged_start = atomicAdd(&ingress_auth_start[r], 0ull);
      if (after_close && !tagged_start && plan_closed[i]) tagged_start = live.ranges[r].begin + 1;
      if (!after_close && atomicAdd(&ingress_auth_closed[r], 0ull)) tagged_start = 0;
    }
    tagged_start = __shfl_sync(FULL_MASK, tagged_start, 0);
    if (tagged_start) {
      const uint64_t start = tagged_start - 1;
      if (ingress_auth_enabled >= 2) {
        if (c == arrival::TILE) publish_ingress_tile(r, start + t * arrival::TILE, t * arrival::TILE, lane, record);
      } else {
        const auto* first_record = 2*lane<c ? record(at) : nullptr;
        const uint32_t first = first_record ? verify_ingress_row(r, start + at,
            first_record + 4, auth::read32(first_record)) : 0;
        const auto* second_record = 2*lane+1<c ? record(at+1) : nullptr;
        const uint32_t second = second_record ? verify_ingress_row(r, start + at + 1,
            second_record + 4, auth::read32(second_record)) : 0;
        const unsigned checked = __reduce_add_sync(FULL_MASK, unsigned(first == 1 || first == 4) +
                                                             unsigned(second == 1 || second == 4));
        const unsigned negative = __reduce_add_sync(FULL_MASK, unsigned(first == 4) + unsigned(second == 4));
        const unsigned missing = __reduce_add_sync(FULL_MASK, unsigned(first == 2) + unsigned(second == 2));
        const unsigned conflict = __reduce_add_sync(FULL_MASK, unsigned(first == 3) + unsigned(second == 3));
        if (!lane) {
          if (checked) {
            atomicAdd(&ingress_auth_checked[r], static_cast<unsigned long long>(checked));
            atomicMax(&ingress_auth_last[r], static_cast<unsigned long long>(now_ns()));
          }
          if (negative) atomicAdd(&ingress_auth_negative, static_cast<unsigned long long>(negative));
          if (missing) atomicAdd(&ingress_auth_missing, static_cast<unsigned long long>(missing));
          if (conflict) atomicAdd(&ingress_auth_conflict, static_cast<unsigned long long>(conflict));
        }
      }
    }
#endif
  }
}
// ---- Stage B: close at readiness (arrival mode bit CLOSE; docs section 11) -----------------------
// An idle range closes when the proposal window drains. A mixed range whose next datagram
// cannot physically fit can close within the flight window. Rank 0 holds rx_lease in both cases.
TC_FN bool arrival_close_ready() {
  if (!arrival::close_mode) return false;
  arrival::take_close();  // a requested close takes the end here, at the cursor (rank 0 holds rx_lease)
  const uint32_t k=arrival::cursor.k;
  if (k>=state.count || !arrival::cursor.index || arrival::made[k]) return false;
  if (!fixed_layout[k]
#if TC_CB_TERM_ARRIVAL_MIXED
      && !arrival::mixed(k)
#endif
  ) return false;
  const uint32_t published=atomicAdd(&live.published,0u), committed=atomicAdd(&live.verified_commit,0u);
#if TC_SETTLEMENT
  // The range ends with an import (core_b_external_api_receive.cuh imports): it closes as soon as it can be proposed,
  // with no wait and no row minimum (nothing else may join it).
  if (tc_arrival::import_close_due(arrival::cursor, imports::ends)) {
    const bool ready = k==published && committed==published && k<atomicAdd(&live.count,0u);
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
    if (ready) arrival::wait_close = false;
#endif
    return ready;
  }
#endif
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  bool by_wait = false;
  if (arrival::mixed(k)) {
    const uint64_t now = now_ns();
    // The bounded wait's clock: the first check that sees range k hold a request (each turn that places ends in one).
    if (arrival::open_range != k + 1) { arrival::open_range = k + 1; arrival::open_since = now; }
#if TC_CB_EDGE_SIGNATURE
    if (edge::input_complete()) {
      const bool ready = k==published && committed==published && k<atomicAdd(&live.count,0u);
      if (ready) arrival::wait_close = false;   // an edge close, never the wait's (a stale flag counted it)
      return ready;
    }
#endif
    const auto& wire = endpoints[0].wire;
    const bool queued = bridge::load_volatile(wire.in_head[1]) != state.taken;
#if TC_CB_TERM_MIXED_RETAIN_HEAD
    if (arrival::held_range == k) {
      const uint32_t count = atomicAdd(&live.count, 0u);
      if (arrival::held_sequence != state.taken || k >= count || arrival::known_anchors() != k + 1)
        return false;
      // The parent anchor is known, so earlier mixed layouts have finished. Closing k
      // leaves at most k and k+1 using open tiles. Placement claims the successor afresh.
      // Keep the drained close even on a tiny ring that needs k to retire to open k+1.
      const bool ready = (k == published && committed == published) ||
          (published <= k && committed <= k && k - committed < flight_limit &&
           k + 1 < count && source_room(k + 1));
      if (ready) arrival::wait_close = false;   // a retained head's close, never the wait's
      return ready;
    }
#endif
    // close_ready waits while anything is queued; the bounded wait does not (tc_mixed_lease::wait_due).
    if (!tc_mixed_lease::close_ready(arrival::cursor.index, arrival::cursor.position,
            arrival::end_position, queued, arrival::mixed_last_admitted, now)) {
      if (!tc_mixed_lease::wait_due(arrival::cursor.index, arrival::open_since, now,
              arrival::close_wait_rows, arrival::close_wait_ns)) return false;
      by_wait = true;
    }
  }
  const bool ready = k==published && committed==published && k<atomicAdd(&live.count,0u);
  if (ready) arrival::wait_close = by_wait;
  return ready;
#else
  return k==published && committed==published && k<atomicAdd(&live.count,0u);
#endif
}
#if TC_WORM_GUARD
// Worm sections held on the leader (core_b_external_api_receive.cuh worm_vote) join the open range at its natural
// close: when arrival_close_ready says it closes now, every held section that fits goes in first, so a section never
// closes a range per batch (outside review, 11-30, item 2). With nothing else to carry them (open range empty, no
// frame queued, nothing in flight) the leader forces a worm-only range, at most once per range time: the stream's
// own idle close (tc_mixed_lease::IDLE_NS), the review's limit. worm_forced_range marks that range ready (k + 1).
__device__ uint64_t worm_forced_at;
__device__ uint32_t worm_forced_range;
TC_FN bool arrival_close_ready_worm() {
#if TC_SETTLEMENT
  // A range that ends with an import takes no held section at its close: they wait for the next range.
  if (imports::pending()) return arrival_close_ready();
#endif
  const uint32_t k=arrival::cursor.k;
  if (worm_forced_range==k+1 && arrival::cursor.index) {
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
    arrival::wait_close = false;   // the forced worm range, never the wait's
#endif
    return atomicAdd(&live.published,0u)==k && atomicAdd(&live.verified_commit,0u)==k && k<atomicAdd(&live.count,0u);
  }
  if (!arrival::enabled || !arrival::close_mode || !worm_vote::pending()) return arrival_close_ready();
  if (arrival::cursor.index) {
    if (!arrival_close_ready()) return false;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
    if (arrival::held_range==k) return true;   // a retained head's range closes as it is; the next range takes them
#endif
    if (worm_vote::drain(k)) ++worm_natural;
    return true;
  }
  if (k>=state.count || arrival::made[k]) return false;
#if TC_CB_TERM_ARRIVAL_MIXED
  if (!fixed_layout[k] && !arrival::mixed(k)) return false;
#else
  if (!fixed_layout[k]) return false;
#endif
  if (bridge::load_volatile(endpoints[0].wire.in_head[1])!=state.taken) return false;   // a natural range follows
  if (atomicAdd(&live.published,0u)!=k || atomicAdd(&live.verified_commit,0u)!=k || k>=atomicAdd(&live.count,0u))
    return false;
  const uint64_t now=now_ns();
  if (worm_forced_at && now-worm_forced_at<tc_mixed_lease::IDLE_NS) return false;
  if (!worm_vote::drain(k) || !arrival::cursor.index) return false;
  worm_forced_at=now; worm_forced_range=k+1; ++worm_forced;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  arrival::wait_close = false;   // a forced worm range, never the wait's
#endif
  return true;
}
#else
#define arrival_close_ready_worm arrival_close_ready   // the off build's text is v12's (tensor/worm/pp_sink.sh)
#endif
#if TC_WORM_VM
// A range that closes with rows in it (natural or forced) takes a v2 TICK last (worm_vm_place_group: with room for its
// placements), after any held worm section: the tick then sees the range's external events before it, as the plan's
// step 1 orders them. One TICK a range: an empty lease asks twice in one turn (the close-only check, then the close),
// and a range whose TICK went in (worm_vm_group_range = k + 1) takes no second one.
// Ticks on an idle market (core_b_external_api_receive.cuh worm_vm_idle_ns): with nothing else to close a range (the
// open range empty, no frame queued, nothing in flight: the guard's tests above), the leader forces a range holding
// only a TICK, at most once per worm_vm_idle_ns and only while the driver has armed it (worm_vm_idle_from_ms).
// It never takes a range a natural close would (an empty one only) nor the wait's close; worm_vm_idle_range marks that
// range ready (k + 1) for the turn's second ask, as worm_forced_range does the guard's.
__device__ uint64_t worm_vm_idle_at;
__device__ uint32_t worm_vm_idle_range, worm_vm_group_range;
TC_FN bool worm_vm_idle_close(uint32_t k) {
  if (!worm_vm_room || !worm_vm_idle_ns || !arrival::enabled || !arrival::close_mode || arrival::cursor.index)
    return false;
  const uint64_t from_ms = atomicAdd(&worm_vm_idle_from_ms, 0ull);
  if (!from_ms) return false;   // disarmed: no worm active and no stake due (a TICK would be refused)
#if TC_SETTLEMENT
  if (imports::pending()) return false;   // a range that ends with an import closes on its own
#endif
  if (k>=state.count || arrival::made[k] || !arrival::mixed(k)) return false;   // worm_vm_place_group: mixed ranges
  if (bridge::load_volatile(endpoints[0].wire.in_head[1])!=state.taken) return false;   // a natural range follows
  if (atomicAdd(&live.published,0u)!=k || atomicAdd(&live.verified_commit,0u)!=k || k>=atomicAdd(&live.count,0u))
    return false;
  const uint64_t now=now_ns();
  if (now/1000000u<from_ms) return false;   // armed for a later time: the TICK stamped now would do nothing
  if (worm_vm_idle_at && now-worm_vm_idle_at<worm_vm_idle_ns) return false;
  worm_vm_idle_at=now;   // one attempt an interval (one that places nothing is counted once: held or no operator)
  if (!worm_vm_place_group(k) || !arrival::cursor.index) return false;
  worm_vm_idle_range=k+1; worm_vm_group_range=k+1; ++worm_vm_idle_groups;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  arrival::wait_close = false;   // a forced idle range, never the wait's
#endif
  return true;
}
TC_FN bool arrival_close_ready_vm() {
  const uint32_t k = arrival::cursor.k;
  if (worm_vm_idle_range == k + 1 && arrival::cursor.index) {
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
    arrival::wait_close = false;   // the forced idle range, never the wait's
#endif
    return atomicAdd(&live.published,0u)==k && atomicAdd(&live.verified_commit,0u)==k && k<atomicAdd(&live.count,0u);
  }
  if (arrival_close_ready_worm()) {
    const uint32_t c = arrival::cursor.k;
    if (arrival::enabled && arrival::cursor.index && worm_vm_group_range != c + 1 && worm_vm_place_group(c))
      worm_vm_group_range = c + 1;
    return true;
  }
  return worm_vm_idle_close(arrival::cursor.k);
}
#undef arrival_close_ready_worm
#define arrival_close_ready_worm arrival_close_ready_vm
#endif
TC_FN void arrival_close_now() {
  ++arrival::close_attempts;
  const uint32_t k=arrival::cursor.k;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  // The ready answer this close follows; cleared here whether or not it closes, so a close that does not happen
  // (n == 0) never leaves it set for a later edge, retained-head or worm close to be counted as the wait's.
  const bool by_wait = arrival::wait_close;
  arrival::wait_close = false;
#endif
#if TC_SETTLEMENT
  const bool for_import=tc_arrival::import_close_due(arrival::cursor,imports::ends);
#endif
  const uint32_t n=tc_arrival::close(arrival::cursor,arrival::widths,state.count);
  if (!n) return;
#if TC_SETTLEMENT
  if (for_import) ++imports::closes;
#endif
#if TC_CB_INGRESS_AUTH
  if (ingress_auth_enabled)
    atomicCAS(&ingress_auth_closed[k], 0ull, static_cast<unsigned long long>(now_ns()));
#endif
  ++arrival::closes;
  if (n<arrival::caps[k]) ++arrival::short_closes;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  if (by_wait) ++arrival::wait_closes;
#endif
  arrival::shift_after(k,live.ranges[k].begin+n);
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
  if (arrival::held_range == k) {
    arrival::held_range = 0;
    ++arrival::released_events;
  }
#endif
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE
  if (arrival::mixed(k) &&
#if TC_CB_EDGE_SIGNATURE
      !edge::input_complete() &&
#endif
      tc_mixed_lease::exhausted(arrival::cursor.k, state.count,
        arrival::cursor.position, arrival::end_position)) live.error = 126;
#endif
}
// A short range's body: its table is written right in front of the records ingress placed (they
// stay where they are), so the body is contiguous in the standard layout for width n, and the
// arena slot's offset moves to the table. One warp; lane 0 then publishes the layout.
TC_FN void arrival_short_layout(uint32_t r, uint32_t n, uint32_t lane) {
  const uint64_t start=arrival_arena_offsets[r]+8ull*(arrival::caps[r]-n);
  uint8_t* body=ingress+start;
  const uint32_t head=batch::BODY_HEAD+8*n;
#if TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(r)) {
    const auto* records = ingress + arrival_record_base(r);
    for (uint32_t i = lane; i < n; i += 32)
      auth::write32(body + batch::BODY_HEAD + 4*i, head + auth::read32(records - 4*(i+1)));
    __syncwarp();  // all reverse offsets have been consumed before replacing them with ordinals
    for (uint32_t i = lane; i < n; i += 32)
      auth::write32(body + batch::BODY_HEAD + 4*(n+i), i);
  } else
#endif
  for (uint32_t i=lane; i<n; i+=32) {
    auth::write32(body+batch::BODY_HEAD+4*i,head+i*STRIDE);
    auth::write32(body+batch::BODY_HEAD+4*(n+i),i);
  }
  if (!lane) { auth::write32(body,batch::BODY_KEPT); auth::write32(body+4,n); }
  __syncwarp();
  if (lane) return;
  __threadfence();
  state.offsets[r]=start;
  state.sizes[r]=head+n*STRIDE;
#if TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(r)) state.sizes[r]=head+arrival::payload_bytes[r];
#endif
  arrival::set_width(r,n);
  state.send_next[r][0]=transport::count(state.sizes[r]);
  __threadfence();
  state.counts[r]=n;
  // Fragments of r sent while it was open were laid out for its configured width (another body id):
  // send r again from its first fragment.
  if (detached_bulk) {
#if TC_CB_TERM_MIXED_BULK_LEASE
    // No mixed fragment could have been sent before made[r] (set by the caller).
    // Keep the initial ACTIVE state so a real whole-body WANT can follow DONE.
    if (arrival::mixed(r)) return;
#endif
    for (uint32_t peer=1; peer<N; ++peer) atomicExch(&bulk_phase[r][peer],uint32_t(BULK_REQUESTED));
    atomicMin(&rewind_floor,r);
  } else {
    for (uint32_t peer=1; peer<N; ++peer) state.send_next[r][peer]=0;
  }
}
// One warp, after the tiles: each planned range that is complete (full, or closed early) gets its root
// from its tile roots (at most 128: two levels in lanes, then shuffles), a short range its table, and
// the root is published for the chain (whoever holds extend_lock extends it).
extern "C" __global__ void tc_term_arrival_close_roots() {
  if (blockIdx.x || threadIdx.x>=32 || !arrival::ingress_root || !grid_rx_enabled) return;
  const uint32_t lane=threadIdx.x;
  const uint32_t count=plan_count;
  for (uint32_t i=0; i<count; ++i) {
    const uint32_t r=plan_range[i], have=plan_have[i];
    if (!lane) arrival::tiles_done[r]=plan_end[i];
    if (!plan_closed[i]) continue;
    const uint32_t tiles=plan_end[i];
    uint32_t node[8];
    // Level one: tile roots 4*lane.. fold into close_scratch[2*lane], [2*lane+1]; level two into lanes.
    uint32_t m=tiles;
    if (m>64) {
      for (uint32_t h=0; h<2; ++h) {
        uint32_t half[8];
        const uint32_t base=2*(2*lane+h);
        const auto* src=arrival::open_tiles[r%arrival::OPEN];
        if (base+1<m) proposal::hash_pair(src[base],src[base+1],reinterpret_cast<uint8_t*>(half));
        else if (base<m) for (uint32_t w=0; w<8; ++w) half[w]=auth::read32(src[base]+4*w);
        if (base<m) for (uint32_t w=0; w<8; ++w) auth::write32(close_scratch[2*lane+h]+4*w,half[w]);
      }
      m=(m+1)/2;
      __syncwarp();
      __threadfence_block();
      m=warp_pairs(close_scratch,m,node,lane);
    } else if (m>1) {
      m=warp_pairs(arrival::open_tiles[r%arrival::OPEN],m,node,lane);
    } else {
      for (uint32_t w=0; w<8; ++w) node[w]=auth::read32(arrival::open_tiles[r%arrival::OPEN][0]+4*w);
    }
    warp_root(node,m,lane);
    if (!lane) for (uint32_t w=0; w<8; ++w) auth::write32(arrival::made_roots[r]+4*w,node[w]);
    __syncwarp();
    if (have<arrival::caps[r]
#if TC_CB_TERM_ARRIVAL_MIXED
        || arrival::mixed(r)
#endif
    ) arrival_short_layout(r,have,lane);
    if (!lane) {
      arrival::made_at[r]=now_ns();
      __threadfence();
      atomicExch(&arrival::made[r],1u);
#if TC_CB_TERM_MIXED_BODY_WAKE && TC_CB_TERM_LIVE_MAILBOX
      // The final native extent and root are already published. Wake only
      // the transport launcher. Its normal eligibility and lease checks apply.
      execution_notice::signal(execution_notice::BODY_READY, uint64_t(r) + 1);
#endif
    }
    __syncwarp();
  }
  if (!lane) {
    // An empty successor outside the open ring still aliases an older range's made bit.
    const uint32_t limit = range_ring::limit(state.count);
    while (root_first<limit && ((!fixed_layout[root_first]
#if TC_CB_TERM_ARRIVAL_MIXED
        && !arrival::mixed(root_first)
#endif
    ) || atomicAdd(&arrival::made[root_first],0u))) {
      if (root_first>=atomicAdd(&arrival::cursor.k,0u) && !atomicAdd(&arrival::made[root_first],0u)) break;
      ++root_first;
    }
    arrival::try_advance();
  }
}
#endif

#if TC_CB_TERM_GRID_HEADER_PLAN
__device__ bool rx_header_plan;

extern "C" __global__ void tc_term_funded_api_grid_header_plan(uint32_t mode, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  *result=0;
  if (mode>1 || !grid_rx_enabled || accepted || live.published) return;
  rx_header_plan=mode==1;
  *result=uint64_t(1u+mode);
}

static __device__ __forceinline__ void grid_copy_frame_words(const tc_wire_record& slot,
    transport::Frame& frame, uint32_t lane, uint32_t first, uint32_t last) {
  auto* to=reinterpret_cast<uint4*>(frame.bytes);
  const auto* from=reinterpret_cast<const uint4*>(slot.bytes);
  for (uint32_t word=first+lane; word<last; word+=32) to[word]=__ldcg(from+word);
}
#endif

#if TC_CB_TERM_GRID_RETAINED_STAGE
__device__ bool rx_retained_stage;
__device__ unsigned long long rx_retained_stage_rows;
extern "C" __global__ void tc_term_funded_api_grid_retained_stage(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 1 && grid_rx_enabled && !accepted && !live.published) rx_retained_stage = mode == 1;
  out[0] = rx_retained_stage;
  out[1] = rx_retained_stage_rows;
}

// Plan classification is complete at the preceding grid join. One warp
// owns this frame workspace, the fresh native rows and their projections.
static __device__ __forceinline__ void copy_compact_staged(const BatchPlan& batch,
    const uint8_t* frame, uint32_t lane, uint16_t* retained) {
  auto* native = ingress + state.offsets[batch.range] + batch.offset;
  auto* projection = body_pack::transmit_cache + body_pack::cache_offsets[batch.range] +
                     batch.first * body_pack::RETAINED;
  for (uint32_t j = 0; j < batch.count; ++j) {
    const auto* source = frame + COMPACT_PAYLOAD + j * body_pack::RETAINED;
    auto* row = native + j * STRIDE;
    auto* cache = reinterpret_cast<uint16_t*>(projection + j * body_pack::RETAINED);
    for (uint32_t w = lane; w < body_pack::RETAINED / 2; w += 32) {
      const auto value = __ldcg(reinterpret_cast<const uint16_t*>(source) + w);
      retained[w] = value;
      cache[w] = value;
    }
    __syncwarp();
    if (!lane) auth::write32(row, TRADE_BYTES);
    for (uint32_t w = lane; w < TRADE_BYTES / 2; w += 32) {
      const auto value = compact_word(reinterpret_cast<const uint8_t*>(retained), w, false);
      if (!(reinterpret_cast<uintptr_t>(row) & 1)) reinterpret_cast<uint16_t*>(row + 4)[w] = value;
      else { row[4 + 2*w] = uint8_t(value); row[5 + 2*w] = uint8_t(value >> 8); }
    }
    if (!lane) body_pack::ingress_projection_ready[batch.range][batch.first + j] = 1;
    __syncwarp();
  }
}
#endif

static __device__ __forceinline__ void copy_grid_request(BatchPlan batch, const uint8_t* frame, uint32_t lane) {
  if (batch.compact) { copy_compact_batch(batch, frame, lane, true); return; }
  const auto* payload=frame+BATCH_PAYLOAD;
  auto* body=ingress+state.offsets[batch.range]+batch.offset;
  static_assert((BATCH_PAYLOAD|TRADE_BYTES|STRIDE)%2==0, "wire records align the payload's halfwords");
  const bool aligned=(reinterpret_cast<uint64_t>(body)&1)==0;
  for (uint32_t j=0; j<batch.count; ++j) {
    const auto* source=payload+j*TRADE_BYTES;
    auto* target=body+j*STRIDE;
    if (!lane) auth::write32(target,TRADE_BYTES);
    if (aligned) {
      const auto* from=reinterpret_cast<const uint16_t*>(source);
      auto* to=reinterpret_cast<uint16_t*>(target+4);
      if (body_pack::ingress_tiles && fixed_layout[batch.range]) {
        body_pack::copy_ingress_projection(batch.range, batch.first+j, from, to, lane);
      } else {
        for (uint32_t word=lane; word<TRADE_BYTES/2; word+=32) to[word]=__ldcg(from+word);
      }
    } else {
      for (uint32_t byte=lane; byte<TRADE_BYTES; byte+=32) target[4+byte]=__ldcg(source+byte);
    }
  }
}

// A variable-layout group must append to a fully present range prefix.
TC_FN bool mixed_group_appends(const BatchPlan& group, const BatchPlan* previous) {
  const uint32_t k=group.range;
  if (previous && previous->range==k)
    return previous->first+previous->count==group.first &&
           uint64_t(previous->offset)+previous->count*STRIDE==group.offset;
  if (group.first!=prefix[k] || arrived[k]!=prefix[k]) return false;
  if (!group.first) return true;  // plan_batch already checked the header.
  const auto* body=ingress+state.offsets[k];
  const uint32_t left=auth::read32(body+batch::BODY_HEAD+4*(group.first-1));
  return left && left<group.offset && group.offset-left>=4 &&
         auth::read32(body+left)==group.offset-left-4;
}


#if TC_CB_EDGE_SIGNATURE
#if TC_CB_EDGE_GRID_PREFIX
// The grid still owns the RX lease and owns the exact signed bytes in
// edge_prepared. A contiguous prefix of whole native TRADE frames can be
// placed across the open range and (when open and empty) its immediate
// successor, avoiding scalar handoff stalls at range boundaries.
// A known-negative or byte-overflow frame stays with the protocol owner.
__device__ bool edge_wave_needs_check;
__device__ uint32_t edge_wave_direct;
__device__ uint32_t rx_edge_first_rows, rx_edge_next_rows;
__device__ uint32_t rx_edge_frame_pos[edge::WAVE_FRAMES];
#if TC_CB_EDGE_DIRECT_DENIAL && TC_CB_EDGE_STRIPED_CRYPTO
__device__ uint32_t rx_edge_frame_denied[edge::WAVE_FRAMES];
__device__ uint32_t rx_edge_frame_kept[edge::WAVE_FRAMES];
__device__ uint32_t rx_edge_frame_rej[edge::WAVE_FRAMES];
__device__ uint32_t rx_edge_frame_raw_pos[edge::WAVE_FRAMES];
__device__ uint32_t rx_edge_frame_den_pos[edge::WAVE_FRAMES];
__device__ uint32_t rx_edge_total_denied, rx_edge_total_offered;
__device__ uint64_t rx_edge_first_refusal;
#endif

TC_FN void place_mixed_edge_window(GridReceive& work, uint32_t lane, tc_arrival::Cursor start, uint32_t budget) {
  constexpr uint32_t FULL = 0xffffffffu;
  const uint32_t k = start.k, next_range = k + 1;
  if (!__shfl_sync(FULL, lane ? 0u : uint32_t(source_room(k)), 0)) {
    if (!lane) work.limit = 0;
    return;
  }
  const uint32_t first_cap = arrival::widths[k] - start.index;
  const uint32_t used = arrival::payload_bytes[k];
  const uint64_t first_head = batch::BODY_HEAD + 8ull * arrival::caps[k] + used;
  const uint32_t first_room = first_head < arrival::byte_caps[k]
      ? uint32_t((arrival::byte_caps[k] - first_head) / STRIDE) : 0;
  const uint32_t first_limit = min(first_cap, first_room);
  uint32_t next_ok = 0;
  if (!lane) {
    const uint32_t anchors = arrival::known_anchors();
    next_ok = anchors && next_range < anchors - 1 + arrival::OPEN &&
        next_range < state.count && source_room(next_range) && arrival::mixed(next_range) &&
        !arrival::payload_bytes[next_range] && !arrived[next_range] &&
        !atomicAdd(&arrival::made[next_range], 0u);
  }
  const bool has_next = __shfl_sync(FULL, next_ok, 0) != 0;
  const uint32_t next_cap = has_next ? arrival::widths[next_range] : 0;
  const uint64_t next_head = has_next ? batch::BODY_HEAD + 8ull * arrival::caps[next_range] : 0;
  const uint32_t next_room = has_next && next_head < arrival::byte_caps[next_range]
      ? uint32_t((arrival::byte_caps[next_range] - next_head) / STRIDE) : 0;
  const uint32_t next_limit = min(next_cap, next_room);
  const uint32_t total_limit = min(budget, first_room >= first_cap ? first_cap + next_limit : first_limit);

#if TC_CB_EDGE_DIRECT_DENIAL && TC_CB_EDGE_STRIPED_CRYPTO
  const uint32_t outbox_room = __shfl_sync(FULL, lane ? 0u : edge::room_available(), 0);
  uint32_t rows = 0, rej_rows = 0, raw_rows = 0, frames = 0;
  for (uint32_t c = 0; c < work.limit; c += 32) {
    const uint32_t i = c + lane;
    const uint32_t active = min(32u, work.limit - c);
    const uint32_t kn = lane < active ? rx_edge_frame_kept[i] : 0;
    const uint32_t rn = lane < active ? rx_edge_frame_rej[i] : 0;
    const uint32_t tn = lane < active ? work.jobs[i].count : 0;
    uint32_t inc_k = kn, inc_r = rn, inc_t = tn;
    for (uint32_t d = 1; d < 32; d <<= 1) {
      const uint32_t pk = __shfl_up_sync(FULL, inc_k, d);
      const uint32_t pr = __shfl_up_sync(FULL, inc_r, d);
      const uint32_t pt = __shfl_up_sync(FULL, inc_t, d);
      if (lane >= d) { inc_k += pk; inc_r += pr; inc_t += pt; }
    }
    const uint32_t end_k = rows + inc_k;
    const uint32_t end_r = rej_rows + inc_r;
    const uint32_t end_t = raw_rows + inc_t;
    const bool ok = lane < active && tn && end_k <= total_limit && end_r <= outbox_room && end_t <= budget;
    const uint32_t bad = __ballot_sync(FULL, lane < active && !ok);
    const uint32_t take = bad ? uint32_t(__ffs(bad) - 1) : active;
    if (lane < take) {
      rx_edge_frame_pos[i] = end_k - kn;
      rx_edge_frame_den_pos[i] = end_r - rn;
      rx_edge_frame_raw_pos[i] = end_t - tn;
    }
    if (take) {
      rows = __shfl_sync(FULL, end_k, take - 1);
      rej_rows = __shfl_sync(FULL, end_r, take - 1);
      raw_rows = __shfl_sync(FULL, end_t, take - 1);
    }
    frames += take;
    if (take < active) break;
  }
  __syncwarp();
  if (lane) return;
  const uint32_t first_rows = min(rows, first_cap);
  const uint32_t next_rows = rows - first_rows;
  if (frames && ((first_rows && !source_claim(k)) || (next_rows && !source_claim(next_range)))) {
    work.limit = 0; rx_arrival_first = k; rx_arrival_start = start; rx_arrival_placed = 0;
    rx_edge_total_denied = 0; rx_edge_total_offered = 0; rx_edge_first_rows = 0; rx_edge_next_rows = 0;
    return;
  }
  work.limit = frames;
  rx_arrival_first = k;
  rx_arrival_start = start;
  rx_arrival_placed = rows;
  rx_edge_total_denied = rej_rows;
  rx_edge_total_offered = raw_rows;
  rx_edge_first_refusal = edge::Counter(edge::head).load(cuda::memory_order_relaxed);
  rx_mixed_range = k;
  rx_mixed_payload = used;
  rx_edge_first_rows = first_rows;
  rx_edge_next_rows = next_rows;
  if (!frames) return;
  if (rows) {
    tc_arrival::advance(arrival::cursor, arrival::widths, state.count, rows);
    arrival::payload_bytes[k] = used + first_rows * STRIDE;
    if (next_rows) arrival::payload_bytes[next_range] = next_rows * STRIDE;
    arrival::admitted += frames;
    arrival::admitted_requests += rows;
  }
  ++rx_parallel_leases;
#else
  uint32_t rows = 0, frames = 0;
  for (uint32_t c = 0; c < work.limit; c += 32) {
    const uint32_t i = c + lane;
    const uint32_t active = min(32u, work.limit - c);
    const uint32_t n = lane < active ? work.jobs[i].count : 0;
    uint32_t inclusive = n;
    for (uint32_t d = 1; d < 32; d <<= 1) {
      const uint32_t prev = __shfl_up_sync(FULL, inclusive, d);
      if (lane >= d) inclusive += prev;
    }
    const uint32_t end = rows + inclusive;
    const bool ok = lane < active && n && end <= total_limit;
    const uint32_t bad = __ballot_sync(FULL, lane < active && !ok);
    const uint32_t take = bad ? uint32_t(__ffs(bad) - 1) : active;
    if (lane < take) rx_edge_frame_pos[i] = end - n;
    if (take) rows = __shfl_sync(FULL, end, take - 1);
    frames += take;
    if (take < active) break;
  }
  __syncwarp();
  if (lane) return;
  const uint32_t first_rows = min(rows, first_cap);
  const uint32_t next_rows = rows - first_rows;
  if (frames && ((first_rows && !source_claim(k)) || (next_rows && !source_claim(next_range)))) {
    work.limit = 0; rx_arrival_first = k; rx_arrival_start = start; rx_arrival_placed = 0;
    rx_edge_first_rows = 0; rx_edge_next_rows = 0;
    return;
  }
  work.limit = frames;
  rx_arrival_first = k;
  rx_arrival_start = start;
  rx_arrival_placed = rows;
  rx_mixed_range = k;
  rx_mixed_payload = used;
  rx_edge_first_rows = first_rows;
  rx_edge_next_rows = next_rows;
  if (!frames) return;
  tc_arrival::advance(arrival::cursor, arrival::widths, state.count, rows);
  arrival::payload_bytes[k] = used + first_rows * STRIDE;
  if (next_rows) arrival::payload_bytes[next_range] = next_rows * STRIDE;
  arrival::admitted += frames;
  arrival::admitted_requests += rows;
  ++rx_parallel_leases;
#endif
}

TC_FN void place_edge_verified_prefix(parallel::GridGroup g, const tc_wire_attach& wire) {
  const uint32_t rank = g.rank(), lane = threadIdx.x % 32;
  const uint32_t begin = uint32_t(state.taken - edge::wave_first);
  const uint32_t count = edge::wave_count - begin;
  const auto start = arrival::cursor;
  const auto offered = edge::Counter(edge::offered).load(cuda::memory_order_relaxed);
  auto& work = rx_grid;
  if (!rank) {
    work.limit = !live.error && arrival_arena_ready && ingress && start.k < state.count &&
        arrival::mixed(start.k) && arrived[start.k] == start.index &&
        offered < edge::offered_end() && !atomicAdd(&arrival::made[start.k], 0u)
        ? count : 0;
  }
  g.sync();
  const uint32_t ready = work.limit;
  g.sync();
  if (!ready) return;
  for (uint32_t i = rank; i < count; i += g.size()) {
    const auto& prepared = edge_prepared[begin + i];
#if TC_CB_EDGE_DIRECT_DENIAL && TC_CB_EDGE_STRIPED_CRYPTO
    if (!prepared.count) {
      atomicMin(&work.limit, i);
    } else if (prepared.all_keep) {
      rx_edge_frame_denied[i] = 0;
      rx_edge_frame_kept[i] = prepared.count;
      rx_edge_frame_rej[i] = 0;
      work.jobs[i].count = prepared.count;
    } else {
      const bool has_cookie = prepared.cookie && prepared.cookie <= UINT64_MAX - (prepared.count - 1);
      bool all_bytes = true;
      uint32_t dmask = 0;
      const uint64_t pos_ub = start.position + uint64_t(i + 1) * EDGE_MAX_ROWS;
      for (uint32_t j = 0; j < prepared.count; ++j) {
        const auto& checked = prepared.checked[j];
        if (!checked.bytes) { all_bytes = false; break; }
        if (has_cookie && checked.key && start.position >= checked.key->first_commit &&
            definite_edge_bad_signature(checked, pos_ub, edge::potential_grants)) {
          dmask |= 1u << j;
        }
      }
      if (!all_bytes || !dmask) {
        atomicMin(&work.limit, i);
      } else {
        const uint32_t rej = __popc(dmask);
        rx_edge_frame_denied[i] = dmask;
        rx_edge_frame_kept[i] = prepared.count - rej;
        rx_edge_frame_rej[i] = rej;
        work.jobs[i].count = prepared.count;
      }
    }
#else
    if (!prepared.count || !prepared.all_keep) atomicMin(&work.limit, i);
    else work.jobs[i].count = prepared.count;
#endif
  }
  g.sync();

  if (rank < 32) {
    const uint32_t budget = uint32_t(min(edge::offered_end() - uint64_t(offered),
                                         uint64_t(UINT32_MAX)));
    place_mixed_edge_window(work, lane, start, budget);
  }
  g.sync();
  if (!work.limit) return;

  const uint32_t k = start.k, next_range = k + 1;
  const uint32_t first_rows = rx_edge_first_rows, next_rows = rx_edge_next_rows;
  const uint32_t head0 = batch::BODY_HEAD + 8 * arrival::caps[k];
  auto* body0 = ingress + state.offsets[k];
  const uint32_t head1 = next_rows ? batch::BODY_HEAD + 8 * arrival::caps[next_range] : 0;
  auto* body1 = next_rows ? ingress + state.offsets[next_range] : nullptr;
  const uint32_t placed = uint32_t(rx_arrival_placed);
#if TC_CB_EDGE_DIRECT_DENIAL && TC_CB_EDGE_STRIPED_CRYPTO
  const uint32_t total_denied = rx_edge_total_denied;
  const uint32_t total_offered = rx_edge_total_offered;
  const uint64_t first_refusal = rx_edge_first_refusal;
  for (uint32_t r = rank; r < total_offered; r += g.size()) {
    uint32_t lo = 0, hi = work.limit;
    while (lo + 1 < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (rx_edge_frame_raw_pos[mid] <= r) lo = mid;
      else hi = mid;
    }
    const auto& frame = edge_prepared[begin + lo];
    const uint32_t row = r - rx_edge_frame_raw_pos[lo];
    const uint32_t dmask = rx_edge_frame_denied[lo];
    const uint32_t prior_den = __popc(dmask & ((1u << row) - 1u));
    if ((dmask >> row) & 1u) {
      edge::write_refusal(first_refusal + rx_edge_frame_den_pos[lo] + prior_den,
                          frame.cookie + row, frame.bytes[row], TRADE_BYTES);
    } else {
      const uint32_t kr = rx_edge_frame_pos[lo] + row - prior_den;
      const bool in_next = kr >= first_rows;
      const uint32_t target_k = in_next ? next_range : k;
      const uint32_t index = in_next ? (kr - first_rows) : (start.index + kr);
      const uint32_t offset = in_next ? (kr - first_rows) * STRIDE : (rx_mixed_payload + kr * STRIDE);
      const uint32_t head = in_next ? head1 : head0;
      auto* body = in_next ? body1 : body0;
      const auto& checked = frame.checked[row];
      auth::write32(body + head - 4 * (index + 1), offset);
      auth::write32(body + head + offset, TRADE_BYTES);
      net::wide_copy(body + head + offset + 4, checked.bytes, TRADE_BYTES);
      publish_edge_signature(checked, target_k, start.position + kr);
    }
  }
  __threadfence();
  g.sync();
  if (!rank) {
    if (first_rows) {
      arrived[k] += first_rows;
      prefix[k] = arrived[k];
      if (timing && arrived[k] == state.counts[k]) ingress_ready_at[k] = now_ns();
      publish_arrivals(k);
    }
    if (next_rows) {
      arrived[next_range] += next_rows;
      prefix[next_range] = arrived[next_range];
      if (timing && arrived[next_range] == state.counts[next_range]) ingress_ready_at[next_range] = now_ns();
      publish_arrivals(next_range);
    }
    if (total_denied) {
      edge::Counter(edge::head).store(first_refusal + total_denied, cuda::memory_order_release);
      edge::Counter(edge::rejected).fetch_add(total_denied, cuda::memory_order_relaxed);
    }
    if (placed) {
      accepted += placed;
      arrival::mixed_last_admitted = now_ns();
    }
    edge_publish_offered(offered + total_offered, arrival::cursor);
    rx_fast_frames += work.limit;
    received_packets += work.limit;
    state.taken += work.limit;
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1], state.taken);
    atomicExch(&rx_published_taken, state.taken);
  }
#else
  for (uint32_t r = rank; r < placed; r += g.size()) {
    uint32_t lo = 0, hi = work.limit;
    while (lo + 1 < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (rx_edge_frame_pos[mid] <= r) lo = mid;
      else hi = mid;
    }
    const uint32_t row = r - rx_edge_frame_pos[lo];
    const bool in_next = r >= first_rows;
    const uint32_t target_k = in_next ? next_range : k;
    const uint32_t index = in_next ? (r - first_rows) : (start.index + r);
    const uint32_t offset = in_next ? (r - first_rows) * STRIDE : (rx_mixed_payload + r * STRIDE);
    const uint32_t head = in_next ? head1 : head0;
    auto* body = in_next ? body1 : body0;
    const auto& checked = edge_prepared[begin + lo].checked[row];
    auth::write32(body + head - 4 * (index + 1), offset);
    auth::write32(body + head + offset, TRADE_BYTES);
    net::wide_copy(body + head + offset + 4, checked.bytes, TRADE_BYTES);
    publish_edge_signature(checked, target_k, start.position + r);
  }
  __threadfence();
  g.sync();
  if (!rank) {
    if (first_rows) {
      arrived[k] += first_rows;
      prefix[k] = arrived[k];
      if (timing && arrived[k] == state.counts[k]) ingress_ready_at[k] = now_ns();
      publish_arrivals(k);
    }
    if (next_rows) {
      arrived[next_range] += next_rows;
      prefix[next_range] = arrived[next_range];
      if (timing && arrived[next_range] == state.counts[next_range]) ingress_ready_at[next_range] = now_ns();
      publish_arrivals(next_range);
    }
    accepted += placed;
    arrival::mixed_last_admitted = now_ns();
    edge_publish_offered(offered + placed, arrival::cursor);
    rx_fast_frames += work.limit;
    received_packets += work.limit;
    state.taken += work.limit;
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1], state.taken);
    atomicExch(&rx_published_taken, state.taken);
  }
#endif
}
#endif

#if TC_CB_EDGE_STRIPED_CRYPTO
static_assert(TC_CB_EDGE_GRID_PREFIX, "striped crypto requires prepared prefix ownership");
__device__ uint32_t edge_row_offsets[edge::WAVE_FRAMES + 1];

// One thread per signed trade using KeyTable<2> and shared RADIX_10_ROWS,
// striped across CTAs so both light and saturated waves engage every block,
// followed by a 256-thread block balanced Montgomery inversion tree.
TC_FN void check_radix10_batched_edge_rows(uint32_t rows, crypto::ed25519::ref10::fe (&inv_tree)[512]) {
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t base = 0; base < rows; base += stride) {
    const uint32_t i = base + threadIdx.x * gridDim.x + blockIdx.x;
    EdgeSignature* out = nullptr;
    crypto::ed25519::ref10::ge_p2 pt{};
    bool has_point = false;
    if (i < rows) {
      uint32_t lo = 0, hi = edge::wave_count;
      while (lo + 1 < hi) {
        const auto mid = (lo + hi) / 2;
        if (edge_row_offsets[mid] <= i) lo = mid;
        else hi = mid;
      }
      auto& frame = edge_prepared[lo];
      const uint32_t row = i - edge_row_offsets[lo];
      const auto* bytes = frame.bytes[row];
      auto checked = bind_edge_signature(bytes, TRADE_BYTES);
      if (checked.key) {
#if TC_CB_LAZY_KEY_TABLES
        const uint32_t hot = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            const_cast<uint32_t&>(checked.key->hot_slot)).load(cuda::memory_order_acquire);
        if (hot < ia::HOT_CAP && ingress_keys &&
            edge_crypto::fast::matches(checked.key->key, 32, ingress_keys->hot_tables[hot])) {
          has_point = edge_crypto::project_edge_radix10_hot(bytes, ingress_keys->hot_tables[hot], pt);
        } else {
          has_point = edge_crypto::project_edge_radix10_cold(bytes, *checked.key, pt);
        }
#else
        has_point = edge_crypto::project_edge_radix10(bytes, *checked.key, pt);
#endif
      }
      frame.checked[row] = checked;
      out = &frame.checked[row];
    }
    edge_crypto::finish_block_points(has_point, pt, out, inv_tree);
  }
  __threadfence();
}

TC_FN void check_striped_edge_wave(parallel::GridGroup g, crypto::ed25519::ref10::fe (&inv_tree)[512]) {
  const uint32_t rank = g.rank();
  static_assert(edge::WAVE_FRAMES <= GridReceive::MAX_FRAMES);
  if (rank < 32) {
    const unsigned lane = rank;
    const unsigned frames = edge::wave_count;
    const unsigned row_budget = max(256u, gridDim.x * blockDim.x);
    unsigned sum_rows = 0, kept_frames = 0;
    if (!lane) edge_row_offsets[0] = 0;
    for (unsigned base = 0; base < frames; base += 32) {
      const unsigned frame = base + lane;
      const unsigned width = frame < frames ? edge_prepared[frame].count : 0;
      unsigned prefix = width;
      for (unsigned stride = 1; stride < 32; stride *= 2) {
        const unsigned before = __shfl_up_sync(0xffffffffu, prefix, stride);
        if (lane >= stride) prefix += before;
      }
      const unsigned next = sum_rows + prefix;
      const bool fits = frame < frames && next <= row_budget;
      const unsigned included = __popc(__ballot_sync(0xffffffffu, fits));
      if (fits) edge_row_offsets[frame + 1] = next;
      const unsigned last = __shfl_sync(0xffffffffu, next, included ? included - 1 : 0);
      if (included) sum_rows = last;
      kept_frames += included;
      if (included < min(32u, frames - base)) break;
    }
    if (!lane) {
      // All preceding packet lengths are nonnegative. A frame outside this prefix
      // stays on the RX ring and is decoded again under the next immutable lease.
      edge::wave_count = kept_frames;
      const unsigned per_wave = kept_frames * row_budget / max(1u, sum_rows);
      edge::frame_budget = min(edge::WAVE_FRAMES, max(edge::BASE_WAVE_FRAMES, per_wave));
    }
  }
  g.sync();
  const uint32_t rows = edge_row_offsets[edge::wave_count];
  if (rows) check_radix10_batched_edge_rows(rows, inv_tree);
  g.sync();
  for (uint32_t i = rank; i < edge::wave_count; i += g.size()) {
    auto& frame = edge_prepared[i];
    bool keep = frame.count != 0;
    for (uint32_t j = 0; keep && j < frame.count; ++j) {
      const auto& checked = frame.checked[j];
      keep = checked.bytes && (!checked.key || checked.valid);
    }
    frame.all_keep = keep;
  }
}
#endif

#if TC_CB_EDGE_DIRECT_DENIAL
// Grid ranks 0..31 use the still-owned generation. All parsed native trades
// are authority-neutral, so every lane shares the same preceding-grants bound.
TC_FN bool take_edge_prepared_denial(uint32_t lane, const tc_wire_attach& wire) {
  const auto index = state.taken - edge::wave_first;
  if (index >= edge::wave_count || live.error) return false;
  const auto& frame = edge_prepared[index];
  if (!frame.count || frame.all_keep || !frame.cookie ||
      frame.cookie > UINT64_MAX - (frame.count - 1)) return false;
  const auto checked = lane < frame.count ? frame.checked[lane] : EdgeSignature{};
  const bool strict = __all_sync(0xffffffffu, lane >= frame.count || checked.bytes != nullptr);
  const bool deny = strict && lane < frame.count && definite_edge_bad_signature(
      checked, arrival::cursor.position + lane + 1, edge::potential_grants);
  const auto denied = __ballot_sync(0xffffffffu, deny);
  if (lane || !denied || !commit_edge_prepared_denial(frame, denied)) return false;
  ++state.taken;
  ++rx_fast_frames;
  ++received_packets;
  __threadfence_system();
  bridge::store_volatile(wire.in_tail[1], state.taken);
  atomicExch(&rx_published_taken, state.taken);
  return true;
}
#endif

#if TC_CB_EDGE_GRANT_FORWARD
#if !TC_CB_EDGE_GRID_PREFIX
#error TC_CB_EDGE_GRANT_FORWARD requires the edge grid prefix
#endif
__device__ bool edge_grant_forward;
__device__ uint64_t edge_grants_forwarded;
extern "C" __global__ void tc_term_edge_grant_forward(uint32_t enable, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (enable && !live.who && !state.taken) edge_grant_forward = true;
  out[0] = edge_grant_forward;
  out[1] = edge_grants_forwarded;
}

// Run only on the ingress grid's rank zero, under the same RX lease as
// normal ordered intake. scratch is this CTA's private frame; repair RX
// keeps its own endpoint frame and the canonical sink verifies the grant.
__device__ __noinline__ bool take_edge_grant(transport::Frame& scratch,
    const tc_wire_record* record, const tc_wire_attach& wire) {
  if (!edge_grant_forward || live.error || !atomicAdd(&live.verified_commit, 0u) ||
      !arrival::enabled || !arrival_arena_ready || !ingress ||
      arrival::head_disposition() != arrival::HeadDisposition::consumed) return false;

  const auto start = arrival::cursor;
  const auto k = start.k;
  if (k >= state.count || !arrival::mixed(k) || start.index >= arrival::widths[k] ||
      arrived[k] != start.index || atomicAdd(&arrival::made[k], 0u) ||
      edge::Counter(edge::offered).load(cuda::memory_order_relaxed) >= edge::offered_end() ||
      !edge::room(0)) return false;

  constexpr uint32_t outer = transport::FRAME_HEADER + transport::HEADER_BYTES;
  const auto h = __ldcg(reinterpret_cast<const uint4*>(record));
  const auto& peer = wire.peers[api::ID - 1];
  if (h.x < outer + api::HEADER + auth::HEADER_BYTES + 32 + 2 ||
      h.x > outer + api::HEADER + auth::MAX_REQUEST_BYTES || (h.y & 0xffff) != 1 ||
      !(peer.flags & TC_WIRE_PEER_PRESENT) || peer.addr != h.z ||
      peer.src_port[1] != (h.w & 0xffff)) return false;
  bridge::copy(scratch, record, h.x);
  transport::Fragment fragment{};
  EdgeFrame input{};
  if (!transport::decode(scratch, h.x, api::ID, 1, fragment) || fragment.index ||
      fragment.total != fragment.length || !plan_edge_frame(fragment, input) ||
      !input.scalar || !input.cookie || input.bytes == TRADE_BYTES ||
      !arrival_fits(k, start.index, input.bytes)) return false;

  const auto* bytes = fragment.payload + api::HEADER;
  auth::Parsed request{};
  const auto& genesis_roots = roots_ref();
#if TC_UNIFIED_INGRESS
  // The unified chain (contract 14.1): a request's market names a section (any nonzero); the chain id binds the chain.
  if (!auth::parse(bytes, input.bytes, request) || request.kind != auth::GRANT ||
      !auth::equal(bytes + 32, auth::signing_chain(genesis_roots.id), 32) || !request.market ||
      request.account >= sizeof(genesis_roots.keys) / sizeof(genesis_roots.keys[0])) return false;
#else
  if (!auth::parse(bytes, input.bytes, request) || request.kind != auth::GRANT ||
      !auth::equal(bytes + 32, auth::signing_chain(genesis_roots.id), 32) || request.market != MARKET ||
      request.account >= sizeof(genesis_roots.keys) / sizeof(genesis_roots.keys[0])) return false;
#endif

  // Scalar API frames identify the exact signed row, unlike generic
  // domain-separated transport fragments. The original scalar path handles
  // identifiers and frame shapes outside this strict optimization.
  uint8_t id[32];
  Sha256 hash;
  sha_init(&hash);
  sha_update(&hash, bytes, input.bytes);
  sha_final(&hash, id);
  if (!auth::equal(id, fragment.id, sizeof(id))) return false;

  edge::blocked = false;
  if (!assemble_edge_arrival<true>(fragment) || live.error || edge::blocked ||
      arrival::head_disposition() != arrival::HeadDisposition::consumed) return false;
  ++edge_grants_forwarded;
  ++state.taken;
  ++rx_fast_frames;
  ++received_packets;
  __threadfence_system();
  bridge::store_volatile(wire.in_tail[1], state.taken);
  atomicExch(&rx_published_taken, state.taken);
  return true;
}
#endif

template<uint32_t WARPS>
TC_FN void prepare_edge_wave(parallel::GridGroup g, transport::Frame (&frames)[WARPS]) {
  const uint32_t rank = g.rank(), lane = threadIdx.x % 32;
#if TC_CB_EDGE_STRIPED_CRYPTO
  __shared__ crypto::ed25519::ref10::fe edge_inv_tree[512];
#endif
  const auto& wire = endpoints[0].wire;
  const auto& peer = wire.peers[api::ID - 1];
  const auto* records = reinterpret_cast<const tc_wire_record*>(wire.in_records[1]);
  const auto capacity = wire.in_capacity[1];
  if (!rank) {
    edge::wave_owned = false;
    if (!atomicAdd(&rx_error, 0u) && !atomicAdd(&rx_wait, 0u) &&
        atomicCAS(&rx_lease, 0u, 1u) == 0) {
      __threadfence();
      const auto first = state.taken, head = bridge::load_volatile(wire.in_head[1]);
      if (head < first || head - first > capacity) atomicExch(&rx_error, 29u);
      else {
        if (!live.error && arrival_close_ready_worm()) arrival_close_now();
#if TC_CB_EDGE_STRIPED_CRYPTO
        const auto visible = min(head - first, uint64_t(edge::frame_budget));
#else
        const auto visible = min(head - first, uint64_t(edge::WAVE_FRAMES));
#endif
        const bool ready = !live.error && visible &&
            arrival::head_disposition() != arrival::HeadDisposition::retained;
#if TC_CB_EDGE_GRID_PREFIX
        edge_wave_needs_check = first < edge::wave_first || first - edge::wave_first >= edge::wave_count;
        if (ready && edge_wave_needs_check) {
          edge::wave_first = first;
          edge::wave_count = visible;
        }
        edge::wave_owned = ready;
#else
        edge::wave_first = first;
        edge::wave_count = ready ? visible : 0;
        edge::wave_owned = edge::wave_count != 0;
#endif
      }
      if (!edge::wave_owned) atomicExch(&rx_lease, 0u);
    }
  }
  g.sync();
  if (!edge::wave_owned) return;
#if TC_CB_EDGE_GRID_PREFIX
  if (edge_wave_needs_check)
#endif
  for (uint32_t i = rank / 32; i < edge::wave_count; i += g.size() / 32) {
    const auto* slot = records + ((edge::wave_first + i) & (capacity - 1));
    const auto header = __ldcg(reinterpret_cast<const uint4*>(slot));
    const bool allowed = header.x > transport::FRAME_HEADER + transport::HEADER_BYTES &&
        header.x <= transport::FRAME_HEADER + transport::HEADER_BYTES + transport::FRAGMENT_BYTES &&
        (header.y & 0xffff) == 1 && (peer.flags & TC_WIRE_PEER_PRESENT) && peer.addr == header.z &&
        peer.src_port[1] == (header.w & 0xffff);
    auto& frame = frames[threadIdx.x / 32];
    auto& prepared = edge_prepared[i];
    if (!lane) prepared.count = 0;
    if (!allowed) continue;
    auto* to = reinterpret_cast<uint4*>(frame.bytes);
    const auto* from = reinterpret_cast<const uint4*>(slot->bytes);
    for (uint32_t word = lane; word < (header.x + 15) / 16; word += 32) to[word] = __ldcg(from + word);
    __syncwarp();
    EdgeFrame input{};
    if (!lane) {
      transport::Fragment fragment{};
      if (!transport::decode(frame, header.x, api::ID, 1, fragment) || fragment.index ||
          fragment.length < BATCH_HEADER || fragment.total != fragment.length ||
          !plan_edge_frame(fragment, input) || input.bytes != TRADE_BYTES) input.count = 0;
    }
    input.count = __shfl_sync(0xffffffffu, input.count, 0);
    if (!input.count) continue;
    const auto message = __shfl_sync(0xffffffffu, reinterpret_cast<uintptr_t>(input.message), 0);
    input.message = reinterpret_cast<const uint8_t*>(message);
    input.scalar = __shfl_sync(0xffffffffu, uint32_t(input.scalar), 0) != 0;
    input.compact = __shfl_sync(0xffffffffu, uint32_t(input.compact), 0) != 0;
    if (!lane) {
      prepared.count = input.count;
#if TC_CB_EDGE_DIRECT_DENIAL
      prepared.cookie = input.cookie;
#endif
    }
    if (lane < input.count) {
      auto& saved = prepared.bytes[lane];
      const auto* row = input.row(lane, saved);
      if (row != saved) net::wide_copy(saved, row, TRADE_BYTES);
#if !TC_CB_EDGE_STRIPED_CRYPTO
      prepared.checked[lane] = check_edge_signature(saved, TRADE_BYTES);
#endif
    }
#if TC_CB_EDGE_GRID_PREFIX && !TC_CB_EDGE_STRIPED_CRYPTO
    // A parsed TRADE with unavailable crypto evidence stays ordered for
    // the canonical verifier. A known-negative row needs the protocol owner.
    const bool all_keep = __all_sync(0xffffffffu, lane >= input.count ||
        (prepared.checked[lane].bytes && (!prepared.checked[lane].key || prepared.checked[lane].valid)));
    if (!lane) prepared.all_keep = all_keep;
#endif
    __threadfence();
    __syncwarp();
  }
  g.sync();
#if TC_CB_EDGE_STRIPED_CRYPTO
  if (edge_wave_needs_check) check_striped_edge_wave(g, edge_inv_tree);
  g.sync();
#endif
  bool direct = false;
#if TC_CB_EDGE_GRID_PREFIX && TC_CB_EDGE_DIRECT_DENIAL
  // Drain the entire already-verified wave across any scattered bad-signature
  // frames without discarding and re-verifying the remaining frames in the wave.
  for (;;) {
    place_edge_verified_prefix(g, wire);
    g.sync();
    if (state.taken == edge::wave_first + edge::wave_count) {
      direct = true;
      break;
    }
    if (!rank) edge_wave_direct = 0;
    g.sync();
    if (rank < 32) {
      const bool took = take_edge_prepared_denial(lane, wire);
      if (!lane && took) edge_wave_direct = 1;
    }
    g.sync();
    if (!edge_wave_direct) {
      direct = false;
      break;
    }
  }
#else
#if TC_CB_EDGE_GRID_PREFIX
  place_edge_verified_prefix(g, wire);
  g.sync();
#endif
#if TC_CB_EDGE_DIRECT_DENIAL
  if (rank < 32) direct = take_edge_prepared_denial(lane, wire);
#endif
#endif
  if (!rank) {
    if (!direct && state.taken != edge::wave_first + edge::wave_count) {
#if TC_CB_EDGE_GRANT_FORWARD
      const auto& next = edge_prepared[state.taken - edge::wave_first];
      if (!next.count) direct = take_edge_grant(frames[0],
          records + (state.taken & (capacity - 1)), wire);
#endif
      if (!direct) atomicExch(&rx_wait, 1u);
    }
    atomicExch(&rx_lease, 0u);
  }
}
#endif

extern "C" __global__ void tc_term_funded_api_receive_grid() {
  constexpr uint32_t WARPS=GridReceive::WARPS;
  if (!grid_rx_enabled || blockDim.x!=32*WARPS) return;
  parallel::GridGroup g{nullptr};
  const uint32_t rank=g.rank(), size=g.size(), lane=threadIdx.x%32;
  __shared__ transport::Frame frames[WARPS];
#if TC_CB_EDGE_SIGNATURE
  if (edge::enabled()) {
    prepare_edge_wave(g, frames);
    return;
  }
#endif
  const uint32_t first_job=rank/32, warp_count=size/32;
  auto& work=rx_grid;
  const auto& wire=endpoints[0].wire;
  const auto& peer=wire.peers[api::ID-1];
  const auto* records=reinterpret_cast<const tc_wire_record*>(wire.in_records[1]);
  const uint64_t capacity=wire.in_capacity[1];
  if (!rank) {
    work.count=0;
#if TC_CB_TERM_ARRIVAL
    rx_close_only=0;
#endif
    if (!atomicAdd(&rx_error,0u) && !atomicAdd(&rx_wait,0u) && atomicCAS(&rx_lease,0u,1u)==0) {
      __threadfence();
      work.first=state.taken;
      const uint64_t available=bridge::load_volatile(wire.in_head[1])-work.first;
      if (available>capacity) atomicExch(&rx_error,29u);
      else {
        work.count=uint32_t(min(uint64_t(GridReceive::MAX_FRAMES),available));
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
        // No API entry is removed or retried until readiness has advanced.
        // The owner still services the independent repair ring each turn.
        if (arrival::head_disposition() == arrival::HeadDisposition::retained) work.count=0;
#endif
        work.limit=work.count;
        if (work.count) {
          work.started=measure_rx_start(available,GridReceive::MAX_FRAMES);
#if TC_CB_TERM_MIXED_GRID_PREFIX
          if(mixed_prefix_mode && arrival::mixed(arrival::cursor.k)){
            sampled_head=work.first+available;sampled_position=arrival::cursor.position;
            prefix_metrics[12]=max(uint64_t(prefix_metrics[12]),available);
          }
#endif
          work.backlog=available>work.count;
        }
      }
#if TC_CB_TERM_ARRIVAL
      // Stage B: an empty lease still closes the open range when the pipeline can propose it.
      if (!work.count && !atomicAdd(&rx_error,0u) && arrival::enabled && arrival_close_ready_worm()) {
        rx_close_only=1;
        work.limit=0;
        work.started=now_ns();
        work.backlog=false;
      } else
#endif
      if (!work.count) atomicExch(&rx_lease,0u);
    }
  }
  g.sync();
#if TC_CB_TERM_ARRIVAL
  if (!work.count && !rx_close_only) return;
#else
  if (!work.count) return;
#endif

  for (uint32_t i=first_job; i<work.count; i+=warp_count) {
    const auto* slot=records+((work.first+i)&(capacity-1));
    const auto header=__ldcg(reinterpret_cast<const uint4*>(slot));
    const bool allowed=header.x>transport::FRAME_HEADER+transport::HEADER_BYTES &&
        header.x<=transport::FRAME_HEADER+transport::HEADER_BYTES+transport::FRAGMENT_BYTES &&
        (header.y&0xffff)==1 && api_sender(peer,header.z,header.w);
    auto& frame=frames[threadIdx.x/32];
#if TC_CB_TERM_GRID_HEADER_PLAN
    // The valid raw and compact lengths are disjoint. Raw frames can take the
    // unchanged full-copy path. Confirm the compact tag after the short read.
    if (rx_header_plan && allowed && compact_groups &&
        header.x>=COMPACT_PAYLOAD+body_pack::RETAINED &&
        (header.x-COMPACT_PAYLOAD)%body_pack::RETAINED==0) {
      constexpr uint32_t PREFIX_WORDS=(COMPACT_PAYLOAD+sizeof(uint4)-1u)/sizeof(uint4);
      const uint32_t words=(header.x+sizeof(uint4)-1u)/sizeof(uint4);
      grid_copy_frame_words(*slot,frame,lane,0,PREFIX_WORDS);
      __syncwarp();
      bool compact=false;
      if (!lane)
        compact=auth::equal(frame.bytes+transport::FRAME_HEADER+transport::HEADER_BYTES,
                            COMPACT_TAG,sizeof(COMPACT_TAG));
      compact=__shfl_sync(0xffffffffu,uint32_t(compact),0);
      if (!compact) {
        grid_copy_frame_words(*slot,frame,lane,PREFIX_WORDS,words);
        __syncwarp();
      }
      if (!lane) work.jobs[i]=plan_batch<true,true>(frame,header.x);
#if TC_CB_TERM_MIXED_GRID_PREFIX
      if(!lane && mixed_prefix_mode==2)consider_mixed_single(frame,header.x,i,work.jobs[i]);
#endif
      __syncwarp();
      // A fresh compact plan only depends on the header and the presence map.
      // An exact repeat still compares every retained payload byte as before.
      if (work.jobs[i].repeated) {
        if (compact) {
          grid_copy_frame_words(*slot,frame,lane,PREFIX_WORDS,words);
          __syncwarp();
        }
        if (!matches_stored_batch(work.jobs[i],frame,lane) && !lane) work.jobs[i].count=0;
        __syncwarp();
      }
#if TC_CB_TERM_ARRIVAL
      // No request planned: what is it (junk::classify reads the whole frame)?
      if (!work.jobs[i].count) {
        if (compact) {
          grid_copy_frame_words(*slot,frame,lane,PREFIX_WORDS,words);
          __syncwarp();
        }
        if (!lane) junk::drop[i]=junk::classify(frame,header,true);
      } else if (!lane) junk::drop[i]=tc_junk::KEEP;
      __syncwarp();
#endif
      continue;
    }
#endif
    {
      auto* to=reinterpret_cast<uint4*>(frame.bytes);
      const auto* from=reinterpret_cast<const uint4*>(slot->bytes);
      if (allowed)
        for (uint32_t word=lane; word<(header.x+15)/16; word+=32) to[word]=__ldcg(from+word);
#if TC_CB_TERM_ARRIVAL
      // A record the grid does not plan: its record header, source and tag (its first 64 bytes) say whose it is.
      else if (header.x>=tc_junk::PAYLOAD && header.x<=TC_WIRE_FRAME_MAX)
        for (uint32_t word=lane; word<4; word+=32) to[word]=__ldcg(from+word);
#endif
    }
    __syncwarp();
    if (!lane) work.jobs[i]=allowed ? plan_batch<true,true>(frame,header.x) : BatchPlan{};
#if TC_CB_TERM_MIXED_GRID_PREFIX
    if(!lane && allowed && mixed_prefix_mode==2)consider_mixed_single(frame,header.x,i,work.jobs[i]);
#endif
    __syncwarp();
    if (work.jobs[i].repeated && !matches_stored_batch(work.jobs[i],frame,lane) && !lane)
      work.jobs[i].count=0;
    __syncwarp();
#if TC_CB_TERM_ARRIVAL
    if (!lane) junk::drop[i]=work.jobs[i].count ? uint8_t(tc_junk::KEEP) : junk::classify(frame,header,allowed);
    __syncwarp();
#endif
  }
  g.sync();

  // Adjacency suffices to prove that an increasing prefix has no write
  // overlap. The first exception stays on the ring for the scalar owner.
  for (uint32_t i=rank; i<work.count; i+=size) {
    const auto batch=work.jobs[i];
#if TC_CB_TERM_ARRIVAL_MIXED
    // The correctness-first mixed profile lets the existing scalar holder of
    // rx_lease place one entire datagram. Its packet order and ownership are unchanged.
    if (arrival::mixed(arrival::cursor.k)
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_API_GRID_RX
        && (!rx_mixed_grid || arrival::cursor.k >= state.count)
#endif
    ) { atomicMin(&work.limit,0u); continue; }
#endif
#if TC_CB_TERM_ARRIVAL
    // Junk the grid drops (junk::drop) does not end the lease: it is consumed in place, with no position.
    if (tc_junk::ends_lease(batch.count,junk::drop[i])) atomicMin(&work.limit,i);
    else if (arrival::enabled) continue;  // positions are assigned below; datagrams cannot overlap
#else
    if (!batch.count) atomicMin(&work.limit,i);
#endif
    else if (!fixed_layout[batch.range] && !mixed_group_appends(batch,i ? &work.jobs[i-1] : nullptr))
      atomicMin(&work.limit,i);
    else if (i) {
      const auto previous=work.jobs[i-1];
      if (batch.range<previous.range ||
          (batch.range==previous.range && batch.first<previous.first+previous.count))
        atomicMin(&work.limit,i);
    }
  }
  g.sync();
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) {
    if (rank<32) place_lease(work,lane);
    g.sync();
    for (uint32_t i=first_job; i<work.limit; i+=warp_count) {
      const auto job=work.jobs[i];
      const auto& placed=rx_arrival[i];
      const auto* slot=records+((work.first+i)&(capacity-1));
#if TC_OPEN_CLIENTS
      const auto sent_by=__ldcg(reinterpret_cast<const uint4*>(slot));
#endif
      for (uint32_t s=0; s<placed.segments; ++s) {
        const auto& seg=placed.seg[s];
#if TC_OPEN_CLIENTS
        open_clients::note_lanes(seg.k,seg.index,seg.count,open_clients::client(sent_by.z,sent_by.w),lane);
#endif
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_API_GRID_RX
#if TC_CB_TERM_MIXED_GRID_PREFIX
        if(mixed_prefix_mode==2 && rx_mixed_range!=RING_NONE(MAX_RANGES)){
          const auto d=prefix_jobs[i];const unsigned head=batch::BODY_HEAD+8*arrival::caps[seg.k],first=d.offset[s];
          auto* body=ingress+state.offsets[seg.k];
          const unsigned stride=d.single_bytes?4+d.single_bytes:STRIDE;
          for(unsigned j=lane;j<seg.count;j+=32)auth::write32(body+head-4*(seg.index+j+1),first+j*stride);
          if(d.single_bytes){
            auto* dst=body+head+first;const auto* src=slot->bytes+transport::FRAME_HEADER+transport::HEADER_BYTES+api::HEADER;
            if(!lane)auth::write32(dst,d.single_bytes);
            for(unsigned j=lane;j<d.single_bytes;j+=32)dst[4+j]=src[j];
          }else{
            copy_grid_request({seg.k,seg.index,seg.count,head+first,false,job.compact},
                 slot->bytes+seg.from*(job.compact?body_pack::RETAINED:TRADE_BYTES),lane);
          }
          continue;
        }
#endif
        if (seg.k == rx_mixed_range) {
          const uint32_t first = rx_mixed_payload + (seg.index - rx_arrival_start.index) * STRIDE;
          const uint32_t head = batch::BODY_HEAD + 8 * arrival::caps[seg.k];
          auto* body = ingress + state.offsets[seg.k];
          for (uint32_t j = lane; j < seg.count; j += 32)
            auth::write32(body + head - 4 * (seg.index + j + 1), first + j * STRIDE);
          copy_grid_request({seg.k, seg.index, seg.count, head + first, false, job.compact}, slot->bytes, lane);
          continue;
        }
#endif
        const BatchPlan part{seg.k,seg.index,seg.count,batch::BODY_HEAD+8*state.counts[seg.k]+seg.index*STRIDE,false,job.compact};
        // copy_grid_request reads request j at frame + payload + j·row; start at the segment's first row.
        copy_grid_request(part,slot->bytes+seg.from*(job.compact ? body_pack::RETAINED : TRADE_BYTES),lane);
      }
      __threadfence();
    }
    g.sync();
    uint32_t placed_orders=0;
    for (uint32_t i=rank; i<work.limit; i+=size) {
      junk::consume(i);  // a dropped job: counted, nothing placed (segments 0)
      for (uint32_t s=0; s<rx_arrival[i].segments; ++s) {
        atomicAdd(&arrived[rx_arrival[i].seg[s].k],rx_arrival[i].seg[s].count);
        placed_orders+=rx_arrival[i].seg[s].count;
      }
    }
    const uint32_t placed_sum=__reduce_add_sync(0xffffffffu,placed_orders);
    if (!lane && placed_sum) atomicAdd(reinterpret_cast<unsigned long long*>(&accepted),placed_sum);
    g.sync();
    if (arrival::close_mode) {
      if (!rank) {
        ++arrival::close_turns;
#if TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_API_GRID_RX
        // Admitted: a datagram placed (dropped junk is not an admission and moves no idle clock).
        if (work.limit>junk::lease_dropped && rx_mixed_range!=RING_NONE(MAX_RANGES)) arrival::mixed_last_admitted = now_ns();
#endif
        if (arrival_close_ready_worm()) arrival_close_now();
      }
      g.sync();
    }
    if (!rank) {
      // Every position below the cursor is copied: each touched range's prefix is its arrival count.
      const uint32_t limit = range_ring::limit(state.count);
      for (uint32_t k=rx_arrival_first; k<limit && k<=arrival::cursor.k; ++k) {
        prefix[k]=arrived[k];
        // A range closed early is complete at its closed width (its layout follows after the lease).
        if (timing && !ingress_ready_at[k] && arrived[k]==arrival::widths[k]) ingress_ready_at[k]=now_ns();
        publish_arrivals(k);
      }
#if TC_CB_TERM_MIXED_GRID_PREFIX
      if(mixed_prefix_mode && work.count && rx_mixed_range!=RING_NONE(MAX_RANGES)){
        const uint64_t finish=now_ns();
        if(!work.limit){wait_began=finish;
          ++prefix_metrics[work.jobs[0].count?5:6];
          prefix_metrics[7]=max(uint64_t(prefix_metrics[7]),sampled_head-work.first);}
        sample_prefix(work.started,finish,work.first,sampled_head,work.first+work.limit,
                      sampled_position,arrival::cursor.position,work.limit?0:1);
      }
#endif
      if (!work.limit && !rx_close_only) atomicExch(&rx_wait,1u);
      if (junk::lease_dropped) ++junk::leases;
      rx_fast_frames+=work.limit;
      received_packets+=work.limit;
      state.taken+=work.limit;
      __threadfence_system();
      bridge::store_volatile(wire.in_tail[1],state.taken);
      atomicExch(&rx_published_taken,state.taken);
      measure_rx_finish(work.started,work.backlog);
      atomicExch(&rx_lease,0u);
    }
    return;
  }
#endif
#if TC_CB_TERM_GRID_RETAINED_STAGE
  uint32_t staged_rows=0;
#endif
  for (uint32_t i=first_job; i<work.limit; i+=warp_count) {
    const auto batch=work.jobs[i];
    if (!batch.repeated) {
      const auto* slot=records+((work.first+i)&(capacity-1));
#if TC_CB_TERM_GRID_RETAINED_STAGE
      if (rx_retained_stage && batch.compact && body_pack::ingress_tiles && fixed_layout[batch.range]) {
        copy_compact_staged(batch,slot->bytes,lane,reinterpret_cast<uint16_t*>(frames[threadIdx.x/32].bytes));
        staged_rows+=batch.count;
      } else
#endif
      copy_grid_request(batch,slot->bytes,lane);
#if TC_OPEN_CLIENTS
      const auto sent_by=__ldcg(reinterpret_cast<const uint4*>(slot));
      open_clients::note_lanes(batch.range,batch.first,batch.count,open_clients::client(sent_by.z,sent_by.w),lane);
#endif
      if (!fixed_layout[batch.range]) {
        auto* offsets=ingress+state.offsets[batch.range]+batch::BODY_HEAD;
        for (uint32_t order=lane; order<batch.count; order+=32) {
          const uint32_t index=batch.first+order;
          auth::write32(offsets+4*index,batch.offset+order*STRIDE);
          auth::write32(offsets+4*(state.counts[batch.range]+index),index);
        }
      }
      __threadfence();
    }
  }
  g.sync();

#if TC_CB_TERM_GRID_RETAINED_STAGE
  if (!lane && staged_rows) atomicAdd(&rx_retained_stage_rows,static_cast<unsigned long long>(staged_rows));
#endif
  uint32_t new_orders=0, repeated_orders=0, repeated_frames=0;
  for (uint32_t i=rank; i<work.limit; i+=size) {
    const auto batch=work.jobs[i];
    if (batch.repeated) {
      repeated_orders+=batch.count;
      ++repeated_frames;
      continue;
    }
    new_orders+=batch.count;
    for (uint32_t order=batch.first; order<batch.first+batch.count; ++order)
      atomicOr(&present[batch.range][order/32],1u<<(order%32));
    atomicAdd(&arrived[batch.range],batch.count);
  }
  const uint32_t new_sum=__reduce_add_sync(0xffffffffu,new_orders);
  const uint32_t repeated_sum=__reduce_add_sync(0xffffffffu,repeated_orders);
  const uint32_t frames_sum=__reduce_add_sync(0xffffffffu,repeated_frames);
  if (!lane) {
    if (new_sum) atomicAdd(reinterpret_cast<unsigned long long*>(&accepted),new_sum);
    if (repeated_sum) atomicAdd(reinterpret_cast<unsigned long long*>(&duplicate),repeated_sum);
    if (frames_sum) atomicAdd(reinterpret_cast<unsigned long long*>(&rx_duplicate_frames),frames_sum);
  }
  g.sync();

#if TC_CB_TERM_GRID_WORD_PREFIX
  // One warp per touched range finds the first missing request using the
  // bitmap words published by the copy phase. Complete ranges need no scan.
  for (uint32_t i=first_job; i<work.limit; i+=warp_count) {
    const uint32_t k=work.jobs[i].range, n=state.counts[k];
    if (i && k==work.jobs[i-1].range) continue;
    uint32_t next=n;
    const bool complete=arrived[k]==n;
    if (!complete) {
      const uint32_t start=prefix[k], first_word=start/32;
      for (uint32_t word=first_word+lane; word<(n+31)/32; word+=32) {
        const uint32_t keep=word==first_word ? 0xffffffffu<<(start%32) : 0xffffffffu;
        const uint32_t missing=~present[k][word]&keep;
        if (missing) { next=min(n,word*32+uint32_t(__ffs(missing)-1)); break; }
      }
      next=__reduce_min_sync(0xffffffffu,next);
    }
    if (!lane) {
      prefix[k]=next;
      if (timing && !ingress_ready_at[k] && complete) ingress_ready_at[k]=now_ns();
      publish_arrivals(k);
    }
  }
#else
  for (uint32_t i=rank; i<work.limit; i+=size) {
    const uint32_t k=work.jobs[i].range, n=state.counts[k];
    if (i && k==work.jobs[i-1].range) continue;
    auto& next=prefix[k];
    while (next<n && ((present[k][next/32] >> (next%32)) & 1u)) ++next;
    if (timing && !ingress_ready_at[k] && arrived[k]==n) ingress_ready_at[k]=now_ns();
    publish_arrivals(k);
  }
#endif
  g.sync();
  if (!rank) {
    if (gap_retry_ns && work.limit) {
      const auto& last = work.jobs[work.limit - 1];
      publish_gap_witness(last.range, last.first + last.count);
      ++gap_witness_turns;
    }
    if (!work.limit) atomicExch(&rx_wait,1u);
    rx_fast_frames+=work.limit;
    received_packets+=work.limit;
    state.taken+=work.limit;
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1],state.taken);
    atomicExch(&rx_published_taken,state.taken);
    measure_rx_finish(work.started,work.backlog);
    atomicExch(&rx_lease,0u);
  }
}
