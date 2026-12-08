// Opt-in inside api_source. The grid checks sender and network ownership before classifying jobs.
struct PrefixDescriptor {
  uint32_t single_bytes, kind, offset[2];
};
__device__ PrefixDescriptor prefix_jobs[GridReceive::MAX_FRAMES];

extern "C" __global__ void tc_term_mixed_grid_prefix_mode(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 2 && rx_mixed_grid && separate_repair_rx && !state.taken && !live.published)
    mixed_prefix_mode = mode;
  *out = mixed_prefix_mode;
}
extern "C" __global__ void tc_term_mixed_grid_prefix_stats(uint64_t* out) {
  const unsigned i = threadIdx.x;
  if (!blockIdx.x && i < 14) out[i] = prefix_metrics[i];
}

__device__ __noinline__ void consider_mixed_single(const transport::Frame& frame, uint32_t length,
                                                   unsigned i, BatchPlan& job) {
  auto& descriptor = prefix_jobs[i];
  descriptor.single_bytes = 0;
  if (job.count || !arrival::mixed(arrival::cursor.k)) return;
  transport::Fragment fragment{};
  if (!transport::decode(frame, length, api::ID, 1, fragment) || fragment.index ||
      fragment.total != fragment.length || fragment.length < api::HEADER) return;
  const uint8_t tag[16] = "TC/api-order/v1";
  const unsigned bytes = fragment.length - api::HEADER;
  if (!auth::equal(fragment.payload, tag, 16) || auth::read32(fragment.payload + 28) != bytes ||
      bytes < auth::HEADER_BYTES || bytes > auth::MAX_REQUEST_BYTES) return;
  // A kind-7 request is never placed here: an authorized import stays at the ring's head for the scalar owner, which
  // places it and ends its range with it (core_b_external_api_receive.cuh imports, assemble_arrival); any other the grid
  // drops itself (junk::classify, the same refusal). Nor a worm row (TC_WORM_GUARD): a section is the scalar owner's
  // (assemble_worm places it with its WORM_PLACE rows, as the operator's), a client's WORM_PLACE is refused (junk).
  bool import = false, worm_row = false;
#if TC_SETTLEMENT
  import = ::tc::settle::is_import(fragment.payload + api::HEADER, bytes);
#endif
#if TC_WORM_GUARD
  worm_row = worm::is_worm(fragment.payload + api::HEADER, bytes);
#endif
  if (!tc_junk::grid_takes_single(import, worm_row)) return;
  descriptor.single_bytes = bytes;
  descriptor.kind = auth::read32(fragment.payload + api::HEADER + 64);
  job = BatchPlan{0, 0, 1, 0, false, false};
}

TC_FN unsigned inclusive_count(unsigned value, unsigned lane) {
  for (unsigned offset = 1; offset < 32; offset *= 2) {
    const unsigned before = __shfl_up_sync(0xffffffffu, value, offset);
    if (lane >= offset) value += before;
  }
  return value;
}
TC_FN unsigned byte_room(unsigned k, unsigned used) {
  const uint64_t header = batch::BODY_HEAD + 8ull * arrival::caps[k] + used;
  return header < arrival::byte_caps[k] ? uint32_t(arrival::byte_caps[k] - header) : 0;
}

// The cut and both byte capacities are immutable for this lease. Reduce the largest admissible
// whole-datagram prefix. The first exception stays at the ring head for the existing scalar owner.
// Junk the grid drops (junk::drop) is admissible with no rows and no bytes: it takes no position.
__device__ __noinline__ void place_mixed_window(GridReceive& work, unsigned lane, tc_arrival::Cursor start) {
  const unsigned k = start.k, next_range = k + 1;
  // The open range's source slot must be its own (both range-ring and circular source-arena modes).
  if (!__shfl_sync(0xffffffffu, lane ? 0u : uint32_t(source_room(k)), 0)) {
    if (!lane) work.limit = 0;
    return;
  }
  const unsigned first_capacity = arrival::widths[k] - start.index;
  const unsigned used = arrival::payload_bytes[k], first_room = byte_room(k, used);
  unsigned next_ok = 0;
  if (!lane) {
    const unsigned anchors = arrival::known_anchors();
    next_ok = anchors && next_range < anchors - 1 + arrival::OPEN && next_range < state.count && source_room(next_range) &&
              arrival::mixed(next_range) && !arrival::payload_bytes[next_range] && !arrived[next_range] &&
              !atomicAdd(&arrival::made[next_range], 0u);
  }
  const bool next = __shfl_sync(0xffffffffu, next_ok, 0) != 0;
  const unsigned next_capacity = next ? arrival::widths[next_range] : 0;
  const unsigned next_room = next ? byte_room(next_range, 0) : 0;
  unsigned rows = 0, first_bytes = 0, next_bytes = 0, frames = 0, single = 0, split = 0, dropped = 0;
  for (unsigned begin = 0; begin < work.limit; begin += 32) {
    const unsigned i = begin + lane, active = min(32u, work.limit - begin);
    const bool drop = lane < active && junk::dropped_job(i);
    const unsigned count = lane < active ? tc_arrival::lease_requests(work.jobs[i].count, drop) : 0;
    const unsigned single_bytes = lane < active && !drop ? prefix_jobs[i].single_bytes : 0;
    const unsigned stride = single_bytes ? 4 + single_bytes : STRIDE;
    const unsigned end = rows + inclusive_count(count, lane), prior = end - count;
    const unsigned first_rows = prior < first_capacity ? min(count, first_capacity - prior) : 0;
    const unsigned next_rows = count - first_rows;
    const unsigned first_end = first_bytes + inclusive_count(first_rows * stride, lane);
    const unsigned next_end = next_bytes + inclusive_count(next_rows * stride, lane);
    bool allowed = lane < active && (count || drop) && end <= uint64_t(first_capacity) + next_capacity &&
                   first_end <= first_room && next_end <= next_room;
    if (allowed && single_bytes && fixed_layout[first_rows ? k : next_range])
      allowed = prefix_jobs[i].kind == auth::TRADE;

    const unsigned bad = __ballot_sync(0xffffffffu, lane < active && !allowed);
    const unsigned take = bad ? unsigned(__ffs(bad) - 1) : active;
    if (lane < take) {
      auto& plan = rx_arrival[i];
      auto& descriptor = prefix_jobs[i];
      plan.segments = 0;
      if (first_rows) {
        descriptor.offset[plan.segments] = used + first_end - first_rows * stride;
        plan.seg[plan.segments++] = {k, start.index + prior, first_rows, 0};
      }
      if (next_rows) {
        descriptor.offset[plan.segments] = next_end - next_rows * stride;
        plan.seg[plan.segments++] = {next_range, prior + first_rows - first_capacity, next_rows, first_rows};
      }
    }
    single += __popc(__ballot_sync(0xffffffffu, lane < take && single_bytes));
    dropped += __popc(__ballot_sync(0xffffffffu, lane < take && drop));
    split += __popc(__ballot_sync(0xffffffffu, lane < take && first_rows && next_rows));
    const unsigned last = take ? take - 1 : 0;
    const unsigned tail_rows = __shfl_sync(0xffffffffu, end, last);
    const unsigned tail_first = __shfl_sync(0xffffffffu, first_end, last);
    const unsigned tail_next = __shfl_sync(0xffffffffu, next_end, last);
    if (take) {
      rows = tail_rows;
      first_bytes = tail_first;
      next_bytes = tail_next;
    }
    frames += take;
    if (take < active) break;
  }
  __syncwarp();
  if (lane) return;
  if (frames && ((first_bytes && !source_claim(k)) || (next_bytes && !source_claim(next_range)))) {
    frames = 0; rows = 0; dropped = 0; first_bytes = 0; next_bytes = 0;
  }
  work.limit = frames;
  junk::lease_dropped = dropped;
  rx_arrival_first = k;
  rx_arrival_start = start;
  rx_arrival_placed = rows;
  rx_mixed_range = k;
  rx_mixed_payload = used;
  if (!frames) return;
  tc_arrival::advance(arrival::cursor, arrival::widths, state.count, rows);
  arrival::payload_bytes[k] = used + first_bytes;
  if (next_bytes) arrival::payload_bytes[next_range] = next_bytes;
  arrival::admitted += frames - dropped;
  arrival::admitted_requests += rows;
  ++rx_parallel_leases;
  ++prefix_metrics[0];
  prefix_metrics[1] += frames - dropped;
  prefix_metrics[2] += single;
  prefix_metrics[3] += split;
  prefix_metrics[4] += next_bytes != 0;
}
