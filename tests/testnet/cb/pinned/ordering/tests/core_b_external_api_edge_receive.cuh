// The input lease owns all cursor and frame transitions. A datagram commits
// as a unit, including its standalone refusal notifications and RX tail.
static_assert(COMPACT_MAX <= 32 && BATCH_MAX <= 32);
constexpr uint32_t EDGE_MAX_ROWS = COMPACT_MAX > BATCH_MAX ? COMPACT_MAX : BATCH_MAX;
// Prepared evidence lives from grid release to owner retirement. The exact
// whole-frame generation and every native signed byte are matched again.
struct EdgePreparedFrame {
  uint32_t count;
#if TC_CB_EDGE_DIRECT_DENIAL
  uint64_t cookie;
#endif
#if TC_CB_EDGE_GRID_PREFIX
  bool all_keep;
#endif
  EdgeSignature checked[EDGE_MAX_ROWS];
  uint8_t bytes[EDGE_MAX_ROWS][TRADE_BYTES];
};
__device__ EdgePreparedFrame edge_prepared[edge::WAVE_FRAMES];
// Only the RX owner accesses compact scratch while it holds the input lease.
__device__ uint8_t edge_decoded[EDGE_MAX_ROWS][TRADE_BYTES];
struct EdgeFrame {
  const uint8_t* message;
  uint32_t count, bytes;
  uint64_t cookie;
  bool scalar, compact;

  TC_FN const uint8_t* row(uint32_t i, uint8_t (&native)[TRADE_BYTES]) const {
    if (scalar) return message + api::HEADER;
    if (!compact) return message + BATCH_HEADER + i * TRADE_BYTES;
    const auto* packed = message + COMPACT_HEADER + i * body_pack::RETAINED;
    if (!(reinterpret_cast<uintptr_t>(native) & 1)) {
      auto* dst = reinterpret_cast<uint16_t*>(native);
      for (uint32_t word = 0; word < TRADE_BYTES / 2; ++word) dst[word] = compact_word(packed, word);
    } else {
      for (uint32_t word = 0; word < TRADE_BYTES / 2; ++word) {
        const uint16_t value = compact_word(packed, word);
        native[2 * word] = value;
        native[2 * word + 1] = value >> 8;
      }
    }
    return native;
  }
};

TC_FN bool plan_edge_frame(const transport::Fragment& frame, EdgeFrame& plan) {
  const uint8_t order[16] = "TC/api-order/v1", batch_tag[16] = "TC/api-batch/v1";
  const auto* message = frame.payload;
  const uint64_t cookie = uint64_t(auth::read32(message + 16)) |
                          (uint64_t(auth::read32(message + 24)) << 32);
  if (auth::equal(message, order, sizeof(order))) {
    if (frame.length < api::HEADER || auth::read32(message + 28) != frame.length - api::HEADER) return false;
    const uint32_t bytes = frame.length - api::HEADER;
    if (bytes < auth::HEADER_BYTES || bytes > auth::MAX_REQUEST_BYTES) return false;
    plan = {message, 1, bytes, cookie, true, false};
    return true;
  }
  const bool compact = compact_groups && auth::equal(message, COMPACT_TAG, sizeof(COMPACT_TAG));
  if (!compact && !auth::equal(message, batch_tag, sizeof(batch_tag))) return false;
  const uint32_t count = auth::read32(message + 20) >> 16;
  if (compact ? !compact_extent(message, frame.length, count) :
      (!count || count > BATCH_MAX || frame.length != BATCH_HEADER + count * TRADE_BYTES)) return false;
  for (uint32_t i = 0; !compact && i < count; ++i)
    if (auth::read32(message + BATCH_HEADER + i * TRADE_BYTES + 64) != auth::TRADE) return false;
  plan = {message, count, TRADE_BYTES, cookie, false, compact};
  return true;
}

TC_FN void edge_publish_offered(uint64_t offered, const tc_arrival::Cursor& cursor) {
  edge::Counter(edge::offered).store(offered, cuda::memory_order_release);
  if (offered != edge::offered_end()) return;

  const uint32_t ranges = cursor.k + uint32_t(cursor.index != 0);
  edge::Counter(edge::final_end).store(cursor.position, cuda::memory_order_relaxed);
  if (ranges) {
    atomicMin(&live.count, ranges);
    edge::Counter(edge::final_ranges).store(ranges, cuda::memory_order_release);
  }
}

template<bool GridGrant = false>
TC_FN bool assemble_edge_arrival(const transport::Fragment& frame) {
  EdgeFrame input{};
  if (!plan_edge_frame(frame, input)) return false;
#if TC_MARKET_TRANSFER
  if (input.scalar && auth::transfer_request(input.message + api::HEADER, input.bytes)) {
    if (arrival::placement_closed()) { ++arrival::refused_closed; ++arrival::refused_requests; return true; }
    const auto k = arrival::cursor.k;
    if (k >= state.count || !arrival::mixed(k)) { ++arrival::refused_layout; ++arrival::refused_requests; return true; }
#if TC_SETTLEMENT
    if (imports::pending()) { imports::wait_for_end(frame, 1); return true; }
#endif
  }
#endif
  if constexpr (GridGrant) {
    if (!input.scalar || input.count != 1 || input.bytes == TRADE_BYTES) return false;
  }
  const auto request_at = [&](uint32_t i) {
    if constexpr (GridGrant) return input.message + api::HEADER;
    else return input.row(i, edge_decoded[i]);
  };
  const auto previous = edge::Counter(edge::offered).load(cuda::memory_order_relaxed);
  const auto stop = edge::offered_end();
  if (previous >= stop) return true;
  if (input.count > stop - previous) return false;

  const bool has_cookie = input.cookie && input.cookie <= UINT64_MAX - (input.count - 1);
  const auto first_position = arrival::cursor.position;
  auto possible_grants = edge::potential_grants;
  EdgeSignature checked[EDGE_MAX_ROWS];
  uint32_t denied = 0;
  for (uint32_t i = 0; i < input.count; ++i) {
    const auto* request = request_at(i);
    checked[i] = {};
    if (input.bytes == TRADE_BYTES && state.taken >= edge::wave_first &&
        state.taken - edge::wave_first < edge::wave_count) {
      const auto& prepared = edge_prepared[state.taken - edge::wave_first];
      if (prepared.count == input.count && auth::equal(prepared.bytes[i], request, TRADE_BYTES))
        checked[i] = prepared.checked[i];
    }
    if (has_cookie && definite_edge_bad_signature(checked[i], first_position + i + 1, possible_grants))
      denied |= 1u << i;
    else if (possible_grants != UINT64_MAX && edge_grant_candidate(request, input.bytes))
      ++possible_grants;
  }
  const uint32_t rejects = __popc(denied), kept = input.count - rejects;
  if (!edge::room(rejects)) {
    edge::blocked = true;
    edge::Counter(edge::held).fetch_add(1, cuda::memory_order_relaxed);
    return true;
  }

  auto cursor = arrival::cursor;
  tc_arrival::Segment segments[tc_arrival::MAX_SEGMENTS];
  uint32_t n = 0;
  if (kept && tc_arrival::place(cursor, arrival::widths, nullptr, state.count, range_ring::limit(state.count),
                              kept, kept > 1, segments, n) != tc_arrival::ADMITTED) {
    live.error = 126;
    return true;
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (!source_room(segments[i].k)) {
      edge::blocked = true;
      edge::Counter(edge::held).fetch_add(1, cuda::memory_order_relaxed);
      return true;
    }
  }
  for (uint32_t i = 0; i < n; ++i) {
    const auto& seg = segments[i];
    if (!arrival::mixed(seg.k)) {
      if (input.scalar && arrival_fits(seg.k, seg.index, input.bytes)) continue;
      live.error = 125;
      return true;
    }
    if (uint64_t(batch::BODY_HEAD) + 8ull * arrival::caps[seg.k] + arrival::payload_bytes[seg.k] +
        uint64_t(seg.count) * (4ull + input.bytes) <= arrival::byte_caps[seg.k]) continue;
    if (!retain_overflow(seg.k, kept, input.bytes)) live.error = 125;
    return true;
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (!source_claim(segments[i].k)) {
      edge::blocked = true;
      edge::Counter(edge::held).fetch_add(1, cuda::memory_order_relaxed);
      return true;
    }
  }

  arrival::cursor = cursor;
  edge::potential_grants = possible_grants;
  uint32_t row = 0;
  uint64_t position = first_position;
  for (uint32_t s = 0; s < n; ++s)
    for (uint32_t j = 0; j < segments[s].count; ++j) {
      while (denied & (1u << row)) ++row;
      const auto* request = request_at(row);
      if (checked[row].key) publish_edge_signature(checked[row], segments[s].k, position);
      arrival_store(segments[s].k, segments[s].index + j, request, input.bytes);
      ++position;
      ++row;
    }
  if (kept) {
    ++arrival::admitted;
    arrival::admitted_requests += kept;
  }
  for (uint32_t i = 0; i < input.count; ++i)
    if (denied & (1u << i)) edge::push(input.cookie + i, request_at(i), input.bytes);
  edge::Counter(edge::rejected).fetch_add(rejects, cuda::memory_order_relaxed);
  edge_publish_offered(previous + input.count, cursor);
  return true;
}

#if TC_CB_EDGE_DIRECT_DENIAL
static_assert(TC_CB_EDGE_GRID_PREFIX && TC_CB_EDGE_STRIPED_CRYPTO,
              "direct denial requires immutable striped prepared frames");

TC_FN bool edge_prepared_all_keep(uint64_t position) {
  return edge_prepared[position - edge::wave_first].all_keep;
}

// Sole grid RX lease owner, and only after the whole warp voted on strict
// native TRADE bytes. Preflight leaves the frame untouched on all misses.
TC_FN bool commit_edge_prepared_denial(const EdgePreparedFrame& frame, uint32_t denied) {
  const uint32_t rejects = __popc(denied);
  const uint32_t kept = frame.count - rejects;
  const auto previous = edge::Counter(edge::offered).load(cuda::memory_order_relaxed);
  const auto stop = edge::offered_end();
  if (!rejects || previous >= stop || frame.count > stop - previous ||
      !edge::room(rejects)) return false;

  const auto start = arrival::cursor;
  const auto k = start.k;
  if (kept && (!arrival_arena_ready || k >= state.count || !arrival::mixed(k) ||
               !source_room(k) ||
               start.index != arrived[k] || arrival::made[k] ||
               kept > arrival::widths[k] - start.index ||
               uint64_t(batch::BODY_HEAD) + 8ull * arrival::caps[k] + arrival::payload_bytes[k] +
                   uint64_t(kept) * (4 + TRADE_BYTES) > arrival::byte_caps[k] ||
               !source_claim(k))) return false;

  auto cursor = start;
  if (kept) {
    tc_arrival::advance(cursor, arrival::widths, state.count, kept);
    arrival::cursor = cursor;
  }
  const auto first_refusal = edge::Counter(edge::head).load(cuda::memory_order_relaxed);
  uint32_t accepted_rows = 0, refused_rows = 0;
  for (uint32_t i = 0; i < frame.count; ++i) {
    const auto* bytes = frame.bytes[i];
    if (denied & (1u << i)) {
      edge::write_refusal(first_refusal + refused_rows++, frame.cookie + i, bytes, TRADE_BYTES);
    } else {
      publish_edge_signature(frame.checked[i], k, start.position + accepted_rows);
      arrival_store(k, start.index + accepted_rows++, bytes, TRADE_BYTES);
    }
  }
  if (kept) {
    ++arrival::admitted;
    arrival::admitted_requests += kept;
    arrival::mixed_last_admitted = now_ns();
  }
  edge::Counter(edge::head).store(first_refusal + rejects, cuda::memory_order_release);
  edge::Counter(edge::rejected).fetch_add(rejects, cuda::memory_order_relaxed);
  edge_publish_offered(previous + frame.count, cursor);
  return true;
}
#endif
