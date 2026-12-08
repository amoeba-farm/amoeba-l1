// Included inside api_source (core_b_external_api_source.cuh) right after put_result, only with
// TC_OPEN_CLIENTS=1. The committed reply rows leave as before (the
// same formats, rows, shift and order), but each datagram holds one run of consecutive rows whose requests
// came from one client, and goes to that client: its header names the run (`first`, `count`) and the
// refusals before it (`shift`), so a client reads a run as it reads any datagram. A frame of rows from one
// client is one datagram, as with the registered client.
TC_FN void transmit_repair();

// Rows [first, first + count) of range k (records = their committed results), as put_result sends them.
// `only`: just that client's runs (a repair answers its asker); 0: every run, to its client, and a row with
// no recorded client is an error (140: every placed request has one). `refused` gets the refused rows.
TC_FN bool put_replies(uint32_t k, uint32_t first, uint32_t count, const api::Result* records,
                       const uint8_t* body_root, uint32_t shift, uint32_t* refused, uint64_t only) {
  uint32_t seen = 0;
  for (uint32_t r0 = 0; r0 < count;) {
    const uint64_t c = open_clients::of(k, first + r0);
    uint32_t r1 = r0 + 1;
    while (r1 < count && open_clients::of(k, first + r1) == c) ++r1;
    if (!c && !only) { live.error = 140; return false; }
    uint32_t in_run = 0;
    if (c && (!only || c == only)) {
      if (!put_result(k, first + r0, r1 - r0, records + r0, body_root, shift + seen, &in_run, c)) return false;
    } else {
      for (uint32_t i = r0; i < r1; ++i) in_run += refused_row(records[i]);
    }
    seen += in_run;
    r0 = r1;
  }
  if (refused) *refused = seen;
  return true;
}

#if TC_CB_TERM_LIVE_MAILBOX
// Decision 3 with open clients: range k's certificate (TC/api-cert/v1) leaves before its first reply datagram,
// once to every client with rows in the range (result_cert::lead_with_certificate's rule, per client). A client
// whose rows are spread over the range may get it more than once (16 recent clients are remembered); when the
// ring fills, the next turn goes on from the row it stopped at.
__device__ uint32_t cert_range[2] = {UINT32_MAX, UINT32_MAX}, cert_row[2];
template<typename E>
TC_FN bool lead_with_certificates(E& e, transport::Frame& frame, uint32_t k, uint32_t path) {
  if (!result_cert::enabled || result_cert::api_sent[path] > k) return true;
  if (cert_range[path] != k) { cert_range[path] = k; cert_row[path] = 0; }
  uint64_t recent[16] = {};
  uint32_t n = 0;
  for (uint32_t& row = cert_row[path]; row < state.counts[k]; ++row) {
    const uint64_t c = open_clients::of(k, row);
    bool seen = !c;
    for (uint32_t i = 0; i < 16 && !seen; ++i) seen = recent[i] == c;
    if (seen) continue;
    if (!result_cert::put_api_certificate(e, frame, k, path, c)) return false;
    recent[n++ % 16] = c;
  }
  result_cert::api_sent[path] = k + 1;
  ++result_cert::counts[result_cert::CERT_SENT];
  return true;
}
#endif

// transmit_cooperative with open clients: each warp takes one frame of rows (as there) and writes one
// datagram per client run of it. A wave is planned for the worst case, a datagram per row.
template<uint32_t Warps, bool Detached>
__device__ void transmit_split(transport::Frame (&frames)[Warps]) {
  constexpr uint32_t FULL = 0xffffffffu;
  constexpr uint32_t HEAD = transport::FRAME_HEADER + transport::HEADER_BYTES;
  auto& e = Detached ? reply_endpoint : static_cast<TxEndpoint&>(endpoints[0]);
  auto& error = Detached ? reply_error : live.error;
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#if TC_CB_TERM_RANGE_RING
  if (placement_bounded() && !threadIdx.x) transmit_busy(e, frames[0]);  // BUSY replies (core_b_external_api_source.cuh)
  __syncthreads();
#endif
  __shared__ uint32_t range, total, planned, failed;
  __shared__ uint32_t refused_in[Warps], runs_in[Warps];
  const uint32_t budget = response_frame_budget, rows = result_packet_rows();
  const uint32_t row_words = result_record_bytes() / 4, packet_header = result_packet_header();
  for (uint32_t posted = 0; posted < budget;) {
    if (!threadIdx.x) {
      range = outbox->released;
      total = Detached ? standalone_reply_count(range) : next_result_count(range);
      planned = 0;
#if TC_CB_TERM_LIVE_MAILBOX
      // Decision 3: the range's certificate leaves before its first reply datagram, to each of its clients.
      if (total && !next_response && !lead_with_certificates(e, frames[0], range, Detached ? 1 : 0)) total = 0;
#endif
    }
#if TC_CB_ROW_PROOFS
    // Row proofs: the range's batches before its first reply datagram, a part a warp (core_b_external_api_proofs_tx.cuh).
    __syncthreads();
    if (total && !next_response && !send_proof_waves<Warps>(e, frames, range, Detached ? 1 : 0)) {
      if (!threadIdx.x) total = 0;
    }
    __syncthreads();
#endif
    if (!threadIdx.x) {
      if (total) {
        const uint64_t worst = uint64_t(Warps) * rows;
        if (e.produced - e.tail_seen + worst > e.wire.out_capacity)
          e.tail_seen = bridge::load_volatile(e.wire.out_tail);
        const uint64_t pending = e.produced - e.tail_seen;
        const uint64_t room = pending < e.wire.out_capacity ? e.wire.out_capacity - pending : 0;
        if (room < rows) tc_tx_hold(3);  // section 12.11
        const uint32_t wanted = (total - next_response + rows - 1) / rows;
        planned = min(min(Warps, uint32_t(room / rows)), min(wanted, budget - posted));
        // The range's repair slot is its own before any warp writes it (ring: a slot taken from an older range
        // starts clean, once, not once a warp).
        if (planned && repair_records) repair_own(range);
      }
    }
    __syncthreads();
    const uint32_t wave = planned;
    if (!wave) break;
    uint32_t first = 0, count = 0, refused = 0, starts = 0;
    uint64_t c = 0;
    if (warp < wave) {
      first = next_response + warp * rows;
      count = min(rows, total - first);
      const auto* row = outbox->ranges[range % api::OUTBOX_SLOTS].records + first;
      refused = __ballot_sync(FULL, lane < count && refused_row(row[lane]));
      c = lane < count ? open_clients::of(range, first + lane) : 0;
      const uint64_t left = __shfl_up_sync(FULL, c, 1);
      starts = __ballot_sync(FULL, lane < count && (!lane || c != left));
      if (__any_sync(FULL, lane < count && !c) && !lane) atomicCAS(&error, 0u, 140u);
      if (!lane) { refused_in[warp] = __popc(refused); runs_in[warp] = __popc(starts); }
    }
    __syncthreads();
    if (!threadIdx.x) failed = error;
    __syncthreads();
    if (failed) return;
    if (warp < wave) {
      auto& frame = frames[warp];
      uint32_t shift = reply_refused, base = 0;
      for (uint32_t w = 0; w < warp; ++w) { shift += refused_in[w]; base += runs_in[w]; }
      const auto& result = outbox->ranges[range % api::OUTBOX_SLOTS];
      const auto* row = result.records + first;
      auto* cache = repair_records ? reinterpret_cast<uint8_t*>(repair_records + repair_records_at(range) + first) : nullptr;
      if (cache && !lane) repair_shift[repair_row(range)][first / rows] = shift;  // repair_own(range): planned above
      if (cache) {
        const auto* payload = reinterpret_cast<const uint8_t*>(row);
        for (uint32_t i = lane; i < count * sizeof(api::Result); i += 32) cache[i] = payload[i];
      }
      const uint32_t group = first / api::BODY_REPLY_ROWS;
      if (reply_format) {
        const bool fits = lane >= count ||
            wire_result_fits(row[lane], range, first + lane, shift + __popc(refused & ((1u << lane) - 1)));
        if (!__all_sync(FULL, fits) && !lane) atomicCAS(&error, 0u, 95u);
        if (reply_format == 2 && cache) repair_group_roots[32 * (repair_groups_at(range) + group) + lane] =
            result.body_groups[group][lane];
      }
      uint32_t run = 0;
      for (uint32_t bits = starts; bits; bits &= bits - 1, ++run) {
        const uint32_t r0 = __ffs(bits) - 1, rest = bits & (bits - 1);
        const uint32_t n = (rest ? __ffs(rest) - 1 : count) - r0;
        const uint64_t to = __shfl_sync(FULL, c, r0);
        const uint32_t run_shift = shift + __popc(refused & ((1u << r0) - 1));
        uint32_t length = 0;
        if (!lane) {
          const uint8_t id[32] = {};
          transport::encode_header(frame, packet_header + n * result_record_bytes(), id, 0, 1, api::ID, length);
          response_header(frame.bytes + HEAD, range, first + r0, n, run_shift);
        }
        length = __shfl_sync(FULL, length, 0);
        if (reply_format) {
          if (reply_format == 2) frame.bytes[HEAD + api::HEADER + lane] = result.body_groups[group][lane];
          for (uint32_t i = lane; i < n * row_words; i += 32)
            auth::write32(frame.bytes + HEAD + packet_header + 4 * i, wire_word(row[r0 + i / row_words], i % row_words));
        } else {
          const auto* payload = reinterpret_cast<const uint8_t*>(row + r0);
          for (uint32_t i = lane; i < n * sizeof(api::Result); i += 32) frame.bytes[HEAD + packet_header + i] = payload[i];
        }
        if (length + lane < ((length + 15) & ~15u)) frame.bytes[length + lane] = 0;
        __syncwarp();
        auto& record = reinterpret_cast<tc_wire_record*>(e.wire.out_records)[
            (e.produced + base + run) & (e.wire.out_capacity - 1)];
        auto* dst = reinterpret_cast<uint4*>(record.bytes);
        const auto* src = reinterpret_cast<const uint4*>(frame.bytes);
        for (uint32_t i = lane; i < (length + 15) / 16; i += 32) dst[i] = src[i];
        if (!lane) {
          record.length = length; record.lane = 1; record.pad0 = 0;
          record.addr = open_clients::client_addr(to); record.port = open_clients::client_port(to); record.pad1 = 0;
        }
        __syncwarp();  // the frame is reused by the next run
      }
      __threadfence_system();
    }
    __syncthreads();
    if (!threadIdx.x) failed = error;
    __syncthreads();
    if (failed) return;
    if (!threadIdx.x) {
      uint32_t runs = 0;
      for (uint32_t w = 0; w < wave; ++w) { reply_refused += refused_in[w]; runs += runs_in[w]; }
      e.produced += runs;
      __threadfence_system();
      bridge::store_volatile(e.wire.out_head, e.produced);
      responses_queued(range, total, min(total - next_response, wave * rows), runs);
    }
    posted += wave;
  }
  if constexpr (!Detached) {
    // No gap probes (tc_term_funded_api_gap_config refuses open clients); repairs go to their askers.
    if (!threadIdx.x && !live.error) transmit_repair();
  }
}
