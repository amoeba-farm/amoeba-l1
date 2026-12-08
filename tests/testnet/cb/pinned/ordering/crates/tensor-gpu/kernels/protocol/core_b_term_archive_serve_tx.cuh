// Catch-up from the leader's body archive, the sender (the rest is in
// core_b_term_archive_serve.cuh). The pump's whole block, as send_word_flight_warps: the owner thread plans a wave
// of fragments out of the replay slots, each warp writes one record from card memory, the owner publishes the head.
// It runs only while archive_serve::work is set (by the owner in transfer(), before the pump's barrier), so the
// block takes the same branch, and a leader with nothing to serve pays one load.
namespace funded {
__device__ void send_archive_warps(transport::Frame (&frames)[TX_WARPS]) {
  if (!archive_serve::work || live.error) return;
  auto& endpoint = endpoints[0];
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr uint32_t WAVE = 32;
  __shared__ uint32_t count, peer_of[WAVE], range_of[WAVE], slot_of[WAVE], index_of[WAVE];
  if (!threadIdx.x) {
    count = 0;
    // A fresh tail every wave: the half-ring rule below needs the ring's real use (the other writers refresh it
    // only when the ring looks full, so a stale tail would read as "more than half used" for good).
    endpoint.tail_seen = bridge::load_volatile(endpoint.wire.out_tail);
    const uint64_t used = endpoint.produced - endpoint.tail_seen;
    // Half the ring stays for votes, proposals and repairs: catch-up never takes the room they need.
    const uint64_t half = endpoint.wire.out_capacity / 2;
    const uint32_t room = used < half ? uint32_t(min(uint64_t(WAVE), half - used)) : 0u;
    for (uint32_t turn = 0; count < room && turn < WAVE; ++turn) {
      bool any = false;
      for (uint32_t i = 0; i < N - 1 && count < room; ++i) {
        const uint32_t peer = 1 + (archive_serve::rr_peer + i) % (N - 1);
        uint32_t r, s, index;
        if (!archive_serve::next(peer, r, s, index)) continue;
        peer_of[count] = peer; range_of[count] = r; slot_of[count] = s; index_of[count] = index; ++count; any = true;
      }
      if (!any) break;
    }
    archive_serve::rr_peer = (archive_serve::rr_peer + 1) % (N - 1);
  }
  __syncthreads();
  const uint32_t planned = count;
  for (uint32_t j = warp; j < planned; j += TX_WARPS) {
    auto& frame = frames[warp];
    const uint32_t peer = peer_of[j], k = range_of[j], i = index_of[j];
    uint32_t length = 0;
    if (!lane) {
      transport::encode_header(frame, archive_serve::size_of(k), archive_serve::id_of(k), i, 1, peer + 1, length);
      const uint8_t tag[16] = "TC/batch/v1";
      for (uint32_t t = 0; t < 16; ++t) frame.bytes[42 + t] = tag[t];
    }
    length = __shfl_sync(0xffffffffu, length, 0);
    const uint32_t header = transport::FRAME_HEADER + transport::HEADER_BYTES;
    const uint8_t* bytes = archive_serve::slot_bytes(peer, slot_of[j]) + uint64_t(i) * transport::FRAGMENT_BYTES;
    for (uint32_t off = header + lane; off < length; off += 32) frame.bytes[off] = bytes[off - header];
    for (uint32_t off = length + lane; off < ((length + 15) & ~15u); off += 32) frame.bytes[off] = 0;
    __syncwarp();
    store_wave_packet(endpoint, frame, endpoint.produced + j, length, peer, lane);
    __syncwarp();
  }
  if (warp < planned) __threadfence_system();
  __syncthreads();
  if (!threadIdx.x && planned) {
    for (uint32_t j = 0; j < planned; ++j)
      FRAG_TRACE(archive_serve::id_of(range_of[j]), index_of[j], 0, peer_of[j], frag_trace::ARCHIVE_SEND);
    archive_serve::stats[5] += planned;
    endpoint.produced += planned; __threadfence_system();
    bridge::store_volatile(endpoint.wire.out_head, endpoint.produced);
  }
  __syncthreads();
}
}  // namespace funded
