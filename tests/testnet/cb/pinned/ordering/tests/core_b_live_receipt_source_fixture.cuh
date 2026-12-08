// Included in the funded UDP owner after its verified position lookup.
namespace receipt_source {
namespace rw = term_receipt_wire;
__device__ rw::Outbox* outbox;
__device__ rw::ClientInbox* client;
__device__ uint32_t sent_share, sent_frames;
__device__ uint32_t witness_bulk, witness_sharded, witness_header_id;
__device__ uint64_t witness_taken;
__device__ uint8_t share[rw::SHARE_BYTES];
__device__ uint64_t* request_released_at;
__device__ uint64_t request_released;
__device__ uint32_t release_range;

extern "C" __global__ void tc_term_receipt_source_attach(rw::Outbox* target) {
  if (!blockIdx.x && !threadIdx.x && live.who < N && !outbox) outbox = target;
}

extern "C" __global__ void tc_term_receipt_client_attach(rw::ClientInbox* target) {
  if (blockIdx.x || threadIdx.x || live.who != CLIENT || client || !target) return;
  const uint32_t records = target->record_capacity ? target->record_capacity : 2048;
  if (target->ranges == live.count && live.count <= rw::RANGES && target->witnesses &&
      target->count == live.anchors[live.count].position && records == rw::RECORDS) client = target;
  else live.error = 47;
}

extern "C" __global__ void tc_term_receipt_witness_lane() {
  if (!blockIdx.x && !threadIdx.x && live.who >= rw::WITNESS_ROLE) witness_bulk = 1;
}

extern "C" __global__ void tc_term_receipt_witness_shard() {
  if (!blockIdx.x && !threadIdx.x && live.who >= rw::WITNESS_ROLE) witness_sharded = 1;
}

extern "C" __global__ void tc_term_receipt_witness_header_id() {
  if (!blockIdx.x && !threadIdx.x && witness_bulk) witness_header_id = 1;
}

extern "C" __global__ void tc_term_receipt_offer_attach(uint64_t* stamps, uint64_t count) {
  if (blockIdx.x || threadIdx.x || live.who || request_released_at || live.offer_origin) return;
  if (!stamps || count != live.anchors[live.count].position || !live.offer_period || live.offer_period > 1000000000) {
    live.error = 50;
    return;
  }
  request_released_at = stamps;
}

// The synthetic gateway owns the original signed bytes. Release each ordinal
// on the GPU's pacing clock and retain the actual release turn. A range may
// be published only after its original signed requests have been released.
TC_FN void release_requests() {
  if (!request_released_at) return;
  const uint64_t stamp = now_ns(), elapsed = stamp - live.offer_origin;
  uint64_t budget = 4096;
  while (budget && release_range < live.count) {
    const uint64_t begin = live.anchors[release_range].position;
    const uint64_t end = live.anchors[release_range + 1].position;
    uint64_t eligible = end;
    if (release_range) {
      const uint64_t from = uint64_t(release_range - 1) * live.offer_period;
      if (elapsed < from) return;
      const uint64_t delta = elapsed - from;
      if (delta < live.offer_period) eligible = begin + 1 + delta * (end - begin) / live.offer_period;
    }
    while (request_released < eligible && budget) {
      request_released_at[request_released++] = stamp;
      --budget;
    }
    if (request_released != end) return;
    ++release_range;
  }
}

TC_FN bool range_released(uint32_t range) {
  return !request_released_at || request_released >= live.anchors[range + 1].position;
}

TC_FN void committed(uint32_t prior, uint32_t end, uint64_t stamp) {
  if (!client) return;
  for (uint32_t k = prior; k < end; ++k) {
    auto& range = client->range[k];
    range.anchor = live.anchors[k + 1];
    __threadfence();
    atomicExch(reinterpret_cast<unsigned long long*>(&range.commit_ns), stamp);
  }
}

TC_FN void header(uint8_t* bytes, uint32_t kind, uint64_t end, uint32_t frame) {
  const uint8_t domain[16] = "TC/receipt/v1";
  for (uint32_t i = 0; i < sizeof(domain); ++i) bytes[i] = domain[i];
  copy32(bytes + 16, members.genesis);
  auth::write32(bytes + 48, MARKET);
  auth::write32(bytes + 52, kind);
  auth::write64(bytes + 56, end);
  auth::write32(bytes + 64, frame);
  auth::write32(bytes + 68, 0);
}

TC_FN bool send_witness(Endpoint& e, uint32_t size) {
  if (!witness_bulk) return send(live.who, CLIENT, size);
  const auto& peer = e.wire.peers[CLIENT];
  if (!(peer.flags & TC_WIRE_PEER_PRESENT)) return false;
  uint8_t id[32]; uint32_t length;
  // The header identifies this transport fragment. Its untrusted receipt
  // bytes must still reconstruct the signed rolling root on the keyless GPU.
  transport::message_id(e.packet, witness_header_id ? rw::HEADER_BYTES : size, id);
  return transport::encode(e.frame, e.packet, size, id, 0, live.who + 1, CLIENT + 1, length) &&
         bridge::put(e.wire, e.produced, e.tail_seen, e.frame, length, 1, peer.addr, peer.port[1]);
}

__device__ void transmit() {
  if (!outbox) return;
  auto& endpoint = endpoints[live.who];
  auto* bytes = endpoint.packet;
  uint32_t budget = witness_sharded ? 24 : 16;
  while (budget && outbox->released < atomicAdd(&outbox->produced, 0u)) {
    __threadfence();
    const uint32_t k = outbox->released;
    const auto& row = outbox->range[k % rw::SEND_SLOTS];
    const auto& prefix = row.prefix;
    if (k >= live.count || row.begin != live.anchors[k].position || prefix.ordered != live.anchors[k + 1].position ||
        prefix.view != live.anchors[k + 1].term || !equal(prefix.anchor, live.anchors[k + 1].id, 32) ||
        !prefix.ordered || prefix.ordered - row.begin > rw::RECORDS || prefix.applied > prefix.ordered ||
        zero32(prefix.root)) { live.error = 48; return; }
    if (k >= live.verified_commit) return;
    if (!sent_share) {
      rolling_vote_message(endpoint.crypto.message, members.genesis, MARKET, live.who, prefix);
      if (!hot_sign(members, live.who, keys[live.who], HOT_RECEIPTS, endpoint.crypto.message, ROLLING_VOTE_MESSAGE,
                    share + rw::PREFIX_BYTES, funded::hot TC_ND_VIEW(prefix.view))) { live.error = 49; return; }
      rolling_write_prefix(share, prefix);
      sent_share = 1;
    }
    if (sent_share == 1) {
      header(bytes, rw::SHARE_KIND, prefix.ordered, 0);
      for (uint32_t i = 0; i < rw::SHARE_BYTES; ++i) bytes[rw::HEADER_BYTES + i] = share[i];
      if (!send(live.who, CLIENT, rw::HEADER_BYTES + rw::SHARE_BYTES)) return;
      sent_share = 2; --budget;
    }
    if (live.who == rw::WITNESS_ROLE || (witness_sharded && live.who > rw::WITNESS_ROLE)) {
      const uint32_t count = uint32_t(prefix.ordered - row.begin);
      while (sent_frames * rw::PER_FRAME < count) {
        if (rw::witness_owner(sent_frames, witness_sharded) != live.who) { ++sent_frames; continue; }
        if (!budget) return;
        const uint32_t offset = sent_frames * rw::PER_FRAME, remain = count - offset;
        const uint32_t n = remain < rw::PER_FRAME ? remain : rw::PER_FRAME;
        header(bytes, rw::WITNESS_KIND, prefix.ordered, sent_frames);
        for (uint32_t i = 0; i < n; ++i) {
          const auto& witness = row.witness[offset + i];
          auto* at = bytes + rw::HEADER_BYTES + i * sizeof(rw::Witness);
          auth::write32(at, witness.admission);
          copy32(at + 4, witness.receipt);
        }
        if (!send_witness(endpoint, rw::HEADER_BYTES + n * sizeof(rw::Witness))) return;
        ++sent_frames; --budget;
      }
    }
    sent_share = sent_frames = 0;
    __threadfence(); atomicExch(&outbox->released, k + 1);
    execution_notice::signal(execution_notice::RECEIPT_ROOM, uint64_t(k) + 1);
  }
}

__device__ bool receive(uint32_t source, uint32_t kind, const uint8_t* bytes, uint32_t length) {
  const uint8_t domain[16] = "TC/receipt/v1";
  if (!client || source >= N || length < rw::HEADER_BYTES || !equal(bytes, domain, sizeof(domain)) ||
      !equal(bytes + 16, members.genesis, 32) || auth::read32(bytes + 48) != MARKET || auth::read32(bytes + 68)) return false;
  const uint64_t ordered = auth::read64(bytes + 56);
  const uint32_t k = position_index(ordered), frame = auth::read32(bytes + 64);
  if (!k || k > live.count || k > rw::RANGES) return false;
  auto& range = client->range[k - 1];
  if (kind == rw::SHARE_KIND) {
    if (frame || length != rw::HEADER_BYTES + rw::SHARE_BYTES || auth::read64(bytes + rw::HEADER_BYTES) != ordered) return false;
    const uint32_t bit = 1u << source;
    if (!(range.signers & bit)) {
      for (uint32_t i = 0; i < rw::SHARE_BYTES; ++i) range.shares[source][i] = bytes[rw::HEADER_BYTES + i];
      __threadfence(); atomicOr(&range.signers, bit);
    }
    return true;
  }
  if (frame >= rw::FRAMES || source != rw::witness_owner(frame, witness_sharded)) return false;
  const uint64_t begin = live.anchors[k - 1].position, start = begin + frame * rw::PER_FRAME;
  if (start >= ordered || ordered > client->count) return false;
  const uint32_t remain = uint32_t(ordered - start), n = remain < rw::PER_FRAME ? remain : rw::PER_FRAME;
  if (length != rw::HEADER_BYTES + n * sizeof(rw::Witness)) return false;
  const uint32_t bit = 1u << (frame % 32);
  if (range.seen[frame / 32] & bit) return true;
  for (uint32_t i = 0; i < n; ++i) {
    auto& witness = client->witnesses[start + i];
    const auto* at = bytes + rw::HEADER_BYTES + i * sizeof(rw::Witness);
    witness.admission = auth::read32(at);
    copy32(witness.receipt, at + 4);
  }
  range.seen[frame / 32] |= bit;
  __threadfence(); atomicAdd(&range.frames_ready, 1u);
  return true;
}

__device__ void receive_witnesses() {
  if (!witness_bulk || !client) return;
  auto& e = endpoints[CLIENT]; const auto& wire = e.wire;
  const uint64_t visible = bridge::load_volatile(wire.in_head[1]) - witness_taken;
  if (visible > wire.in_capacity[1]) { live.error = 51; return; }
  if (!visible) return;
  const uint64_t max_turn = 128, count = visible < max_turn ? visible : max_turn;
  auto* const slots = reinterpret_cast<const tc_wire_record*>(wire.in_records[1]);
  __threadfence();
  for (uint64_t i = 0; i < count; ++i) {
    const auto* slot = slots + (witness_taken++ & (wire.in_capacity[1] - 1));
    const auto h = __ldcg(reinterpret_cast<const uint4*>(slot));
    transport::Fragment f{};
    if (h.x < transport::FRAME_HEADER + transport::HEADER_BYTES || h.x > TC_WIRE_FRAME_MAX ||
        (h.y & 0xffff) != 1) { live.error = 52; break; }
    bridge::copy(e.frame, slot, h.x);
    const uint32_t from = net::get32(e.frame.bytes + 26);
    if (from <= rw::WITNESS_ROLE || from > N) { live.error = 52; break; }
    const auto& source = wire.peers[from - 1];
    if (!(source.flags & TC_WIRE_PEER_PRESENT) || source.addr != h.z || source.src_port[1] != (h.w & 0xffff) ||
        !transport::decode(e.frame, h.x, from, CLIENT + 1, f) || f.index || f.length != f.total ||
        f.total < rw::HEADER_BYTES || auth::read32(f.payload + 52) != rw::WITNESS_KIND) { live.error = 53; break; }
    uint8_t id[32]; transport::message_id(f.payload, witness_header_id ? rw::HEADER_BYTES : f.length, id);
    if (!equal(id, f.id, 32) || !receive(from - 1, rw::WITNESS_KIND, f.payload, f.length)) {
      live.error = 54; break;
    }
  }
  __threadfence_system(); bridge::store_volatile(wire.in_tail[1], witness_taken);
}
}  // namespace receipt_source
