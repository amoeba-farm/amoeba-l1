// Included inside api_source (core_b_external_api_source.cuh) after put_result (and, with TC_OPEN_CLIENTS, after
// core_b_external_api_clients_tx.cuh), only with TC_CB_ROW_PROOFS=1. Row proofs (core_b_row_proofs.cuh):
// the leader's sink writes each executed range's proofs on the
// board, already encoded as TC/api-proof/v1 datagrams; this module sends them as they are. Range k's proofs leave
// after its certificate and before its first reply datagram, each to its row's client (open clients) or to the
// registered client; a repaired frame takes its rows' proofs again (only the asker's, with open clients). When the
// ring fills the next turn goes on from the part it stopped at. A range the sink wrote no proofs for (its tree did
// not check, or the arena was full) goes without them, counted: its rows then never count as proven. The sink builds
// proofs off its execution path, so a released range's proofs can still be in the making: until the sink has settled
// range k (Board.settled) its replies wait here (PROOF_WAITS counts the ranges that waited), never leave without them.
namespace rp = tc::consensus::coreb::row_proofs;
__device__ const rp::Board* proof_board;
__device__ uint32_t proof_range[2] = {UINT32_MAX, UINT32_MAX}, proof_part[2], proof_sent[2], proof_waited[2];
enum ProofCount : uint32_t { PROOF_PARTS_SENT, PROOF_RANGES_SENT, PROOF_RANGES_MISSING, PROOF_PARTS_REPAIRED,
                             PROOF_STALE, PROOF_WAITS, PROOF_COUNTS };
__device__ unsigned long long proof_counts[PROOF_COUNTS];

// The board (tc_live_sink_row_proofs on this validator's sink), on the leader before its first request. With open
// clients the board gets this module's client table, which the sink batches each range's rows by.
extern "C" __global__ void tc_term_row_proofs(rp::Board* board, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (board && !live.who && !proof_board && !accepted && !live.published) {
#if TC_OPEN_CLIENTS
    board->clients = &open_clients::to[0][0];
    board->owners = open_clients::owner;
    board->client_slots = open_clients::SLOTS;
    board->client_rows = api::RECORDS;
#else
    board->clients = nullptr; board->owners = nullptr; board->client_slots = board->client_rows = 0;
#endif
    __threadfence_system();
    proof_board = board;
  }
  out[0] = proof_board != nullptr; out[1] = sizeof(rp::Board);
}
extern "C" __global__ void tc_term_row_proof_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i = 0; i < PROOF_COUNTS; ++i) out[i] = proof_counts[i];
}

TC_FN uint64_t proof_written() { return *reinterpret_cast<const volatile uint64_t*>(&proof_board->written); }
// Range k's span, while the arena still holds it (null: none written, or overwritten since).
TC_FN const rp::Span* proof_span(uint32_t k) {
  if (!proof_board) return nullptr;
  const auto& s = proof_board->spans[k % rp::SLOTS];
  if (*reinterpret_cast<const volatile uint32_t*>(&s.stamp) != k + 1) return nullptr;
  __threadfence();
  if (proof_written() - s.offset > proof_board->capacity) return nullptr;
  return &s;
}
// Whether the sink has decided range k's proofs (published them, or none). It writes `settled` after the span's
// stamp, so once k is settled proof_span(k) is final.
TC_FN bool proof_settled(uint32_t k) {
  const bool settled = *reinterpret_cast<const volatile uint32_t*>(&proof_board->settled[k % rp::SLOTS]) == k + 1;
  if (settled) __threadfence();
  return settled;
}
// Range k's replies wait for its proofs on `path` (counted once a range).
TC_FN void proof_wait(uint32_t k, uint32_t path) {
  if (proof_waited[path] != k + 1) { proof_waited[path] = k + 1; ++proof_counts[PROOF_WAITS]; }
}
TC_FN const uint8_t* proof_base(const rp::Span& s) { return rp::arena(proof_board) + s.offset % proof_board->capacity; }
TC_FN const rp::Part& proof_entry(const rp::Span& s, uint32_t j) {
  return reinterpret_cast<const rp::Part*>(proof_base(s))[j];
}
// Part j of span s to `to` (open clients; 0: the registered client). False when the ring is full; a part the arena
// overwrote while it was copied is dropped (counted), not sent.
template<typename E>
TC_FN bool put_proof(E& e, transport::Frame& frame, uint32_t k, const rp::Span& s, uint32_t j, uint64_t to) {
  const auto& part = proof_entry(s, j);
  const auto& peer = e.wire.peers[api::ID - 1];
  const uint8_t id[32] = {};
  uint32_t length = 0;
  if (part.length > transport::FRAGMENT_BYTES ||
      !transport::encode(frame, proof_base(s) + part.offset, part.length, id, 0, 1, api::ID, length)) return true;
  if (!proof_span(k)) { ++proof_counts[PROOF_STALE]; return true; }
  return bridge::put(e.wire, e.produced, e.tail_seen, frame, length, 1, to ? open_clients::client_addr(to) : peer.addr,
                     to ? open_clients::client_port(to) : peer.port[1]);
}
// Before range k's first reply datagram on `path`: its proofs, once.
template<typename E>
TC_FN bool lead_with_proofs(E& e, transport::Frame& frame, uint32_t k, uint32_t path) {
  if (!proof_board || proof_sent[path] > k) return true;
  if (proof_range[path] != k) { proof_range[path] = k; proof_part[path] = 0; }
  const auto* s = proof_span(k);
  if (!s) {
    if (!proof_settled(k)) { proof_wait(k, path); return false; }
    s = proof_span(k);
  }
  if (!s) {
    ++proof_counts[PROOF_RANGES_MISSING];
    proof_sent[path] = k + 1;
    return true;
  }
  for (uint32_t& j = proof_part[path]; j < s->parts; ++j) {
    uint64_t to = 0;
#if TC_OPEN_CLIENTS
    to = open_clients::of(k, proof_entry(*s, j).row);
    if (!to) continue;  // (every placed request has a client; transmit refuses the rows with error 140)
#endif
    if (!put_proof(e, frame, k, *s, j, to)) return false;
    ++proof_counts[PROOF_PARTS_SENT];
  }
  proof_sent[path] = k + 1;
  ++proof_counts[PROOF_RANGES_SENT];
  return true;
}
// A repaired frame (rows [first, first + count) of range k): its rows' proofs again, only `asker`'s with open
// clients (0: every row's, to the registered client).
template<typename E>
TC_FN bool repair_proofs(E& e, transport::Frame& frame, uint32_t k, uint32_t first, uint32_t count, uint64_t asker) {
  const auto* s = proof_span(k);
  if (!s) return true;
  // Parts are in window order (a part's rows lie in one window of rp::WINDOW rows): the first part of first's
  // window, then every part of the windows the frame touches that holds one of its rows.
  const uint32_t window = first / rp::WINDOW;
  uint32_t lo = 0, hi = s->parts;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) / 2;
    if (proof_entry(*s, mid).row / rp::WINDOW < window) lo = mid + 1; else hi = mid;
  }
  for (uint32_t j = lo; j < s->parts; ++j) {
    const auto& entry = proof_entry(*s, j);
    const uint32_t row = entry.row;
    if (row >= first + count && row / rp::WINDOW > (first + count - 1) / rp::WINDOW) break;
    if (entry.last < first || row >= first + count) continue;
#if TC_OPEN_CLIENTS
    if (open_clients::of(k, row) != asker) continue;
#endif
    if (!put_proof(e, frame, k, *s, j, asker)) return false;
    ++proof_counts[PROOF_PARTS_REPAIRED];
  }
  return true;
}

// Range k's proofs on the cooperative paths (transmit_cooperative, transmit_split): every thread of the block
// calls it; each warp writes one part a wave straight from the board into the TX ring (as the reply datagrams go),
// then thread 0 publishes the wave. True once range k's proofs are all out (or it has none); false when the ring
// is full (the next turn goes on from the part it stopped at). A wave whose span the arena overwrote while it was
// copied is not published (counted stale): its rows go without proofs rather than with wrong bytes.
template<uint32_t Warps, typename E>
__device__ bool send_proof_waves(E& e, transport::Frame (&frames)[Warps], uint32_t k, uint32_t path) {
  constexpr uint32_t HEAD = transport::FRAME_HEADER + transport::HEADER_BYTES;
  __shared__ uint32_t wave, done, next, bad, at[Warps];
  __shared__ uint64_t dest[Warps];
  __shared__ const rp::Span* span;
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (;;) {
    if (!threadIdx.x) {
      wave = 0; done = 0; bad = 0; span = nullptr;
      if (!proof_board || proof_sent[path] > k) done = 1;
      else {
        if (proof_range[path] != k) { proof_range[path] = k; proof_part[path] = 0; }
        span = proof_span(k);
        bool waiting = false;
        if (!span) {
          if (proof_settled(k)) span = proof_span(k);
          else { waiting = true; proof_wait(k, path); }  // wave 0, not done: the replies wait
        }
        if (waiting) {}
        else if (!span) { ++proof_counts[PROOF_RANGES_MISSING]; proof_sent[path] = k + 1; done = 1; }
        else {
          if (e.produced - e.tail_seen + Warps > e.wire.out_capacity) e.tail_seen = bridge::load_volatile(e.wire.out_tail);
          const uint64_t pending = e.produced - e.tail_seen;
          const uint64_t room = pending < e.wire.out_capacity ? e.wire.out_capacity - pending : 0;
          uint32_t j = proof_part[path];
          while (j < span->parts && wave < Warps && wave < room) {
            uint64_t to = 0;
#if TC_OPEN_CLIENTS
            to = open_clients::of(k, proof_entry(*span, j).row);
            if (!to) { ++j; continue; }  // (every placed request has a client; transmit refuses the rows with error 140)
#endif
            at[wave] = j; dest[wave] = to; ++wave; ++j;
          }
          next = j;
          if (!wave) {
            if (j >= span->parts) { proof_part[path] = j; proof_sent[path] = k + 1; ++proof_counts[PROOF_RANGES_SENT]; done = 1; }
            else tc_tx_hold(3);  // section 12.11
          }
        }
      }
    }
    __syncthreads();
    if (done) return true;
    if (!wave) return false;
    if (warp < wave) {
      auto& frame = frames[warp];
      const auto& part = proof_entry(*span, at[warp]);
      const uint32_t n = part.length;
      const uint8_t* payload = proof_base(*span) + part.offset;
      uint32_t length = 0;
      if (!lane) {
        const uint8_t id[32] = {};
        if (n > transport::FRAGMENT_BYTES || !transport::encode_header(frame, n, id, 0, 1, api::ID, length)) length = 0;
        if (!length) bad = 1;
      }
      length = __shfl_sync(0xffffffffu, length, 0);
      if (length) {
        for (uint32_t i = lane; i < n; i += 32) frame.bytes[HEAD + i] = payload[i];
        if (length + lane < ((length + 15) & ~15u)) frame.bytes[length + lane] = 0;
      }
      __syncwarp();
      auto& record = reinterpret_cast<tc_wire_record*>(e.wire.out_records)[(e.produced + warp) & (e.wire.out_capacity - 1)];
      auto* dst = reinterpret_cast<uint4*>(record.bytes);
      const auto* src = reinterpret_cast<const uint4*>(frame.bytes);
      for (uint32_t i = lane; i < (length + 15) / 16; i += 32) dst[i] = src[i];
      if (!lane) {
        record.length = length; record.lane = 1; record.pad0 = 0;
#if TC_OPEN_CLIENTS
        record.addr = open_clients::client_addr(dest[warp]); record.port = open_clients::client_port(dest[warp]);
#else
        const auto& peer = e.wire.peers[api::ID - 1];
        record.addr = peer.addr; record.port = peer.port[1];
#endif
        record.pad1 = 0;
      }
      __threadfence_system();
    }
    __syncthreads();
    if (!threadIdx.x) {
      if (bad || proof_span(k) != span) {
        ++proof_counts[PROOF_STALE];
        proof_sent[path] = k + 1;  // the range's rest goes without proofs (its rows are then never counted)
        ++proof_counts[PROOF_RANGES_MISSING];
      } else {
        e.produced += wave;
        __threadfence_system();
        bridge::store_volatile(e.wire.out_head, e.produced);
        proof_counts[PROOF_PARTS_SENT] += wave;
        proof_part[path] = next;
      }
    }
    __syncthreads();
  }
}
