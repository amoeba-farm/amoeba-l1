// Included inside stream_fixture. The ordered owner is the only Journal
// writer. Only fixed bytes, bounds and readback tokens cross this mailbox.
__device__ void accept_wal_ack(const journal::Ack& ack);
namespace native_wal {
struct alignas(64) Box {
  uint64_t offered;
  uint32_t length;
  alignas(64) uint64_t completed;
  uint8_t footer[32];
  alignas(64) uint8_t bytes[4084];
};
static_assert(offsetof(Box,bytes)==128 && sizeof(Box)==4224);
__device__ Box* box;
__device__ uint64_t offered,observed;
__device__ uint64_t stamps[2*MAX_RANGES][3];
// Ring: a term has no record count, so the stamps keep the latest 2 * MAX_RANGES records.
TC_FN uint64_t* stamp(uint64_t sequence) { return stamps[RANGE_RING_ON ? (sequence-1)%(2*MAX_RANGES) : sequence-1]; }
TC_FN bool beyond(uint64_t sequence) { return !RANGE_RING_ON && sequence>2*live.count; }
#if TC_TERM_NODISK
// ---- TC_TERM_NODISK ----
// The card writes each vote record into a pinned host ring (one 4,096-byte slot per journal
// sequence, the vote file's own slot format: little-endian length, then the record), fences, publishes
// `written`, and acknowledges the record itself in the same turn. A host thread copies slots to the
// vote file in the background (pinned/host/nodisk_vote.c); nothing on the card reads what it does
// except the diagnostic `completed` (the writer's lag). The ring lives in process memory
// (cuMemHostAlloc): it dies with the process, as the fast key does. Nothing here holds a key.
struct alignas(64) Ring {
  uint64_t written;             // card: highest sequence whose slot is complete (system-scope release)
  uint64_t slots;               // host: number of slots (2 * ranges)
  uint64_t pad0[6];
  uint64_t completed;           // host writer: highest sequence written, synced and read back
  uint64_t lag_max;             // host writer: most records it was ever behind
  uint64_t pad1[6];
};
static_assert(sizeof(Ring) == 128);
constexpr uint32_t RING_SLOT = 4096;
__device__ Ring* ring;
__device__ uint64_t ring_slots;  // the ring's slot count, kept on the card at attach (the header is host memory)
// The range ring: a term has no record count, so record s goes to slot
// (s - 1) % slots, overwriting record s - slots. Nothing on the card reads a slot back: the host writer copies a
// slot only while it still holds its record (pinned/host/nodisk_vote.c, the lap check) and counts the rest as a
// gap in the vote file, which no restart reads (the key dies with the process:
// no disk on the path).
TC_FN uint8_t* ring_slot(uint64_t sequence) {
  const uint64_t slot = RANGE_RING_ON ? (sequence - 1) % ring_slots : sequence - 1;
  return reinterpret_cast<uint8_t*>(ring + 1) + slot * RING_SLOT;
}
#endif

#if TC_CB_TERM_INLINE_WAL_PREPARE
struct WarpVoteSignature {
  uint64_t sequence;
  TermPhase phase;
  TermAnchor target;
  uint8_t public_key[32], message[TERM_VOTE_BYTES], signature[64];
  crypto::ed25519::fast::WarpSignScratch scratch;
};
__device__ uint32_t warp_sign;
__device__ WarpVoteSignature vote_signature;
enum SignTicket : uint32_t { SIGN_IDLE, SIGN_PUBLISHING, SIGN_READY, SIGN_WORKING, SIGN_DONE };
__device__ uint32_t sign_ticket;
__device__ bool detached_sign;
__device__ uint64_t ticket_offered, ticket_busy;

TC_FN void fill_sign_ticket(WarpVoteSignature& ticket, uint64_t sequence, TermPhase phase) {
  const auto& pending = endpoints[live.who].wal.pending.votes;
  ticket.sequence = sequence;
  ticket.phase = phase;
  ticket.target = phase == TERM_PREPARE ? pending.prepared : pending.locked;
  copy32(ticket.public_key, keys[live.who].public_key);
  term_vote_message(ticket.message, members, MARKET, live.who, phase, ticket.target);
}
__device__ uint64_t warp_signed, warp_used, warp_missed, warp_sign_ns, warp_prepares, warp_commits;

// The same CTA owns both the pending record and acknowledgement. Start the
// private signature after releasing the WAL bytes to the storage worker.
TC_FN void sign_offered_vote(uint64_t sequence, TermPhase phase) {
  auto& prepared = vote_signature;
  const auto& key = keys[live.who];
  uint64_t begin = 0;
  if (!threadIdx.x) {
    begin = now_ns();
    fill_sign_ticket(prepared, sequence, phase);
  }
  __syncwarp();
  crypto::ed25519::fast::sign_expanded_warp(key.secret, key.public_key, prepared.message,
                                           TERM_VOTE_BYTES, prepared.signature, prepared.scratch);
  if (!threadIdx.x) {
    ++warp_signed;
    warp_sign_ns += now_ns() - begin;
  }
}

// The ordered owner may discard an unclaimed or finished old ticket. A
// running signer keeps its storage until it releases the completed signature.
TC_FN void offer_detached_sign(uint64_t sequence, TermPhase phase) {
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> gate(sign_ticket);
  uint32_t state = gate.load(cuda::memory_order_acquire);
  if (state == SIGN_WORKING || state == SIGN_PUBLISHING ||
      !gate.compare_exchange_strong(state, SIGN_PUBLISHING, cuda::memory_order_acq_rel)) {
    ++ticket_busy;
    return;
  }
  fill_sign_ticket(vote_signature, sequence, phase);
  ++ticket_offered;
  gate.store(SIGN_READY, cuda::memory_order_release);
}

extern "C" __global__ void tc_native_wal_detached_sign_turn() {
  if (blockIdx.x || blockDim.x != 32 || !detached_sign) return;
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> gate(sign_ticket);
  uint32_t claimed = 0;
  uint64_t begin = 0;
  if (!threadIdx.x) {
    uint32_t expected = SIGN_READY;
    claimed = gate.compare_exchange_strong(expected, SIGN_WORKING, cuda::memory_order_acq_rel);
    if (claimed) begin = now_ns();
  }
  if (!__shfl_sync(0xffffffffu, claimed, 0)) return;
  __syncwarp();
  auto& ticket = vote_signature;
  crypto::ed25519::fast::sign_expanded_warp(keys[live.who].secret, ticket.public_key,
      ticket.message, TERM_VOTE_BYTES, ticket.signature, ticket.scratch);
  __syncwarp();
  if (!threadIdx.x) {
    ++warp_signed;
    warp_sign_ns += now_ns() - begin;
    gate.store(SIGN_DONE, cuda::memory_order_release);
  }
}

__device__ __noinline__ bool copy_vote_signature(const journal::Ack& ack, term_wire::VoteFrame& vote) {
  if (!(warp_sign & uint32_t(vote.header.phase))) return false;
  if (detached_sign) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> gate(sign_ticket);
    if (gate.load(cuda::memory_order_acquire) != SIGN_DONE) {
      ++warp_missed;
      return false;
    }
  }
  auto& prepared = vote_signature;
  uint8_t message[TERM_VOTE_BYTES];
  term_vote_message(message,members,MARKET,live.who,vote.header.phase,vote.header.target);
  if (prepared.sequence != ack.sequence || prepared.phase != vote.header.phase ||
      !term_same_anchor(prepared.target, vote.header.target) ||
      !equal(prepared.public_key,keys[live.who].public_key,32) ||
      !equal(prepared.message,message,TERM_VOTE_BYTES)) {
    ++warp_missed;
    return false;
  }
  copy32(vote.signature, prepared.signature);
  copy32(vote.signature+32, prepared.signature+32);
  prepared.sequence=0;
  if (detached_sign) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> gate(sign_ticket);
    gate.store(SIGN_IDLE, cuda::memory_order_release);
  }
  ++warp_used;
  if (vote.header.phase == TERM_PREPARE) ++warp_prepares;
  else ++warp_commits;
  return true;
}

extern "C" __global__ void tc_native_wal_warp_sign_enable(uint32_t phases, uint32_t detached, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
#if TC_TERM_NODISK
  // With the ring, the vote is acknowledged in the turn that stages it: the signature is made
  // inline by the owner's first warp on any validator; a detached signer could never be ready.
  if (ring) {
    warp_sign = !detached && phases <= 3 && live.who < N && !offered ? phases : 0;
    detached_sign = false;
    *out = warp_sign;
    return;
  }
#endif
  warp_sign = detached <= 1 && phases <= 3 && box &&
    (live.who == 2 || live.who == 3) && !offered ? phases : 0;
  detached_sign = warp_sign && detached;
  *out = warp_sign | (uint32_t(detached_sign) << 8);
}

extern "C" __global__ void tc_native_wal_warp_sign_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = warp_signed;
  out[1] = warp_used;
  out[2] = warp_missed;
  out[3] = warp_sign_ns;
  out[4] = warp_prepares;
  out[5] = warp_commits;
  out[6] = ticket_offered;
  out[7] = ticket_busy;
}
#endif

TC_FN void poll() {
  if (observed==offered || live.tx_tail-live.tx_head>=OUTBOX) return;
  uint64_t seq=cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(box->completed).load(cuda::memory_order_acquire);
  if (seq==observed) return;
  if (seq!=offered || !seq || beyond(seq)) {live.error=107;return;}
  journal::Ack ack{};ack.sequence=seq;
  copy32(ack.hash,box->footer);
  const auto bad=live.bad_acks;
  // The ordinary GPUseal/body test can hold this exact PREPARE token.
  // On hold the WAL is still pending and cannot expose a subsequent record.
  accept_wal_ack(ack);
  if (live.bad_acks!=bad) {live.error=107;return;}
  observed=seq;
  stamp(seq)[2]=now_ns();
}
TC_FN void offer() {
  auto& log=endpoints[live.who].wal.log;
  __shared__ uint32_t count;
  if (!threadIdx.x) {
    count=0;
    if (!live.error && log.pending && log.expected.sequence!=offered) {
      if (observed!=offered || log.expected.sequence!=offered+1 ||
          beyond(log.expected.sequence) || log.length<32 || log.length>sizeof(box->bytes)) live.error=107;
      else {
        count=log.length;
        stamp(log.expected.sequence)[0]=now_ns();
      }
    }
  }
  __syncthreads();
  if (!count) return;
  const uint32_t n=count;
  auto* dst=reinterpret_cast<uint32_t*>(box->bytes);
  for (uint32_t i=threadIdx.x;i<n/4;i+=blockDim.x) {
    uint32_t v;memcpy(&v,log.bytes+i*4,4);dst[i]=v;
  }
  for (uint32_t i=n/4*4+threadIdx.x;i<n;i+=blockDim.x) box->bytes[i]=log.bytes[i];
  __threadfence_system();
  __syncthreads();
  if (!threadIdx.x) {
    box->length=n;
    offered=log.expected.sequence;
#if TC_CB_TERM_INLINE_WAL_PREPARE
    const auto phase = TermPhase(live.io_phase);
    if (detached_sign && (phase == TERM_PREPARE || phase == TERM_COMMIT) &&
        (warp_sign & uint32_t(phase))) offer_detached_sign(offered, phase);
#endif
    cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(box->offered).store(offered,cuda::memory_order_release);
    stamp(offered)[1]=now_ns();
  }
#if TC_CB_TERM_INLINE_WAL_PREPARE
  const auto phase = TermPhase(live.io_phase);
  if (!detached_sign && (phase == TERM_PREPARE || phase == TERM_COMMIT) &&
      (warp_sign & uint32_t(phase)) && blockDim.x >= 32 && threadIdx.x < 32) {
    __syncwarp();
    sign_offered_vote(log.expected.sequence, phase);
  }
#endif
}
#if TC_TERM_NODISK
// ---- TC_TERM_NODISK: write the record to the ring, fence, publish, then acknowledge it here ----
__device__ uint64_t nd_deferred;  // acknowledgements put off to a later point of the turn (outbox full)
TC_FN void nd_offer() {
  auto& log=endpoints[live.who].wal.log;
  __shared__ uint32_t count;
  if (!threadIdx.x) {
    count=0;
    if (!live.error && log.pending && log.expected.sequence!=offered) {
      if (observed!=offered || log.expected.sequence!=offered+1 || beyond(log.expected.sequence) ||
          (!RANGE_RING_ON && log.expected.sequence>ring_slots) || log.length<32 || log.length>RING_SLOT-4) live.error=107;
      else {
        count=log.length;
        stamp(log.expected.sequence)[0]=now_ns();
      }
    }
  }
  __syncthreads();
  if (!count) return;
  const uint32_t n=count;
  const uint64_t sequence=log.expected.sequence;
  uint8_t* slot=ring_slot(sequence);
  auto* dst=reinterpret_cast<uint32_t*>(slot+4);
  for (uint32_t i=threadIdx.x;i<n/4;i+=blockDim.x) {
    uint32_t v;memcpy(&v,log.bytes+i*4,4);dst[i]=v;
  }
  for (uint32_t i=n/4*4+threadIdx.x;i<n;i+=blockDim.x) slot[4+i]=log.bytes[i];
  if (!threadIdx.x) *reinterpret_cast<uint32_t*>(slot)=n;  // little-endian, as the vote file's slots
  __threadfence_system();
  __syncthreads();
  if (!threadIdx.x) {
    offered=sequence;
    cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(ring->written).store(sequence,cuda::memory_order_release);
    // The release orders the slot's bytes before `written`, not `written` before what follows: without this fence
    // the next record's slot bytes (on the range ring, the slot of record sequence + 1 - slots) could reach the host
    // before `written` = sequence does, and the writer's lap check (nodisk_vote.c `lapped`, which relies on "the card
    // starts record s + slots only after publishing s + slots - 1") could pass over a torn copy.
    __threadfence_system();
    stamp(sequence)[1]=now_ns();
  }
#if TC_CB_TERM_INLINE_WAL_PREPARE
  const auto phase = TermPhase(live.io_phase);
  if ((phase == TERM_PREPARE || phase == TERM_COMMIT) && (warp_sign & uint32_t(phase)) &&
      blockDim.x >= 32 && threadIdx.x < 32) {
    __syncwarp();
    sign_offered_vote(sequence, phase);
  }
#endif
  __syncthreads();
}
// Owner thread 0. The same checks as the storage acknowledgement path (poll), with the record's own
// footer as the token: the journal advances, and the vote is signed and queued, in this turn.
TC_FN void nd_ack() {
  if (observed==offered) return;
  if (live.tx_tail-live.tx_head>=OUTBOX) { ++nd_deferred; return; }
  const auto& log=endpoints[live.who].wal.log;
  if (!log.pending || log.expected.sequence!=offered) { live.error=107; return; }
  journal::Ack ack{}; ack.sequence=offered;
  copy32(ack.hash,log.expected.hash);
  const auto bad=live.bad_acks;
  accept_wal_ack(ack);
  if (live.bad_acks!=bad) { live.error=107; return; }
  observed=offered;
  stamp(offered)[2]=now_ns();
}
extern "C" __global__ void tc_native_wal_attach_ring(Ring* mapping,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  *out=0;
  // The range ring: live.count is OPEN_COUNT for the whole term; the vote ring holds 2R records (R configured slots).
  const uint64_t need=2ull*range_ring::configured(live.count);
  if (live.who>=N || !mapping || box || ring || !live.count || mapping->slots<need ||
      endpoints[live.who].wal.log.pending || endpoints[live.who].wal.log.stable.sequence) return;
  ring=mapping;ring_slots=mapping->slots;*out=1;
}
extern "C" __global__ void tc_native_wal_ring_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=ring!=nullptr; out[1]=offered; out[2]=observed; out[3]=nd_deferred;
}
#endif
extern "C" __global__ void tc_native_wal_attach(Box* mapping,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  *out=0;
  if (live.who>=N || !mapping || box || endpoints[live.who].wal.log.pending ||
      endpoints[live.who].wal.log.stable.sequence) return;
#if TC_TERM_NODISK
  if (ring) return;
#endif
  box=mapping;*out=1;
}
extern "C" __global__ void tc_native_wal_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=offered;out[1]=observed;out[2]=endpoints[live.who].wal.log.stable.sequence;
#if TC_CB_TERM_RANGE_RING
  // Ring: the latest 2R records (R = range_ring::slots), record s in row (s - 1) % 2R (the host's vote ring).
  if (RANGE_RING_ON) {
    const uint64_t cap=2ull*range_ring::slots, n=observed>cap ? cap : observed;
    for (uint64_t seq=observed-n+1;seq<=observed;++seq) for (uint32_t k=0;k<3;++k) out[3+((seq-1)%cap)*3+k]=stamp(seq)[k];
    return;
  }
#endif
  for (uint32_t j=0;j<observed;++j) for (uint32_t k=0;k<3;++k) out[3+j*3+k]=stamps[j][k];
}
}
