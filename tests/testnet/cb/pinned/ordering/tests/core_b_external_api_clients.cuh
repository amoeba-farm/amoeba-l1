// Included inside api_source (core_b_external_api_source.cuh) after its arena and repair state.
// With TC_OPEN_CLIENTS=1 the leader takes API
// datagrams from any source address and answers each request at the address it came from (the sender the
// host bridge records in every inbound record header: addr and port, network order), not at peer slot 5.
// TC_OPEN_CLIENTS=0 (the default) keeps the one registered client, peer slot 5, exactly as before.
// Only addressing changes here: the reply rows, their format and their order are the same.
#ifndef TC_OPEN_CLIENTS
#define TC_OPEN_CLIENTS 0
#endif
#if TC_OPEN_CLIENTS && !TC_CB_TERM_ARRIVAL
#error "TC_OPEN_CLIENTS needs arrival sequencing (TC_CB_TERM_ARRIVAL): clients cannot share client-chosen slots"
#endif

namespace open_clients {
// A client: addr | port << 32, both as the bridge recorded them (network order); 0 names none.
TC_FN uint64_t client(uint32_t addr, uint32_t port_word) {
  return uint64_t(addr) | (uint64_t(port_word & 0xffff) << 32);
}
TC_FN uint32_t client_addr(uint64_t c) { return uint32_t(c); }
TC_FN uint16_t client_port(uint64_t c) { return uint16_t(c >> 32); }
}  // namespace open_clients

// Whether a datagram from (addr, port word of the record header) is an API client's. Closed: peer slot 5's
// address and source port only (the trunk's rule at every receive site).
TC_FN bool api_sender(const tc_wire_peer& peer, [[maybe_unused]] uint32_t addr, [[maybe_unused]] uint32_t port_word) {
#if TC_OPEN_CLIENTS
  return true;
#else
  return (peer.flags & TC_WIRE_PEER_PRESENT) && peer.addr == addr && peer.src_port[1] == (port_word & 0xffff);
#endif
}

#if TC_OPEN_CLIENTS
namespace open_clients {
// The return address of every placed request, by its slot (range k, row): the rows of range k live in
// `to[k % SLOTS]` while `owner[k % SLOTS] == k + 1`. A range claims its slot when its first request is
// placed; replies leave after COMMIT, a few ranges behind placement (the ordering ring is 8 open ranges and
// the outbox 8), so a live reply always finds its own range. A repair of a range whose slot a newer range
// took finds no client and sends nothing (128 ranges back, the default reply repair ring's depth).
constexpr uint32_t SLOTS = MAX_RANGES < 128 ? MAX_RANGES : 128;
__device__ uint64_t to[SLOTS][api::RECORDS];
__device__ uint32_t owner[SLOTS];
// Rows of slot k % SLOTS with a repair answer queued (one bit a row; a row is one client's, so a bit is that
// client's ask for it): a repeated probe merges into what is queued instead of queueing the frame again.
__device__ uint32_t row_queued[SLOTS][api::RECORDS / 32];
// The sender of the datagram the scalar receiver (api_source::receive) is handling; the grid receiver reads
// each datagram's own record header instead.
__device__ uint64_t sender;

TC_FN void claim(uint32_t k) {
  auto& slot = owner[k % SLOTS];
  if (slot != k + 1) {
    for (uint32_t w = 0; w < api::RECORDS / 32; ++w) row_queued[k % SLOTS][w] = 0;  // the older range's asks
    slot = k + 1;
  }
}
TC_FN void note(uint32_t k, uint32_t row, uint64_t c) {
  claim(k);
  to[k % SLOTS][row] = c;
}
// Rows [row, row + count) of range k came from client c (one warp; every lane calls it).
TC_FN void note_lanes(uint32_t k, uint32_t row, uint32_t count, uint64_t c, uint32_t lane) {
  if (!lane) claim(k);
  for (uint32_t j = lane; j < count; j += 32) to[k % SLOTS][row + j] = c;
}
TC_FN uint64_t of(uint32_t k, uint32_t row) {
  return owner[k % SLOTS] == k + 1 ? to[k % SLOTS][row] : 0;
}

// Reply repair (TC/api-repair/v1) with open clients: each queued frame carries its asker, who gets only its
// own rows of that frame; no pending-frame merge (two clients may ask for the same frame), and a probe's
// floor is not kept (one client's floor would refuse another's repairs).
__device__ uint64_t repair_to[REPAIR_QUEUE];
}  // namespace open_clients
#endif

// A probe names row `row` of range k as the asker's proof (its signed identity). With open clients the row
// must also be the asker's own.
TC_FN bool repair_asker_holds([[maybe_unused]] uint32_t k, [[maybe_unused]] uint32_t row) {
#if TC_OPEN_CLIENTS
  return open_clients::of(k, row) == open_clients::sender;
#else
  return true;
#endif
}
// How many ranges before the probed one the proof row is (bits 24-31 of a close-mode probe's `first`):
// closed, 0 or 1 (bit 24; bits 25-31 zero); open, 0-255, since the asker's nearest earlier row may be several
// ranges back when other clients' ranges lie between. UINT32_MAX: malformed.
TC_FN uint32_t repair_back(uint32_t first) {
#if TC_OPEN_CLIENTS
  return first >> 24;
#else
  return (first >> 25) ? UINT32_MAX : (first >> 24) & 1;
#endif
}
TC_FN void repair_raise_floor([[maybe_unused]] uint32_t floor) {
#if !TC_OPEN_CLIENTS
  repair_floor = max(repair_floor, floor);
#endif
}
#if TC_OPEN_CLIENTS
namespace open_clients {
// Rows of frame `index` of range k that are client c's: [*first, *first + *count) bounds the frame.
TC_FN void frame_rows(uint32_t k, uint32_t index, uint32_t* first, uint32_t* count) {
  *first = index * result_packet_rows();
  const uint32_t n = repair_count(k);  // a repaired range's slot may be a newer range's (range ring)
  *count = *first < n ? min(result_packet_rows(), n - *first) : 0;
}
// Mark (queue) or clear (answered) c's rows of the frame; returns how many of c's rows were not marked before.
TC_FN uint32_t mark_rows(uint32_t k, uint32_t index, uint64_t c, bool queue) {
  if (owner[k % SLOTS] != k + 1) return 0;
  uint32_t first, count, fresh = 0;
  frame_rows(k, index, &first, &count);
  auto* bits = row_queued[k % SLOTS];
  for (uint32_t r = first; r < first + count; ++r) {
    if (to[k % SLOTS][r] != c) continue;
    const uint32_t bit = 1u << (r % 32);
    if (queue) { fresh += !(bits[r / 32] & bit); bits[r / 32] |= bit; }
    else bits[r / 32] &= ~bit;
  }
  return fresh;
}
}  // namespace open_clients
#endif
// Queue frame `index` of range k for a repair answer. Returns false when the queue is full.
// Open clients: a probe queues a frame only when it
// holds rows of the asker's not already queued for it, so one probe's work is at most its frames' own rows of the
// asker's, once, and repeating it adds nothing until those are answered.
TC_FN bool repair_enqueue(uint32_t k, uint32_t index) {
  if (repair_head - repair_tail >= REPAIR_QUEUE) return false;
#if TC_OPEN_CLIENTS
  if (!open_clients::mark_rows(k, index, open_clients::sender, true)) {
    ++repair_merged;
    return true;
  }
  open_clients::repair_to[repair_head & (REPAIR_QUEUE - 1)] = open_clients::sender;
#else
  auto& pending = repair_pending[repair_row(k)][index];
  if (pending) return true;
  pending = 1;
#endif
  repair_queue[repair_head++ & (REPAIR_QUEUE - 1)] = decltype(repair_queue[0])(k) * FRAMES_PER_RANGE + index;
  return true;
}

#if TC_OPEN_CLIENTS
// The scalar sender of committed reply rows, one datagram per run of rows from one client, to that client
// (core_b_external_api_clients_tx.cuh).
TC_FN bool put_replies(uint32_t k, uint32_t first, uint32_t count, const api::Result* records,
                       const uint8_t* body_root, uint32_t shift, uint32_t* refused, uint64_t only);
#endif
