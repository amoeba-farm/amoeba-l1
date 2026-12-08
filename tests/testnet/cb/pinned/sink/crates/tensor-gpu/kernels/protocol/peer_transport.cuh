#pragma once
#include "fragments.cuh"
#ifdef TC_ROUND_TIMING
#include "../runtime/round_trace.cuh"  // the body part stamps (BODY_SENT, BODY_TAKEN), record section 31
#endif
#if defined(TC_GPUNETIO) && !TC_GPUNETIO
#include "../net/no_gpunetio.cuh"  // production: no NVIDIA DOCA (the UDP bridge carries the packets)
#else
#include "../net/gpunetio.cuh"
#endif
#if TC_BODY_ASKS_HEADER || TC_HEADER_FIRST
#if !TC_PROPOSAL_FRAGMENTS
#error "TC_BODY_ASKS_HEADER and TC_HEADER_FIRST name proposal headers (TC_PROPOSAL_FRAGMENTS)"
#endif
#include "proposal_fragments.cuh"
namespace tc::transport {
// A proposal header message: messages.cuh's header (kind COMMAND_MESSAGE = 4 at byte 52), then the header form
// (u32 64, command_fragments.cuh), the header its last bytes.
TC_FN bool want_head_message(const uint8_t* m, uint32_t length) {
  return length >= 64 + proposal::HEADER_BYTES && auth::read32(m + 52) == 4 &&
         auth::read32(m + 56) == proposal::PROPOSAL_HEADER_RECORD;
}
}
#endif

namespace tc::transport {
// A GPU-owned retransmission transport over the actual GPUNetIO queue calls.
// Slots/Bytes are caller-supplied storage allocations, not consensus or trading
// limits. Messages remain in their semantic slot until the protocol replaces
// them. There is no host packet scheduler or assumed lossless Ethernet queue.
// A slot's `later` word: bit 0 the class (queue); bit 1 set while a
// retransmission attempt of the slot is set aside part way (send), its place
// in bits 8..15 (destination) and 16..47 (fragment); while the message is
// fresh, bit 2 and bits 48..55 (its first destination, queue).
constexpr uint64_t LATER_CLASS = 1, LATER_SAVED = 2, LATER_FIRST_SENT = 4;
constexpr uint32_t LATER_FIRST_SHIFT = 48;
template<uint32_t Bytes> struct Outgoing {
  uint8_t bytes[Bytes], id[32];
  uint32_t length;
  uint64_t destinations, retry_due, retry_round;
  // When this message was queued (Endpoint::queued, counting): fresh
  // messages leave oldest first, so a sender's messages leave in the order made.
  // `later`: bit 0 the message's class (queue). 0: protocol traffic
  // (proposals, votes, certificates, timeouts, fetches); 1: traffic that waits
  // behind it (tentative receipts: docs/receipts.md). Above it,
  // a retransmission attempt's place while set aside (send, LATER_SAVED).
  // While the message is fresh, bits 48..55 name a destination that has its
  // first attempt before the others (queue's `first`, plus one; 0 for none)
  // and bit 2 says that attempt is over (LATER_FIRST_SENT). Formerly padding.
  uint64_t queued, later;
#if TC_BRIDGE_HAVE
  // The bridge's selective repeat (docs/runtime.md): per destination,
  // the fragments that destination reported holding of this message's partial copy (a HAVE
  // frame). A retransmission attempt skips them, except every HAVE_FULL_EVERY-th round, which
  // resends the whole message (a receiver that lost its partial copy still completes).
  uint64_t have[8];
#endif
};
template<uint32_t Bytes> struct Incoming {
  Reassembly<Bytes> assembly;
  uint64_t touched;
#if TC_BRIDGE_HAVE
  // The fragments held when this receiver last reported them (HAVE), and duplicates since.
  uint32_t have_reported, have_dups;
#endif
#if defined(TC_NODE_TIME) && TC_NODE_TIME
  // Agreed node time (docs/oracle.md):
  // the receiver's clock (Endpoint::rx_clock_ms) when this assembly's first
  // fragment was received; 0: no fresh clock then.
  uint64_t first_ms;
#endif
};
#ifndef TC_TRANSPORT_ASSEMBLIES
// Partial messages kept per peer (an allocation): a third message from the same peer evicts the
// oldest partial one. The bridge's loss runs (docs/runtime.md) set more.
#define TC_TRANSPORT_ASSEMBLIES 2
#endif
template<uint32_t Peers, uint32_t Bytes, uint32_t Slots, uint32_t Assemblies = TC_TRANSPORT_ASSEMBLIES>
struct Endpoint {
  static_assert(Peers && Peers <= 64 && Slots && Assemblies, "explicit transport allocation");
#ifdef TC_TEST_RING_SLOTS
  // Test build only: a deeper simulated NIC
  // ring, TC_TEST_RING_SLOTS frames each way (a power of two, at most 64).
  net::PacketTxQueue<Frame,TC_TEST_RING_SLOTS> tx;
  net::PacketRxQueue<Frame,TC_TEST_RING_SLOTS> rx;
#else
  net::PacketTxQueue<Frame,4> tx;
  net::PacketRxQueue<Frame,4> rx;
#endif
  Outgoing<Bytes> outgoing[Slots];
#if TC_S5B_SLOT_MASK
  // Bit i: outgoing[i] holds a message (length != 0); kept by slot_mark at
  // every write of a length.
  uint64_t occupied[(Slots + 63) / 64];
#endif
  Incoming<Bytes> incoming[Peers][Assemblies];
  Frame frame;
  uint32_t identity, send_slot, destination, fragment, ready_peer, ready_slot;
  uint64_t received_frames, sent_frames, completed_messages, rejected_frames;
  uint64_t send_due;
  uint64_t queued; // messages queued so far (Outgoing::queued)
  uint64_t retry_turn; // 1 after a fresh message's attempt: a due retransmission goes next
  // Where the message now ready sits in this endpoint's receive ring: the
  // SDK's own count of completions consumed from the ring (cqe_ci) when the
  // frame that completed the message was read. The ring slot is this number
  // masked; the number itself never repeats while the ring lives. It is the
  // position the protocol names for a request.
  uint64_t ready_sequence;
  uint32_t failed;
  // 1 after a class-0 message's fresh attempt: a waiting class-1 message's
  // first frame goes next (send). In what was the structure's tail padding.
  uint32_t later_turn;
  // Bundles (the receipt-flow record, 14 November): bundle_slot is the slot a
  // bundle is built in (S: none, so no bundles); part_offset, while a bundle
  // received is being handed out part by part, where its next part starts
  // (0: none), and part_ready, that part is due at the next receive. Counts:
  // bundles sent and messages they carried.
  // turn_firsts: first attempts (client copies) in the class-1 turn under
  // way; turn_firsts_max: the most in one turn so far. Counts only, never
  // read by the protocol; the two halves of what was bundle_pad.
  uint32_t bundle_slot, part_offset, part_ready;
  uint16_t turn_firsts, turn_firsts_max;
  uint64_t bundles_sent, bundled_messages;
#if TC_BRIDGE_HAVE
  Frame have_frame;              // a HAVE frame being built (never the receive buffer `frame`)
  uint64_t haves_sent, haves_taken;
#endif
#if TC_TX_CREDIT
  // TC_TX_CREDIT: per peer, the frames this endpoint may
  // still send it in retransmissions: the free receive slots that peer reported in its last HAVE (each HAVE
  // carries them in its one payload byte), less the retransmission frames sent it since. Counts: completion
  // HAVEs sent, retransmission frames held back for want of credit (the old spacing then applies).
  uint32_t credit[8];
  uint64_t acks_sent, credit_waits;
  // The window (section 23): frames sent to each peer (tx_to), the count that peer last reported taking from
  // this endpoint (acked_to) and when (acked_at, protocol ticks); frames taken from each peer (rx_from) and the
  // count last reported to it (rx_reported). A retransmission frame goes to a peer only while fewer than
  // TX_WINDOW frames to it are unreported, so a resend never outruns what the receiver takes in.
  uint64_t tx_to[8], acked_to[8], acked_at[8], rx_from[8], rx_reported[8];
  uint64_t credits_sent, credits_taken;
  Frame credit_frame;
#endif
#if TC_S5C_RETRY_CURSOR
  // S5c (19 November): where the round robin over due retransmissions goes on
  // from (the last slot a retransmission was chosen in), apart from send_slot,
  // which every fresh message moves.
  uint64_t retry_cursor;
#endif
#if defined(TC_NODE_TIME) && TC_NODE_TIME
  // Agreed node time: the owner's clock (ms; 0 without a fresh one), set by the
  // owner before it receives; the ready message's first fragment's receipt time
  // (Incoming::first_ms), until it is consumed. Never sent, never signed.
  uint64_t rx_clock_ms, ready_first_ms;
#endif
};
// A bundle is transport framing only: messages that wait for the same
// destinations travel in one message, BUNDLE_DOMAIN, a u32 count, then each
// message as a u32 length and its bytes. The receiver hands each part to its
// caller as if it had arrived alone (receive, consume); nothing is signed or
// checked here, the caller checks every part as it checks any message.
constexpr uint32_t BUNDLE_HEAD = 20, BUNDLE_PART = 4;
TC_FN bool bundle_domain(const uint8_t* b, uint32_t size) {
  const uint8_t d[16] = "TC/bundle/v1";
  if (size < BUNDLE_HEAD) return false;
  for (unsigned i = 0; i < 16; ++i) if (b[i] != d[i]) return false;
  return true;
}
// S5b (TC_S5B_SLOT_MASK): the occupied-slot mask and the iteration over it.
// TC_SLOTS_FROM(e, i): the first occupied slot at or after i (S: none); every
// slot from i when the switch is off, so `for (i = TC_SLOTS_FROM(e, 0); i < S;
// i = TC_SLOTS_FROM(e, i + 1))` is the old loop then.
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN void slot_mark(Endpoint<P,B,S,A>& e, uint32_t i) {
#if TC_S5B_SLOT_MASK
  if (i >= S) return;
  const uint64_t bit = uint64_t(1) << (i & 63);
  if (e.outgoing[i].length) e.occupied[i >> 6] |= bit; else e.occupied[i >> 6] &= ~bit;
#else
  (void)e; (void)i;
#endif
}
#if TC_S5B_SLOT_MASK
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN unsigned occupied_from(const Endpoint<P,B,S,A>& e, unsigned i) {
  if (i >= S) return S;
  unsigned w = i >> 6; uint64_t bits = e.occupied[w] & (~uint64_t(0) << (i & 63));
  for (;;) {
    if (bits) { const unsigned at = (w << 6) + unsigned(__ffsll((long long)bits)) - 1; return at < S ? at : S; }
    if (++w >= (S + 63) / 64) return S;
    bits = e.occupied[w];
  }
}
#define TC_SLOTS_FROM(e, i) occupied_from(e, i)
#else
#define TC_SLOTS_FROM(e, i) (i)
#endif
#if TC_BRIDGE_HAVE
// Selective repeat (section 14 of the bridge record): every HAVE_FULL_EVERY-th retransmission
// round of a message is whole; a receiver reports what it holds of a partial message after this
// many duplicate fragments without progress (or at once when it has progressed since its last report).
constexpr uint64_t HAVE_FULL_EVERY = 4;
constexpr uint32_t HAVE_DUPS = 8;
#endif
#if TC_TX_CREDIT
#if !TC_BRIDGE_HAVE
#error "TC_TX_CREDIT builds on the HAVE frames (TC_BRIDGE_HAVE)"
#endif
// A retransmission round that ignores HAVE: every TX_FULL_EVERY-th instead of every HAVE_FULL_EVERY-th (a HAVE
// now replaces the held mask, so a peer that lost its partial copy is resent everything once it reports again;
// full rounds every 16th were most of the duplicates in the first window runs), never to a peer that reported
// the message whole.
constexpr uint64_t TX_FULL_EVERY = 64;
constexpr uint32_t TX_CREDIT_START = 16;
// Unreported frames allowed in flight to one peer before a retransmission frame waits; a receiver reports every
// TX_REPORT_EVERY frames it takes from a peer; a window whose reports stopped for TX_RESYNC_TICKS is reopened
// (the frames in flight were lost).
constexpr uint64_t TX_WINDOW = 16, TX_REPORT_EVERY = 8, TX_RESYNC_TICKS = 50;
// The free receive slots of an endpoint's own ring (the credit it grants in a HAVE), at most 255.
template<typename Q> TC_FN uint32_t rx_free(const Q& r) {
  const uint64_t used = r.produced - r.copied, cap = r.sdk.pkt_num;
  const uint64_t f = used >= cap ? 0 : cap - used;
  return f > 255 ? 255u : uint32_t(f);
}
#endif
#if TC_HEADER_FIRST
__device__ unsigned long long tc_header_first;  // fresh proposal headers chosen first (TC_HEADER_FIRST)
#endif
#if TC_TX_KINDS
// TC_TX_KINDS (diagnostic, off): per endpoint identity (the
// links 0..7, the small checkpoint links 8..15) and message kind (messages.cuh byte 52; 24 a proposal body part,
// 25 a proposal header, 26 a bundle): [0] frames sent in a first attempt, [1] frames sent in a retransmission,
// [2] messages completed here, [3] fragments taken that were duplicates. tc_tx_from[receiver][source]: messages
// completed by sender.
__device__ unsigned long long tc_tx_kinds[16][32][4];
__device__ unsigned long long tc_tx_from[16][8];
TC_FN uint32_t tx_kind(const uint8_t* m, uint32_t n) {
  if (n >= 20 && m[0] == 'T' && m[1] == 'C' && m[2] == '/' && m[3] == 'b') return 26;
  if (n < 60) return 31;
  const uint32_t k = auth::read32(m + 52);
  if (k == 4) { const uint32_t f = auth::read32(m + 56); if (f == 65) return 24; if (f == 64) return 25; }
  return k < 24 ? k : 31;
}
#endif
#if TC_BODY_ASKS_HEADER
// TC_BODY_ASKS_HEADER (off by default): a receiver holding
// body parts of a node with no header asks that node's sender for the header at once (want_header), at most
// once per node per WANT_HEADER_TICKS; the sender makes that header message due now (receive). Counts: 0 asks
// sent, 1 asks taken, 2 headers made due, 3 asks not sent (no TX room).
constexpr uint64_t WANT_HEADER_TICKS = 20;
__device__ unsigned long long tc_want_counts[4];
__device__ Frame tc_want_frame;
__device__ uint8_t tc_want_hash[32];
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN bool want_header(Endpoint<P,B,S,A>& e, uint32_t peer, const uint8_t hash[32]) {
  const uint8_t one = 0; uint32_t length = 0;
  if (peer >= P || e.failed || !net::tx_space(e.tx) || !encode(tc_want_frame, &one, 1, hash, 0, e.identity+1, peer+1, length)) {
    ++tc_want_counts[3]; return false;
  }
  const uint8_t wd[16] = "TC/want-head/v1"; uint8_t* wb = tc_want_frame.bytes;
  for (unsigned k = 0; k < 16; ++k) wb[42+k] = wd[k];
  if (!net::post(e.tx, tc_want_frame, length)) { ++tc_want_counts[3]; return false; }
  net::submit(e.tx); ++e.sent_frames; ++tc_want_counts[0];
  return true;
}
#endif
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN void init(Endpoint<P,B,S,A>& e, uint32_t identity, uint32_t queue_capacity = 4) {
  // A one-slot queue is useful for exercising TX ownership/backpressure.
#ifdef TC_TEST_RING_SLOTS
  e.failed = identity >= P || !queue_capacity || queue_capacity > TC_TEST_RING_SLOTS || (queue_capacity & (queue_capacity-1));
#else
  e.failed = identity >= P || !queue_capacity || queue_capacity > 4 || (queue_capacity & (queue_capacity-1));
#endif
  if (e.failed) return;
  e.identity = identity; e.send_slot = e.destination = e.fragment = 0;
  e.ready_peer = P; e.ready_slot = A;
  e.received_frames = e.sent_frames = e.completed_messages = e.rejected_frames = 0;
  e.send_due = 0; e.ready_sequence = 0; e.queued = e.retry_turn = 0; e.later_turn = 0;
  e.bundle_slot = S; e.part_offset = e.part_ready = 0; e.turn_firsts = e.turn_firsts_max = 0; e.bundles_sent = e.bundled_messages = 0;
#if TC_BRIDGE_HAVE
  e.haves_sent = e.haves_taken = 0;
#endif
#if TC_TX_CREDIT
  for (auto& c : e.credit) c = TX_CREDIT_START;
  e.acks_sent = e.credit_waits = 0;
  for (unsigned i = 0; i < 8; ++i) e.tx_to[i] = e.acked_to[i] = e.acked_at[i] = e.rx_from[i] = e.rx_reported[i] = 0;
  e.credits_sent = e.credits_taken = 0;
#endif
#if TC_S5C_RETRY_CURSOR
  e.retry_cursor = 0;
#endif
  net::init_tx(e.tx, queue_capacity, identity+101); net::init_rx(e.rx, queue_capacity);
  for (unsigned i = 0; i < S; ++i) {
    e.outgoing[i].length = 0; e.outgoing[i].retry_due = e.outgoing[i].retry_round = 0;
    e.outgoing[i].queued = e.outgoing[i].later = 0;
#if TC_BRIDGE_HAVE
    for (auto& h : e.outgoing[i].have) h = 0;
#endif
  }
#if TC_S5B_SLOT_MASK
  for (auto& w : e.occupied) w = 0;
#endif
  for (unsigned p = 0; p < P; ++p) for (unsigned i = 0; i < A; ++i) {
    reset(e.incoming[p][i].assembly); e.incoming[p][i].touched = 0;
#if TC_BRIDGE_HAVE
    e.incoming[p][i].have_reported = e.incoming[p][i].have_dups = 0;
#endif
#if defined(TC_NODE_TIME) && TC_NODE_TIME
    e.incoming[p][i].first_ms = 0;
#endif
  }
#if defined(TC_NODE_TIME) && TC_NODE_TIME
  e.rx_clock_ms = e.ready_first_ms = 0;
#endif
}
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
#if TC_S5C_FRAG_ID_CACHE
// `id_known` (S5c): the message's id when the caller already holds it (a
// fragment of a node this endpoint sent or received before: the same bytes).
TC_FN bool queue(Endpoint<P,B,S,A>& e, uint32_t slot, const uint8_t* bytes, uint32_t size, uint64_t destinations,
                  uint32_t later = 0, uint32_t first = P, const uint8_t* id_known = nullptr) {
#else
TC_FN bool queue(Endpoint<P,B,S,A>& e, uint32_t slot, const uint8_t* bytes, uint32_t size, uint64_t destinations,
                  uint32_t later = 0, uint32_t first = P) {
#endif
  if (slot >= S || !size || size > B || !destinations || (P < 64 && (destinations >> P)) || later > 1) return false;
  auto& out = e.outgoing[slot];
  if (out.length == size && out.destinations == destinations && (out.later & 1) == later && auth::equal(out.bytes,bytes,size)) return true;
  // `first` (a destination of this message, P for none): its first attempt
  // goes to that destination alone, before the others' (send).
  out.later = later | (first < P && (destinations >> first & 1) ? uint64_t(first + 1) << LATER_FIRST_SHIFT : 0);
#if TC_S5C_WIDE_COPY
  net::wide_copy(out.bytes, bytes, size);
#else
  for (unsigned i = 0; i < size; ++i) out.bytes[i] = bytes[i];
#endif
  out.length = size; out.destinations = destinations; out.retry_due = out.retry_round = 0; slot_mark(e, slot);
#if TC_BRIDGE_HAVE
  for (auto& h : out.have) h = 0;
#endif
  // A replacement, of a fresh message or of one being retransmitted, is a
  // fresh message queued now: it leaves after every message queued before it.
  out.queued = ++e.queued;
#if TC_S5C_FRAG_ID_CACHE
  if (id_known) for (unsigned i = 0; i < 32; ++i) out.id[i] = id_known[i];
  else message_id(out.bytes, size, out.id);
#elif defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { TC_LANE_T(3, size); message_id(out.bytes, size, out.id); }
#else
  message_id(out.bytes, size, out.id);
#endif
  // Already posted WQEs own separate buffers. Replacing an unsent semantic
  // message restarts its fragments; it never edits a NIC-owned source buffer.
  if (e.send_slot == slot) e.destination = e.fragment = 0;
  return true;
}
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN void erase(Endpoint<P,B,S,A>& e, uint32_t slot) {
  if (slot < S) { e.outgoing[slot].length = 0; slot_mark(e, slot); }
}
// A fresh message's first destination (P for none) and whether its attempt
// alone is still owed (the receipt-flow record, client first, 14 November).
template<uint32_t Bytes> TC_FN uint32_t first_destination(const Outgoing<Bytes>& o, uint32_t P) {
  const uint32_t f = uint32_t(o.later >> LATER_FIRST_SHIFT) & 0xff;
  return !o.retry_round && f && f <= P ? f - 1 : P;
}
template<uint32_t Bytes> TC_FN bool first_owed(const Outgoing<Bytes>& o, uint32_t P) {
  const uint32_t f = first_destination(o, P);
  return o.length && f < P && !(o.later & LATER_FIRST_SENT) && (o.destinations >> f & 1);
}
// The destinations of slot `slot` that have not had a first attempt of its
// message (counting what the protocol drops unsent; never read by the protocol).
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN uint64_t unsent_destinations(const Endpoint<P,B,S,A>& e, uint32_t slot) {
  if (slot >= S) return 0;
  const auto& o = e.outgoing[slot];
  if (!o.length || o.retry_round) return 0;
  const uint32_t f = first_destination(o, P);
  if (first_owed(o, P)) return o.destinations;
  uint64_t m = o.destinations;
  if (f < P) m &= ~(uint64_t(1) << f);
  if (e.send_slot == slot)                         // an attempt part way: who it has passed
    for (uint32_t d = 0; d < e.destination && d < P; ++d) m &= ~(uint64_t(1) << d);
  return m;
}
// Stop sending slot `slot`'s message to `receiver` (docs/receipts.md):
// the caller holds protocol evidence that this receiver has this exact
// message. Its other destinations are untouched; with none left the slot is
// empty. An attempt part way to that receiver goes on at the next destination
// from its first fragment, whether at the cursor or set aside (send).
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN void end_destination(Endpoint<P,B,S,A>& e, uint32_t slot, uint32_t receiver) {
  if (slot >= S || receiver >= P) return;
  auto& out = e.outgoing[slot];
  if (!out.length || !(out.destinations >> receiver & 1)) return;
  out.destinations &= ~(uint64_t(1) << receiver);
  if (!out.destinations) { out.length = 0; out.later &= 1; slot_mark(e, slot); return; }
  if (e.send_slot == slot && e.destination == receiver && e.fragment) { e.fragment = 0; ++e.destination; }
  if ((out.later & 2) && ((out.later >> 8) & 0xff) == receiver && (out.later >> 16))
    out.later = (out.later & 0xff) | (uint64_t(receiver + 1) << 8);
}
#if TC_S5C_DIAG_TX
// S5c diagnostic (item 3, tx): per endpoint identity (0-7) [send calls, send
// cycles, oldest_fresh calls, its cycles, due_retransmission calls, its
// cycles, gather cycles, occupied slots visited by oldest_fresh].
__device__ unsigned long long tc_tx_diag[8][8];
#endif
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN void send(Endpoint<P,B,S,A>& e, uint64_t now, bool fresh_only = false) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(18, 0);
#endif
#if TC_S5C_DIAG_TX
  const long long tx0 = clock64(); const unsigned txi = e.identity < 8 ? e.identity : 7;
  struct TxDiag { unsigned i; long long t; __device__ ~TxDiag() { atomicAdd(&tc_tx_diag[i][0], 1ull); atomicAdd(&tc_tx_diag[i][1], (unsigned long long)(clock64() - t)); } } tx_diag{txi, tx0};
#endif
  // fresh_only: post nothing but a frame of a message not yet sent once (a
  // turn's further frames, runtime send_all): retransmissions keep to one
  // frame a call, as before frames per turn were raised.
  if (e.failed) return;
  if (!net::poll(e.tx)) { e.failed = 1; return; }
  if (!net::tx_space(e.tx)) return;
  // One frame is posted a call. A fresh message (one not yet sent once) in
  // progress is finished first. Otherwise a fresh message goes before any
  // retransmission, and retransmissions take turns with fresh messages
  // (below). Nothing is dropped and no message is delayed for ever: a message
  // is fresh only until its first full attempt.
  //
  // Fresh messages leave in the order they were queued (11 November), within
  // each class (12 November): class 0, the protocol's own traffic, before class
  // 1 (tentative receipts), the classes taking turns after each class-0
  // message's attempt (docs/receipts.md).
  //
  // Retransmissions (12 November): an
  // attempt of a retransmission in progress no longer holds the link. Before,
  // it was finished first, one frame a call, and after each of its frames the
  // spacing below held every frame, fresh ones too: a leader's proposal of 28
  // frames, repeated for as long as its view lasted (nothing acknowledges it),
  // kept the window's receipts, and any fresh vote, waiting for dozens of
  // turns, and receipts not yet sent died with the view. Now a fresh message
  // may start between the frames of a retransmission attempt, which keeps its
  // place in its slot and goes on from there; the spacing holds only
  // retransmission frames. Fairness is as before (review of 11 November,
  // finding 6; of 12 November, finding 1), counted in frames: after each fresh
  // message's attempt, the next frame is a due retransmission's when there is
  // one, and that turn holds across a whole scheduler turn (a turn's further,
  // fresh-only frames start nothing new while it is owed). Bounds, counts not
  // timers: a fresh message waits at most for the fresh message in progress,
  // the fresh messages ahead of it (classes taking turns as above) and one
  // retransmission frame after each of those attempts; a due retransmission
  // posts at least one frame after each fresh attempt, and every frame when no
  // fresh message waits, its frames still spaced as before.
#if TC_S5C_DIAG_TX
  auto oldest_fresh_inner = [&]() {
#else
  auto oldest_fresh = [&]() {
#endif
    // Within a class, a message still owing its first destination's attempt
    // (queue's `first`) goes before the others' remaining attempts, oldest
    // first in each (the receipt-flow record, client first, 14 November).
    unsigned at[3] = {S, S, S};
    for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
      const auto& o = e.outgoing[i];
      const unsigned c = (o.later & LATER_CLASS) ? (first_owed(o, P) ? 2 : 1) : 0;
      if (o.length && !o.retry_round && now >= o.retry_due && (at[c] == S || o.queued < e.outgoing[at[c]].queued)) at[c] = i;
    }
    if (at[2] < S) at[1] = at[2];
#if TC_HEADER_FIRST
    // TC_HEADER_FIRST (off by default): a fresh proposal
    // message, its header and its body parts (u32 64 / 65 after the message header), leaves before anything else
    // fresh, receipt windows included, so followers hold the whole node before they take the window. (The header
    // alone already left first: the first quiet traces showed the window between it and the body.) Order within
    // the sends, nothing held: every other message keeps its place.
    {
      unsigned h = S;
      for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
        const auto& o = e.outgoing[i];
        if (o.length && !o.retry_round && !(o.later & LATER_CLASS) && now >= o.retry_due &&
            (want_head_message(o.bytes, o.length) ||
             (o.length >= 60 && auth::read32(o.bytes + 52) == 4 && auth::read32(o.bytes + 56) == proposal::PROPOSAL_FRAGMENT_RECORD)
#if TC_BATCH_WIRE
             || (o.length >= 60 && auth::read32(o.bytes + 52) == 4 && auth::read32(o.bytes + 56) == 66)  // S3: a reference part
#endif
             ) &&
            (h == S || o.queued < e.outgoing[h].queued)) h = i;
      }
      if (h < S) { ++tc_header_first; return h; }
    }
#endif
    return at[1] < S && (e.later_turn || at[0] == S) ? at[1] : at[0];
  };
#if TC_S5C_DIAG_TX
  auto oldest_fresh = [&]() {
    const long long s0 = clock64(); const unsigned r = oldest_fresh_inner();
    atomicAdd(&tc_tx_diag[txi][2], 1ull); atomicAdd(&tc_tx_diag[txi][3], (unsigned long long)(clock64() - s0));
    unsigned n = 0; for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) ++n;
    atomicAdd(&tc_tx_diag[txi][7], (unsigned long long)n);
    return r;
  };
#endif
  // A due retransmission: the one set aside part way first (the cursor's, or a
  // saved one), else round robin from the cursor.
#if TC_S5C_DIAG_TX
  auto due_retransmission_inner = [&]() {
#else
  auto due_retransmission = [&]() {
#endif
    const auto& cur = e.outgoing[e.send_slot];
    if (cur.length && cur.retry_round && now >= cur.retry_due && (e.destination || e.fragment)) return e.send_slot;
#if TC_S5B_SLOT_MASK
    // The same cyclic orders over the occupied slots: from the cursor, then
    // from the cursor's next (the cursor's own last).
    for (unsigned pass = 0; pass < 2; ++pass)
      for (unsigned i = TC_SLOTS_FROM(e, pass ? 0 : e.send_slot); i < (pass ? e.send_slot : S); i = TC_SLOTS_FROM(e, i + 1)) {
        const auto& o = e.outgoing[i];
        if (o.length && o.retry_round && now >= o.retry_due && (o.later & LATER_SAVED)) return i;
      }
#if TC_S5C_RETRY_CURSOR
    // S5c (19 November, the window drop reproduction): from the retransmission
    // cursor, not from send_slot. Every fresh message moved send_slot, so the
    // scan restarted below a due slot high in the table each time and found a
    // lower one first: a window kept in slot 16,383 was never sent again (M,
    // r104d: retry_due 473 at tick 2,040). Each due slot now has its turn.
#ifdef TC_BREAK_S5C_RETRY_CURSOR
    const unsigned from = 0; // broken build: the scan always starts at slot 0
#else
    const unsigned from = unsigned(e.retry_cursor < S ? e.retry_cursor : 0);
#endif
    for (unsigned pass = 0; pass < 2; ++pass)
      for (unsigned i = TC_SLOTS_FROM(e, pass ? 0 : from + 1); i < (pass ? from + 1 : S); i = TC_SLOTS_FROM(e, i + 1)) {
        const auto& o = e.outgoing[i];
        if (o.length && o.retry_round && now >= o.retry_due) { e.retry_cursor = i; return i; }
      }
#else
    for (unsigned pass = 0; pass < 2; ++pass)
      for (unsigned i = TC_SLOTS_FROM(e, pass ? 0 : e.send_slot + 1); i < (pass ? e.send_slot + 1 : S); i = TC_SLOTS_FROM(e, i + 1)) {
        const auto& o = e.outgoing[i];
        if (o.length && o.retry_round && now >= o.retry_due) return i;
      }
#endif
#else
    for (unsigned k = 0; k < S; ++k) {
      auto i = (e.send_slot + k) % S; const auto& o = e.outgoing[i];
      if (o.length && o.retry_round && now >= o.retry_due && (o.later & LATER_SAVED)) return i;
    }
    for (unsigned k = 1; k <= S; ++k) {
      auto i = (e.send_slot + k) % S; const auto& o = e.outgoing[i];
      if (o.length && o.retry_round && now >= o.retry_due) return i;
    }
#endif
    return S;
  };
#if TC_S5C_DIAG_TX
  auto due_retransmission = [&]() {
    const long long s0 = clock64(); const unsigned r = due_retransmission_inner();
    atomicAdd(&tc_tx_diag[txi][4], 1ull); atomicAdd(&tc_tx_diag[txi][5], (unsigned long long)(clock64() - s0));
    return r;
  };
#endif
  // Move the cursor to slot `at`: a retransmission attempt in progress at the
  // cursor keeps its place in its slot; a slot set aside goes on from its place.
  auto move_to = [&](unsigned at) {
    if (at == e.send_slot) return;
    auto& old = e.outgoing[e.send_slot];
    if (old.length && old.retry_round && (e.destination || e.fragment))
      old.later = (old.later & LATER_CLASS) | LATER_SAVED | (uint64_t(e.destination & 0xff) << 8) | (uint64_t(e.fragment) << 16);
    e.send_slot = at; auto& next = e.outgoing[at];
    if (next.later & LATER_SAVED) {
      e.destination = uint32_t(next.later >> 8) & 0xff; e.fragment = uint32_t(next.later >> 16);
      next.later &= LATER_CLASS;
    } else e.destination = e.fragment = 0;
  };
  // A message whose first destination has had its attempt, chosen for its
  // other destinations' attempt: every such message waiting for the same
  // destinations (oldest first, the chosen one among them) goes in one
  // bundle in bundle_slot, as many as its bytes hold. Each one carried ends
  // its fresh attempt as if sent alone (retransmissions stay its own); the
  // bundle is not retransmitted. One attempt, as the chosen message's was:
  // the classes' turns are as before. Fewer than two: no bundle.
#if TC_S5C_DIAG_TX
  auto gather_inner = [&](unsigned chosen) -> unsigned {
#else
  auto gather = [&](unsigned chosen) -> unsigned {
#endif
    const unsigned b = e.bundle_slot;
    if (b >= S || e.outgoing[b].length) return chosen;
    auto eligible = [&](const Outgoing<B>& o) {
      const uint32_t f = first_destination(o, P);
      return o.length && !o.retry_round && (o.later & LATER_CLASS) && f < P && (o.later & LATER_FIRST_SENT);
    };
    const auto& c = e.outgoing[chosen];
    if (!eligible(c) || (e.send_slot == chosen && (e.destination || e.fragment))) return chosen;
    const uint64_t to = c.destinations & ~(uint64_t(1) << first_destination(c, P));
    auto& out = e.outgoing[b];
    uint32_t used = BUNDLE_HEAD, parts = 0; uint64_t last = 0;
    for (;;) {                                             // oldest first, each once
      unsigned next = S;
      for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
        const auto& o = e.outgoing[i];
        if (i == b || !eligible(o) || o.queued <= last || (e.send_slot == i && (e.destination || e.fragment))) continue;
        if ((o.destinations & ~(uint64_t(1) << first_destination(o, P))) != to) continue;
        if (next == S || o.queued < e.outgoing[next].queued) next = i;
      }
      if (next == S) break;
      auto& o = e.outgoing[next]; last = o.queued;
      if (used + BUNDLE_PART + o.length > B) break;        // what the bundle's bytes hold
      out.bytes[used] = uint8_t(o.length); out.bytes[used+1] = uint8_t(o.length >> 8);
      out.bytes[used+2] = uint8_t(o.length >> 16); out.bytes[used+3] = uint8_t(o.length >> 24);
#if defined(TC_LANE_GATHER_COPY) && TC_LANE_GATHER_COPY && TC_S5C_WIDE_COPY
      net::wide_copy(out.bytes + used + BUNDLE_PART, o.bytes, o.length);  // By words (two slots: never overlapping)
#else
      for (uint32_t k = 0; k < o.length; ++k) out.bytes[used + BUNDLE_PART + k] = o.bytes[k];
#endif
      used += BUNDLE_PART + o.length; ++parts;
      o.later |= uint64_t(1) << 3;                         // carried (marked; settled below)
    }
    if (parts < 2) {
      for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) e.outgoing[i].later &= ~(uint64_t(1) << 3);
      return chosen;
    }
    const uint8_t d[16] = "TC/bundle/v1";
    for (unsigned k = 0; k < 16; ++k) out.bytes[k] = d[k];
    out.bytes[16] = uint8_t(parts); out.bytes[17] = uint8_t(parts >> 8); out.bytes[18] = uint8_t(parts >> 16); out.bytes[19] = uint8_t(parts >> 24);
    for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
      auto& o = e.outgoing[i];
      if (!(o.later & (uint64_t(1) << 3))) continue;
      // Its fresh attempt is the bundle's: from here on as after one.
      uint64_t mixed = auth::read64(o.id) ^ (++o.retry_round * 0x9e3779b97f4a7c15ull) ^ e.identity;
      mixed ^= mixed >> 30; mixed *= 0xbf58476d1ce4e5b9ull; mixed ^= mixed >> 27;
      uint64_t delay = 4*P + mixed%(16*P);
      o.retry_due = now > UINT64_MAX-delay ? UINT64_MAX : now+delay;
      o.later &= LATER_CLASS;
    }
    out.length = used; out.destinations = to; out.retry_due = out.retry_round = 0; out.later = LATER_CLASS; slot_mark(e, b);
#if TC_BRIDGE_HAVE
    for (auto& h : out.have) h = 0;
#endif
    out.queued = c.queued; message_id(out.bytes, used, out.id);
    ++e.bundles_sent; e.bundled_messages += parts;
    return b;
  };
#if TC_S5C_DIAG_TX
  auto gather = [&](unsigned chosen) -> unsigned {
    const long long s0 = clock64(); const unsigned r = gather_inner(chosen);
    atomicAdd(&tc_tx_diag[txi][6], (unsigned long long)(clock64() - s0));
    return r;
  };
#endif
  bool same_turn = false;  // the cursor's message goes on to its others (below)
  for (unsigned tries = 0; tries <= S; ++tries) {
    const auto& cur = e.outgoing[e.send_slot];
    if (same_turn) same_turn = false;
    else if (!(cur.length && !cur.retry_round && (e.destination || e.fragment))) {
      // No fresh message in progress: choose.
      const unsigned fresh = oldest_fresh();
      const unsigned retry = now >= e.send_due ? due_retransmission() : S;
      if (retry < S && (e.retry_turn || fresh == S)) {
        if (fresh_only) return;
        move_to(retry);
      } else if (fresh < S) move_to(gather(fresh));
      else return;
    }
    auto& out = e.outgoing[e.send_slot];
    // A fresh message's attempts: its first destination's alone, then the
    // others' (queue's `first`); a retransmission goes to every destination.
    const uint32_t first = first_destination(out, P); const bool owed = first_owed(out, P);
    const uint64_t to = owed ? uint64_t(1) << first : first < P ? out.destinations & ~(uint64_t(1) << first) : out.destinations;
    while (e.destination < P && !(to & (uint64_t(1) << e.destination))) ++e.destination;
#if TC_TX_CREDIT
    // A retransmission: a peer that reported the whole message is skipped; the fragments a peer reported
    // holding are skipped except in every TX_FULL_EVERY-th round.
    if (out.retry_round) {
      const uint32_t nf = count(out.length);
      const uint64_t all = nf >= 64 ? ~uint64_t(0) : (uint64_t(1) << nf) - 1;
      const bool full = !(out.retry_round % TX_FULL_EVERY);
      while (e.destination < P) {
        if ((to >> e.destination) & 1) {
          const uint64_t h = e.destination < 8 ? out.have[e.destination] : 0;
          if ((h & all) != all) {
            if (!full) while (e.fragment < nf && e.fragment < 64 && ((h >> e.fragment) & 1)) ++e.fragment;
            if (e.fragment < nf) break;
          }
        }
        ++e.destination; e.fragment = 0;
      }
    }
#elif TC_BRIDGE_HAVE
    if (out.retry_round && out.retry_round % HAVE_FULL_EVERY) {
      const uint32_t nf = count(out.length);
      while (e.destination < P) {
        if ((to >> e.destination) & 1) {
          const uint64_t h = e.destination < 8 ? out.have[e.destination] : 0;
          while (e.fragment < nf && e.fragment < 64 && ((h >> e.fragment) & 1)) ++e.fragment;
          if (e.fragment < nf) break;
        }
        ++e.destination; e.fragment = 0;
      }
    }
#endif
    if (e.destination < P) {
      if (fresh_only && out.retry_round) return;
      uint32_t length = 0;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
      bool posted_ok;
      { const bool enc = encode(e.frame, out.bytes, out.length, out.id, e.fragment, e.identity+1, e.destination+1, length);
        TC_LANE_T(24, length); posted_ok = enc && net::post(e.tx, e.frame, length); }
      if (!posted_ok) {
#else
      if (!encode(e.frame, out.bytes, out.length, out.id, e.fragment,
                  e.identity+1, e.destination+1, length) || !net::post(e.tx, e.frame, length)) {
#endif
        e.failed = 1; return;
      }
      net::submit(e.tx); ++e.sent_frames;
#ifdef TC_ROUND_TIMING
      // Section 31: the last frame of a body part's first attempt to this destination.
      if (!out.retry_round && e.fragment + 1 == count(out.length) && out.length >= 112 && auth::read32(out.bytes + 52) == 4 &&
          auth::read32(out.bytes + 56) == proposal::PROPOSAL_FRAGMENT_RECORD)
        ::tc::trace::log(::tc::trace::BODY_SENT, e.identity, e.destination, auth::read32(out.id),
                         uint64_t(auth::read32(out.bytes + 76)) << 32 | auth::read32(out.bytes + 108));
#endif
#if TC_TX_CREDIT
      if (e.destination < 8 && out.length > FRAGMENT_BYTES) ++e.tx_to[e.destination];  // bulk frames only (receive)
#endif
#if TC_TX_KINDS
      atomicAdd(&tc_tx_kinds[(e.identity & 7) + (B <= 4096 ? 8 : 0)][tx_kind(out.bytes, out.length)][out.retry_round ? 1 : 0], 1ull);
#endif
      if (out.retry_round) {
        // Space retry packets as well as whole attempts. With several busy
        // semantic slots, whole-message delays alone can all expire while
        // another slot is being sent, preserving a permanent collision.
        // This is GPU retransmission backoff, not an order-rate constraint.
        // It holds retransmission frames only (above).
        uint64_t jitter = auth::read64(out.id) ^ (e.sent_frames*0x9e3779b97f4a7c15ull) ^ e.identity;
        jitter ^= jitter>>30; jitter *= 0xbf58476d1ce4e5b9ull; jitter ^= jitter>>27;
#if TC_TX_CREDIT
        // While the peer has credit, the next retransmission frame may follow at once; without, the spacing
        // below (a peer that reports nothing still gets its trickle).
        uint64_t delay = 0;
        if (B > 4096 && e.destination < 8 && out.length > FRAGMENT_BYTES) {  // the links' bulk messages (receive counts those)
          const uint32_t d = e.destination;
          if (now - e.acked_at[d] > TX_RESYNC_TICKS && e.tx_to[d] > e.acked_to[d]) { e.acked_to[d] = e.tx_to[d]; e.acked_at[d] = now; }
          if (e.tx_to[d] - e.acked_to[d] >= TX_WINDOW) { delay = 1 + jitter % (4*P); ++e.credit_waits; }
        }
#elif TC_BRIDGE_RETX_BURST
        // The bridge (record section 14): with protocol time in wall-clock ticks, spacing every
        // retransmission frame by 1-20 ticks (2-40 ms) made one attempt of a 55-fragment message
        // to three peers take seconds. A retransmission attempt goes out as fast as the TX ring
        // allows (send_all posts it in the turn); the whole-message backoff above still spaces attempts.
        uint64_t delay = 0; (void)jitter;
#else
        uint64_t delay = 1+jitter%(4*P);
#endif
        e.send_due = now > UINT64_MAX-delay ? UINT64_MAX : now+delay;
        e.retry_turn = 0; // the retransmission's frame owed after a fresh attempt is paid
      }
      if (++e.fragment == count(out.length)) { e.fragment = 0; ++e.destination; }
      return;
    }
    // The attempt ended. Repeated full-message attempts need
    // spacing/decorrelation: otherwise identical round-robin senders can lose
    // the same fragment forever on a small receive ring. This schedules
    // retransmissions, never orders or trading admission. Simulation time is
    // supplied by the GPU scheduler.
    // The first destination's attempt ended. In the same turn, the next
    // class-1 message still owing its own first attempt has it (oldest
    // first), and so on while any is owed; then one attempt to the others,
    // bundled with every message waiting for the same destinations whose
    // first attempt is over, this turn's among them (gather). The turn and
    // the classes' turns end with that attempt (the receipt-flow record,
    // client first within one turn, 14 November).
    if (owed) {
      out.later |= LATER_FIRST_SENT; e.destination = e.fragment = 0;
      ++e.turn_firsts;
      unsigned next = S;
      for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
        const auto& o = e.outgoing[i];
        if ((o.later & LATER_CLASS) && first_owed(o, P) && now >= o.retry_due && (next == S || o.queued < e.outgoing[next].queued)) next = i;
      }
      move_to(next < S ? next : gather(e.send_slot)); same_turn = true; continue;
    }
    if (!out.retry_round && e.turn_firsts) {             // a turn's count of first attempts (diagnostic)
      if (e.turn_firsts > e.turn_firsts_max) e.turn_firsts_max = e.turn_firsts;
      e.turn_firsts = 0;
    }
    if (!out.retry_round) {
      e.retry_turn = 1;                                  // a fresh attempt ended: a retransmission's frame next
      e.later_turn = (out.later & LATER_CLASS) ? 0 : 1;  // and the other class's next fresh message
    }
    // A bundle's one attempt ended: it is not retransmitted (its messages are).
    if (e.send_slot == e.bundle_slot) { out.length = 0; out.later = 0; slot_mark(e, e.send_slot); e.destination = e.fragment = 0; continue; }
    uint64_t mixed = auth::read64(out.id) ^ (++out.retry_round * 0x9e3779b97f4a7c15ull) ^ e.identity;
    mixed ^= mixed >> 30; mixed *= 0xbf58476d1ce4e5b9ull; mixed ^= mixed >> 27;
    uint64_t delay = 4*P + mixed%(16*P);
    out.retry_due = now > UINT64_MAX-delay ? UINT64_MAX : now+delay;
    out.later &= LATER_CLASS;
    e.destination = e.fragment = 0;
  }
}
// Complete messages stay owned by the receiver until consume(). A partially
// assembled message can be replaced under memory pressure; its sender keeps
// retransmitting the whole message. Replacement never creates protocol input.
// The functional simulator tests bounded reordering and eventual delivery; this
// does not claim resistance to unlimited unauthenticated packet flooding.
#ifdef TC_BRIDGE
// Diagnostic (the bridge's loss runs, section 14): per receiving endpoint (row identity for the
// links, 8 + identity for the checkpoint links): fragments taken, completed messages, duplicate
// fragments, partial messages evicted by a newer one, frames refused. No rule reads these.
__device__ unsigned long long tc_bridge_rx[16][7];  // ... then HAVE frames sent, HAVE frames taken
#endif
#if TC_S5C_DIAG_SKIPS
// S5c diagnostic: partial messages evicted from an endpoint's assemblies (a
// third message from the same peer took the oldest slot), by receiver, sender.
__device__ unsigned long long tc_assembly_evictions[8][8];
#endif
#if TC_BATCH_WIRE
} // namespace tc::transport
// S3 (protocol/batch_wire.cuh, TC_BATCH_WIRE): batch and want frames, taken from the ring in place; the
// receive positions of frames and batch requests in one sequence.
namespace tc::consensus::batch {
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
__device__ bool wire_take(transport::Endpoint<P,B,S,A>& e, const net::Batch& b, uint64_t tick);
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
__device__ uint64_t wire_slot(const transport::Endpoint<P,B,S,A>& e, uint64_t generation);
}
namespace tc::transport {
#endif
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN bool receive(Endpoint<P,B,S,A>& e, uint64_t tick,
                    uint32_t& source, const uint8_t*& bytes, uint32_t& size) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(9, 0);
#endif
  // A received bundle's next part (consume set it due): handed out as if it
  // had arrived alone, from the same sender, without reading a frame.
  auto next_part = [&](uint32_t total) {
    const uint8_t* m = e.incoming[e.ready_peer][e.ready_slot].assembly.bytes;
    const uint32_t at = e.part_offset;
    if (at + BUNDLE_PART > total) return false;
    const uint32_t n = uint32_t(m[at]) | uint32_t(m[at+1]) << 8 | uint32_t(m[at+2]) << 16 | uint32_t(m[at+3]) << 24;
    if (!n || n > total - at - BUNDLE_PART) return false;
    source = e.ready_peer; bytes = m + at + BUNDLE_PART; size = n;
    e.part_offset = at + BUNDLE_PART + n;
    return true;
  };
  if (!e.failed && e.ready_peer != P && e.part_ready) {
    e.part_ready = 0;
    if (next_part(e.incoming[e.ready_peer][e.ready_slot].assembly.total)) return true;
    ++e.rejected_frames; e.part_offset = 0;           // a malformed rest: the bundle ends there
    reset(e.incoming[e.ready_peer][e.ready_slot].assembly); e.ready_peer = P; e.ready_slot = A;
    return false;
  }
  if (e.failed || e.ready_peer != P) return false;
  net::Batch batch;
  if (!net::receive(e.rx, 1, batch)) { e.failed = 1; return false; }
  if (!batch.count) return false;
#if TC_BATCH_WIRE
  // S3: batch frames (and want frames) go to the batch store where they lie in the ring, and the next frame
  // is read at once: a call takes up to the ring's size of them before it returns.
  for (uint32_t taken = 0; batch.count && ::tc::consensus::batch::wire_take(e, batch, tick);) {
    if (++taken >= sizeof(e.rx.generations) / sizeof(e.rx.generations[0])) return false;
    if (!net::receive(e.rx, 1, batch)) { e.failed = 1; return false; }
  }
  if (!batch.count) return false;
#endif
  ++e.received_frames;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  bool copied;
  { TC_LANE_T(12, batch.attrs[0].bytes); copied = net::copy_received(e.rx, batch, 0, e.frame); }
  if (!copied || batch.attrs[0].bytes < FRAME_HEADER+HEADER_BYTES) {
    ++e.rejected_frames; return false;
  }
#else
  if (!net::copy_received(e.rx, batch, 0, e.frame) || batch.attrs[0].bytes < FRAME_HEADER+HEADER_BYTES) {
    ++e.rejected_frames; return false;
  }
#endif
  auto address = net::get32(e.frame.bytes+26);
  if (!address || address > P) { ++e.rejected_frames; return false; }
  source = address-1;
#if TC_TX_CREDIT
  {
    // A CREDIT frame (the fragment header's layout, domain TC/credit/v1, one byte of payload): the peer `source`
    // has taken this many frames from this endpoint (b+90, 64 bits).
    const uint8_t cd[16] = "TC/credit/v1"; const uint8_t* b = e.frame.bytes;
    if (batch.attrs[0].bytes == FRAME_HEADER+HEADER_BYTES+1 && auth::equal(b+42, cd, 16)) {
      if (source < 8) {
        const uint64_t taken = uint64_t(auth::read32(b+90)) | uint64_t(auth::read32(b+94)) << 32;
        if (taken > e.acked_to[source] && taken <= e.tx_to[source]) e.acked_to[source] = taken;
        e.acked_at[source] = tick; ++e.credits_taken;
      }
      return false;
    }
  }
#endif
#if TC_BODY_ASKS_HEADER
  {
    // A WANT-HEADER frame (body_asks_header): `source` holds body parts of a node whose header it does not
    // have; the id field is that header's hash. Our proposal header message with that hash (a COMMAND_MESSAGE
    // whose payload is the header form, u32 64, its last 252 bytes the header) is due again now, and so are
    // that node's body parts (u32 65, the fragment tag, then the header hash): the receiver refused the parts
    // it took without their header. Only messages already sent once (a fresh one leaves as it would).
    const uint8_t wd[16] = "TC/want-head/v1"; const uint8_t* b = e.frame.bytes;
    if (batch.attrs[0].bytes == FRAME_HEADER+HEADER_BYTES+1 && auth::equal(b+42, wd, 16)) {
      ++tc_want_counts[1];
      bool found = false;
      for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
        auto& o = e.outgoing[i];
        if (!o.length || !((o.destinations >> source) & 1) || !want_head_message(o.bytes, o.length)) continue;
        proposal::header_hash(o.bytes + o.length - proposal::HEADER_BYTES, tc_want_hash);
        if (auth::equal(tc_want_hash, b+58, 32)) { found = true; break; }
      }
      if (found) for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
        auto& o = e.outgoing[i];
        if (!o.length || !o.retry_round || !((o.destinations >> source) & 1)) continue;
        const bool head = want_head_message(o.bytes, o.length) &&
                          (proposal::header_hash(o.bytes + o.length - proposal::HEADER_BYTES, tc_want_hash), auth::equal(tc_want_hash, b+58, 32));
        const bool part = !head && o.length >= 56 + 4 + 16 + 32 && auth::read32(o.bytes + 52) == 4 &&
                          auth::read32(o.bytes + 56) == proposal::PROPOSAL_FRAGMENT_RECORD && auth::equal(o.bytes + 76, b+58, 32);
        if (!head && !part) continue;
        o.retry_due = tick;
#if TC_BRIDGE_HAVE
        if (source < 8) o.have[source] = 0;
#endif
        ++tc_want_counts[2];
      }
      return false;
    }
  }
#endif
#if TC_BRIDGE_HAVE
  {
    // A HAVE frame (the fragment header's layout, domain TC/have/v1, one byte of payload): the
    // sender `source` holds these fragments of our message `id` (total bytes): skip them.
    const uint8_t hd[16] = "TC/have/v1"; const uint8_t* b = e.frame.bytes;
    if (batch.attrs[0].bytes == FRAME_HEADER+HEADER_BYTES+1 && auth::equal(b+42, hd, 16)) {
      const uint32_t total = auth::read32(b+90);
      const uint64_t held = uint64_t(auth::read32(b+94)) | uint64_t(auth::read32(b+98)) << 32;

      if (source < 8) for (unsigned i = TC_SLOTS_FROM(e, 0); i < S; i = TC_SLOTS_FROM(e, i + 1)) {
        auto& o = e.outgoing[i];
        if (o.length == total && auth::equal(o.id, b+58, 32)) {
#if TC_TX_CREDIT
          o.have[source] = held;  // what the peer holds now (its partial copy may have been evicted since an earlier report)
#else
          o.have[source] |= held;
#endif
          ++e.haves_taken; atomicAdd(&tc_bridge_rx[(e.identity & 7) + (B <= 4096 ? 8 : 0)][6], 1ull); break;
        }
      }
      return false;
    }
  }
#endif
  Fragment part;
  if (!decode(e.frame, batch.attrs[0].bytes, address, e.identity+1, part) || part.total > B) {
    ++e.rejected_frames; return false;
  }
#if TC_TX_CREDIT
  // Only the frames of messages of several frames are counted and reported (bulk: a proposal's body, catch-up
  // records, fetch answers); the sender counts the same (send), so single-frame traffic carries no reports.
  if (B > 4096 && source < 8 && part.total > FRAGMENT_BYTES && ++e.rx_from[source] - e.rx_reported[source] >= TX_REPORT_EVERY) {
    const uint8_t one = 0; uint32_t length = 0; const uint8_t zero[32] = {};
    if (net::tx_space(e.tx) && encode(e.credit_frame, &one, 1, zero, 0, e.identity+1, address, length)) {
      const uint8_t cd[16] = "TC/credit/v1"; uint8_t* cb = e.credit_frame.bytes;
      for (unsigned k = 0; k < 16; ++k) cb[42+k] = cd[k];
      auth::write32(cb+90, uint32_t(e.rx_from[source])); auth::write32(cb+94, uint32_t(e.rx_from[source] >> 32));
      if (net::post(e.tx, e.credit_frame, length)) { net::submit(e.tx); ++e.credits_sent; ++e.sent_frames; e.rx_reported[source] = e.rx_from[source]; }
    }
  }
#endif
  uint32_t chosen = A, empty = A, oldest = 0;
  for (unsigned i = 0; i < A; ++i) {
    auto& incoming = e.incoming[source][i];
    if (incoming.assembly.total && auth::equal(incoming.assembly.id, part.id, 32)) chosen = i;
    if (!incoming.assembly.total) empty = i;
    if (incoming.touched < e.incoming[source][oldest].touched) oldest = i;
  }
#if TC_S5C_DIAG_SKIPS
  if (chosen == A && empty == A && e.identity < 8) atomicAdd(&tc_assembly_evictions[e.identity][source < 8 ? source : 7], 1ull);
#endif
#ifdef TC_BRIDGE
  const unsigned bridge_row = (e.identity & 7) + (B <= 4096 ? 8 : 0);
  if (chosen == A && empty == A) atomicAdd(&tc_bridge_rx[bridge_row][3], 1ull);
#endif
  if (chosen == A) {
    chosen = empty < A ? empty : oldest; reset(e.incoming[source][chosen].assembly);
#if defined(TC_NODE_TIME) && TC_NODE_TIME
    e.incoming[source][chosen].first_ms = e.rx_clock_ms;  // its first fragment, received now
#endif
  }
  auto& incoming = e.incoming[source][chosen]; incoming.touched = tick;
#if TC_BRIDGE_HAVE
  if (incoming.assembly.total == 0) incoming.have_reported = incoming.have_dups = 0;  // a new partial message
#endif
  auto result = ingest(incoming.assembly, part);
#if TC_BRIDGE_HAVE
  if (B > 4096 && result == DUPLICATE && !incoming.assembly.ready) {  // the links (not the small checkpoint links)
    // A retransmission of a message still incomplete here: report what is held (once it has
    // progressed since the last report, or after HAVE_DUPS duplicates without progress).
    ++incoming.have_dups;
    if (incoming.assembly.received != incoming.have_reported || incoming.have_dups >= HAVE_DUPS) {
      uint64_t held = 0; const uint32_t nf = count(incoming.assembly.total);
      for (uint32_t k = 0; k < nf && k < 64; ++k) if (incoming.assembly.present[k]) held |= uint64_t(1) << k;
#if TC_TX_CREDIT
      const uint8_t one = uint8_t(rx_free(e.rx)); uint32_t length = 0;
#else
      const uint8_t one = 0; uint32_t length = 0;
#endif
      if (net::tx_space(e.tx) && encode(e.have_frame, &one, 1, incoming.assembly.id, 0, e.identity+1, address, length)) {
        const uint8_t hd[16] = "TC/have/v1"; uint8_t* hb = e.have_frame.bytes;
        for (unsigned k = 0; k < 16; ++k) hb[42+k] = hd[k];
        auth::write32(hb+90, incoming.assembly.total); auth::write32(hb+94, uint32_t(held)); auth::write32(hb+98, uint32_t(held >> 32));
        if (net::post(e.tx, e.have_frame, length)) { net::submit(e.tx); ++e.haves_sent; ++e.sent_frames; atomicAdd(&tc_bridge_rx[bridge_row][5], 1ull); }
      }
      incoming.have_reported = incoming.assembly.received; incoming.have_dups = 0;
    }
  }
#endif
#ifdef TC_BRIDGE
  atomicAdd(&tc_bridge_rx[bridge_row][result == COMPLETE ? 1 : result == DUPLICATE ? 2 : result == PARTIAL ? 0 : 4], 1ull);
#endif
#if TC_TX_CREDIT
  // A message of several frames in progress here (the links only): every TX_CREDIT_START fragments taken, what is
  // held and this ring's free slots go back to its sender (a HAVE), so its credit is renewed while it sends.
  if (result == PARTIAL && B > 4096 && incoming.assembly.received >= incoming.have_reported + TX_CREDIT_START) {
    const uint8_t room = uint8_t(rx_free(e.rx)); uint32_t length = 0;
    uint64_t held = 0; const uint32_t nf = count(incoming.assembly.total);
    for (uint32_t k = 0; k < nf && k < 64; ++k) if (incoming.assembly.present[k]) held |= uint64_t(1) << k;
    if (net::tx_space(e.tx) && encode(e.have_frame, &room, 1, incoming.assembly.id, 0, e.identity+1, address, length)) {
      const uint8_t hd[16] = "TC/have/v1"; uint8_t* hb = e.have_frame.bytes;
      for (unsigned k = 0; k < 16; ++k) hb[42+k] = hd[k];
      auth::write32(hb+90, incoming.assembly.total); auth::write32(hb+94, uint32_t(held)); auth::write32(hb+98, uint32_t(held >> 32));
      if (net::post(e.tx, e.have_frame, length)) { net::submit(e.tx); ++e.acks_sent; ++e.sent_frames; }
    }
    incoming.have_reported = incoming.assembly.received;
  }
  // A message of several frames completed here (the links only): reported whole to its sender at once (a HAVE
  // with every fragment), with this ring's free slots as its credit, so its retransmissions skip this peer.
  if (result == COMPLETE && B > 4096 && count(incoming.assembly.total) >= 2) {
    const uint8_t room = uint8_t(rx_free(e.rx)); uint32_t length = 0;
    const uint32_t nf = count(incoming.assembly.total);
    const uint64_t all = nf >= 64 ? ~uint64_t(0) : (uint64_t(1) << nf) - 1;
    if (net::tx_space(e.tx) && encode(e.have_frame, &room, 1, incoming.assembly.id, 0, e.identity+1, address, length)) {
      const uint8_t hd[16] = "TC/have/v1"; uint8_t* hb = e.have_frame.bytes;
      for (unsigned k = 0; k < 16; ++k) hb[42+k] = hd[k];
      auth::write32(hb+90, incoming.assembly.total); auth::write32(hb+94, uint32_t(all)); auth::write32(hb+98, uint32_t(all >> 32));
      if (net::post(e.tx, e.have_frame, length)) { net::submit(e.tx); ++e.acks_sent; ++e.sent_frames; }
    }
  }
#endif
#if TC_TX_KINDS
  if (result == COMPLETE) {
    const unsigned row = (e.identity & 7) + (B <= 4096 ? 8 : 0);
    atomicAdd(&tc_tx_kinds[row][tx_kind(incoming.assembly.bytes, incoming.assembly.total)][2], 1ull);
    atomicAdd(&tc_tx_from[row][source & 7], 1ull);
  } else if (result == DUPLICATE) atomicAdd(&tc_tx_kinds[(e.identity & 7) + (B <= 4096 ? 8 : 0)][31][3], 1ull);
#endif
  if (result == COMPLETE) {
    e.ready_peer = source; e.ready_slot = chosen; bytes = incoming.assembly.bytes;
#if TC_BATCH_WIRE
    e.ready_sequence = ::tc::consensus::batch::wire_slot(e, batch.generation);  // S3: one sequence with batch requests
#else
    e.ready_sequence = batch.generation;
#endif
#if defined(TC_NODE_TIME) && TC_NODE_TIME
    e.ready_first_ms = incoming.first_ms;
#endif
    size = incoming.assembly.total; ++e.completed_messages;
#ifdef TC_ROUND_TIMING
    // Section 31: a body part completed here (handed to the actor's turn now).
    if (size >= 112 && auth::read32(bytes + 52) == 4 && auth::read32(bytes + 56) == proposal::PROPOSAL_FRAGMENT_RECORD)
      ::tc::trace::log(::tc::trace::BODY_TAKEN, e.identity, source, auth::read32(incoming.assembly.id),
                       uint64_t(auth::read32(bytes + 76)) << 32 | auth::read32(bytes + 108));
#endif
    if (bundle_domain(bytes, size)) {
      e.part_offset = BUNDLE_HEAD;
      if (next_part(size)) return true;
      e.part_offset = 0; ++e.rejected_frames;       // a bundle without a well-formed first part: nothing
      reset(incoming.assembly); e.ready_peer = P; e.ready_slot = A;
      return false;
    }
    return true;
  }
  if (result != PARTIAL && result != DUPLICATE) ++e.rejected_frames;
  return false;
}
template<uint32_t P, uint32_t B, uint32_t S, uint32_t A>
TC_FN void consume(Endpoint<P,B,S,A>& e) {
  // A bundle with parts left: the next is due at the next receive.
  if (e.part_offset && e.ready_peer < P && e.ready_slot < A && e.part_offset < e.incoming[e.ready_peer][e.ready_slot].assembly.total) {
    e.part_ready = 1; return;
  }
  e.part_offset = e.part_ready = 0;
#if defined(TC_NODE_TIME) && TC_NODE_TIME
  e.ready_first_ms = 0;
#endif
  if (e.ready_peer < P && e.ready_slot < A) reset(e.incoming[e.ready_peer][e.ready_slot].assembly);
  e.ready_peer = P; e.ready_slot = A;
}
} // namespace tc::transport
