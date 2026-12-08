#pragma once
// Junk at the leader's ingress (1 December).
//
// The grid receive (core_b_external_api_grid_receive.cuh) takes a lease of datagrams off the leader's API ring and places
// the batches it can plan in parallel. Before, the first datagram it could not plan ended the lease, and the next turn
// left it at the ring's head for the scalar owner (one thread, one datagram at a time, and in a mixed range the next 31
// datagrams with it): any open client's junk, at a few thousand datagrams a second, put the whole ring on the scalar
// path (measured 1 December: 4,000 a second stalled the term, 400 a second cut 585k committed/s to 213k/s).
//
// reason() decides, for a datagram the grid could not plan, what the scalar owner would do with it, from its record
// header and its bytes alone: KEEP when the scalar owner has work to do (a control, a single request, an authorized
// import, a reply repair, a peer's frame), else the reason it would discard it with nothing but a counter (receive_frame,
// api_source::receive, assemble, assemble_arrival, imports::authorized). The grid drops those inside the lease: counted
// by reason, no position, no reply, the lease goes on. Nothing the scalar owner would place or answer is dropped, and
// the leader's order of everything else is unchanged (a dropped datagram takes no position).
//
// One function for the card (grid ranks, lane 0 of the warp that planned the datagram) and for the host checks
// (pinned/host/ingress_junk_check.cc). The caller reads the record and runs the card's helpers (transport::decode,
// api_sender, the peers' registered addresses, imports::refusal); this file decides only.
#include <stdint.h>

#if defined(__CUDACC__)
#define TC_JUNK_FN __host__ __device__ inline
#else
#define TC_JUNK_FN inline
#endif

namespace tc_junk {
// The wire sizes this decides by (checked against the card's own constants where it is included).
constexpr uint32_t FRAME_HEADER = 42, TRANSPORT_HEADER = 64, FRAGMENT_BYTES = 1200;  // transport (fragments.cuh)
constexpr uint32_t PAYLOAD = FRAME_HEADER + TRANSPORT_HEADER;                        // a fragment's first payload byte
constexpr uint32_t API_HEADER = 32, BATCH_HEADER = 28;                               // api::HEADER, BATCH_HEADER
constexpr uint32_t REQUEST_HEADER = 104, MAX_REQUEST = 104 + 64 + 2 + 713;           // auth::HEADER_BYTES, MAX_REQUEST_BYTES

// Why a datagram is dropped (KEEP: it is not). The import reasons are imports::refusal's, in its order.
enum Reason : uint8_t {
  KEEP = 0,
  RECORD,           // the record: a frame shorter than the transport headers or longer than a record, or not the API lane
  SOURCE,           // from an address no API client sends from (closed build), or another source id that is no peer's
                    // body or want from that peer's registered address and port
  TRANSPORT,        // not one whole transport fragment to the leader from the API
  TAG,              // a message tag the leader does not take
  ORDER,            // a single request whose length field disagrees with the datagram, or (mixed range) outside a
                    // request's sizes (arrival_fits refuses it)
  BATCH,            // a batch the grid could not plan: its extent, or a row that is not a TRADE
  IMPORT_FORM,      // kind 7 that is not an import's form
  IMPORT_NO_RING,   // kind 7 with no ring attached
  IMPORT_ABSENT,    // its row is not in this validator's ring
  IMPORT_MISMATCH,  // the ring holds another row for its (market, op, n)
  IMPORT_REPEATED,  // placed before this term
  WORM,             // (TC_WORM_GUARD) a worm row assemble_worm refuses: a WORM_PLACE from a client (only the leader
                    // writes those, from the section it places), a section that does not parse, or no operator
  REASONS
};
// single()'s worm facts: not a worm row; a section assemble_worm places (with its WORM_PLACE rows, as the operator's);
// a worm row it refuses.
enum Worm : uint8_t { NOT_WORM = 0, WORM_SECTION = 1, WORM_REFUSED = 2 };
constexpr uint8_t SINGLE = 0xfe;      // envelope(): an order-tagged request, for single()
constexpr uint8_t NOT_IMPORT = 0xff;  // single(): the request is not kind 7

TC_JUNK_FN uint32_t be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
TC_JUNK_FN uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
TC_JUNK_FN bool same16(const uint8_t* a, const uint8_t* b) {
  for (uint32_t i = 0; i < 16; ++i) if (a[i] != b[i]) return false;
  return true;
}

// What the caller read of one record and decided with the card's helpers.
struct Record {
  uint32_t length, lane;    // the bridge's record header: frame bytes, receive lane
  const uint8_t* frame;     // the frame: its first min(length, 64) bytes, all of them when `whole`
  bool whole;
  uint32_t frame_max;       // TC_WIRE_FRAME_MAX
  uint32_t api_id, validators;
  uint32_t peers;           // bit s (1..validators): peer s is present at the record's address and source port
  bool api_sender;          // api_sender(): an API client may send from that address
  bool repair_ring;         // reply repair is on (repair_records): a TC/api-repair/v1 frame is the scalar owner's
  bool compact_groups;      // the compact batch tag is known (tc_term_funded_api_compact_groups)
  // transport::decode(frame, length, api_id, 1) of a whole frame: whether it decoded, and the fragment
  bool decoded;
  uint32_t index, total, fragment_length;
  const uint8_t* message;   // the fragment's payload
};

// The record, its source and transport, and the message tag: a drop reason, KEEP (the scalar owner's), or SINGLE (an
// order-tagged request of `bytes` bytes at message + API_HEADER: the caller asks single() with its kind's facts).
TC_JUNK_FN uint8_t envelope(const Record& r, uint32_t& bytes) {
  const uint8_t body_tag[16] = "TC/batch/v1", want_tag[16] = "TC/bwant/v1", repair_tag[16] = {'T', 'C', '/', 'a', 'p',
      'i', '-', 'r', 'e', 'p', 'a', 'i', 'r', '/', 'v', '1'};
  const uint8_t order_tag[16] = "TC/api-order/v1", batch_tag[16] = "TC/api-batch/v1", compact_tag[16] = "TC/api-pack/v1";
  bytes = 0;
  // receive_frame: the record's length and lane.
  if (r.length < PAYLOAD || r.length > r.frame_max || r.lane != 1) return RECORD;
  const uint32_t src = be32(r.frame + 26);
  if (src != r.api_id) {
    // receive_frame on the leader goes past its checks for another source only with a body from source 1 (itself) or a
    // want (the bulk tags), from that peer's registered address and port: the scalar owner's. Anything else it refuses.
    const bool body = same16(r.frame + FRAME_HEADER, body_tag), want = same16(r.frame + FRAME_HEADER, want_tag);
    if (!src || src > r.validators || !((body && src == 1) || want)) return SOURCE;
    return (r.peers >> src) & 1u ? KEEP : SOURCE;
  }
  if (!r.api_sender) return SOURCE;                                                      // strays
  if (r.length == PAYLOAD || r.length > PAYLOAD + FRAGMENT_BYTES) return TRANSPORT;      // decode's sizes
  if (!r.whole) return KEEP;                                                             // (not read: the scalar owner's)
  if (r.repair_ring && r.length >= PAYLOAD + 16 && same16(r.frame + PAYLOAD, repair_tag)) return KEEP;
  // assemble: one whole fragment.
  if (!r.decoded || r.index || r.total != r.fragment_length || r.fragment_length < BATCH_HEADER) return TRANSPORT;
  const uint8_t* m = r.message;
  if (same16(m, order_tag)) {
    if (r.fragment_length < API_HEADER || le32(m + 28) != r.fragment_length - API_HEADER) return ORDER;
    bytes = r.fragment_length - API_HEADER;
    return SINGLE;
  }
  // A batch the grid could not plan: assemble_arrival refuses it by the same extent and row-kind checks.
  if ((r.compact_groups && same16(m, compact_tag)) || same16(m, batch_tag)) return BATCH;
  return TAG;
}

// An order-tagged request of `bytes` bytes. import: NOT_IMPORT, else KEEP (this leader may place it: an authentic
// import, which the scalar owner places and ends its range with) or the IMPORT_* reason imports::refusal gave. worm:
// (TC_WORM_GUARD) a section the scalar owner places as its group (assemble_worm), or a worm row it refuses. mixed: the
// cursor's range takes mixed requests.
TC_JUNK_FN uint8_t single(uint32_t bytes, uint8_t import, uint8_t worm, bool mixed) {
  if (import != NOT_IMPORT) return import;
  if (worm == WORM_SECTION) return KEEP;
  if (worm == WORM_REFUSED) return WORM;
  if (mixed && (bytes < REQUEST_HEADER || bytes > MAX_REQUEST)) return ORDER;
  return KEEP;
}

// May the grid place this single request itself, as one ordinary row (core_b_mixed_grid_prefix_fixture.cuh
// consider_mixed_single)? Not a kind-7 request (only an authorized import is placed, by the scalar owner, and it ends
// its range) and not a worm row (TC_WORM_GUARD: assemble_worm places a section as its group, the WORM row and the
// WORM_PLACE rows the leader writes from it, as the operator's, and refuses a client's WORM_PLACE).
TC_JUNK_FN bool grid_takes_single(bool import, bool worm) {
#if TC_JUNK_MUTANT_WORM_SINGLE
  // Deliberately broken build (the grid before 1 December): a worm row is placed as one ordinary row. The KAT's worm
  // cases must catch it.
  (void)worm;
  return !import;
#else
  return !import && !worm;
#endif
}

// The grid's lease: a datagram it planned (requests > 0) or drops goes on; a datagram it keeps for the scalar owner
// ends the lease there (the scalar owner takes it next, in ring order).
TC_JUNK_FN bool ends_lease(uint32_t requests, uint8_t reason) {
#if TC_JUNK_MUTANT_CUT
  // Deliberately broken build (the rule before): every datagram the grid cannot plan ends the lease. The host check's
  // flood must catch it (scalar hand-offs then grow with the junk).
  (void)reason;
  return !requests;
#else
  return !requests && reason == KEEP;
#endif
}
}  // namespace tc_junk
#undef TC_JUNK_FN
