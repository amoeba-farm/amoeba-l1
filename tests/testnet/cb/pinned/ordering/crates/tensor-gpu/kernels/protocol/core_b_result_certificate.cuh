#pragma once
// Result certificates on the card.
// Included inside namespace stream_fixture (core_b_term_stream_fixture.cuh), before the funded
// fixture, so the leader's reply path (core_b_external_api_source.cuh) can gate on it.
//
// 1. The execution sink (keyless) writes every executed range's (position, node, state root, receipt root)
//    on the result board (tests/core_b_result_board.cuh), slot k for the term's k-th range.
// 2. This module, which holds the validator's hot key (keys[who], derived on the card), signs each board
//    slot in order once its node is the anchor this endpoint holds for range k. The message is
//        "amoeba/tensor/result-cert/v1" (zero-padded to 32) || chain_id (32) || term genesis id (32)
//        || market (u32 LE) || position (u64 LE) || node (32) || state root (32) || receipt root (32)
//    (204 bytes; hot_key.cuh hot_permits admits it under the receipts purpose). The signature goes to every
//    other validator over the term wire (kind VOTE_KIND, below).
// 3. Each validator checks every received vote with the signer's granted hot key (one warp a vote, the
//    prepared table) and counts, per range, the signers of each distinct result. Signers of one result whose
//    committee weight reaches the consensus quorum (term_quorum: the term's weights and threshold, the same
//    rule its PREPARE and COMMIT votes use; 7 of 10 with weights 1, 2, 3, 4) are a certificate. Since the
//    quorum is more than two thirds of the weight, two results of one range can never both be certified. A validator whose own result differs from
//    a certified one has diverged: it stops voting (finish_wal_ack withholds its PREPARE and COMMIT votes)
//    and signs no further results. A vote that differs from its own result is counted, not acted on alone,
//    so one faulty validator cannot stop the others.
// 4. The leader replies for range k only once k is certified and its own result is in the certificate, and
//    sends the certificate to the client (TC/api-cert/v1, put_api_certificate) before the range's first reply
//    datagram and again with any repaired frame of the range.
// 5. A vote lost on the wire is asked for again (ASK_KIND) after ASK_NS without a certificate.
//
// chain_id: the chain id (decision 1: term 1's genesis id), set once by tc_term_result_certificates (its
// argument, the manifest's chain_id; null: the chain this module was named, else the term's genesis id).
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
// tests/core_b_result_board.cuh is included at the top of core_b_term_stream_fixture.cuh (outside any namespace).
TC_FN bool packet(uint32_t destinations, uint32_t size);  // core_b_term_stream_fixture.cuh
__device__ void flush();
namespace result_cert {
namespace rb = tc::consensus::coreb::result_board;
static_assert(rb::SLOTS >= MAX_RANGES, "the shared result board covers every configured range");
#define TC_RESULT_CERT_DOMAIN "amoeba/tensor/result-cert/v1"
constexpr uint32_t VOTE_KIND = 0x52564f54u, ASK_KIND = 0x5241534bu;  // "TOVR", "KSAR": not term_wire kinds
constexpr uint32_t WIRE_HEAD = 56, VOTE_FRAME = WIRE_HEAD + 4 + 4 + 8 + 96 + 64, ASK_FRAME = 112;
constexpr uint32_t MESSAGE_BYTES = 32 + 32 + 32 + 4 + 8 + 96;
constexpr uint32_t INBOX = 32, NONE = 0xffffffffu, ASK_SPAN = 8;
constexpr uint64_t ASK_NS = 20000000ull;  // a range without a certificate asks for its missing votes again
constexpr uint32_t CERT_HEAD = 200, CERT_ROW = 68, CERT_BYTES = CERT_HEAD + N * CERT_ROW;
static_assert(VOTE_FRAME <= transport::FRAGMENT_BYTES && ASK_FRAME >= term_wire::HEADER_BYTES &&
              CERT_BYTES <= transport::FRAGMENT_BYTES && N <= 32);

struct Tuple { uint64_t position; uint8_t node[32], state_root[32], receipt_root[32]; };
struct Vote { uint32_t state, pad; Tuple t; uint8_t signature[64]; };
struct Range {
  Vote votes[N];
  uint32_t mask, own;            // mask: the certificate's signers (published last), own: this validator signed
  uint64_t own_ns, asked_ns, certified_ns;
  uint32_t stamp, pad;           // range ring: the slot is range stamp - 1's (claim)
};
struct Item {
  uint32_t k, signer, ok, pad;
  Tuple t;
  uint8_t signature[64], message[MESSAGE_BYTES];
  crypto::ed25519::VerifyScratch scratch;
};
enum Count : uint32_t {
  SIGNED, SENT, RECEIVED, VERIFIED, BAD_SIGNATURE, MALFORMED, DUPLICATE, CONFLICT, MISMATCH, CERTIFIED,
  ASKS_SENT, ASKS_ANSWERED, INBOX_FULL, WITHHELD_VOTES, BAD_ROW, REPLY_WAITS, CERT_SENT, CERT_REPAIRED,
  CERT_WAIT_NS, CERT_WAIT_MAX_NS, COUNTS
};
__device__ uint32_t enabled;
__device__ rb::Board* board;
__device__ uint8_t chain_id[32];  // CHAIN ID SLOT (see the header)
__device__ Range ranges[rb::SLOTS];
__device__ uint32_t signed_next, sent_next, floor_k, diverged, diverged_at, reply_wait_tip;
__device__ unsigned long long counts[COUNTS], verified_by[N];
__device__ Item inbox[INBOX];
__device__ uint32_t inbox_count;
__device__ Tuple sign_tuple;
__device__ uint8_t sign_message[MESSAGE_BYTES], sign_out[64];
__device__ crypto::ed25519::fast::WarpSignScratch sign_scratch;
__device__ uint8_t api_packets[2][CERT_BYTES];  // [0]: the pump (repair), [1]: the detached reply turn
__device__ uint32_t api_sent[2];                 // per path: one past the last range whose certificate left

TC_FN Range& at(uint32_t k) { return ranges[k % rb::SLOTS]; }
// Range ring: a ring term has no range count, so slot k % SLOTS serves ranges k,
// k + SLOTS, ... in turn. It is range k's while its stamp is k + 1; rank 0 (the only writer) claims it for k by
// clearing what the older range left (its mask first, the stamp last), and never for a range older than the one
// it holds. A reader of range k takes the slot only while the stamp names k. Without the ring a term has at most
// SLOTS ranges and nothing is ever claimed.
TC_FN bool holds(uint32_t k) {
  if (!RANGE_RING_ON) return true;
  return *reinterpret_cast<const volatile uint32_t*>(&at(k).stamp) == k + 1;
}
TC_FN bool claim(uint32_t k) {
  if (!RANGE_RING_ON) return true;
  auto& r = at(k);
  if (r.stamp == k + 1) return true;
  if (r.stamp > k + 1) return false;  // a newer range has the slot: k is gone
  atomicExch(&r.stamp, 0u);
  __threadfence_system();
  atomicExch(&r.mask, 0u);
  r.own = 0; r.own_ns = r.asked_ns = r.certified_ns = 0;
  for (uint32_t j = 0; j < N; ++j) r.votes[j].state = 0;
  __threadfence_system();
  atomicExch(&r.stamp, k + 1);
  return true;
}
TC_FN bool same(const Tuple& a, const Tuple& b) {
  return a.position == b.position && equal(a.node, b.node, 32) && equal(a.state_root, b.state_root, 32) &&
         equal(a.receipt_root, b.receipt_root, 32);
}
TC_FN void put_tuple(uint8_t* p, const Tuple& t) {
  auth::write64(p, t.position); copy32(p + 8, t.node); copy32(p + 40, t.state_root); copy32(p + 72, t.receipt_root);
}
TC_FN void get_tuple(const uint8_t* p, Tuple& t) {
  t.position = auth::read64(p); copy32(t.node, p + 8); copy32(t.state_root, p + 40); copy32(t.receipt_root, p + 72);
}
// The signed statement (header): domain, chain id, term genesis, market, position, node, both roots.
TC_FN void message(uint8_t* m, const Tuple& t) {
  const uint8_t domain[32] = TC_RESULT_CERT_DOMAIN;
  copy32(m, domain); copy32(m + 32, chain_id); copy32(m + 64, members.genesis);
  auth::write32(m + 96, MARKET); put_tuple(m + 100, t);
}
TC_FN uint32_t mask_of(const Range& r) {
  const uint32_t mask = *reinterpret_cast<const volatile uint32_t*>(&r.mask);
  __threadfence();  // the votes it names were written before it (evaluate)
  return mask;
}
// Range k's certificate signers (0 while the slot is another range's; checked again after the read).
TC_FN uint32_t mask_for(uint32_t k) {
  if (!holds(k)) return 0;
  const uint32_t mask = mask_of(at(k));
  return holds(k) ? mask : 0;
}
TC_FN bool weighty(uint32_t mask) { return term_quorum(members, uint64_t(mask)); }  // consensus weight quorum
TC_FN bool certified(uint32_t k) { return weighty(mask_for(k)); }
// The leader replies for range k only when k is certified and its own result is among the signers.
TC_FN bool reply_ready(uint32_t k) {
  if (!enabled) return true;
  const uint32_t mask = mask_for(k);
  if (weighty(mask) && (mask & (1u << live.who))) return true;
  if (k + 1 > reply_wait_tip) { reply_wait_tip = k + 1; ++counts[REPLY_WAITS]; }
  return false;
}
TC_FN bool withhold_votes() { return enabled && diverged; }
TC_FN void diverge(uint32_t k) { if (!diverged) { diverged = 1; diverged_at = k; } }

TC_FN void wire_head(uint8_t* p, uint32_t kind) {
  const uint8_t domain[16] = "TC/term-wire/v1";
  for (uint32_t i = 0; i < 16; ++i) p[i] = domain[i];
  copy32(p + 16, members.genesis); auth::write32(p + 48, MARKET); auth::write32(p + 52, kind);
}
TC_FN bool wire_ok(const uint8_t* p) {
  const uint8_t domain[16] = "TC/term-wire/v1";
  return equal(p, domain, 16) && equal(p + 16, members.genesis, 32) && auth::read32(p + 48) == MARKET;
}
// This validator's vote for k, to the validators in `to`.
TC_FN bool send_vote(uint32_t k, uint32_t to) {
  const auto& v = at(k).votes[live.who];
  uint8_t* p = endpoints[live.who].packet;
  wire_head(p, VOTE_KIND);
  auth::write32(p + 56, live.who); auth::write32(p + 60, k); put_tuple(p + 64, v.t);
  for (uint32_t i = 0; i < 64; ++i) p[168 + i] = v.signature[i];
  return packet(to, VOTE_FRAME);
}

// Count range k: the signers of each result; 3 of one result certify it.
TC_FN void evaluate(uint32_t k) {
  auto& r = at(k);
  uint32_t quorum = 0;
  for (uint32_t i = 0; i < N && !quorum; ++i) {
    if (!r.votes[i].state) continue;
    uint32_t m = 0;
    for (uint32_t j = 0; j < N; ++j) if (r.votes[j].state && same(r.votes[i].t, r.votes[j].t)) m |= 1u << j;
    if (weighty(m)) quorum = m;
  }
  if (!quorum) return;
  if (r.own && !(quorum & (1u << live.who))) diverge(k);  // a certified result that is not this validator's
  if (r.mask == quorum) return;
  if (!r.mask) {
    r.certified_ns = now_ns();
    ++counts[CERTIFIED];
    if (r.own) {
      const uint64_t waited = r.certified_ns - r.own_ns;
      counts[CERT_WAIT_NS] += waited;
      if (waited > counts[CERT_WAIT_MAX_NS]) counts[CERT_WAIT_MAX_NS] = waited;
    }
  }
  __threadfence_system();
  atomicExch(&r.mask, quorum);
}
// Keep one verified vote (rank 0).
TC_FN void keep(uint32_t k, uint32_t signer, const Tuple& t, const uint8_t* signature) {
  if (!claim(k)) { ++counts[DUPLICATE]; return; }  // range ring: a vote for a range whose slot a newer one took
  auto& r = at(k);
  auto& v = r.votes[signer];
  if (v.state) {
    if (same(v.t, t)) ++counts[DUPLICATE];
    else ++counts[CONFLICT];  // a second, different result from one signer: the first is kept
    return;
  }
  v.t = t;
  for (uint32_t i = 0; i < 64; ++i) v.signature[i] = signature[i];
  __threadfence();
  v.state = 1;
  if (signer != live.who && r.own && !same(r.votes[live.who].t, t)) ++counts[MISMATCH];
  if (signer == live.who)
    for (uint32_t j = 0; j < N; ++j)
      if (j != signer && r.votes[j].state && !same(r.votes[j].t, t)) ++counts[MISMATCH];
  evaluate(k);
}

// dispatch_frame (rank 0 of the pump): a result vote or an ask from validator `source`.
TC_FN bool receive(uint32_t source, const uint8_t* raw, uint32_t length) {
  if (!enabled || live.who >= N) return true;
  const uint32_t kind = auth::read32(raw + 52);
  if (!wire_ok(raw) || source >= N || source == live.who) { ++counts[MALFORMED]; return true; }
  const uint32_t signer = auth::read32(raw + 56), k = auth::read32(raw + 60);
  // Range ring: no range count; a vote is kept only within SLOTS of the first range not yet certified here (one
  // further ahead would take the slot of a range still being certified; it is asked for again).
  if (signer != source || (RANGE_RING_ON ? k >= floor_k + rb::SLOTS : k >= MAX_RANGES)) { ++counts[MALFORMED]; return true; }
  if (kind == ASK_KIND) {
    if (length != ASK_FRAME) { ++counts[MALFORMED]; return true; }
    if (holds(k) && at(k).own && send_vote(k, 1u << source)) ++counts[ASKS_ANSWERED];
    return true;
  }
  if (length != VOTE_FRAME || !(members.hot_purposes[signer] & HOT_RECEIPTS)) { ++counts[MALFORMED]; return true; }
  ++counts[RECEIVED];
  if (holds(k) && at(k).votes[signer].state) { ++counts[DUPLICATE]; return true; }
  if (inbox_count == INBOX) { ++counts[INBOX_FULL]; return true; }  // asked for again (ASK_NS)
  auto& item = inbox[inbox_count++];
  item.k = k; item.signer = signer; item.ok = 0;
  get_tuple(raw + 64, item.t);
  for (uint32_t i = 0; i < 64; ++i) item.signature[i] = raw[168 + i];
  message(item.message, item.t);
  return true;
}

// Rank 0: the next board slot to sign, once the sink published it and its node is this endpoint's anchor.
TC_FN uint32_t next_to_sign() {
  if (diverged || !board || (!RANGE_RING_ON && signed_next >= MAX_RANGES)) return NONE;
  const uint32_t k = signed_next;
  if (k >= atomicAdd(&board->produced, 0u)) return NONE;
  auto& slot = board->slots[k % rb::SLOTS];
  if (atomicAdd(&slot.stamp, 0u) != k + 1) return NONE;
  __threadfence();
  sign_tuple.position = slot.position;
  copy32(sign_tuple.node, slot.node); copy32(sign_tuple.state_root, slot.state_root);
  copy32(sign_tuple.receipt_root, slot.receipt_root);
  // Range ring: anchor k + 1 is held here (range k retires only once this validator signed it, range_ring::ready).
  const auto& anchor = live.anchors[k + 1];
  if (k >= live.count || anchor.position != sign_tuple.position || !equal(anchor.id, sign_tuple.node, 32)) {
    // The sink executed a node this endpoint did not order: never sign; this validator stops voting.
    ++counts[BAD_ROW];
    diverge(k);
    return NONE;
  }
  message(sign_message, sign_tuple);
  return k;
}

// Rank 0, after the warps: keep and send this turn's signature, count the verified votes, ask for missing ones.
TC_FN void finish(uint32_t signing, uint32_t items) {
  if (signing != NONE) {
    claim(signing);  // (never refused: a newer range than this validator's next to sign has no slot yet)
    auto& r = at(signing);
    r.own = 1; r.own_ns = now_ns();
    keep(signing, live.who, sign_tuple, sign_out);
    ++counts[SIGNED];
    signed_next = signing + 1;
  }
  const uint32_t others = ((1u << N) - 1) & ~(1u << live.who);
  while (sent_next < signed_next && send_vote(sent_next, others)) { ++sent_next; ++counts[SENT]; }
  for (uint32_t i = 0; i < items; ++i) {
    const auto& item = inbox[i];
    if (!item.ok) { ++counts[BAD_SIGNATURE]; continue; }
    ++counts[VERIFIED]; ++verified_by[item.signer];
    keep(item.k, item.signer, item.t, item.signature);
  }
  inbox_count = 0;
  const uint64_t now = now_ns();
  while (floor_k < sent_next && certified(floor_k)) ++floor_k;
  for (uint32_t k = floor_k; k < sent_next && k < floor_k + ASK_SPAN; ++k) {
    if (!holds(k)) continue;
    auto& r = at(k);
    const uint64_t since = r.asked_ns > r.own_ns ? r.asked_ns : r.own_ns;
    if (certified(k) || now - since < ASK_NS) continue;
    uint32_t missing = 0;
    for (uint32_t j = 0; j < N; ++j) if (j != live.who && !r.votes[j].state) missing |= 1u << j;
    if (!missing) continue;
    uint8_t* p = endpoints[live.who].packet;
    wire_head(p, ASK_KIND);
    auth::write32(p + 56, live.who); auth::write32(p + 60, k); auth::write64(p + 64, r.votes[live.who].t.position);
    for (uint32_t i = 72; i < ASK_FRAME; ++i) p[i] = 0;
    if (!packet(missing, ASK_FRAME)) break;
    r.asked_ns = now;
    ++counts[ASKS_SENT];
  }
  flush();
}

// The certificate of range k for the client (rank 0 of the path that sends it):
//   "TC/api-cert/v1" (16) | k u32 | signer mask u32 | n u32 | market u32 | chain id 32 | term genesis 32
//   | position u64 | node 32 | state root 32 | receipt root 32 | n x (signer u32, signature 64), signers ascending
// The signed message is rebuilt from it (`message`). Sent on the reply lane to the API client slot, or with
// open clients (decision 4) to `to` (addr | port << 32, network order, as api_source::open_clients keeps them).
template<typename E>
TC_FN bool put_api_certificate(E& e, transport::Frame& frame, uint32_t k, uint32_t path, uint64_t to = 0) {
  namespace api = tc::consensus::coreb::external_api;
  const uint32_t mask = mask_for(k);
  if (!weighty(mask)) return false;
  const auto& r = at(k);
  const Tuple& t = r.votes[__ffs(mask) - 1].t;
  uint8_t* p = api_packets[path];
  const char tag[] = "TC/api-cert/v1";
  for (uint32_t i = 0; i < 16; ++i) p[i] = i < sizeof(tag) ? tag[i] : 0;
  auth::write32(p + 16, k); auth::write32(p + 20, mask); auth::write32(p + 24, __popc(mask));
  auth::write32(p + 28, MARKET);
  copy32(p + 32, chain_id); copy32(p + 64, members.genesis); put_tuple(p + 96, t);
  uint32_t size = CERT_HEAD;
  for (uint32_t j = 0; j < N; ++j) if (mask & (1u << j)) {
    auth::write32(p + size, j);
    for (uint32_t i = 0; i < 64; ++i) p[size + 4 + i] = r.votes[j].signature[i];
    size += CERT_ROW;
  }
  const auto& peer = e.wire.peers[api::ID - 1];
  uint8_t id[32];
  uint32_t length = 0;
  transport::message_id(p, size, id);
  return transport::encode(frame, p, size, id, 0, 1, api::ID, length) &&
         bridge::put(e.wire, e.produced, e.tail_seen, frame, length, 1, to ? uint32_t(to) : peer.addr,
                     to ? uint16_t(to >> 32) : peer.port[1]);
}
// Before range k's first reply datagram on `path`: its certificate, once.
template<typename E>
TC_FN bool lead_with_certificate(E& e, transport::Frame& frame, uint32_t k, uint32_t path) {
  if (!enabled || api_sent[path] > k) return true;
  if (!put_api_certificate(e, frame, k, path)) return false;
  api_sent[path] = k + 1;
  ++counts[CERT_SENT];
  return true;
}

// One turn (one block, whole warps; the driver launches it on the order stream after the pump): rank 0 picks
// the next board slot, warp 0 signs it, every warp checks received votes, rank 0 keeps and sends.
__device__ void turn() {
  __shared__ uint32_t signing, items;
  const uint32_t warp = threadIdx.x / 32, warps = blockDim.x / 32;
  if (!threadIdx.x) {
    signing = NONE; items = 0;
    if (enabled && live.who < N && !live.error) { signing = next_to_sign(); items = inbox_count; }
  }
  __syncthreads();
  if (signing == NONE && !items) {
    if (!threadIdx.x && enabled && live.who < N && !live.error) finish(NONE, 0);  // resends and asks
    return;
  }
  if (signing != NONE && !warp) {
    const auto& key = keys[live.who];
    crypto::ed25519::fast::sign_expanded_warp(key.secret, key.public_key, sign_message, MESSAGE_BYTES, sign_out,
                                              sign_scratch);
  }
  for (uint32_t i = warp; i < items; i += warps) {
    auto& item = inbox[i];
    const bool ok = crypto::ed25519::fast::verify_prepared_warp<2>(
        members.hot[item.signer], 32, members.hot_tables[item.signer], item.message, MESSAGE_BYTES,
        item.signature, 64, item.scratch);
    if (!(threadIdx.x % 32)) item.ok = ok;
  }
  __syncthreads();
  if (!threadIdx.x) finish(signing, items);
}
} // namespace result_cert

// The driver's switch (TC_TERM_RESULT_CERTIFICATES=1): the board this validator's sink writes, and the chain id
// (null: the term genesis stands in, see the header). Before the first range. out: [enabled, board bytes].
extern "C" __global__ void tc_term_result_certificates(result_cert::rb::Board* target, const uint8_t* chain,
                                                       uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  namespace rc = result_cert;
  if (target && live.who < N && live.count && !live.published && !rc::enabled) {
    rc::board = target;
    copy32(rc::chain_id, chain ? chain : auth::signing_chain(members.genesis));
    rc::enabled = 1;
  }
  out[0] = rc::enabled; out[1] = sizeof(rc::rb::Board);
}
extern "C" __global__ void tc_term_result_turn() {
  if (blockIdx.x || blockDim.x % 32) return;
  result_cert::turn();
}
// out: [enabled, who, signed, sent, certified floor, diverged, diverged at, board produced, COUNTS..., verified by N]
extern "C" __global__ void tc_term_result_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  namespace rc = result_cert;
  out[0] = rc::enabled; out[1] = live.who; out[2] = rc::signed_next; out[3] = rc::sent_next; out[4] = rc::floor_k;
  out[5] = rc::diverged; out[6] = rc::diverged_at; out[7] = rc::board ? atomicAdd(&rc::board->produced, 0u) : 0;
  for (uint32_t i = 0; i < rc::COUNTS; ++i) out[8 + i] = rc::counts[i];
  for (uint32_t i = 0; i < N; ++i) out[8 + rc::COUNTS + i] = rc::verified_by[i];
}
// Range k as this validator holds it: [mask, own, then per signer: state, position] then the certified tuple.
extern "C" __global__ void tc_term_result_range(uint32_t k, uint8_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  namespace rc = result_cert;
  const auto& r = rc::at(k);
  if (!rc::holds(k)) { for (uint32_t i = 0; i < 8 + 12 * N + 104; ++i) out[i] = 0; return; }  // range ring: gone
  auth::write32(out, r.mask); auth::write32(out + 4, r.own);
  for (uint32_t j = 0; j < N; ++j) {
    auth::write32(out + 8 + 12 * j, r.votes[j].state); auth::write64(out + 12 + 12 * j, r.votes[j].t.position);
  }
  const uint32_t first = r.mask ? __ffs(r.mask) - 1 : live.who < N ? live.who : 0;
  rc::put_tuple(out + 8 + 12 * N, r.votes[first].t);
}
// A background checkpoint's certificate: where range k's
// result votes live, so the host can read them with the copy engine (no kernel while the chain runs) and lay out the
// TC/api-cert/v1 certificate itself (cb_live_term_gpu.Checkpointer.certificate). Once, before the chain runs.
// out: [version 1, &ranges, sizeof(Range), SLOTS, offsetof mask, offsetof stamp, sizeof(Vote), offsetof Vote.state,
//       offsetof Vote.t, offsetof Vote.signature, the range ring on, N, MARKET].
extern "C" __global__ void tc_term_result_certificate_layout(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  namespace rc = result_cert;
  const auto& r = rc::ranges[0];
  const auto at = [&](const void* field) { return uint64_t(reinterpret_cast<const char*>(field) -
                                                           reinterpret_cast<const char*>(&r)); };
  out[0] = 1;  // the layout's version
  out[1] = reinterpret_cast<uint64_t>(&rc::ranges[0]);
  out[2] = uint64_t(reinterpret_cast<const char*>(&rc::ranges[1]) - reinterpret_cast<const char*>(&r));
  out[3] = rc::rb::SLOTS; out[4] = at(&r.mask); out[5] = at(&r.stamp);
  out[6] = uint64_t(reinterpret_cast<const char*>(&r.votes[1]) - reinterpret_cast<const char*>(&r.votes[0]));
  out[7] = at(&r.votes[0].state); out[8] = at(&r.votes[0].t); out[9] = at(r.votes[0].signature);
  out[10] = RANGE_RING_ON ? 1 : 0; out[11] = N; out[12] = MARKET;
}
// The term-end statement (the sink's core_b_live_sink.cu
// tc_live_sink_end_fields computes its fields from the committed state): this validator's hot-key signature over
//   "amoeba/tensor/term-end/v1" || chain id || term genesis || end position (u64 LE) || end node || export hash
//   || root-keys digest || next validator set                                                        (232 bytes)
// `fields` is the sink's output on the card (FIELDS_BYTES: ok u32, rows u32, position u64 at 8, node at 16, export
// hash at 48, root-keys digest at 80, next validator set at 144). One warp. out: [ok u32, signer u32, message 232,
// signature 64]; ok 0 when the sink had no statement (no range executed) or this is no validator.
namespace term_end {
constexpr uint32_t MESSAGE_BYTES = 232;
__device__ uint8_t message[MESSAGE_BYTES], signature[64];
__device__ crypto::ed25519::fast::WarpSignScratch scratch;
}
extern "C" __global__ void tc_term_end_sign(const uint8_t* fields, uint8_t* out) {
  if (blockIdx.x || blockDim.x != 32) return;
  namespace te = term_end;
  const bool ok = live.who < N && auth::read32(fields) == 1;
  if (!threadIdx.x) {
    for (uint32_t i = 0; i < 8 + te::MESSAGE_BYTES + 64; ++i) out[i] = 0;
    if (ok) {
      const uint8_t domain[32] = "amoeba/tensor/term-end/v1";
      copy32(te::message, domain);
      copy32(te::message + 32, result_cert::enabled ? result_cert::chain_id : auth::signing_chain(members.genesis));
      copy32(te::message + 64, members.genesis);
      for (uint32_t i = 0; i < 8; ++i) te::message[96 + i] = fields[8 + i];
      copy32(te::message + 104, fields + 16); copy32(te::message + 136, fields + 48); copy32(te::message + 168, fields + 80);
      copy32(te::message + 200, fields + 144);
    }
  }
  __syncwarp();
  if (!ok) return;
  const auto& key = keys[live.who];
  crypto::ed25519::fast::sign_expanded_warp(key.secret, key.public_key, te::message, te::MESSAGE_BYTES, te::signature,
                                            te::scratch);
  __syncwarp();
  if (!threadIdx.x) {
    auth::write32(out, 1); auth::write32(out + 4, live.who);
    for (uint32_t i = 0; i < te::MESSAGE_BYTES; ++i) out[8 + i] = te::message[i];
    for (uint32_t i = 0; i < 64; ++i) out[8 + te::MESSAGE_BYTES + i] = te::signature[i];
  }
}
#else
namespace result_cert {
TC_FN bool reply_ready(uint32_t) { return true; }
TC_FN bool withhold_votes() { return false; }
}
#endif
