#pragma once
// Included only by the isolated process fixture. One CUDA context holds one
// signing key or the independent public client. One term and journal span
// every range. Checked COMMIT credit limits how far the leader can emit.
#if TC_CB_TERM_FUNDED_STREAM
#include <cuda/atomic>
#include "../runtime/genesis.cuh"
#include "core_b_catchup.cuh"
#include "core_b_stale_certificate.h"
#if TC_CB_TERM_LIVE_MAILBOX
#include "../../../../tests/core_b_live_mailbox.cuh"
#endif
#if TC_CB_TERM_EXTERNAL_API
#include "../../../../tests/core_b_external_api.cuh"
#endif
#if TC_CB_TERM_LIVE_MAILBOX
#include "../../../../tests/core_b_result_board.cuh"  // result certificates (core_b_result_certificate.cuh)
#if TC_CB_ROW_PROOFS
#include "../../../../tests/core_b_row_proofs.cuh"  // row proofs (tests/core_b_external_api_proofs_tx.cuh)
#endif
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
#include "core_b_rolling_vote_wire.cuh"
#include "../../../../tests/core_b_live_receipt_transport.cuh"
#endif
#endif

#if TC_CB_INGRESS_AUTH
#if !TC_CB_TERM_FUNDED_STREAM || !TC_CB_TERM_EXTERNAL_API || !TC_CB_TERM_API_GRID_RX || !TC_CB_TERM_ARRIVAL
#error "ingress authentication requires funded grid arrival"
#endif
#include "../../../../../core_b_ingress_auth.cuh"
#endif

#if TC_CB_TERM_READY_COMMIT_CREDIT && !(TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API)
#error "ready commit credit requires the funded external API and its execution mailbox"
#endif

namespace stream_fixture {
#if !TC_CB_TERM_FUNDED_STREAM
constexpr uint32_t CORPUS_RANGES = 128;
#elif TC_CB_TERM_EXTENDED_CORPUS
constexpr uint32_t CORPUS_RANGES = 2049;
#elif TC_CB_TERM_LONG_CORPUS
constexpr uint32_t CORPUS_RANGES = 513;
#else
constexpr uint32_t CORPUS_RANGES = 129;
#endif
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_RANGE_RING && defined(TC_CB_TERM_RANGE_CAP)
// The production profile provisions a fixed number of physical slots. Absolute
// range ordinals still run to the term end and slot zero stays the bootstrap.
constexpr uint32_t MAX_RANGES = TC_CB_TERM_RANGE_CAP;
#else
constexpr uint32_t MAX_RANGES = CORPUS_RANGES;
#endif
#include "core_b_term_range_ring.cuh"
#ifndef TC_CB_TERM_STREAM_FLIGHT
#define TC_CB_TERM_STREAM_FLIGHT 8
#endif
constexpr uint32_t DEFAULT_FLIGHT = TC_CB_TERM_STREAM_FLIGHT, MAX_FLIGHT = 11, VOTE_EVERY = 2, JOBS = 8, OUTBOX = 32, ARCHIVE_IO = 16384;
static_assert(DEFAULT_FLIGHT > 0 && DEFAULT_FLIGHT <= MAX_FLIGHT);
static_assert(MAX_FLIGHT <= TERM_PROOF_RANGES, "flight exceeds certificate path");
// A newly emitted prefix advances at least one range beyond its base. Its
// supporters can sign all the way through the last published range.
static_assert(term_wire::HEADER_BYTES + 12 + N * term_wire::SUPPORT_BYTES +
              (MAX_FLIGHT - 1) * term_wire::RANGE_BYTES <= transport::FRAGMENT_BYTES,
              "the largest advancing certificate must fit this fixture's UDP lane");
#if TC_CB_TERM_FUNDED_STREAM
static_assert(MAX_FLIGHT <= batch::WIRE_SLOTS_);
#endif
#if !TC_CB_TERM_FUNDED_STREAM
static_assert(MAX_RANGES <= batch::WIRE_SLOTS, "preloaded synthetic body slots");
#endif
struct Datagram { uint32_t destinations, length, publication, prepare_tip; uint8_t data[transport::FRAGMENT_BYTES]; };
struct PrepareTrace {
  uint64_t proposal, staged, sequence, signed_at, sent;
  uint64_t supporting_tip[N];
};
struct PrepareShareTrace { uint64_t decoded, verified, retained; };
__device__ uint32_t trace_prepare;
__device__ RangeArray<PrepareTrace> prepare_trace;
__device__ RangeArray<PrepareShareTrace[N]> prepare_shares;
struct ProofJob {
  uint32_t state, ok;
  term_wire::ProofFrame<N> proof;
#if TC_CB_TERM_FUNDED_STREAM
  uint32_t wire_size;
  uint8_t received[transport::FRAGMENT_BYTES];
#endif
};
struct Stream {
  uint32_t who, count, error, archived, published, seen, verified_prepare, verified_commit, released;
  uint32_t marked_prepare, marked_commit, shared_prepare, shared_commit, io_phase, q_head, q_tail, tx_head, tx_tail;
  uint32_t prepare_proofs, commit_proofs, max_flight, shares, rejected, bad_acks;
  uint32_t maximal_ready, pending_prepare_width, prepare_widths[TERM_PROOF_RANGES + 1];
  uint64_t offer_period, offer_origin;
  RangeArray<uint64_t> publish, prepare_at, commit_at;
  RangeArray<uint64_t> formed_prepare, formed_commit;
  RangeArray<uint8_t> got; RangeArray<uint8_t[64]> signature; uint8_t archive_hash[32];
  AnchorArray<TermAnchor> anchors; RangeArray<TermRange> ranges; RangeArray<TermOrderSeal> seals;
  RangeArray<term_body::Part> part; RangeArray<term_body::Retained> held;
  term_frontier::Path window;
  ProofJob jobs[JOBS]; Datagram outgoing[OUTBOX];
};
__device__ Stream live;
// The ranges whose slots hold them: live.count; in ring mode the first range whose slot is not its own yet.
// Every guard or forward scan over per-range data is bounded by it.
TC_FN uint32_t open_count() { return range_ring::limit(live.count); }
// Contiguous copies of a few ranges for the proof helpers (range_ring::span; owner thread only).
__device__ TermRange span_ranges[TERM_PROOF_RANGES];
__device__ TermOrderSeal span_seals[TERM_PROOF_RANGES];
__device__ TermVerifyBlock<N> checks[JOBS];
__device__ uint32_t local_certificates, local_certificate_count;
__device__ uint32_t inline_certificate_check, inline_certificate_count;
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
__device__ bool commit_body_bypass;
__device__ uint32_t bypassed_commit_proofs, bypassed_commit_ranges;
__device__ bool speculative_commit_mailbox;
__device__ uint32_t speculative_commit_tip, speculative_commit_ranges;
__device__ uint32_t speculative_reply_hold_tip, speculative_reply_holds;

TC_FN uint32_t retained_body_limit() {
  // Leave space for the preview pin and, on large-body builds, the repair slot.
#if TC_CBC_LARGE_BODY
  constexpr uint32_t usable = batch::WIRE_SLOTS - 2;
#else
  constexpr uint32_t usable = batch::WIRE_SLOTS - 1;
#endif
  return live.released + usable;
}
#endif
#if TC_CB_TERM_FUNDED_STREAM
__device__ uint32_t overlap_prepare_wal, early_prepare_records, held_prepare_records;
__device__ journal::Ack held_prepare_ack;
#endif
struct Evidence { uint32_t size; uint64_t verified_ns; uint8_t bytes[transport::FRAGMENT_BYTES]; };
__device__ Evidence client_ledger[2 * MAX_RANGES];
__device__ uint32_t ledger_count;
__device__ term_journal::Writer<N> replayed_writer;
// Arrival sequencing: TC_CB_TERM_ARRIVAL blocks.
#include "core_b_term_arrival_fixture.cuh"

__device__ uint32_t flight_limit = DEFAULT_FLIGHT;
extern "C" __global__ void tc_term_stream_flight(uint32_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out = flight_limit;
}
extern "C" __global__ void tc_term_stream_flight_limit(uint32_t limit) {
  if (blockIdx.x || threadIdx.x) return;
  if (!limit || limit > MAX_FLIGHT || live.published || live.q_head || live.q_tail) {
    live.error = 90;
    return;
  }
  flight_limit = limit;
}


TC_FN uint32_t position_index(uint64_t pos) {
  uint32_t lo = 0, hi = live.count + 1;
#if TC_CB_TERM_RANGE_RING
  // Ring: only the anchors held here, [retired, opened] (positions monotone there), and anchor 0 (the
  // base), which keeps its slot for good.
  if (RANGE_RING_ON) {
    if (pos <= live.anchors[0].position) return pos == live.anchors[0].position ? 0u : range_ring::NONE;
    const uint32_t f = range_ring::load(range_ring::retired), o = range_ring::opened_after(f);
    lo = f;
    hi = (o < live.count ? o : live.count) + 1u;
  }
  const uint32_t top = hi - 1u;
#else
  const uint32_t top = live.count;
#endif
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (live.anchors[mid].position < pos) lo = mid + 1; else hi = mid;
  }
  return lo <= top && live.anchors[lo].position == pos ? lo : RING_NONE(MAX_RANGES + 1);
}
TC_FN uint32_t height(const TermAnchor& tip) {
  const uint32_t k = position_index(tip.position);
#if TC_CB_TERM_RANGE_RING
  if (k == range_ring::NONE) return k;
#endif
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled && k + 1 > arrival::known_anchors()) return RING_NONE(MAX_RANGES + 1);  // not known here yet
#endif
  return k <= live.count && term_same_anchor(tip, live.anchors[k]) ? k : RING_NONE(MAX_RANGES + 1);
}

#if TC_CB_TERM_FUNDED_STREAM
// Loss and repair. Everything in
// this namespace is inert until the driver calls tc_term_recovery_mode(1).
namespace recovery {
__device__ uint32_t enabled, adaptive_cohort;
__device__ uint32_t ack_tip[N];               // leader: highest range end named by each signer's verified PREPARE
__device__ uint32_t verified_end, first_unverified; // follower: one past the highest verified body; lowest unverified
__device__ uint32_t top;                      // one past the highest range whose proposal this endpoint holds
__device__ uint64_t progress_at;              // card time of the last certificate-cursor advance
__device__ RangeArray<uint64_t> full_want_at; // follower: card time of the last whole-body request per range
__device__ unsigned long long body_wants, cohort_changes;
}
#endif
__device__ unsigned long long control_rx_dropped;  // control datagrams dropped
// Result certificates: before the funded fixture, whose reply path
// gates on them.
#include "core_b_result_certificate.cuh"
#if TC_CB_TERM_FUNDED_STREAM
#include "core_b_term_funded_stream_fixture.cuh"
#include "core_b_term_funded_tx_fixture.cuh"
#include "core_b_term_archive_serve_tx.cuh"
#if TC_TERM_NODISK
#include "core_b_term_nodisk_fixture.cuh"
#endif
#if TC_CB_TERM_LIVE_MAILBOX
#include "../../../../tests/core_b_live_source_fixture.cuh"
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
#include "../../../../tests/core_b_live_receipt_source_fixture.cuh"
#endif
#endif
TC_FN bool window() {
  const uint32_t from = live.verified_commit;
#if TC_CB_TERM_ARRIVAL
  // Ring: only ranges whose slots are theirs (a ring smaller than the flight window).
  uint32_t n = open_count() - from < flight_limit ? open_count() - from : flight_limit;
  if (arrival::enabled) {  // the path covers only ranges whose contents are known here
    const uint32_t known = arrival::known_anchors();
    n = known > from + 1 ? min(n, known - 1 - from) : 0;
  }
#else
  const uint32_t n = live.count - from < flight_limit ? live.count - from : flight_limit;
#endif
  return term_frontier::path_from(members.genesis, MARKET, 1, live.anchors[from], range_ring::span(live.ranges, from, n, span_ranges), n, live.window);
}
TC_FN bool packet(uint32_t destinations, uint32_t size) {
  if (!size || size > transport::FRAGMENT_BYTES || live.tx_tail - live.tx_head == OUTBOX) return false;
  auto& p = live.outgoing[live.tx_tail++ % OUTBOX];
  p.destinations = destinations; p.length = size; p.publication = p.prepare_tip = 0;
  for (uint32_t i = 0; i < size; ++i) p.data[i] = endpoints[live.who].packet[i];
  return true;
}
__device__ void flush() {
  auto& e = endpoints[live.who];
  while (live.tx_head != live.tx_tail) {
    auto& p = live.outgoing[live.tx_head % OUTBOX];
    for (uint32_t i = 0; i < p.length; ++i) e.packet[i] = p.data[i];
    for (uint32_t v = 0; v < PEERS; ++v) if (p.destinations & (1u << v)) {
      if (!send(live.who, v, p.length)) return;
      if (p.prepare_tip) prepare_trace[p.prepare_tip - 1].sent = now_ns();
      if (p.publication && !live.publish[p.publication-1]) {
        live.publish[p.publication-1] = now_ns();
        const uint32_t in_flight = p.publication - live.verified_commit;
        if (in_flight > live.max_flight) live.max_flight = in_flight;
      }
      p.destinations &= ~(1u << v);
    }
    ++live.tx_head;
  }
}
#if TC_CB_TERM_FUNDED_STREAM
#include "core_b_term_recovery_fixture.cuh"
#endif
#if TC_CB_TERM_API_GRID_RX
// A private signature is prepared only after all request bytes for its range
// arrived. The owner remains the sole publisher and enforces COMMIT credit.
constexpr uint32_t PROPOSAL_SIGNERS = 8;
struct ProposalSignature { uint32_t state; uint8_t bytes[64]; };
struct ProposalSigner {
  uint8_t message[TERM_VOTE_BYTES];
  crypto::ed25519::fast::WarpSignScratch scratch;
};
__device__ RangeArray<ProposalSignature> proposal_signatures;
__device__ ProposalSigner proposal_signers[PROPOSAL_SIGNERS];
__device__ uint32_t ahead_proposal_signing, ahead_proposal_hits, ahead_proposal_misses;

extern "C" __global__ void tc_term_stream_ahead_proposal_signing() {
  if (!blockIdx.x && !threadIdx.x && !live.who) ahead_proposal_signing = 1;
}
extern "C" __global__ void tc_term_stream_prepare_proposals() {
  if (!ahead_proposal_signing || blockIdx.x >= PROPOSAL_SIGNERS || blockDim.x != 32) return;
  __shared__ uint32_t candidate;
  auto& signer = proposal_signers[blockIdx.x];
  if (!threadIdx.x) {
    const uint32_t k = atomicAdd(&live.published, 0u) + blockIdx.x;
    candidate = RING_NONE(MAX_RANGES);
#if TC_CB_TERM_ARRIVAL
    if (arrival::enabled && !blockIdx.x) arrival::try_advance();
#endif
    if (k < live.count && range_ring::writable(k) && funded::api_source::ready(k) &&
#if TC_CB_TERM_ARRIVAL
        (!arrival::enabled || arrival::known(k)) &&  // the anchor it signs is made at the leader's verify
#endif
        atomicCAS(&proposal_signatures[k].state, 0u, 1u) == 0) {
      term_vote_message(signer.message, members, MARKET, 0, TERM_PROPOSE, live.anchors[k+1]);
      candidate = k;
    }
  }
  __syncwarp();
  if (candidate == RING_NONE(MAX_RANGES)) return;
  auto& ready = proposal_signatures[candidate];
  const auto& key = keys[0];
  crypto::ed25519::fast::sign_expanded_warp(key.secret, key.public_key, signer.message,
                                           TERM_VOTE_BYTES, ready.bytes, signer.scratch);
  if (!threadIdx.x) {
    __threadfence();
    atomicExch(&ready.state, 2u);
  }
}
extern "C" __global__ void tc_term_stream_ahead_proposal_stats(uint32_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = ahead_proposal_hits;
  out[1] = ahead_proposal_misses;
}
#endif

__device__ bool dispatch_frame(uint32_t source, const uint8_t* raw, uint32_t length);  // below
__device__ void offer() {
  if (live.who || !live.archived) return;
  auto& e = endpoints[0];
  if (!live.offer_origin) live.offer_origin = now_ns();
#if TC_CB_TERM_LIVE_RECEIPTS
  receipt_source::release_requests();
#endif
  while (live.published < live.count && live.published - live.verified_commit < flight_limit) {
    const uint32_t k = live.published;
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
    if ((commit_body_bypass || speculative_commit_mailbox) && k >= retained_body_limit()) return;
#endif
    if (live.offer_period && now_ns() - live.offer_origin < k * live.offer_period) return;
#if TC_CB_TERM_EXTERNAL_API
    if (!funded::api_source::ready(k)) return;
#endif
#if TC_CB_TERM_ARRIVAL
    // The leader proposes range k once it computed k's root (at its ingress, or at its verify) and
    // extended the chain.
    if (arrival::enabled && !arrival::known(k)) arrival::try_advance();
    if (arrival::enabled && !arrival::known(k)) return;
    if (arrival::enabled && !arrival::refresh_window()) { live.error = 122; return; }
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
    if (!receipt_source::range_released(k)) return;
#endif
    auto& p = e.proposal;
    p.header = {TERM_PROPOSE, live.anchors[k+1]}; p.count = 1; p.path[0] = live.ranges[k];
#if TC_CB_TERM_API_GRID_RX
    auto& cached = proposal_signatures[k];
    const bool prepared = ahead_proposal_signing && atomicAdd(&cached.state, 0u) == 2u;
    if (prepared) {
      __threadfence();
      copy32(p.signature, cached.bytes);
      copy32(p.signature + 32, cached.bytes + 32);
    } else
#endif
      sign(0, p.header.target, TERM_PROPOSE, p.signature);
    wire::Writer out{e.packet, sizeof(e.packet), 0, true};
    if (!term_wire::put_proposal(out, members.genesis, MARKET, p)) { live.error = 1; return; }
    // The leader no longer sends its own proposal to itself over the
    // network (a lost copy left it waiting on that range for good: recovery re-sends a proposal only to
    // an endpoint that asks, and the leader never asks itself). It takes it through the same decoder
    // below, as local certificates do.
    if (!packet(((1u << PEERS) - 1) & ~1u, out.used)) return;
#if TC_CB_TERM_FUNDED_STREAM
    recovery::keep_proposal(k, p.signature);
#endif
#if TC_CB_TERM_API_GRID_RX
    if (ahead_proposal_signing) {
      if (prepared) ++ahead_proposal_hits; else ++ahead_proposal_misses;
      live.outgoing[(live.tx_tail - 1) % OUTBOX].publication = atomicAdd(&live.published, 1u) + 1;
    } else
#endif
      live.outgoing[(live.tx_tail - 1) % OUTBOX].publication = ++live.published;
    // The leader's own copy (see above): the exact wire decoder and checks any endpoint applies.
    if (!dispatch_frame(0, e.packet, out.used)) { live.error = 65; return; }
  }
}
__device__ bool data(uint32_t source, const uint8_t* raw, uint32_t length) {
  auto& e = endpoints[live.who]; const uint64_t pos = auth::read64(raw + 68);
#if TC_CB_TERM_ARRIVAL
  uint32_t at = position_index(pos);
#else
  const uint32_t at = position_index(pos);
#endif
#if TC_CB_TERM_ARRIVAL
  // Stage B: a range closed early ends where no preset position says, so a proposal whose target
  // matches no known anchor is taken as one for the next range (k = known - 1); take_proposal then
  // checks its path from the anchor held here, and adopt() its width.
  if (arrival::close_mode && (!at || at > live.count)) at = arrival::known_anchors();
#endif
  if (!at || at > live.count) return false;
  const uint32_t k = at - 1;
#if TC_CB_TERM_RANGE_RING
  // Ring: a proposal for a range whose slot is not its own: a late copy of a retired range is dropped, and
  // recovery asks again for one that does not fit yet.
  if (RANGE_RING_ON && !range_ring::writable(k)) {
    ++range_ring::dropped;
    if (k >= range_ring::load(range_ring::retired) && k + 1 > recovery::top) recovery::top = k + 1;
    return true;
  }
#endif
#if TC_CB_TERM_FUNDED_STREAM
  // A re-sent or duplicated copy of the statement already held changes nothing.
  if (recovery::enabled && live.got[k] && recovery::same_proposal(k, raw, length)) {
    ++recovery::duplicate_proposals;
    return true;
  }
#endif
#if TC_CB_TERM_ARRIVAL
  // Chain rule: proposal k is checked on top of the anchor k held here; one for a later position
  // waits (recovery re-requests what is missing).
  if (arrival::enabled && k + 1 > arrival::known_anchors()) {
    ++arrival::early_proposals;
#if TC_CB_TERM_FUNDED_STREAM
    // An early proposal is evidence that the leader proposed up to k, so
    // ranges below it are missing here. Without this the endpoint held nothing beyond its cursor, recovery
    // saw no outstanding work and never asked, and it dropped every later proposal as early for good.
    // `top` only makes this endpoint ask (STATUS); it is never voted on.
    if (recovery::enabled && k + 1 > recovery::top) recovery::top = k + 1;
#endif
    return true;
  }
#endif
  if (!term_wire::take_proposal(raw, length, source, members, MARKET, 1, live.anchors[k], e.proposal, e.crypto) ||
      e.proposal.count != 1) return false;
#if TC_CB_TERM_ARRIVAL
  // First proposal for k: adopt the range the leader signed (its root is checked against this
  // endpoint's own bytes before any vote, in install_body).
  if (arrival::enabled && !arrival::known(k)) {
    if (!arrival::adopt(k, e.proposal.path[0], e.proposal.header.target)) { ++arrival::bad_ranges; return true; }
#if TC_CB_TERM_FUNDED_STREAM
    if (arrival::close_mode) funded::arrival_adopted(k);  // stage B: this endpoint's layout of k
#endif
    if (!arrival::refresh_window()) return false;
  }
#endif
  if (!term_same_anchor(e.proposal.header.target, live.anchors[k + 1])) {
#if TC_CB_TERM_FUNDED_STREAM
    // A validly signed proposal for this position with another target: the
    // leader signed two statements for one position. It is refused and
    // counted; nothing derived from it is kept, signed or sent.
    if (recovery::enabled) { ++recovery::equivocations; return true; }
#endif
    return false;
  }
  if (live.got[k]) return true;
#if !TC_CB_TERM_FUNDED_STREAM
  if (live.who < N && (!term_body::acquire(members, MARKET, live.who, 1, live.anchors[k], e.proposal.path[0],
                                           &live.part[k], nullptr, 1, live.held[k], e.tree, e.crypto) ||
                        !term_body::seal(live.held[k], e.proposal.path[0], live.seals[k]))) return false;
#endif
  for (uint32_t i = 0; i < 64; ++i) live.signature[k][i] = e.proposal.signature[i];
  live.got[k] = 1;
#if TC_CB_TERM_FUNDED_STREAM
  if (k + 1 > recovery::top) recovery::top = k + 1;
  funded::held_at[k] = now_ns();  // core_b_body_want_policy.h: an absent body's grace runs from here
#endif
  if (trace_prepare) prepare_trace[k].proposal = now_ns();
#if TC_CB_TERM_FUNDED_STREAM
  funded::progress();
#else
  while (live.seen < live.count && live.got[live.seen]) ++live.seen;
#endif
  return true;
}
#if TC_CB_TERM_WARP_COLLECTOR
namespace vote_batch {
// One owner and one pump block. A transport packet can retire immediately
// after strict decoding: each outstanding share has its own immutable copy.
constexpr uint32_t CAPACITY = 8;
struct Slot {
  term_wire::VoteFrame vote;
  uint8_t message[TERM_VOTE_BYTES];
  crypto::ed25519::VerifyScratch scratch;
  uint32_t verified;
  uint64_t decoded_at, verified_at;
};
__device__ Slot slots[CAPACITY];
__device__ uint32_t count;

TC_FN bool enabled() { return live.who == 0 && blockDim.x >= 32 && blockDim.x % 32 == 0; }

TC_FN void enqueue(uint32_t source, const uint8_t* bytes, uint32_t length) {
  auto& vote = slots[count].vote;
  if (!term_wire::decode_vote(bytes, length, source, members, MARKET, vote) ||
      !(members.hot_purposes[source] & HOT_VOTES)) {
    ++live.rejected;
    return;
  }
  if (trace_prepare) slots[count].decoded_at = now_ns();
  ++count;
}

// Every lane participates. Each warp verifies a different signer's message
// (or a different vote from that signer) and never writes the frontier.
__device__ __noinline__ void verify_and_retain() {
  __syncthreads();
  for (uint32_t i = threadIdx.x / 32; i < count; i += blockDim.x / 32) {
    auto& job = slots[i];
    const auto& vote = job.vote;
    const uint32_t signer = vote.signer;
    if (!(threadIdx.x % 32))
      term_vote_message(job.message, members, MARKET, signer, vote.header.phase, vote.header.target);
    __syncwarp();
    const bool ok = crypto::ed25519::fast::verify_prepared_warp<2>(
        members.hot[signer], 32, members.hot_tables[signer], job.message, TERM_VOTE_BYTES,
        vote.signature, 64, job.scratch);
    if (!(threadIdx.x % 32)) {
      job.verified = ok;
      if (trace_prepare) job.verified_at = now_ns();
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    auto& frontier = endpoints[0].frontiers;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& job = slots[i];
#if TC_TERM_NODISK
      const bool kept = job.verified && term_frontier::retain_verified(frontier, members, live.window, job.vote);
      nodisk_test::note_share(job.vote.signer, job.verified, kept);
      if (kept) {
#else
      if (job.verified && term_frontier::retain_verified(frontier, members, live.window, job.vote)) {
#endif
        ++live.shares;
#if TC_CB_TERM_FUNDED_STREAM
        recovery::acknowledged(job.vote);
#endif
        if (trace_prepare && job.vote.header.phase == TERM_PREPARE) {
          const uint32_t tip = height(job.vote.header.target);
          if (tip && tip <= live.count) {
            auto& share = prepare_shares[tip - 1][job.vote.signer];
            if (!share.retained) share = {job.decoded_at, job.verified_at, now_ns()};
          }
        }
      } else ++live.rejected;
    }
    count = 0;
  }
}
} // namespace vote_batch
#endif

#include "core_b_peer_prepare_fixture.cuh"
__device__ bool dispatch_frame(uint32_t source, const uint8_t* raw, uint32_t length) {
  auto& e = endpoints[live.who];
  if (length < term_wire::HEADER_BYTES) return false;
  const auto kind = auth::read32(raw + 52);
#if TC_CB_TERM_FUNDED_STREAM
  if (kind == recovery::STATUS_KIND) return recovery::receive_status(source, raw, length);
  if (source >= N) return false; // the keyless client sends nothing but STATUS
#endif
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
  if (kind == result_cert::VOTE_KIND || kind == result_cert::ASK_KIND) return result_cert::receive(source, raw, length);
#endif
  if(kind==peer_prepare::COPY_KIND)return peer_prepare::receive_copy(source,raw,length);
#if TC_CB_TERM_LIVE_RECEIPTS
  if (kind == term_receipt_wire::SHARE_KIND || kind == term_receipt_wire::WITNESS_KIND)
    return receipt_source::receive(source, kind, raw, length);
#endif
  if (kind == term_wire::PROPOSAL) return data(source, raw, length);
  if (kind == term_wire::VOTE) {
    if (live.who || source >= N) return false;
#if TC_WORM_GUARD
    // A follower's worm section rides after its vote (worm_seal::append; vote and section within one
    // transport::FRAGMENT_BYTES packet). The leader counts the 176-byte vote first and only then reads the trailing
    // bytes (outside review, 11-30, item 6): a section never delays or changes a vote.
    // A scope guard, not a second call: dispatch_frame stays inlinable (a recursive call cost every frame, 30 Nov).
    struct WormAfterVote {
      const uint8_t* part; uint32_t bytes;
      __device__ ~WormAfterVote() { if (bytes) ::tc::worm::inbox::push(part, bytes); }
    } after_vote{raw + term_wire::VOTE_BYTES, length > term_wire::VOTE_BYTES ? length - term_wire::VOTE_BYTES : 0u};
    if (after_vote.bytes) length = term_wire::VOTE_BYTES;
#endif
    // A quorum for an already finalized tip cannot advance this collector.
    if (auth::read64(raw + 68) <= live.anchors[live.verified_commit].position) return true;
#if TC_CB_TERM_WARP_COLLECTOR
    if (vote_batch::enabled()) {
      vote_batch::enqueue(source, raw, length);
      return true;
    }
#endif
    if (!term_frontier::receive(e.frontiers, members, live.window, source, raw, length, e.vote, e.crypto)) {
      ++live.rejected; return true; // invalid or late shares cannot change the retained frontier
    }
#if TC_CB_TERM_FUNDED_STREAM
    recovery::acknowledged(e.vote);
#endif
    ++live.shares; return true;
  }
  if (kind == term_wire::CERTIFICATE) {
#if TC_CB_TERM_FUNDED_STREAM
    // Mode 2: a certificate is checked in full whoever forwards it, so any validator may.
    const bool peer = source && recovery::holders && source < N && live.who;
    if (peer) {
      if (!recovery::solicited() || live.q_tail - live.q_head >= JOBS) return true;  // dropped; asked again if needed
      ++recovery::peer_certificates;
    } else
#endif
    if (source || live.q_tail - live.q_head >= JOBS) return false;
    auto& job = live.jobs[live.q_tail % JOBS];
#if TC_CB_TERM_ARRIVAL
    // A certificate for a range whose proposal this endpoint does not hold yet cannot be checked
    // against its chain; it is dropped and counted (a holder serves it again).
    if (arrival::enabled && term_wire::read_proof(raw, length, members.genesis, MARKET, job.proof.header,
                                                  job.proof.certificate) &&
        height(job.proof.header.target) > live.count &&
        (arrival::close_mode ||  // stage B: positions past the known anchors are not preset
         (position_index(job.proof.header.target.position) <= live.count &&
          position_index(job.proof.header.target.position) + 1 > arrival::known_anchors()))) {
      ++arrival::unknown_targets;
      return true;
    }
#endif
    if (!term_wire::read_proof(raw, length, members.genesis, MARKET, job.proof.header, job.proof.certificate) ||
        height(job.proof.header.target) > live.count) {
#if TC_CB_TERM_FUNDED_STREAM
      if (peer) { ++recovery::certificates_invalid; return true; }  // a follower's garbage is never fatal
#endif
      return false;
    }
#if TC_CB_TERM_FUNDED_STREAM
    // A certificate whose end this endpoint already received or applied adds
    // nothing; skip its verification instead of queueing a second copy.
    if (recovery::enabled && !recovery::fresh_certificate(job.proof.header.phase, height(job.proof.header.target)))
      return true;
#endif
#if TC_CB_TERM_FUNDED_STREAM
    if (live.who == CLIENT) {
      if (length > sizeof(job.received)) return false;
      job.wire_size=length;
      for (uint32_t i=0;i<length;++i) job.received[i]=raw[i];
    }
#endif
#if TC_CB_TERM_FUNDED_STREAM && TC_RECOVERY_MUTANT_TRUST_PEER
    // Deliberately broken build for the gate: a certificate forwarded by a follower is taken as
    // verified. The forged-certificate test must catch this (certificates_invalid stays 0).
    if (peer) { job.ok = 1; ++live.q_tail; __threadfence(); atomicExch(&job.state, DONE); return true; }
#endif
    ++live.q_tail; __threadfence(); atomicExch(&job.state, QUEUED);
    return true;
  }
  return false;
}
__device__ void receive() {
  auto& e = endpoints[live.who];
  for (uint32_t budget = 0; budget < 32; ++budget) {
    const auto* slot = bridge::peek(e.wire, 0, e.taken); if (!slot) break;
    const auto head = __ldcg(reinterpret_cast<const uint4*>(slot)); bool ok = false;
    if (head.x >= transport::FRAME_HEADER && head.x <= TC_WIRE_FRAME_MAX && !(head.y & 0xffff)) {
      bridge::copy(e.frame, slot, head.x); const uint32_t src = net::get32(e.frame.bytes + 26);
#if TC_CB_TERM_FUNDED_STREAM
      // With recovery on, the leader also takes STATUS from the keyless client.
      const uint32_t senders = recovery::enabled && !live.who ? PEERS : N;
#else
      constexpr uint32_t senders = N;
#endif
      if (src && src <= senders) {
        const auto& p = e.wire.peers[src - 1]; transport::Fragment f{};
        if ((p.flags & TC_WIRE_PEER_PRESENT) && p.addr == head.z && p.src_port[0] == (head.w & 0xffff) &&
            transport::decode(e.frame, head.x, src, live.who + 1, f) && !f.index && f.length == f.total &&
            f.total >= term_wire::HEADER_BYTES) {
          if (auth::read32(f.payload + 52) == term_wire::CERTIFICATE && live.q_tail - live.q_head == JOBS) {
#if TC_CB_TERM_FUNDED_STREAM
            // Mode 2 (section 9.7): every certificate can be had again from a holder's ring, so
            // when the queue head waits on bodies the incoming one is shed rather than blocking
            // this lane: a re-sent proposal behind it may be what those bodies wait for.
            if (recovery::shed_certificate()) { bridge::take(e.wire, 0, e.taken); continue; }
            // Otherwise kept in order on the ring (mode 1: the leader keeps only its latest).
            if (recovery::enabled) ++recovery::certificates_dropped;  // counts head-of-line waits
#endif
            break;
          }
#if TC_CB_TERM_WARP_COLLECTOR
          if (auth::read32(f.payload + 52) == term_wire::VOTE && vote_batch::enabled() &&
              vote_batch::count == vote_batch::CAPACITY) break; // leave this packet on the ring
#endif
          uint8_t id[32]; transport::message_id(f.payload, f.length, id);
          if (equal(id, f.id, 32)) ok = dispatch_frame(src - 1, f.payload, f.length);
        }
      }
    }
    bridge::take(e.wire, 0, e.taken);
    // A control datagram that is not a well-formed message from a peer at
    // its registered address, or that the dispatcher refuses, is dropped and counted. Votes and
    // certificates carry their own signatures and are checked where they are used, so a dropped
    // datagram can only cost liveness (recovery asks again); it never stops the endpoint.
    if (!ok) ++control_rx_dropped;
  }
}
__device__ bool apply_checked(const ProofJob& j, uint32_t k) {
  auto& e = endpoints[live.who];
  const bool prepare = j.proof.header.phase == TERM_PREPARE;
  uint32_t& prior = prepare ? live.verified_prepare : live.verified_commit;
  if (k <= prior) return true;
#if TC_CB_TERM_LIVE_MAILBOX
  if (!prepare) {
    uint32_t handoff = prior;
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_EXTERNAL_API
    if (speculative_commit_mailbox) handoff = max(handoff,speculative_commit_tip);
#endif
    if (k>handoff && !live_source::publish(handoff,k,j.proof)) return false;
  }
#endif
  const uint64_t stamp = now_ns();
  if (live.who == CLIENT) {
#if TC_CB_TERM_RANGE_RING
    // Ring: the observer keeps the latest 2 * MAX_RANGES proofs (tc_term_stream_certificate reads them).
    if (!RANGE_RING_ON && ledger_count == 2 * MAX_RANGES) { live.error = 16; return false; }
    auto& evidence = client_ledger[ledger_count % (2 * MAX_RANGES)];
#else
    if (ledger_count == 2 * MAX_RANGES) { live.error = 16; return false; }
    auto& evidence = client_ledger[ledger_count];
#endif
    wire::Writer encoded{evidence.bytes, sizeof(evidence.bytes), 0, true};
    if (!term_wire::put_proof(encoded, members.genesis, MARKET, j.proof)) { live.error = 17; return false; }
#if TC_CB_TERM_FUNDED_STREAM
    if (encoded.used!=j.wire_size || !equal(evidence.bytes,j.received,j.wire_size)) { live.error=24; return false; }
    for (uint32_t i=0;i<j.wire_size;++i) evidence.bytes[i]=j.received[i];
#endif
    evidence.size = encoded.used; evidence.verified_ns = stamp; ++ledger_count;
  }
  auto& at = prepare ? live.prepare_at : live.commit_at;
#if TC_CB_TERM_FUNDED_STREAM
  const bool keep_earlier = prepare && recovery::enabled && live.who == CLIENT;
#else
  constexpr bool keep_earlier = false;
#endif
  for (uint32_t i = prior; i < k; ++i) if (!keep_earlier || !at[i]) at[i] = stamp;
#if TC_CB_TERM_FUNDED_STREAM
  if (recovery::enabled && live.who == CLIENT) {
    // The observer's stamps (section 9.7): a COMMIT certificate implies a PREPARE certificate for
    // its prefix, so one applied before a re-sent PREPARE stamps PREPARE too, and the late PREPARE
    // keeps that earlier stamp.
    if (!prepare) { for (uint32_t i = range_ring::held_from(); i < k; ++i) if (!live.prepare_at[i]) live.prepare_at[i] = stamp; }
  }
  recovery::hold_certificate(j.proof, k);
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
  if (!prepare) receipt_source::committed(prior, k, stamp);
#endif
  prior = k;
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_EXTERNAL_API
  if (!prepare && !live.who) funded::api_source::release_reply_credit(k);
#endif
  if (prepare) { ++live.prepare_proofs; if (live.who < N) e.saved_prepare = j.proof; }
  else { ++live.commit_proofs; if (live.who == 0 && !window()) live.error = 4; }
  return !live.error;
}

// The same owner executes apply_checked and stage; this code only offers the
// exact PREPARE result. COMMIT WAL, checked ACK and signing stay in stage().
__device__ void peer_prepare_check(){
  using namespace peer_prepare;
  if(!active() || blockDim.x<TermVerifyBlock<N>::threads || blockDim.x%32)return;
  __syncthreads(); // receive() and WAL poll belonged to lane zero immediately before this hook.
  if(!threadIdx.x){picked=0;if(!live.error)choose();}
  __syncthreads();const unsigned target=picked;if(!target)return;
  const auto& proof=candidate.proof;
  const bool passed=term_verify_prefix_block<N,true>(members,MARKET,TERM_PREPARE,proof.header.target,
                                                     proof.certificate,signature_scratch);
  if(!threadIdx.x){
    if(passed){const unsigned before=live.verified_prepare;
      if(apply_checked(candidate,target) && live.verified_prepare>before){
        ++advanced;unequal+=proof.certificate.count!=0;const auto time=now_ns();
        for(unsigned i=before;i<target;++i)local_at[i]=time;
      }
    }else ++invalid;
  }
  __syncthreads();
}
extern "C" __global__ void tc_term_peer_prepare_mode(unsigned mode,uint64_t* out){
  if(threadIdx.x||blockIdx.x)return;
  if(mode<=1 && !live.published && !live.verified_prepare)peer_prepare::enabled=mode;
  out[0]=peer_prepare::enabled;out[1]=peer_prepare::emitted;out[2]=peer_prepare::received;out[3]=peer_prepare::skipped;
  out[4]=peer_prepare::attempts;out[5]=peer_prepare::invalid;out[6]=peer_prepare::advanced;out[7]=peer_prepare::unequal;
}
extern "C" __global__ void tc_term_peer_prepare_stamps(uint64_t* out){
  const unsigned i=blockDim.x*blockIdx.x+threadIdx.x, k=range_ring::export_base(live.count)+i;
  if(i<range_ring::export_rows(live.count))out[i]=range_ring::held(k)?peer_prepare::local_at[k]:0;
}
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
__device__ void apply_body_ready_commits() {
  for (uint32_t q = live.q_head + 1; q != live.q_tail; ++q) {
    auto& j = live.jobs[q % JOBS];
    if (atomicAdd(&j.state, 0u) != DONE) return;
    __threadfence();
    const uint32_t k = height(j.proof.header.target);
    if (!j.ok || k > live.count) return;
    if (j.proof.header.phase == TERM_PREPARE) continue;
    if (j.proof.header.phase != TERM_COMMIT || k > live.seen) return;
    const uint32_t prior = live.verified_commit;
    if (k <= prior) continue;
    if (!apply_checked(j,k)) return;
    // Keep the verified job until ordered retirement. Its target is now
    // covered, so retirement skips the COMMIT side effects.
    ++bypassed_commit_proofs;
    bypassed_commit_ranges += k - prior;
  }
}

#if TC_CB_TERM_READY_COMMIT_CREDIT
__device__ bool ready_commit_credit;
__device__ uint64_t ready_commit_proofs, ready_commit_ranges;

// Only the leader's queue owner retires or changes a DONE job. A verified
// certificate can cover a prefix already handed to execution while an
// unrelated queue head still waits. The normal checked-proof application
// publishes credit only after local durability covers that entire prefix.
TC_FN void credit_staged_commits() {
#if TC_TERM_NODISK
  if (funded::nodisk_bodies) return;
#endif
  const uint32_t prior = live.verified_commit;
  const uint32_t upper = min(live.seen, speculative_commit_tip);
  if (!ready_commit_credit || !speculative_commit_mailbox || live.who || live.error ||
      !recovery::enabled || prior >= upper || !term_fixed_authority(members)) return;
  uint32_t best = prior, selected = live.q_head;
  for (uint32_t q = live.q_tail; q != live.q_head;) {
    --q;
    auto& j = live.jobs[q % JOBS];
    if (atomicAdd(&j.state, 0u) != DONE) continue;
    __threadfence();
    if (!j.ok || j.proof.header.phase != TERM_COMMIT) continue;
    const uint32_t k = height(j.proof.header.target);
    if (k > best && k <= upper) {
      best = k; selected = q;
      if (k == upper) break;
    }
  }
  if (best != prior && apply_checked(live.jobs[selected % JOBS], best)) {
    ++ready_commit_proofs;
    ready_commit_ranges += best - prior;
  }
}

extern "C" __global__ void tc_term_ready_commit_credit(uint32_t mode, uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  if (mode <= 1 && !live.published && !live.who && speculative_commit_mailbox)
    ready_commit_credit = mode;
  out[0] = ready_commit_credit; out[1] = ready_commit_proofs; out[2] = ready_commit_ranges;
}
#endif

// Stage execution on already checked COMMITs while the leader's local
// archive finishes. The consensus cursor and API still wait for live.seen.
__device__ void stage_commit_execution() {
  uint32_t handoff=max(live.verified_commit,speculative_commit_tip);
  for (uint32_t q=live.q_head;q!=live.q_tail;++q) {
    auto& j=live.jobs[q%JOBS];
    if (atomicAdd(&j.state,0u)!=DONE) return;
    __threadfence();
    const uint32_t end=height(j.proof.header.target);
    if (!j.ok || end>live.count) return;
    if (j.proof.header.phase==TERM_PREPARE) continue;
    if (j.proof.header.phase!=TERM_COMMIT) return;
    if (end<=handoff) continue;
    // A ready durable handoff belongs to the ordinary queue/apply path.
    if (end<=live.seen || end-handoff>flight_limit) return;
    for (uint32_t k=handoff;k<end;++k)
      if (!live.got[k] || !funded::state.verified_at[k]) return;
    if (!live_source::publish(handoff,end,j.proof,true)) return;
    speculative_commit_ranges+=end-handoff;
    speculative_commit_tip=handoff=end;
  }
}
#endif

__device__ void apply() {
#if TC_CB_TERM_READY_COMMIT_CREDIT
  credit_staged_commits();
  if (live.error) return;
#endif
  while (live.q_head != live.q_tail) {
    auto& j = live.jobs[live.q_head % JOBS];
    if (atomicAdd(&j.state, 0u) != DONE) break;
    __threadfence(); const uint32_t k = height(j.proof.header.target);
#if TC_CB_TERM_FUNDED_STREAM
    // With recovery on, certificates also come from re-sends and (mode 2) from any validator: one
    // that fails verification is dropped and counted, never applied and never fatal.
    if (!j.ok && recovery::enabled) { ++recovery::certificates_invalid; ++live.q_head; atomicExch(&j.state, FREE); continue; }
#endif
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_RANGE_RING
    // The range ring with recovery: a verified certificate whose target this endpoint held when it queued it can
    // name an anchor the ring has since retired (or a slot a later anchor took) by the time it reaches the head: a
    // follower catching up retires ranges fast while certificates wait. It is dropped (counted, never fatal) only
    // when its target is at or below this endpoint's own committed tip, i.e. it certifies ranges already committed
    // here; one above the tip waits at the head until its anchor resolves (core_b_stale_certificate.h).
    // Nothing is applied or signed for it.
    if (RANGE_RING_ON && recovery::enabled && j.ok && k > live.count && term_fixed_authority(members)) {
      if (tc_stale_certificate::action(j.proof.header.target.position,
                                       live.anchors[live.verified_commit].position) ==
          tc_stale_certificate::DROP_APPLIED) {
        ++recovery::stale_certificates; ++live.q_head; atomicExch(&j.state, FREE); continue;
      }
      if (recovery::stale_wait_head != live.q_head + 1) { recovery::stale_wait_head = live.q_head + 1; ++recovery::stale_ahead; }
      break;
    }
#endif
    if (!j.ok || k > live.count || !term_fixed_authority(members)) { live.error = 3; return; }
    if (k > live.seen) {
#if TC_CB_TERM_FUNDED_STREAM
      if (recovery::beyond_reach(k)) { ++live.q_head; atomicExch(&j.state, FREE); continue; }
#endif
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
      if (commit_body_bypass && j.proof.header.phase == TERM_PREPARE) apply_body_ready_commits();
      if (speculative_commit_mailbox && !live.error) stage_commit_execution();
#endif
      break;
    }
    if (!apply_checked(j,k)) break;
    ++live.q_head; atomicExch(&j.state, FREE);
  }
}
__device__ void certify(TermPhase phase, uint32_t& last) {
  if (live.who || live.tx_tail - live.tx_head >= OUTBOX) return;
  if (local_certificates && live.q_tail - live.q_head >= JOBS) return;
  auto& e = endpoints[0];
  if (!term_frontier::highest(e.frontiers, members, live.window, phase, e.certificate)) return;
  const uint32_t k = height(e.certificate.header.target);
  if (k <= last || k > live.count) return;
  wire::Writer out{e.packet, sizeof(e.packet), 0, true};
  if (!term_wire::put_proof(out, members.genesis, MARKET, e.certificate)) { live.error = 5; return; }
  const uint32_t destinations = ((1u << PEERS) - 1) & ~(local_certificates ? 1u : 0u);
  if (packet(destinations, out.used)) {
#if TC_CB_TERM_FUNDED_STREAM
    recovery::keep_certificate(phase, e.packet, out.used, k);
#endif
    auto& formed = phase == TERM_PREPARE ? live.formed_prepare : live.formed_commit;
    const uint64_t stamp = now_ns();
    for (uint32_t i = last; i < k; ++i) {
      formed[i] = stamp;
      if (trace_prepare && phase == TERM_PREPARE) {
        const auto& proof = e.certificate.certificate;
        for (uint32_t v = 0; v < N; ++v)
          if (proof.votes.signers & (uint64_t(1) << v)) prepare_trace[i].supporting_tip[v] = k + proof.signed_index[v];
      }
    }
    // A local proof uses the exact wire decoder and the same queued GPU
    // signature/ancestry check as any remote proof. The owner still applies
    // the result through the durable body frontier.
    if (local_certificates) {
      if (!dispatch_frame(0, e.packet, out.used)) { live.error = 64; return; }
      ++local_certificate_count;
    }
    last = k;
  }
}
// The leader owns this queue already. A newly formed proof can claim the
// same verifier job in the current cooperative turn instead of waiting for
// the next verifier launch. The remaining warps join its block barriers.
__device__ void check_local_certificates() {
  __shared__ uint32_t claimed;
  __syncthreads();
  for (uint32_t offset = 0; offset < 2; ++offset) {
    const uint32_t slot = (live.q_head + offset) % JOBS;
    auto& job = live.jobs[slot];
    if (!threadIdx.x)
      claimed = !live.error && offset < live.q_tail - live.q_head &&
                atomicCAS(&job.state, QUEUED, VERIFYING) == QUEUED;
    __syncthreads();
    if (claimed) {
      __threadfence();
      const bool ok = term_verify_prefix_block<N, true>(members, MARKET, job.proof.header.phase,
          job.proof.header.target, job.proof.certificate, checks[slot]);
      if (!threadIdx.x) {
        job.ok = ok;
        __threadfence();
        atomicExch(&job.state, DONE);
        ++inline_certificate_count;
      }
    }
    __syncthreads();
  }
  if (!threadIdx.x && !live.error) apply();
}

__device__ void finish_wal_ack(const journal::Ack& ack);
#if TC_CB_TERM_FUNDED_STREAM
#include "core_b_native_wal.cuh"
#endif

__device__ void stage() {
  if (live.who == CLIENT || !live.archived) return;
  auto& e = endpoints[live.who]; const auto& s = e.wal.stable.votes;
#if TC_CB_TERM_FUNDED_STREAM
  if (held_prepare_ack.sequence && height(e.wal.pending.votes.prepared) <= live.seen &&
      live.tx_tail - live.tx_head < OUTBOX) {
    finish_wal_ack(held_prepare_ack);
    held_prepare_ack.sequence = 0;
    if (live.error) return;
  }
#endif
  const uint32_t prepared = height(s.prepared), locked = height(s.locked);
  if (prepared > live.count || locked > prepared || s.installed != 1 || s.promised != 1) { live.error = 6; return; }
  while (live.released < live.verified_commit && live.released < prepared) {
    if (!term_body::release(live.held[live.released++])) { live.error = 7; return; }
  }
  if (e.wal.log.pending) return;
  const uint32_t q = live.verified_prepare;
  if (q > locked && q <= prepared && prepared - q <= TERM_PROOF_RANGES) {
#if TC_CB_TERM_REUSE_VERIFIED_PREPARE
    // Only apply() writes this slot in the stream fixture, after the GPU
    // block verifier has accepted the complete proof under fixed authority.
    const auto& prepare = e.saved_prepare;
    if (prepare.header.phase != TERM_PREPARE || !term_same_anchor(prepare.header.target, live.anchors[q]) ||
        !term_commit_extension(members.genesis, MARKET, s, live.anchors[q], range_ring::span(live.ranges, q, prepared - q, span_ranges), prepared - q)) {
      live.error = 8; return;
    }
    e.commit_intent = {s.sequence + 1, s.locked, live.anchors[q], prepare.certificate};
    if (!term_journal::commit(e.wal, e.commit_intent)) { live.error = 8; return; }
#else
    if (!term_commit_intent(members, MARKET, s, live.anchors[q], range_ring::span(live.ranges, q, prepared - q, span_ranges), prepared - q,
                            e.saved_prepare.certificate, e.commit_intent, e.crypto) ||
        !term_journal::commit(e.wal, e.commit_intent)) { live.error = 8; return; }
#endif
    live.io_phase = TERM_COMMIT; return;
  }
  // The live cursor advances only at the exact disk acknowledgement. While
  // a write is outstanding, arrivals accumulate behind the same cursor. At
  // the next free writer, the alternate policy covers all currently ready,
  // contiguous, signed ranges that fit the already verified proof window.
  const uint32_t width = live.maximal_ready ? TERM_PROOF_RANGES : VOTE_EVERY;
  uint32_t next = prepared + width > live.count ? live.count : prepared + width;
  uint32_t ready = live.seen;
#if TC_CB_TERM_FUNDED_STREAM
  // Keep the one journal writer available for an outstanding older lock.
  // A verified, signed body can prepare a private record while its bytes sync.
  if (overlap_prepare_wal && locked == prepared) {
    while (ready < next && live.got[ready] && funded::state.verified_at[ready]) ++ready;
  }
#endif
  if (live.maximal_ready && ready < next) next = ready;
  if (next <= prepared || ready < next) return;
  for (uint32_t i = prepared; i < next; ++i)
    if (!term_body::seal(live.held[i], live.ranges[i], live.seals[i])) { live.error = 9; return; }
  TermPrepareIntent intent;
#if TC_CB_TERM_REUSE_VERIFIED_PROPOSAL
  // data() checked the leader signature on this exact tip under the fixture's
  // fixed authority. Rebuild the extension against the live vote cursor.
  TermAnchor tip{};
  if (!live.got[next - 1] || !term_prepare_extension(members, MARKET, s, range_ring::span(live.ranges, prepared, next - prepared, span_ranges),
      range_ring::span(live.seals, prepared, next - prepared, span_seals), next - prepared, tip) || !term_same_anchor(tip, live.anchors[next])) {
    live.error = 10; return;
  }
  intent = {s.sequence + 1, s.prepared, tip};
#else
  if (!term_prepare_intent(members, MARKET, s, range_ring::span(live.ranges, prepared, next - prepared, span_ranges),
                           range_ring::span(live.seals, prepared, next - prepared, span_seals), next - prepared,
                           live.signature[next - 1], intent, e.crypto)) {
    live.error = 10; return;
  }
#endif
  if (!term_journal::prepare(e.wal, intent)) { live.error = 10; return; }
#if TC_CB_TERM_FUNDED_STREAM
  if (next > live.seen) ++early_prepare_records;
#endif
  if (trace_prepare) {
    auto& timing = prepare_trace[next - 1];
    timing.staged = now_ns();
    timing.sequence = s.sequence + 1;
  }
  live.pending_prepare_width = next - prepared;
  live.io_phase = TERM_PREPARE;
}
} // namespace stream_fixture

extern "C" __global__ void tc_term_stream_policy(uint32_t maximal, uint64_t interval_ns) {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x || live.count) return;
  if (maximal > 1 || interval_ns > UINT64_MAX / MAX_RANGES) { live.error = 18; return; }
  live.maximal_ready = maximal;
  live.offer_period = interval_ns;
}

extern "C" __global__ void tc_term_stream_init(uint32_t who, uint32_t ranges, const tc_wire_attach* attach, const uint8_t* roots) {
  using namespace stream_fixture;
  if (who >= PEERS || !hosted_mask || !hosted(who) || !ranges || ranges > MAX_RANGES) return;
  parallel::GridGroup g{nullptr}; auto& e = endpoints[who]; auto& j = batch::tc_batch;
  if (!g.rank()) {
    live.who=who; live.count=ranges; e.wire=*attach; e.base={};
#if TC_CB_TERM_RANGE_RING
    // Ring: the host configures exactly the R slots; the term has no range count until its end is set.
    if (RANGE_RING_ON) { if (ranges!=range_ring::slots) live.error=20; live.count=range_ring::OPEN_COUNT; }
#endif
#if TC_CB_TERM_FUNDED_STREAM
    if (!funded::state.configured || funded::state.count != live.count) { live.error=20; }
    copy32(e.base.id,members.genesis);
    live.archived=1; // enables publication; proposal + exact per-range archive ACK gates seen/PREPARE
#else
    e.base.id[0]=77; e.base.position=8;
    members.quorum=3; members.total=4;
    for (uint32_t i=0;i<N;++i) { members.weights[i]=1; members.hot_purposes[i]=HOT_VOTES; members.grant_ids[i][0]=10+i; }
#endif
    live.anchors[0]=e.base;
    for (uint32_t k=0;k<ranges;++k) {
      auto& r=live.ranges[k]; const auto& prev=live.anchors[k]; r.term=1; r.begin=prev.position; r.end=prev.position+
#if TC_CB_TERM_FUNDED_STREAM
          funded::state.counts[k];
#else
          2;
#endif
      copy32(r.parent,prev.id); copy32(r.orders,roots+32*k);
      if (!term_range_anchor(members.genesis,MARKET,prev,r,live.anchors[k+1])) live.error=11;
    }
    if (who < N) {
      journal::Identity id{}; copy32(id.genesis,members.genesis); id.market=MARKET; id.validator=who;
      term_journal::init(e.wal,id,e.base); term_frontier::begin(e.frontiers,members,MARKET,1);
    }
    if (!window()) live.error=12;
  }
  g.sync();
#if TC_CB_TERM_FUNDED_STREAM
  return; // no validator, including the leader, installs a preloaded wire entry
#else
  if (who==CLIENT) return;
  for (uint32_t k=0;k<ranges;++k) {
    auto& entry=batch::tc_wire[who][k];
    if (!g.rank()) { body(who,k,roots+32*k); j.wire=&entry; j.wire_bad=j.wire_bytes=0; }
    g.sync(); batch::run_verify<int>(g);
    if (!g.rank()) {
      if (j.wire_bad || !equal(j.wire_root,entry.id,32)) live.error=13;
      else {
        entry.state=batch::W_HELD; entry.admitted=entry.count; entry.kept_bytes=j.wire_bytes; copy32(entry.root,entry.id);
        auto& p=live.part[k]; p.admitted=p.count=entry.count; p.bytes=entry.kept_bytes; copy32(p.root,entry.root);
      }
    }
    g.sync();
  }
#endif
}
extern "C" __global__ void tc_term_stream_archive(uint8_t* out) {
  using namespace stream_fixture; if (blockIdx.x||threadIdx.x||live.who>=N) return;
  if (RANGE_RING_ON) { live.error=14; return; }  // the synthetic fixture's whole-run archive
  wire::Writer w{out+4,ARCHIVE_IO-4-32,0,true}; const uint8_t domain[32]="TC/test-term-stream-archive/v1";
  w.bytes(domain,32); w.bytes(members.genesis,32); w.u32(MARKET); w.u32(live.who); w.u32(live.count);
  for (uint32_t k=0;k<live.count;++k) { const auto& entry=batch::tc_wire[live.who][k]; w.bytes(entry.root,32); w.u32(entry.total); w.bytes(entry.data(),entry.total); }
  if (!w.ok) { live.error=14; return; }
  transport::message_id(out+4,w.used,live.archive_hash); copy32(out+4+w.used,live.archive_hash); auth::write32(out,w.used+32);
}
extern "C" __global__ void tc_term_stream_archive_ack(const uint8_t* footer) {
  using namespace stream_fixture; if (!blockIdx.x&&!threadIdx.x&&live.who<N) live.archived=equal(footer,live.archive_hash,32);
}
namespace stream_fixture {
#if TC_CB_TERM_FUNDED_STREAM
#include "core_b_term_range_ring_owner.cuh"
#endif
#if TC_WORM_GUARD
namespace worm_seal { TC_FN void standalone(); }  // below, with the vote's worm part
#endif
__device__ __forceinline__ void pump_owner_turn() {
#if TC_CB_TERM_FUNDED_STREAM
  __shared__ transport::Frame frames[funded::TX_WARPS];
  const bool batched = live.who == 0 && funded::cooperative_tx_budget;
  const bool warp_bodies=funded::warp_body_receive;
  if ((batched || warp_bodies) && blockDim.x != 32 * funded::TX_WARPS) {
    if (!threadIdx.x) live.error = 27;
    return;
  }
  if (funded::mapped_echo_count && !funded::mapped_echo_inline) funded::consume_mapped_body_echoes();
#endif
#if TC_CB_TERM_API_GRID_RX
  funded::api_source::check_grid_receive_error();
#endif
  if (!threadIdx.x && !live.error) {
#if TC_CB_TERM_RANGE_RING
    range_ring::turn();  // Retire finished ranges, reuse their slots
#endif
#if TC_CB_TERM_LIVE_MAILBOX
    live_source::release_copied();
#endif
#if TC_CB_TERM_FUNDED_STREAM
#if TC_CB_TERM_EXTERNAL_API
    if (funded::archive_wait_echo) funded::consume_wait_echoes();
#endif
    if (native_wal::box) native_wal::poll();
#if TC_TERM_NODISK
    // TC_TERM_NODISK: bodies count from verification; a vote
    // record put off for want of outbox room is acknowledged now. Neither waits for the host.
    if (funded::nodisk_bodies) funded::nodisk_advance();
    if (native_wal::ring) native_wal::nd_ack();
#if TC_TERM_TEST_BUILD
    if (nodisk_test::armed) nodisk_test::amnesia();
#endif
#endif
#endif
#if TC_WORM_GUARD
    worm_seal::standalone();
#endif
    flush(); apply(); receive();
#if TC_CB_TERM_WARP_COLLECTOR
  }
  if (vote_batch::enabled()) vote_batch::verify_and_retain();
  if(peer_prepare::enabled)peer_prepare_check();
  if (!threadIdx.x && !live.error) {
#endif
    apply(); stage();
  }
#if TC_CB_TERM_FUNDED_STREAM
  if (native_wal::box) native_wal::offer();
#if TC_TERM_NODISK
  // TC_TERM_NODISK: the record goes to the ring before the vote can exist; the vote is then signed
  // and queued in this turn, and leaves at this turn's flush.
  if (native_wal::ring) {
    native_wal::nd_offer();
    if (!threadIdx.x && !live.error) native_wal::nd_ack();
  }
#endif
#endif
  if (!threadIdx.x && !live.error) {
#if TC_CB_TERM_FUNDED_STREAM
    if (recovery::enabled) recovery::turn();
#endif
    certify(TERM_PREPARE,live.marked_prepare); certify(TERM_COMMIT,live.marked_commit); offer(); flush();
  }
  if (inline_certificate_check && blockDim.x >= TermVerifyBlock<N>::threads) check_local_certificates();
#if TC_CB_TERM_EXTERNAL_API
  const bool warp_responses=batched && funded::api_source::warp_responses;
  const bool warp_receive=batched && funded::api_source::warp_receive &&
      funded::state.local_delivery && !funded::state.reserve_gap;
  if (warp_responses) {
    __syncthreads();
    funded::api_source::transmit_cooperative(frames);
    if (!threadIdx.x && !live.error) live.error = atomicAdd(&funded::api_source::reply_error, 0u);
    __syncthreads();
  }
  if (warp_receive) {
    if (!threadIdx.x && !live.error && !warp_responses) funded::api_source::transmit();
    funded::api_source::receive_cooperative(frames);
  }
#endif
#if TC_CB_TERM_FUNDED_STREAM
  if (warp_bodies) funded::receive_body_cooperative(frames);
#endif
  if (!threadIdx.x && !live.error) {
#if TC_CB_TERM_EXTERNAL_API
    if (!warp_receive && !warp_responses) funded::api_source::transmit();
#endif
#if TC_CB_TERM_FUNDED_STREAM
#if TC_CB_TERM_EXTERNAL_API
    if (!warp_receive && !warp_bodies) funded::receive();
    if (funded::api_source::ingress) { offer(); flush(); }
#else
    if (!warp_bodies) funded::receive();
#endif
    if (native_wal::box) {const auto prior=native_wal::observed; native_wal::poll(); if (native_wal::observed!=prior) flush();}
#if TC_TERM_NODISK
    if (native_wal::ring) {const auto prior=native_wal::observed; native_wal::nd_ack(); if (native_wal::observed!=prior) flush();}
#endif
    funded::transfer(!batched);
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
    receipt_source::transmit();
    receipt_source::receive_witnesses();
#endif
  }
#if TC_CB_TERM_FUNDED_STREAM
  if (batched) {
    __syncthreads();
#if TC_CB_TERM_EXTERNAL_API
    if (funded::word_repair::continuation>=4) {
      // Give a queued packed repair burst up to four short services before
      // returning to votes. Publish credit separately after every subwave.
      const uint32_t repair_waves = funded::word_repair::continuation>=5 ? 4u : 1u;
      for (uint32_t wave=0; wave<repair_waves; ++wave)
        funded::send_word_flight_warps(frames);
    }
#endif
    funded::send_archive_warps(frames);  // catch-up from the leader's archive (one load when idle)
    if (funded::detached_bulk) {
      if (!threadIdx.x) {
#if TC_CB_TERM_MIXED_BULK_LEASE
        uint32_t cap=live.error ? 0u : funded::fanout_limit();
        if (arrival::mixed_enabled)
          cap=funded::mixed_bulk_lease::source_limit(cap,arrival::known_anchors());
        const uint64_t sampled=(uint64_t(live.published)<<32) | cap;
#else
        const uint64_t sampled=(uint64_t(live.published)<<32) | (live.error ? 0u : funded::fanout_limit());
#endif
        __threadfence();
        atomicExch(&funded::owner_limits,static_cast<unsigned long long>(sampled));
      }
    } else funded::transfer_cooperative(frames);
  }
#endif
}
} // namespace stream_fixture
extern "C" __global__ void tc_term_stream_pump() {
  if (!blockIdx.x) stream_fixture::pump_owner_turn();
}
#if TC_CB_TERM_FUNDED_STREAM
extern "C" __global__ void tc_term_stream_pump_inline_ack() {
  using namespace stream_fixture;
  if (!funded::mapped_echo_inline || gridDim.x!=funded::MAPPED_ECHO_SHARDS+1 || blockDim.x!=256) {
    if (!blockIdx.x && !threadIdx.x) live.error=82;
    return;
  }
  const parallel::GridGroup grid{nullptr};
  if (!blockIdx.x) funded::consume_mapped_body_echoes();
  grid.sync();
  if (funded::mapped_mask) {
    if (blockIdx.x) funded::compare_mapped_echo_shard(blockIdx.x-1);
    grid.sync();
    if (!blockIdx.x) funded::finish_mapped_echoes(parallel::BlockGroup{});
  }
  if (!blockIdx.x) pump_owner_turn();
}
#endif
extern "C" __global__ void tc_term_stream_check() {
  using namespace stream_fixture; const uint32_t slot=blockIdx.x; if (slot>=JOBS) return;
  auto& job=live.jobs[slot]; __shared__ uint32_t claim;
  if (!threadIdx.x) claim=atomicCAS(&job.state,QUEUED,VERIFYING)==QUEUED;
  __syncthreads(); if (!claim) return; __threadfence();
  const bool ok=term_verify_prefix_block(members,MARKET,job.proof.header.phase,job.proof.header.target,job.proof.certificate,checks[slot]);
  if (!threadIdx.x) { job.ok=ok; __threadfence(); atomicExch(&job.state,DONE); }
}
extern "C" __global__ void tc_term_stream_local_certificates() {
  if (!blockIdx.x && !threadIdx.x && !stream_fixture::live.who) stream_fixture::local_certificates = 1;
}
extern "C" __global__ void tc_term_stream_local_certificate_count(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out = stream_fixture::local_certificate_count;
}
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
extern "C" __global__ void tc_term_stream_commit_body_bypass() {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x || live.who) return;
  if (live.published || !local_certificates || !live_source::queue || !funded::state.local_delivery) {
    live.error = 83;
    return;
  }
  commit_body_bypass = true;
}
extern "C" __global__ void tc_term_stream_commit_body_bypass_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = stream_fixture::bypassed_commit_proofs;
  out[1] = stream_fixture::bypassed_commit_ranges;
}
extern "C" __global__ void tc_term_stream_speculative_commit_mailbox() {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x || live.who) return;
  if (live.published || !local_certificates || !live_source::queue || !funded::state.local_delivery) {
    live.error=84;
    return;
  }
  speculative_commit_mailbox=true;
}
extern "C" __global__ void tc_term_stream_speculative_commit_mailbox_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=stream_fixture::speculative_commit_ranges;
  out[1]=stream_fixture::speculative_reply_holds;
}
#endif
extern "C" __global__ void tc_term_stream_inline_certificate_check() {
  if (!blockIdx.x && !threadIdx.x && !stream_fixture::live.who && stream_fixture::local_certificates)
    stream_fixture::inline_certificate_check = 1;
}
extern "C" __global__ void tc_term_stream_inline_certificate_count(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out = stream_fixture::inline_certificate_count;
}
extern "C" __global__ void tc_term_stream_quorum_times(uint64_t* out) {
  using namespace stream_fixture;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, k = range_ring::export_base(live.count) + i;
  if (live.who != 0 || i >= range_ring::export_rows(live.count)) return;
  const bool held = range_ring::held(k);
  out[2*i] = held ? live.formed_prepare[k] : 0;
  out[2*i+1] = held ? live.formed_commit[k] : 0;
}
extern "C" __global__ void tc_term_stream_trace_enable() {
  if (!blockIdx.x && !threadIdx.x) stream_fixture::trace_prepare = 1;
}
extern "C" __global__ void tc_term_stream_prepare_trace(uint64_t* out) {
  using namespace stream_fixture;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, k = range_ring::export_base(live.count) + i;
  if (i >= range_ring::export_rows(live.count)) return;
  constexpr uint32_t words = 5 + 4 * N;
  auto* row = out + i * words;
  if (!range_ring::held(k)) { for (uint32_t w = 0; w < words; ++w) row[w] = 0; return; }
  const auto& timing = prepare_trace[k];
  row[0]=timing.proposal; row[1]=timing.staged; row[2]=timing.sequence;
  row[3]=timing.signed_at; row[4]=timing.sent;
  for (uint32_t v = 0; v < N; ++v) {
    const auto& share = prepare_shares[k][v];
    row[5+v]=timing.supporting_tip[v];
    row[5+N+3*v]=share.decoded; row[6+N+3*v]=share.verified; row[7+N+3*v]=share.retained;
  }
}
namespace stream_fixture {
#if TC_WORM_GUARD
// Slice 4: a follower's home worm slots. Each source is the
// worm runtime's device mailbox of one slot (tensor/worm/worm.cu, spec 5.3 layout, seq odd while written); the
// follower seals each new output as a WORM section signed with its own hot key and sends it to the leader inside the
// vote datagram it sends anyway (a trailing part: magic, length, the WORM row).
namespace worm_seal {
constexpr uint32_t SOURCES = 16, MAILBOX_BYTES = 200;
struct Source { const uint8_t* mailbox; uint32_t slot, owner; uint64_t sent; };
__device__ Source sources[SOURCES];
__device__ uint32_t source_count;
__device__ uint64_t appended, torn, no_room, appended_ns_sum;
// Every sealed row, for the host's harness copy only (the dev gateway's replay needs the bytes): a ring.
constexpr uint32_t SEALED = 64, SEALED_MAX = 1024;
__device__ uint8_t sealed[SEALED][SEALED_MAX];
__device__ uint32_t sealed_length[SEALED];
__device__ uint64_t sealed_count;
}  // namespace worm_seal
namespace worm_seal {
// The newest finished output of one source, sealed and signed into `out` (the WORM row); 0 when nothing new.
TC_FN uint32_t seal(Source& src, uint8_t* out, uint32_t room) {
  const volatile uint8_t* m = src.mailbox;
  const uint64_t s1 = *reinterpret_cast<const volatile uint64_t*>(m);
  if ((s1 & 1) || !s1 || s1 == src.sent) return 0;
  uint8_t mb[MAILBOX_BYTES];
  __threadfence_system();
  for (uint32_t i = 0; i < MAILBOX_BYTES; ++i) mb[i] = m[i];
  __threadfence_system();
  if (*reinterpret_cast<const volatile uint64_t*>(m) != s1) { ++torn; return 0; }
  const uint32_t levels = mb[33] > worm::LEVELS ? worm::LEVELS : mb[33];
  const uint32_t body_len = worm::worm_body(levels), signed_len = worm::HEAD_BYTES + body_len, n = signed_len + 2 + 64;
  if (n > room) { ++no_room; return 0; }
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  for (uint32_t i = 0; i < worm::HEAD_BYTES; ++i) out[i] = 0;
  for (uint32_t i = 0; i < 32; ++i) { out[i] = domain[i]; out[32 + i] = members.genesis[i]; }
  auth::write32(out + 64, worm::WORM_KIND); auth::write32(out + 68, MARKET); auth::write32(out + 72, src.owner);
  auth::write64(out + 80, s1); auth::write64(out + 88, live.who); auth::write32(out + 96, body_len);
  uint8_t* b = out + worm::HEAD_BYTES;
  b[0] = uint8_t(src.slot); b[1] = uint8_t(src.slot >> 8); b[2] = mb[32] ? 1 : 0; b[3] = uint8_t(levels);
  for (uint32_t i = 0; i < 8; ++i) b[4 + i] = mb[8 + i];                       // model id
  for (uint32_t i = 0; i < 8; ++i) b[12 + i] = mb[16 + i];                     // state position (input_position)
  for (uint32_t i = 0; i < 8; ++i) b[20 + i] = 0;                              // state id (O6, later)
  for (uint32_t i = 0; i < 8; ++i) b[28 + i] = mb[24 + i];                     // card time (input_time)
  for (uint32_t i = 0; i < 32; ++i) b[36 + i] = mb[168 + i];                   // output digest (Q7)
  uint8_t* q = b + worm::WORM_FIXED;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t l = 0; l < levels; ++l) {
      const uint8_t* z = mb + 40 + 8 * (side * 8 + l);                         // Quote{price u16, pad u16, size u32}
      q[0] = z[0]; q[1] = z[1]; q[2] = z[4]; q[3] = z[5]; q[4] = z[6]; q[5] = z[7]; q += worm::QUOTE_BYTES;
    }
  out[signed_len] = 64; out[signed_len + 1] = 0;
  auto& e = endpoints[live.who]; const auto& key = keys[live.who];
  crypto::ed25519::sign_expanded(key.secret, key.public_key, out, signed_len, out + signed_len + 2, e.crypto.expanded);
  src.sent = s1;
  if (n <= SEALED_MAX) {
    for (uint32_t i = 0; i < n; ++i) sealed[sealed_count % SEALED][i] = out[i];
    sealed_length[sealed_count % SEALED] = n;
    __threadfence();
    ++sealed_count;
  }
  return n;
}
// After the vote's bytes in the packet: one trailing part per call (the first source with a new output).
TC_FN uint32_t append(uint8_t* packet, uint32_t used, uint32_t capacity) {
  if (!live.who || used + 8 > capacity) return used;
  for (uint32_t i = 0; i < source_count; ++i) {
    const uint64_t t0 = now_ns();
    const uint32_t n = seal(sources[i], packet + used + 8, capacity - used - 8);
    if (!n) continue;
    auth::write32(packet + used, worm::VOTE_MAGIC); auth::write32(packet + used + 4, n);
    ++appended; appended_ns_sum += now_ns() - t0;
    return used + 8 + n;
  }
  return used;
}
// When no vote is due (a quiet stream votes only when a range comes), a new output would wait for the next one:
// on the one-card rig at one request a second, about 0.6 s (measured, 30 Nov). So a follower whose source has a
// new output sends it at once behind a copy of its last vote. That vote is stale or a duplicate at the leader,
// which counts it first (dispatch_frame: a finalized tip returns at its first check) and then reads the section.
// Paced by the model's outputs only.
__device__ uint8_t last_vote[transport::FRAGMENT_BYTES];
__device__ uint32_t last_vote_bytes;
__device__ uint64_t standalone_sent;
TC_FN void keep_vote(const uint8_t* packet, uint32_t bytes) {
  if (!live.who || !source_count || bytes > transport::FRAGMENT_BYTES) return;
  for (uint32_t i = 0; i < bytes; ++i) last_vote[i] = packet[i];
  last_vote_bytes = bytes;
}
TC_FN void standalone() {   // a follower's pump turn, before its flush
  if (!live.who || !last_vote_bytes || !source_count) return;
  bool fresh = false;
  for (uint32_t i = 0; i < source_count && !fresh; ++i) {
    const uint64_t seq = *reinterpret_cast<const volatile uint64_t*>(sources[i].mailbox);
    fresh = seq && !(seq & 1) && seq != sources[i].sent;
  }
  if (!fresh) return;
  auto& e = endpoints[live.who];
  for (uint32_t i = 0; i < last_vote_bytes; ++i) e.packet[i] = last_vote[i];
  const uint32_t used = append(e.packet, last_vote_bytes, transport::FRAGMENT_BYTES);
  if (used > last_vote_bytes && packet(1, used)) ++standalone_sent;
}
}  // namespace worm_seal
#endif
__device__ void finish_wal_ack(const journal::Ack& ack) {
  auto& e=endpoints[live.who];
  if (!term_journal::acknowledge(e.wal,ack)) { ++live.bad_acks; return; }
  const auto phase=TermPhase(live.io_phase); auto& vote=e.vote; vote.signer=live.who;
  vote.header={phase,phase==TERM_PREPARE?e.wal.stable.votes.prepared:e.wal.stable.votes.locked};
#if TC_CB_TERM_FUNDED_STREAM
  if (phase==TERM_PREPARE && !funded::prepare_after_archive(height(vote.header.target),live.pending_prepare_width)) {
    live.error=25; return;
  }
#endif
  // Result certificates (decision 3): a validator whose executed result differs from a certified one has
  // diverged and stops voting. Its journal still advances, so the rest of this endpoint runs as before;
  // the vote is neither signed nor sent.
  const bool withhold = result_cert::withhold_votes();
  wire::Writer w{e.packet,sizeof(e.packet),0,true};
  if (withhold) {
#if TC_CB_TERM_FUNDED_STREAM && TC_CB_TERM_LIVE_MAILBOX && TC_CB_TERM_EXTERNAL_API
    ++result_cert::counts[result_cert::WITHHELD_VOTES];
#endif
  } else {
#if TC_CB_TERM_INLINE_WAL_PREPARE && TC_CB_TERM_FUNDED_STREAM
  if (!(native_wal::warp_sign & uint32_t(phase)) || !native_wal::copy_vote_signature(ack,vote))
#endif
    sign(live.who,vote.header.target,phase,vote.signature);
  // The leader takes its own vote through the same decoder instead of
  // sending it to itself over the network (a lost copy cost a silence period before the re-send).
#if TC_WORM_GUARD
  if (!term_wire::put_vote<N>(w,members.genesis,MARKET,vote)) { live.error=15; return; }
  worm_seal::keep_vote(e.packet, w.used);
  static_assert(sizeof(e.packet) >= transport::FRAGMENT_BYTES, "a vote and its worm section share one packet");
  w.used = worm_seal::append(e.packet, w.used, transport::FRAGMENT_BYTES);   // a follower's newest worm section
  if (live.who ? !packet(1,w.used) : !dispatch_frame(0,e.packet,w.used)) { live.error=15; return; }
#else
  if (!term_wire::put_vote<N>(w,members.genesis,MARKET,vote)||
      (live.who ? !packet(1,w.used) : !dispatch_frame(0,e.packet,w.used))) { live.error=15; return; }
#endif
#if TC_CB_TERM_FUNDED_STREAM
  recovery::keep_vote(phase,e.packet,w.used);
#endif
  }
  if (phase == TERM_PREPARE) {
    if (trace_prepare && !withhold) {
      const uint32_t tip = height(vote.header.target);
      if (tip && tip <= live.count) {
        prepare_trace[tip - 1].signed_at = now_ns();
        live.outgoing[(live.tx_tail - 1) % OUTBOX].prepare_tip = tip;
      }
    }
    const uint32_t width = live.pending_prepare_width;
    if (!width || width > TERM_PROOF_RANGES) { live.error = 19; return; }
    ++live.prepare_widths[width]; ++live.shared_prepare; live.pending_prepare_width = 0;
#if TC_TERM_NODISK
    if(!withhold && (native_wal::box || native_wal::ring) && peer_prepare::enabled)peer_prepare::send_copy(vote,w.used);
#else
    if(!withhold && native_wal::box && peer_prepare::enabled)peer_prepare::send_copy(vote,w.used);
#endif
  } else ++live.shared_commit;
}
__device__ void accept_wal_ack(const journal::Ack& ack) {
#if TC_CB_TERM_FUNDED_STREAM
  auto& wal = endpoints[live.who].wal;
  if (held_prepare_ack.sequence) { ++live.bad_acks; return; }
  if (overlap_prepare_wal && live.io_phase == TERM_PREPARE && height(wal.pending.votes.prepared) > live.seen) {
    if (!wal.log.pending || ack.sequence != wal.log.expected.sequence ||
        !equal(ack.hash, wal.log.expected.hash, 32)) { ++live.bad_acks; return; }
    // A valid storage token is retained without advancing the vote journal or
    // signing. Only the owner with the exact durable body prefix can consume it.
    held_prepare_ack = ack;
    ++held_prepare_records;
    return;
  }
#endif
  finish_wal_ack(ack);
}
} // namespace stream_fixture
extern "C" __global__ void tc_term_stream_ack(const uint8_t* raw) {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x || live.who>=N) return;
#if TC_CB_TERM_FUNDED_STREAM
  if (native_wal::box) {++live.bad_acks;return;}
#if TC_TERM_NODISK
  if (native_wal::ring) {++live.bad_acks;return;}
#endif
#endif
  journal::Ack ack{};ack.sequence=auth::read64(raw);copy32(ack.hash,raw+8);
  accept_wal_ack(ack);
}
#if TC_CB_TERM_FUNDED_STREAM
extern "C" __global__ void tc_term_stream_overlap_prepare_wal() {
  if (!blockIdx.x && !threadIdx.x && stream_fixture::live.who < N) stream_fixture::overlap_prepare_wal = 1;
}
extern "C" __global__ void tc_term_stream_prepare_wal_stats(uint64_t* out) {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x) return;
  out[0] = early_prepare_records; out[1] = held_prepare_records; out[2] = held_prepare_ack.sequence;
}
#endif
__device__ void tc_term_report_progress(uint64_t* out, uint64_t* tips) {
  using namespace stream_fixture;
  const auto& e=endpoints[live.who];
  out[0]=live.error|e.error; out[1]=live.published; out[2]=live.seen; out[3]=live.verified_prepare; out[4]=live.verified_commit;
  out[5]=live.released; out[6]=live.prepare_proofs; out[7]=live.commit_proofs; out[8]=live.shared_prepare; out[9]=live.shared_commit;
  out[10]=live.max_flight; out[11]=e.wal.log.stable.sequence; out[12]=e.produced; out[13]=e.taken;
#if TC_CB_TERM_FUNDED_STREAM
#if TC_CB_TERM_API_GRID_RX
  if (funded::api_source::grid_rx_enabled) out[13]+=atomicAdd(&funded::api_source::rx_published_taken,0ull);
  else
#endif
  out[13]+=funded::state.taken;
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
  out[13]+=receipt_source::witness_taken;
#endif
  out[14]=live.tx_tail-live.tx_head; out[15]=live.rejected;
  tips[0]=e.wal.stable.votes.prepared.position;
  tips[1]=e.wal.stable.votes.locked.position;
}
extern "C" __global__ void tc_term_stream_progress(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) tc_term_report_progress(out, out+16);
#if TC_CB_TERM_ARRIVAL
  if (!blockIdx.x && !threadIdx.x) out[18] = stream_fixture::live.count;  // ranges in use (arrival stage B cuts it at the run's end)
#endif
}
extern "C" __global__ void tc_term_stream_stats(uint64_t* out) {
  using namespace stream_fixture; if (blockIdx.x||threadIdx.x) return;
  // Ring: the rows of the last ranges (range_ring::export_base); a range no longer held reads as zero.
  const uint32_t rows = range_ring::export_rows(live.count), base = range_ring::export_base(live.count);
  tc_term_report_progress(out, out+16+3*rows);
  for (uint32_t i=0;i<rows;++i) {
    const uint32_t k=base+i; const bool held=range_ring::held(k);
    out[16+3*i]=held?live.publish[k]:0; out[17+3*i]=held?live.prepare_at[k]:0; out[18+3*i]=held?live.commit_at[k]:0;
  }
  const uint32_t extra = 18 + 3 * rows;
  for (uint32_t i = 0; i <= TERM_PROOF_RANGES; ++i) out[extra + i] = live.prepare_widths[i];
  out[extra + TERM_PROOF_RANGES + 1] = live.maximal_ready;
  out[extra + TERM_PROOF_RANGES + 2] = live.offer_period;
  out[extra + TERM_PROOF_RANGES + 3] = live.offer_origin;
}

// Diagnostic readback after the measured stream. The client exports exactly
// the independently verifiable wire proofs that first advanced its frontiers.
extern "C" __global__ void tc_term_stream_certificate(uint32_t index, uint8_t* out) {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x) return;
  auth::write32(out, 0);
  if (live.who != CLIENT || index >= ledger_count) return;
#if TC_CB_TERM_RANGE_RING
  if (RANGE_RING_ON && index + 2 * MAX_RANGES < ledger_count) return;  // overwritten
  const auto& record = client_ledger[index % (2 * MAX_RANGES)];
#else
  const auto& record = client_ledger[index];
#endif
  auth::write32(out, record.size); auth::write64(out + 4, record.verified_ns);
  for (uint32_t i = 0; i < record.size; ++i) out[12 + i] = record.bytes[i];
}
extern "C" __global__ void tc_term_stream_recheck(const uint8_t* raw, uint32_t length, uint64_t* out) {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 0;
  if (live.who != CLIENT || !hosted(CLIENT)) return;
  for (uint32_t i = 0; i < N; ++i) {
    for (uint32_t b = 0; b < sizeof(keys[i].secret); ++b) if (keys[i].secret[b]) return;
    if (!zero32(keys[i].public_key)) return;
  }
  auto& e = endpoints[CLIENT];
  if (!term_wire::take_proof(raw, length, members, MARKET, e.pending, e.crypto)) return;
  const auto& proof = e.pending;
  uint32_t k = height(proof.header.target);
#if TC_CB_TERM_RANGE_RING
  // Ring: a target below the anchors still held here (its range retired) is checked on its quorum signatures
  // (take_proof) and its position alone; its anchor id was overwritten with the slot.
  if (RANGE_RING_ON && k == range_ring::NONE &&
      proof.header.target.position < live.anchors[range_ring::held_from()].position) k = 1;
#endif
  if (!k || k > live.seen) return;
  out[0] = 1; out[1] = proof.header.phase; out[2] = proof.header.target.position;
  out[3] = proof.certificate.votes.signers; out[4] = proof.certificate.count;
}

namespace stream_fixture {
// A replayed record's tip names a range here. Ring: a tip below the anchors still held (its range retired) counts by
// its position alone; its anchor id was overwritten with the slot.
TC_FN bool replay_tip(const TermAnchor& tip) {
  if (height(tip) <= live.count) return true;
#if TC_CB_TERM_RANGE_RING
  if (RANGE_RING_ON && tip.position < live.anchors[range_ring::held_from()].position) return true;
#endif
  return false;
}
}  // namespace stream_fixture
// Replay the actual storage records through a new writer, then compare both
// its exact durable cursor/hash and its semantic prepared and locked tips.
extern "C" __global__ void tc_term_stream_replay(uint32_t action, const uint8_t* raw, uint32_t length, uint64_t* out) {
  using namespace stream_fixture;
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 0;
  if (live.who >= N) return;
  auto& e = endpoints[live.who];
  if (action == 0) {
    term_journal::init(replayed_writer, e.wal.log.identity, e.base);
  } else if (action == 1) {
    const auto before = replayed_writer.stable.votes;
    uint32_t consumed = 0;
    uint64_t restored = UINT64_MAX;
#if TC_CB_TERM_FUNDED_STREAM
    if (overlap_prepare_wal) restored = live.anchors[funded::state.next_archive].position;
#endif
    if (term_journal::recover(replayed_writer, raw, length, members, consumed, e.crypto, restored) != journal::RECORD ||
        consumed != length || replayed_writer.stable.votes.sequence != before.sequence + 1 ||
        replayed_writer.stable.votes.installed != 1 || replayed_writer.stable.votes.promised != 1 ||
        !replay_tip(replayed_writer.stable.votes.prepared) || !replay_tip(replayed_writer.stable.votes.locked) ||
        replayed_writer.stable.votes.prepared.position < before.prepared.position ||
        replayed_writer.stable.votes.locked.position < before.locked.position) return;
  } else if (action == 2) {
    if (replayed_writer.log.stable.sequence != e.wal.log.stable.sequence || !equal(replayed_writer.log.stable.hash, e.wal.log.stable.hash, 32) ||
        !term_same_anchor(replayed_writer.stable.votes.prepared, e.wal.stable.votes.prepared) ||
        !term_same_anchor(replayed_writer.stable.votes.locked, e.wal.stable.votes.locked)) return;
  } else if (action == 3) {
    // Test the exact first record with an otherwise valid but empty restored
    // body prefix. A pending recovery must leave both cursors at the base.
    uint32_t consumed = 0;
    if (replayed_writer.log.stable.sequence ||
        term_journal::recover(replayed_writer, raw, length, members, consumed, e.crypto, e.base.position) != journal::GPU_PENDING ||
        consumed || replayed_writer.log.stable.sequence ||
        !term_same_anchor(replayed_writer.stable.votes.prepared, e.base) ||
        !term_same_anchor(replayed_writer.stable.votes.locked, e.base)) return;
  } else return;
  out[0] = 1; out[1] = replayed_writer.log.stable.sequence;
  out[2] = replayed_writer.stable.votes.prepared.position; out[3] = replayed_writer.stable.votes.locked.position;
}

// The bridge board's signing half.
#include "core_b_bridge_sign.cuh"
#if TC_WORM_GUARD
extern "C" __global__ void tc_term_worm_source(const uint8_t* mailbox, uint32_t slot, uint32_t owner, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
  if (!mailbox || slot >= worm::SLOTS || stream_fixture::worm_seal::source_count >= stream_fixture::worm_seal::SOURCES) return;
  stream_fixture::worm_seal::sources[stream_fixture::worm_seal::source_count++] = {mailbox, slot, owner, 0};
  out[0] = 0;
}
extern "C" __global__ void tc_term_worm_vote_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = stream_fixture::worm_seal::source_count; out[1] = stream_fixture::worm_seal::appended; out[2] = stream_fixture::worm_seal::torn; out[3] = stream_fixture::worm_seal::no_room;
  out[4] = stream_fixture::worm_seal::sealed_count; out[5] = stream_fixture::worm_seal::appended_ns_sum;
  out[6] = stream_fixture::worm_seal::standalone_sent;
}
// Sealed row `index` (if still in the ring): out[0..4) its length, then its bytes.
extern "C" __global__ void tc_term_worm_sealed(uint64_t index, uint8_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  uint32_t n = 0;
  if (index < stream_fixture::worm_seal::sealed_count && stream_fixture::worm_seal::sealed_count - index <= stream_fixture::worm_seal::SEALED) {
    n = stream_fixture::worm_seal::sealed_length[index % stream_fixture::worm_seal::SEALED];
    for (uint32_t i = 0; i < n; ++i) out[4 + i] = stream_fixture::worm_seal::sealed[index % stream_fixture::worm_seal::SEALED][i];
  }
  auth::write32(out, n);
}
#endif
