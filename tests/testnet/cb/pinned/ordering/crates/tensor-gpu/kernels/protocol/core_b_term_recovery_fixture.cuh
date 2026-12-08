// Loss and repair for the fixed-term funded stream.
// Included by core_b_term_stream_fixture.cuh inside
// namespace stream_fixture, after packet() and flush(). Every decision here
// runs in the owner turn on the card; the host bridge carries these bytes like
// any other datagram. Nothing runs unless the driver set recovery::enabled.
//
// What is re-sent is always bytes already signed and sent once:
// - the leader keeps each published proposal's signature and every PREPARE and
//   COMMIT certificate it formed (a ring by end), and re-sends them on request;
// - with mode 2 every validator also keeps the certificates it verified and
//   applied, and answers a peer's STATUS with them (certificates only);
// - every validator keeps the last PREPARE and COMMIT vote it sent and re-sends
//   those exact bytes when its certificate cursors stall.
// No path here signs a new vote; the only signing call is the test-only
// forged proposal (forge_range), which models an equivocating leader.
namespace recovery {
constexpr uint32_t STATUS_KIND = 0x53544154u;  // not a term_wire kind; unsigned request
constexpr uint32_t STATUS_BYTES = term_wire::HEADER_BYTES;
constexpr uint32_t STATUS_WINDOW = 64;         // ranges described by one status bitmap
// Card-clock spacings derived from the fixture's existing body retry period.
constexpr uint64_t STALL_NS = funded::RETRY_NS / 8;        // silence fallback: no cursor advance for 25 ms
constexpr uint64_t ANSWER_GAP_NS = funded::RETRY_NS / 200; // leader: one answer per peer per 1 ms
// Certificates kept per end (section 9.7): a ring indexed by end, sized for every end of the
// fixture's fixed run (MAX_RANGES), so any lagging validator can find one it can apply.
constexpr uint32_t CERT_RING = 2048;
static_assert(CERT_RING >= MAX_RANGES - 1, "one slot per possible certificate end");
__device__ uint8_t ring_bytes[2][CERT_RING][transport::FRAGMENT_BYTES];
__device__ uint32_t ring_size[2][CERT_RING], ring_end[2][CERT_RING];
__device__ uint32_t holders;  // mode 2: validators keep and serve the certificates they applied
__device__ uint64_t asked_peers_at;  // card time of this endpoint's last STATUS to the other validators
__device__ RangeArray<uint8_t[64]> proposal_signature;
__device__ uint8_t certificate[2][transport::FRAGMENT_BYTES];
__device__ uint32_t certificate_size[2], certificate_end[2];
__device__ uint8_t vote[2][term_wire::VOTE_BYTES];
__device__ uint32_t vote_size[2];
__device__ uint64_t answered_at[PEERS], status_at;
__device__ uint32_t rx_end[2], mark_prepare, mark_commit, evidence_top, evidence_verified = UINT32_MAX;
__device__ uint32_t forge_range = RING_NONE(MAX_RANGES), forge_to;
__device__ uint32_t forge_cert_at = RING_NONE(MAX_RANGES), forge_cert_mask, forged_certificates;  // TEST ONLY: a lying follower
__device__ uint32_t test_solicited;  // TEST ONLY: take forwarded certificates as if just asked
// The ring (stream fixture apply()): queued certificates whose target the ring retired at or below the committed
// tip (dropped), and head waits on one whose target lies above it (kept); core_b_stale_certificate.h.
__device__ unsigned long long stale_certificates, stale_ahead;
__device__ uint32_t stale_wait_head;
__device__ unsigned long long statuses, evidence_statuses, silence_statuses, status_rx, status_limited, status_bad,
    proposals_resent, certificates_resent, votes_resent, duplicate_proposals, duplicate_certificates,
    equivocations, forged, certificates_dropped, certificates_beyond, statuses_held, ring_answers,
    peer_certificates, certificates_invalid, unsolicited;

TC_FN uint32_t phase_slot(TermPhase phase) { return phase == TERM_COMMIT ? 1u : 0u; }

TC_FN void keep_proposal(uint32_t k, const uint8_t* signature) {
  if (!enabled || (!RANGE_RING_ON && k >= MAX_RANGES) || !range_ring::held(k)) return;
  for (uint32_t i = 0; i < 64; ++i) proposal_signature[k][i] = signature[i];
}
TC_FN void ring_keep(uint32_t p, const uint8_t* bytes, uint32_t size, uint32_t end) {
  const uint32_t slot = end % CERT_RING;
  for (uint32_t i = 0; i < size; ++i) ring_bytes[p][slot][i] = bytes[i];
  ring_size[p][slot] = size;
  ring_end[p][slot] = end;
}
TC_FN void keep_certificate(TermPhase phase, const uint8_t* bytes, uint32_t size, uint32_t end) {
  if (!enabled || size > transport::FRAGMENT_BYTES) return;
  const uint32_t p = phase_slot(phase);
  for (uint32_t i = 0; i < size; ++i) certificate[p][i] = bytes[i];
  certificate_size[p] = size;
  certificate_end[p] = end;
  ring_keep(p, bytes, size, end);
}
// A validator other than the leader keeps each certificate it verified and applied, in the
// canonical encoding (the same encoder the observer's ledger checks byte for byte).
// TEST ONLY (tc_term_recovery_forge_certificate): a lying follower. Once it applied a COMMIT
// certificate ending at or after forge_cert_at, it forwards one copy to each of forge_cert_mask with the
// target moved eight ranges further (ahead of what the receiver applied, inside its reach): the
// signatures no longer match. The receiver must verify,
// refuse and count it (certificates_invalid); the deliberately broken build must not.
TC_FN void forge_certificate(const term_wire::ProofFrame<N>& proof, uint32_t end) {
  if (forge_cert_at >= RING_NONE(MAX_RANGES) || proof.header.phase != TERM_COMMIT || end < forge_cert_at) return;
  const uint32_t to = forge_cert_mask;
  forge_cert_at = RING_NONE(MAX_RANGES);
  auto& e = endpoints[live.who];
  e.certificate = proof;
  e.certificate.header.target = live.anchors[min(live.count, end + 8)];
  wire::Writer w{e.packet, sizeof(e.packet), 0, true};
  // Section 11: re-armed until it is sent (it was lost when the control outbox was full).
  if (term_wire::put_proof(w, members.genesis, MARKET, e.certificate) && packet(to, w.used)) forged_certificates += __popc(to);
  else forge_cert_at = end;
}
TC_FN void hold_certificate(const term_wire::ProofFrame<N>& proof, uint32_t end) {
  if (!enabled || !holders || !live.who || live.who >= N) return;
  forge_certificate(proof, end);
  const uint32_t p = phase_slot(proof.header.phase), slot = end % CERT_RING;
  ring_size[p][slot] = 0;  // the slot is rewritten in place; only the owner thread reads it
  wire::Writer w{ring_bytes[p][slot], transport::FRAGMENT_BYTES, 0, true};
  if (term_wire::put_proof(w, members.genesis, MARKET, proof)) { ring_size[p][slot] = w.used; ring_end[p][slot] = end; }
}
// receive(): the queue is full. Shed the incoming certificate (mode 2) when the queue head is
// verified and waits on bodies; it is served again on request.
__device__ unsigned long long certificates_shed;
TC_FN bool shed_certificate() {
  if (!enabled || !holders || !live.who || live.who >= N) return false;
  const auto& head = live.jobs[live.q_head % JOBS];
  if (atomicAdd(const_cast<uint32_t*>(&head.state), 0u) != DONE || height(head.proof.header.target) <= live.seen) return false;
  ++certificates_shed;
  return true;
}
// A certificate forwarded by a validator other than the leader is taken only while this endpoint
// has asked the other validators within the last STALL_NS: unsolicited ones cannot fill its
// verification queue.
TC_FN bool solicited() {
  if (test_solicited || (asked_peers_at && now_ns() - asked_peers_at < STALL_NS)) return true;
  ++unsolicited;
  return false;
}
// The highest kept certificate of phase p ending in (above, reach].
TC_FN uint32_t ring_best(uint32_t p, uint32_t above, uint32_t reach) {
  for (uint32_t e = reach; e > above && e + CERT_RING > reach; --e)
    if (ring_size[p][e % CERT_RING] && ring_end[p][e % CERT_RING] == e) return e;
  return 0;
}
TC_FN bool ring_send(uint32_t p, uint32_t end, uint32_t to) {
  auto& e = endpoints[live.who];
  const uint32_t slot = end % CERT_RING;
  for (uint32_t i = 0; i < ring_size[p][slot]; ++i) e.packet[i] = ring_bytes[p][slot][i];
  if (!packet(1u << to, ring_size[p][slot])) return false;
  ++certificates_resent;
  ++ring_answers;
  return true;
}
// The highest end this endpoint can apply before its COMMIT cursor moves: its body store admits
// ranges below gap_floor + WIRE_SLOTS and gap_floor <= released <= verified_commit; seen (the
// body frontier every application needs) never passes that.
TC_FN uint32_t reach() {
  if (live.who >= N) return open_count();
  return min(open_count(), live.verified_commit + uint32_t(batch::WIRE_SLOTS_));
}
TC_FN void keep_vote(TermPhase phase, const uint8_t* bytes, uint32_t size) {
  if (!enabled || size > term_wire::VOTE_BYTES) return;
  const uint32_t p = phase_slot(phase);
  for (uint32_t i = 0; i < size; ++i) vote[p][i] = bytes[i];
  vote_size[p] = size;
}
// Leader: a verified, retained PREPARE share is the acknowledgement the bulk
// scheduler reads (adaptive cohort, core_b_term_funded_tx_fixture.cuh).
TC_FN void acknowledged(const term_wire::VoteFrame& v) {
  if (!enabled || v.header.phase != TERM_PREPARE || v.signer >= N) return;
  const uint32_t end = height(v.header.target);
  if (end <= live.count && end > ack_tip[v.signer]) atomicMax(&ack_tip[v.signer], end);
}
// A certificate whose end was already applied, or is already queued, adds nothing. A lower one
// than a queued certificate is still taken: when the queued one lies beyond this endpoint's
// reach, the lower one is what lets it move (section 9.7).
TC_FN bool fresh_certificate(TermPhase phase, uint32_t end) {
  const uint32_t p = phase_slot(phase);
  const uint32_t applied = p ? live.verified_commit : live.verified_prepare;
  bool queued = false;
  for (uint32_t q = live.q_head; q != live.q_tail; ++q) {
    const auto& j = live.jobs[q % JOBS];
    queued |= j.proof.header.phase == phase && height(j.proof.header.target) == end;
  }
  if (end <= applied || queued) { ++duplicate_certificates; return false; }
  if (end <= reach() && end > rx_end[p]) rx_end[p] = end;
  return true;
}
// apply(): the queue head ends beyond reach. It cannot be applied before a lower certificate
// moves the COMMIT cursor, and the queue is in order, so it is dropped; any holder serves it again
// later. Dropping a certificate never changes what this endpoint has applied or signed.
TC_FN bool beyond_reach(uint32_t end) {
  if (!enabled || !live.who || live.who >= N || end <= reach()) return false;
  ++certificates_beyond;
  rx_end[0] = min(rx_end[0], max(live.verified_prepare, reach()));
  rx_end[1] = min(rx_end[1], max(live.verified_commit, reach()));
  return true;
}
// The exact statement already held for position k: same signed target (term,
// position, id) and the same signature this endpoint verified the first time.
TC_FN bool same_proposal(uint32_t k, const uint8_t* raw, uint32_t length) {
#if TC_RECOVERY_MUTANT_POSITION_ONLY
  // Deliberately broken build for the gate: any second proposal for a held
  // position counts as a copy. The forged-resend test must catch this.
  (void)k; (void)raw; (void)length;
  return true;
#else
  const auto& t = live.anchors[k + 1];
  return length > term_wire::HEADER_BYTES + 64 && auth::read32(raw + 56) == TERM_PROPOSE &&
         auth::read64(raw + 60) == t.term && auth::read64(raw + 68) == t.position &&
         equal(raw + 76, t.id, 32) && equal(raw + length - 64, live.signature[k], 64);
#endif
}

// ---- leader side ----
TC_FN bool resend_proposal(uint32_t k, uint32_t to) {
  auto& e = endpoints[0];
  auto& p = e.proposal;
  p.header = {TERM_PROPOSE, live.anchors[k + 1]};
  p.count = 1;
  p.path[0] = live.ranges[k];
  for (uint32_t i = 0; i < 64; ++i) p.signature[i] = proposal_signature[k][i];
  wire::Writer out{e.packet, sizeof(e.packet), 0, true};
  if (!term_wire::put_proposal(out, members.genesis, MARKET, p) || !packet(1u << to, out.used)) return false;
  ++proposals_resent;
  return true;
}
// A proposal the ring retired, from the header the leader kept for it (core_b_term_archive_serve.cuh): the same
// anchor, range and signature it sent once.
TC_FN bool resend_retired_proposal(uint32_t k, uint32_t to) {
  const auto* h = funded::archive_serve::header(k);
  if (!h) return true;
  auto& e = endpoints[0];
  auto& p = e.proposal;
  p.header = {TERM_PROPOSE, h->anchor};
  p.count = 1;
  p.path[0] = h->range;
  for (uint32_t i = 0; i < 64; ++i) p.signature[i] = h->signature[i];
  wire::Writer out{e.packet, sizeof(e.packet), 0, true};
  if (!term_wire::put_proposal(out, members.genesis, MARKET, p) || !packet(1u << to, out.used)) return false;
  ++proposals_resent; ++funded::archive_serve::proposals_from_headers;
  return true;
}
TC_FN bool resend_certificate(uint32_t p, uint32_t to) {
  auto& e = endpoints[0];
  for (uint32_t i = 0; i < certificate_size[p]; ++i) e.packet[i] = certificate[p][i];
  if (!packet(1u << to, certificate_size[p])) return false;
  ++certificates_resent;
  return true;
}
// STATUS: [0,16) domain, [16,48) genesis, 48 market, 52 kind, 56 sender,
// 60 PREPARE end received, 64 COMMIT end received, 68 base range,
// 72..80 bitmap of held proposals for [base, base+64), 80 top. Unsigned: it
// can only make the leader re-send bytes it already signed and sent.
TC_FN bool receive_status(uint32_t source, const uint8_t* raw, uint32_t length) {
  const uint8_t domain[16] = "TC/term-status1";
  const bool leader = !live.who, holder = holders && live.who && live.who < N && source < N;
  if (!enabled || !(leader || holder) || length != STATUS_BYTES || !source || source > CLIENT || source == live.who ||
      !equal(raw, domain, 16) ||
      !equal(raw + 16, members.genesis, 32) || auth::read32(raw + 48) != MARKET ||
      auth::read32(raw + 56) != source) {
    ++status_bad;
    return true;  // never fatal: a malformed request changes nothing
  }
  ++status_rx;
  const uint64_t now = now_ns();
  if (answered_at[source] && now - answered_at[source] < ANSWER_GAP_NS) { ++status_limited; return true; }
  answered_at[source] = now;
  const uint32_t prepare_rx = auth::read32(raw + 60), commit_rx = auth::read32(raw + 64);
  const uint32_t base = auth::read32(raw + 68);
  const uint64_t held = uint64_t(auth::read32(raw + 72)) | (uint64_t(auth::read32(raw + 76)) << 32);
  const uint32_t limit = auth::read32(raw + 84);  // the asker's reach; 0: any (an older asker)
  if (leader && base <= live.count) {
    for (uint32_t j = 0; j < STATUS_WINDOW && base + j < live.published; ++j)
      if (!(held & (uint64_t(1) << j)) && !(range_ring::held(base + j) ? resend_proposal(base + j, source) :
                                            resend_retired_proposal(base + j, source))) return true;
  }
  // Each phase: the highest kept certificate the asker can apply, i.e. ending above what it
  // reported and at or below its reach. Without a reach, the latest (the leader's old answer).
  const uint32_t rx[2] = {prepare_rx, commit_rx};
  for (uint32_t p = 0; p < 2; ++p) {
    if (limit) {
      const uint32_t best = ring_best(p, rx[p], min(limit, live.count));
      if (best && !ring_send(p, best, source)) return true;
    } else if (leader && certificate_size[p] && certificate_end[p] > rx[p] && !resend_certificate(p, source)) {
      return true;
    }
  }
  return true;
}
// TEST ONLY (tc_term_recovery_forge): an equivocating leader. Sends one
// validly signed proposal for an already published position with another
// order root. Followers must refuse and count it.
TC_FN void forge() {
  const uint32_t k = forge_range, to = forge_to;
  forge_range = RING_NONE(MAX_RANGES);
  auto& e = endpoints[0];
  auto& p = e.proposal;
  p.path[0] = live.ranges[k];
  p.path[0].orders[0] ^= 1;
  p.count = 1;
  p.header.phase = TERM_PROPOSE;
  if (!term_range_anchor(members.genesis, MARKET, live.anchors[k], p.path[0], p.header.target)) return;
  sign(0, p.header.target, TERM_PROPOSE, p.signature);
  wire::Writer out{e.packet, sizeof(e.packet), 0, true};
  if (term_wire::put_proposal(out, members.genesis, MARKET, p) && packet(1u << to, out.used)) ++forged;
}

// ---- every validator: its own last votes, byte for byte ----
TC_FN void resend_votes() {
  if (live.who >= N) return;
  auto& e = endpoints[live.who];
  for (uint32_t p = 0; p < 2; ++p) {
    if (!vote_size[p]) continue;
    for (uint32_t i = 0; i < vote_size[p]; ++i) e.packet[i] = vote[p][i];
    if (!packet(1, vote_size[p])) return;
    ++votes_resent;
  }
}

// ---- followers and the client ----
TC_FN void status_message(uint8_t* s) {
  const uint8_t domain[16] = "TC/term-status1";
  for (uint32_t i = 0; i < STATUS_BYTES; ++i) s[i] = 0;
  for (uint32_t i = 0; i < 16; ++i) s[i] = domain[i];
  copy32(s + 16, members.genesis);
  auth::write32(s + 48, MARKET);
  auth::write32(s + 52, STATUS_KIND);
  auth::write32(s + 56, live.who);
  auth::write32(s + 60, max(rx_end[0], live.verified_prepare));
  auth::write32(s + 64, max(rx_end[1], live.verified_commit));
  const uint32_t base = live.verified_commit;
  uint64_t held = 0;
  for (uint32_t j = 0; j < STATUS_WINDOW; ++j)
    if (base + j >= open_count() || live.got[base + j]) held |= uint64_t(1) << j;  // ring: none asked past the slots
  auth::write32(s + 68, base);
  auth::write32(s + 72, uint32_t(held));
  auth::write32(s + 76, uint32_t(held >> 32));
  auth::write32(s + 80, top);
  auth::write32(s + 84, reach());
}

// One owner turn. Triggers (none is a timer except the silence fallback):
// E1 a newer proposal arrived while an older one in the commit window is missing;
// E2 a proposal arrived beyond every COMMIT end received plus the flight window,
//    so the leader holds a COMMIT certificate this endpoint never received;
// E3 (validators) a later range's body is complete while an earlier proposal is missing;
// S  silence: outstanding work and no certificate-cursor advance for STALL_NS.
// E1-E3 fire once per newly arrived proposal or newly verified body; S at most
// once per STALL_NS. A status is answered only with copies of what is missing.
TC_FN void turn() {
  if (live.verified_commit >= live.count) return;
  const uint64_t now = now_ns();
  if (!progress_at || live.verified_prepare != mark_prepare || live.verified_commit != mark_commit) {
    mark_prepare = live.verified_prepare;
    mark_commit = live.verified_commit;
    progress_at = now;
  }
  if (!live.who) {
    if (forge_range < live.count && forge_to && forge_to < PEERS && live.verified_commit > forge_range + 1) forge();
    // The leader's own vote also crosses the bridge; re-send it on silence.
    if (live.published > live.verified_commit && now - progress_at >= STALL_NS && now - status_at >= STALL_NS) {
      status_at = now;
      ++silence_statuses;
      resend_votes();
    }
    return;
  }
  const bool validator = live.who < N;
  const bool outstanding = top > live.verified_commit || (validator && verified_end > live.verified_commit);
  // Section 11: no silence fallback while this validator's own body lane holds unread records
  // (it is busy, not missing anything yet).
  const bool silent = outstanding && now - progress_at >= STALL_NS && now - status_at >= STALL_NS &&
                      !(validator && funded::body_ring_unread());
  // Records still unread on this endpoint's own control ring may be exactly what a trigger would
  // call missing: evaluate (and so consume) no trigger and ask nothing until they are read
  // (section 9.7). statuses_held counts the turns a pending trigger waited.
  {
    auto& e = endpoints[live.who];
    if (bridge::peek(e.wire, 0, e.taken)) {
      if (silent || top != evidence_top || (validator && evidence_verified != funded::state.verified)) ++statuses_held;
      return;
    }
  }
  bool evidence = false;
  if (top != evidence_top) {
    evidence_top = top;
    for (uint32_t j = 0; j < STATUS_WINDOW && live.verified_commit + j + 1 < top && live.verified_commit + j < open_count(); ++j)
      if (!live.got[live.verified_commit + j]) { evidence = true; break; }
    // Only when this endpoint can take a certificate: with its queue full it is
    // waiting on bodies, and a re-sent certificate would only be dropped.
    if (live.q_tail - live.q_head < JOBS && top > max(rx_end[1], live.verified_commit) + flight_limit) evidence = true;
  }
  if (!evidence && validator && evidence_verified != funded::state.verified) {
    evidence_verified = funded::state.verified;
    const uint32_t end = min(open_count(), live.verified_commit + flight_limit);
    for (uint32_t k = live.verified_commit; k < end; ++k)
      if (!live.got[k]) {
        evidence = k + 1 < open_count() && funded::state.verified_at[k + 1];
        break;
      }
  }
  if (!evidence && !silent) return;
  if (live.tx_tail - live.tx_head + 3 > OUTBOX) return;
  status_message(endpoints[live.who].packet);
  // A validator that holds proposals beyond its reach is lagging: it asks every validator, any of
  // which may hold a certificate it can apply. Otherwise only the leader.
  const uint32_t lagging = holders && validator && top > reach() ? ((1u << N) - 1) & ~(1u << live.who) : 0u;
  if (!packet(1u | lagging, STATUS_BYTES)) return;
  if (lagging) asked_peers_at = now;
  status_at = now;
  ++statuses;
  if (evidence) ++evidence_statuses;
  if (silent) {
    ++silence_statuses;
    resend_votes();
  }
}
} // namespace recovery

// mode 1: re-requests and re-sends (section 9); mode 2: also every validator keeps and serves the
// certificates it applied, and takes certificates from any validator (section 9.7).
extern "C" __global__ void tc_term_recovery_mode(uint32_t mode, uint32_t adaptive, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 2 && adaptive <= 1 && !live.published && !live.verified_prepare && !funded::state.taken) {
    recovery::enabled = mode != 0;
    recovery::holders = mode == 2;
    recovery::adaptive_cohort = mode && adaptive;
  }
  out[0] = recovery::enabled + recovery::holders;
  out[1] = recovery::adaptive_cohort;
}
// TEST ONLY: this follower forwards one forged COMMIT certificate to each validator in `mask`
// once it has applied one ending at or after range k.
extern "C" __global__ void tc_term_recovery_forge_certificate(uint32_t k, uint32_t mask) {
  if (blockIdx.x || threadIdx.x || !live.who || live.who >= N || !recovery::holders || live.published ||
      !mask || (mask & ~((1u << N) - 2u)) || (mask & (1u << live.who))) return;
  recovery::forge_cert_at = k;
  recovery::forge_cert_mask = mask;
}
// TEST ONLY: this endpoint takes forwarded certificates as if it had just asked for them, so the
// forged-certificate test reaches verification (the unsolicited guard is tested on the others).
extern "C" __global__ void tc_term_recovery_test_solicit() {
  if (!blockIdx.x && !threadIdx.x && recovery::holders && !live.published) recovery::test_solicited = 1;
}
// TEST ONLY: the leader sends one forged proposal for range k to endpoint `to`.
extern "C" __global__ void tc_term_recovery_forge(uint32_t k, uint32_t to) {
  if (blockIdx.x || threadIdx.x || live.who || !recovery::enabled || live.published) return;
  recovery::forge_range = k;
  recovery::forge_to = to;
}
extern "C" __global__ void tc_term_recovery_stats(uint64_t* out) {
  using namespace recovery;
  if (blockIdx.x || threadIdx.x) return;
  out[0] = enabled; out[1] = adaptive_cohort; out[2] = statuses; out[3] = evidence_statuses;
  out[4] = silence_statuses; out[5] = status_rx; out[6] = status_limited; out[7] = status_bad;
  out[8] = proposals_resent; out[9] = certificates_resent; out[10] = votes_resent;
  out[11] = duplicate_proposals; out[12] = duplicate_certificates; out[13] = equivocations; out[14] = forged;
  out[15] = body_wants; out[16] = cohort_changes; out[17] = verified_end; out[18] = top;
  for (uint32_t v = 0; v < N; ++v) out[19 + v] = ack_tip[v];
  const auto& w = batch::wstats(live.who < N ? live.who : 0);
  out[23] = w.frames; out[24] = w.frames_dup; out[25] = w.frames_bad; out[26] = w.partial_evicted;
  out[27] = w.held_evicted; out[28] = w.store_full; out[29] = certificates_dropped;
  out[30] = certificates_beyond; out[31] = statuses_held; out[32] = ring_answers; out[33] = peer_certificates;
  out[34] = holders; out[35] = funded::body_rewants; out[36] = funded::credit_capacity;
  out[37] = certificates_invalid; out[38] = forged_certificates; out[39] = unsolicited;
  out[40] = certificates_shed; out[41] = stale_certificates; out[42] = stale_ahead;
}
