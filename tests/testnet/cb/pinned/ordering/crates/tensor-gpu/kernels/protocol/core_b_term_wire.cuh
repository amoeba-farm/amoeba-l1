#pragma once
#if defined(TC_CB_TERM_SHADOW_WIRE) && TC_CB_TERM_SHADOW_WIRE
#include "codec.cuh"
#include "core_b_term_prefix.cuh"

namespace tc::consensus::coreb::term_wire {

// This domain is separate from the Basic actor's TC/protocol/v1. These
// routines only read/write evidence. The caller supplies a fixed genesis
// committee and an independent durable stream authorization for any vote.
enum Kind : uint32_t { VOTE = 1, CERTIFICATE = 2, PROPOSAL = 3, REPORT = 4 };
constexpr uint32_t HEADER_BYTES = 108, VOTE_BYTES = HEADER_BYTES + 4 + 64;
constexpr uint32_t RANGE_BYTES = 80, SUPPORT_BYTES = 4 + 64;
constexpr uint32_t REPORT_HEADER_BYTES = 72, REPORT_FIXED_BYTES = REPORT_HEADER_BYTES + 64;
struct Header { TermPhase phase; TermAnchor target; };
struct VoteFrame { Header header; uint32_t signer; uint8_t signature[64]; };
struct ProposalFrame { Header header; uint32_t count; TermRange path[TERM_PROOF_RANGES]; uint8_t signature[64]; };
template<uint32_t N> struct ProofFrame { Header header; TermPrefixCertificate<N> certificate; };
template<uint32_t N> struct ReportFrame { uint64_t term; uint32_t signer; TermReport<N> report; };

TC_FN bool valid_header(const Header& h, Kind kind) {
  const bool phase = kind == PROPOSAL ? h.phase == TERM_PROPOSE : (h.phase == TERM_PREPARE || h.phase == TERM_COMMIT);
  return phase &&
         h.target.term && h.target.term != UINT64_MAX &&
         h.target.position && h.target.position != UINT64_MAX && !zero32(h.target.id);
}

TC_FN void put_header(wire::Writer& out, const uint8_t genesis[32], uint32_t market, Kind kind, const Header& h) {
  const uint8_t domain[16] = "TC/term-wire/v1";
  out.bytes(domain, 16); out.bytes(genesis, 32); out.u32(market); out.u32(kind);
  out.u32(h.phase); out.u64(h.target.term); out.u64(h.target.position); out.bytes(h.target.id, 32);
}

TC_FN bool get_header(wire::Reader& in, const uint8_t genesis[32], uint32_t market, Kind kind, Header& h) {
  const uint8_t domain[16] = "TC/term-wire/v1";
  uint8_t tag[16], chain[32];
  in.bytes(tag, 16); in.bytes(chain, 32);
  const uint32_t m = in.u32(), k = in.u32();
  h.phase = TermPhase(in.u32()); h.target.term = in.u64(); h.target.position = in.u64(); in.bytes(h.target.id, 32);
  return in.ok && equal(tag, domain, 16) && equal(chain, genesis, 32) && m == market && k == kind && valid_header(h, kind);
}

TC_FN void put_range(wire::Writer& out, const TermRange& r) {
  out.u64(r.begin); out.u64(r.end); out.bytes(r.parent, 32); out.bytes(r.orders, 32);
}
TC_FN void get_range(wire::Reader& in, uint64_t term, TermRange& r) {
  r.term = term; r.begin = in.u64(); r.end = in.u64();
  in.bytes(r.parent, 32); in.bytes(r.orders, 32);
}

TC_FN bool put_proposal(wire::Writer& out, const uint8_t genesis[32], uint32_t market, const ProposalFrame& frame) {
  if (!frame.count || frame.count > TERM_PROOF_RANGES || !valid_header(frame.header, PROPOSAL) ||
      !out.ok || out.used > out.capacity ||
      HEADER_BYTES + 4 + frame.count * RANGE_BYTES + 64 > out.capacity - out.used) return false;
  for (uint32_t i = 0; i < frame.count; ++i) if (frame.path[i].term != frame.header.target.term) return false;
  put_header(out, genesis, market, PROPOSAL, frame.header);
  out.u32(frame.count);
  for (uint32_t i = 0; i < frame.count; ++i) put_range(out, frame.path[i]);
  out.bytes(frame.signature, 64);
  return out.ok;
}

// This checks the leader's authenticated extension of a locally known parent.
// Ordering eligibility also needs the local data seals and the durable voter.
template<uint32_t N>
TC_FN bool take_proposal(const uint8_t* bytes, uint32_t length, uint32_t source, const Committee<N>& committee,
                         uint32_t market, uint64_t installed, const TermAnchor& parent,
                         ProposalFrame& scratch, CryptoScratch& crypto) {
  if (!installed || source >= N || source != (installed - 1) % N || !committee.weights[source] ||
      !term_fixed_authority(committee) || length < HEADER_BYTES + 4 + RANGE_BYTES + 64) return false;
  wire::Reader in{bytes, length, 0, true};
  if (!get_header(in, committee.genesis, market, PROPOSAL, scratch.header) ||
      scratch.header.target.term != installed) return false;
  scratch.count = in.u32();
  if (!scratch.count || scratch.count > TERM_PROOF_RANGES ||
      length != HEADER_BYTES + 4 + scratch.count * RANGE_BYTES + 64) return false;
  TermAnchor previous = parent;
  for (uint32_t i = 0; i < scratch.count; ++i) {
    auto& range = scratch.path[i]; get_range(in, installed, range);
    TermAnchor next;
    if (!in.ok || !term_range_anchor(committee.genesis, market, previous, range, next)) return false;
    previous = next;
  }
  in.bytes(scratch.signature, 64);
  return in.end() && previous.position == scratch.header.target.position &&
         equal(previous.id, scratch.header.target.id, 32) &&
         term_verify_vote(committee, market, source, TERM_PROPOSE, previous, scratch.signature, crypto);
}

template<uint32_t N>
TC_FN bool put_vote(wire::Writer& out, const uint8_t genesis[32], uint32_t market, const VoteFrame& vote) {
  if (!valid_header(vote.header, VOTE) || vote.signer >= N || !out.ok || out.used > out.capacity ||
      VOTE_BYTES > out.capacity - out.used) return false;
  put_header(out, genesis, market, VOTE, vote.header);
  out.u32(vote.signer); out.bytes(vote.signature, 64);
  return out.ok;
}

// Strictly decode under the transport source and current fixed authority.
// This result still needs a signature check before a collector can use it.
template<uint32_t N>
TC_FN bool decode_vote(const uint8_t* bytes, uint32_t length, uint32_t source, const Committee<N>& committee,
                       uint32_t market, VoteFrame& scratch) {
  static_assert(N > 0 && N < 64, "term signer mask");
  if (length != VOTE_BYTES || source >= N) return false;
  wire::Reader in{bytes, length, 0, true};
  if (!get_header(in, committee.genesis, market, VOTE, scratch.header)) return false;
  scratch.signer = in.u32(); in.bytes(scratch.signature, 64);
  if (!in.end() || scratch.signer != source || !committee.weights[source]) return false;
  uint64_t active = 0;
  for (uint32_t i = 0; i < N; ++i)
    if (committee.weights[i]) active |= uint64_t(1) << i;
  return term_quorum(committee, active);
}

template<uint32_t N>
TC_FN bool take_vote(const uint8_t* bytes, uint32_t length, uint32_t source, const Committee<N>& committee,
                     uint32_t market, VoteFrame& scratch, CryptoScratch& crypto) {
  return decode_vote(bytes, length, source, committee, market, scratch) &&
         term_verify_vote(committee, market, source, scratch.header.phase, scratch.header.target, scratch.signature, crypto);
}

template<uint32_t N>
TC_FN uint32_t proof_bytes(uint64_t signers, uint32_t count) {
  static_assert(N > 0 && N < 64, "term signer mask");
  if (!signers || (signers >> N) || count > TERM_PROOF_RANGES) return 0;
  uint32_t n = 0;
  for (uint32_t i = 0; i < N; ++i) n += (signers >> i) & 1u;
  return HEADER_BYTES + 8 + 4 + n * SUPPORT_BYTES + count * RANGE_BYTES;
}

template<uint32_t N>
TC_FN bool put_proof(wire::Writer& out, const uint8_t genesis[32], uint32_t market, const Header& head,
                     const TermPrefixCertificate<N>& p) {
  const uint32_t n = proof_bytes<N>(p.votes.signers, p.count);
  if (!n || !valid_header(head, CERTIFICATE) || !out.ok || out.used > out.capacity || n > out.capacity - out.used) return false;
  uint32_t highest = 0;
  for (uint32_t i = 0; i < N; ++i) if (p.votes.signers & (uint64_t(1) << i)) {
    if (p.signed_index[i] > p.count) return false;
    if (p.signed_index[i] > highest) highest = p.signed_index[i];
  }
  if (highest != p.count) return false; // every encoded range is used by a signer
  for (uint32_t i = 0; i < p.count; ++i) if (p.path[i].term != head.target.term) return false;
  put_header(out, genesis, market, CERTIFICATE, head);
  out.u64(p.votes.signers); out.u32(p.count);
  for (uint32_t i = 0; i < N; ++i) if (p.votes.signers & (uint64_t(1) << i)) {
    out.u32(p.signed_index[i]); out.bytes(p.votes.signatures[i], 64);
  }
  for (uint32_t i = 0; i < p.count; ++i) put_range(out, p.path[i]);
  return out.ok;
}

template<uint32_t N>
TC_FN bool put_proof(wire::Writer& out, const uint8_t genesis[32], uint32_t market, const ProofFrame<N>& frame) {
  return put_proof(out, genesis, market, frame.header, frame.certificate);
}

// The canonical ascending mask encodes each signer exactly once. Relays do
// not contribute weight. Each counted signature is checked at its actual tip.
template<uint32_t N>
TC_FN bool read_proof(const uint8_t* bytes, uint32_t length, const uint8_t genesis[32], uint32_t market,
                      Header& head, TermPrefixCertificate<N>& p) {
  if (length < HEADER_BYTES + 12) return false;
  wire::Reader in{bytes, length, 0, true};
  if (!get_header(in, genesis, market, CERTIFICATE, head)) return false;
  p.votes.signers = in.u64(); p.count = in.u32();
  if (!in.ok || length != proof_bytes<N>(p.votes.signers, p.count)) return false;
  uint32_t highest = 0;
  for (uint32_t i = 0; i < N; ++i) if (p.votes.signers & (uint64_t(1) << i)) {
    p.signed_index[i] = in.u32(); in.bytes(p.votes.signatures[i], 64);
    if (p.signed_index[i] > p.count) return false;
    if (p.signed_index[i] > highest) highest = p.signed_index[i];
  }
  if (highest != p.count) return false;
  for (uint32_t i = 0; i < p.count; ++i) get_range(in, head.target.term, p.path[i]);
  return in.end();
}

template<uint32_t N>
TC_FN bool take_proof(const uint8_t* bytes, uint32_t length, const Committee<N>& committee, uint32_t market,
                      ProofFrame<N>& scratch, CryptoScratch& crypto) {
  return read_proof(bytes, length, committee.genesis, market, scratch.header, scratch.certificate) &&
         term_verify_prefix(committee, market, scratch.header.phase, scratch.header.target, scratch.certificate, crypto);
}

template<uint32_t N>
TC_FN bool put_report(wire::Writer& out, const uint8_t genesis[32], uint32_t market, const ReportFrame<N>& frame) {
  const auto& report = frame.report;
  const auto& lock = report.lock;
  if (!frame.term || frame.term == UINT64_MAX || frame.signer >= N || lock.term >= frame.term) return false;
  const uint32_t proof = lock.term ? proof_bytes<N>(report.prepare.votes.signers, report.prepare.count) : 0;
  if ((lock.term && !proof) || (!lock.term && (lock.position || !zero32(lock.id) ||
      report.prepare.votes.signers || report.prepare.count))) return false;
  if (!out.ok || out.used > out.capacity || REPORT_FIXED_BYTES + proof > out.capacity - out.used) return false;
  if (proof) {
    wire::Writer nested{out.data + out.used + REPORT_HEADER_BYTES, proof, 0, true};
    if (!put_proof(nested, genesis, market, Header{TERM_PREPARE, lock}, report.prepare)) return false;
  }
  const uint8_t domain[16] = "TC/term-wire/v1";
  out.bytes(domain, 16); out.bytes(genesis, 32); out.u32(market); out.u32(REPORT);
  out.u64(frame.term); out.u32(frame.signer); out.u32(proof);
  out.used += proof;
  out.bytes(report.signature, 64);
  return out.ok;
}

template<uint32_t N>
TC_FN bool take_report(const uint8_t* bytes, uint32_t length, uint32_t source, const Committee<N>& committee,
                       uint32_t market, const TermAnchor& epoch_base, ReportFrame<N>& frame, CryptoScratch& crypto) {
  if (length < REPORT_FIXED_BYTES || source >= N) return false;
  const uint8_t domain[16] = "TC/term-wire/v1";
  uint8_t tag[16], chain[32];
  wire::Reader in{bytes, length, 0, true};
  in.bytes(tag, 16); in.bytes(chain, 32);
  const uint32_t m = in.u32(), kind = in.u32();
  frame.term = in.u64(); frame.signer = in.u32();
  const uint32_t proof = in.u32();
  if (!in.ok || !equal(tag, domain, 16) || !equal(chain, committee.genesis, 32) || m != market || kind != REPORT ||
      frame.signer != source || proof != length - REPORT_FIXED_BYTES) return false;
  auto& report = frame.report;
  if (proof) {
    Header head;
    if (!read_proof(bytes + in.used, proof, committee.genesis, market, head, report.prepare) || head.phase != TERM_PREPARE)
      return false;
    report.lock = head.target;
    in.used += proof;
  } else {
    report.lock = {};
    report.prepare.count = 0;
    report.prepare.votes.signers = 0;
  }
  in.bytes(report.signature, 64);
  return in.end() && term_report_valid(committee, market, source, frame.term, epoch_base, report, crypto);
}

} // namespace tc::consensus::coreb::term_wire
#endif
