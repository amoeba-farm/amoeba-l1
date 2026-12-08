#pragma once
#include "certificates.cuh"

namespace tc::consensus::coreb {

// This namespace has its own signed transcript. A Core B three-chain vote
// cannot stand in for a vote on a term prefix.
enum TermPhase : uint32_t { TERM_PREPARE = 1, TERM_COMMIT = 2, TERM_PROPOSE = 3 };
struct TermAnchor {
  uint64_t term, position;
  uint8_t id[32];
};
struct TermRange {
  uint64_t term, begin, end;
  uint8_t parent[32], orders[32];
};
template<uint32_t N> struct TermCertificate {
  static_assert(N > 0 && N < 64, "term signer mask");
  uint64_t signers;
  uint8_t signatures[N][64];
};
constexpr uint32_t TERM_PROOF_RANGES = 16;
template<uint32_t N> struct TermPrefixCertificate {
  TermCertificate<N> votes;
  uint32_t count;
  uint32_t signed_index[N]; // 0 is the target, 1..count are its descendants
  TermRange path[TERM_PROOF_RANGES];
};
constexpr uint32_t TERM_VOTE_BYTES = 156;

TC_FN bool term_same_anchor(const TermAnchor& a, const TermAnchor& b) {
  return a.term == b.term && a.position == b.position && equal(a.id, b.id, 32);
}

// A set of range names can be computed concurrently, followed by one check
// per adjacent pair. A descendant's hash commits its supplied parent bytes.
static __device__ __noinline__ bool term_range_name(const uint8_t genesis[32], uint32_t market,
                                                    const TermRange& range, TermAnchor& tip) {
  if (!range.term || range.term == UINT64_MAX || range.end <= range.begin || range.end == UINT64_MAX ||
      zero32(range.parent) || zero32(range.orders)) return false;
  const uint8_t domain[32] = "amoeba/tensor/term-range/v1";
  Sha256 hash;
  sha_init(&hash);
  sha_update(&hash, domain, 32);
  sha_update(&hash, genesis, 32);
  hash_u32(hash, market);
  hash_u64(hash, range.term);
  hash_u64(hash, range.begin);
  hash_u64(hash, range.end);
  sha_update(&hash, range.parent, 32);
  sha_update(&hash, range.orders, 32);
  sha_final(&hash, tip.id);
  tip.term = range.term;
  tip.position = range.end;
  return true;
}

// previous comes from the verified stream or the imported start.
TC_FN bool term_range_follows(const TermAnchor& previous, const TermRange& range) {
  return range.term >= previous.term && range.begin == previous.position && equal(range.parent, previous.id, 32);
}

TC_FN bool term_range_anchor(const uint8_t genesis[32], uint32_t market, const TermAnchor& previous,
                             const TermRange& range, TermAnchor& tip) {
  return term_range_follows(previous, range) && term_range_name(genesis, market, range, tip);
}

template<uint32_t N>
TC_FN void term_vote_message(uint8_t message[TERM_VOTE_BYTES], const Committee<N>& committee, uint32_t market,
                             uint32_t signer, TermPhase phase, const TermAnchor& tip) {
  const uint8_t domain[32] = "amoeba/tensor/term-vote/v1";
  copy32(message, domain);
  copy32(message + 32, committee.genesis);
  copy32(message + 64, committee.grant_ids[signer]);
  auth::write32(message + 96, market);
  auth::write32(message + 100, signer);
  auth::write32(message + 104, phase);
  auth::write64(message + 108, tip.term);
  auth::write64(message + 116, tip.position);
  copy32(message + 124, tip.id);
}

template<uint32_t N>
TC_FN bool term_fixed_authority(const Committee<N>& committee) {
  if (committee.regime || committee.falcon_votes || committee.sunset_committed) return false;
#if TC_NODISK
  for (uint32_t signer = 0; signer < N; ++signer) if (committee.key_epoch[signer]) return false;
#endif
  return true;
}

template<uint32_t N>
TC_FN bool term_quorum(const Committee<N>& committee, uint64_t signers) {
  if (signers >> N || !term_fixed_authority(committee) || !committee.total ||
      committee.quorum != committee.total - (committee.total - 1) / 3) return false;
  uint64_t weight = 0, total = 0;
  for (uint32_t signer = 0; signer < N; ++signer) {
    const uint64_t member = committee.weights[signer];
    if (member > committee.total - total) return false;
    total += member;
    if (signers & (uint64_t(1) << signer)) {
      if (!member) return false;
      weight += member;
    }
  }
  return total == committee.total && weight >= committee.quorum;
}

// Independent per-signer checks can run as separate GPU jobs. Only the
// checked mask goes into the quorum reduction.
template<uint32_t N>
TC_FN bool term_verify_vote(const Committee<N>& committee, uint32_t market, uint32_t signer, TermPhase phase,
                            const TermAnchor& tip, const uint8_t signature[64], CryptoScratch& scratch) {
  if (signer >= N || !(committee.hot_purposes[signer] & HOT_VOTES) ||
      phase < TERM_PREPARE || phase > TERM_PROPOSE || !tip.term || tip.term == UINT64_MAX ||
      !tip.position || tip.position == UINT64_MAX || zero32(tip.id)) return false;
  term_vote_message(scratch.message, committee, market, signer, phase, tip);
  return hot_vote_signature_valid(committee.hot[signer], committee.hot_tables[signer],
                                  scratch.message, TERM_VOTE_BYTES, signature, scratch);
}

template<uint32_t N>
__device__ __noinline__ bool term_verify_exact(const Committee<N>& committee, uint32_t market, TermPhase phase,
                                               const TermAnchor& tip, const TermCertificate<N>& proof,
                                               CryptoScratch& scratch) {
  if (phase == TERM_PROPOSE || !term_quorum(committee, proof.signers)) return false;
  for (uint32_t signer = 0; signer < N; ++signer) {
    if ((proof.signers & (uint64_t(1) << signer)) &&
        !term_verify_vote(committee, market, signer, phase, tip, proof.signatures[signer], scratch)) return false;
  }
  return true;
}

// In one term with a chain of header extensions, signers can be at
// different positions. A single path supplies the common ancestry.
template<uint32_t N>
__device__ __noinline__ bool term_verify_prefix(const Committee<N>& committee, uint32_t market, TermPhase phase,
                                                const TermAnchor& target, const TermPrefixCertificate<N>& proof,
                                                CryptoScratch& scratch) {
  if (phase == TERM_PROPOSE || proof.count > TERM_PROOF_RANGES || !term_quorum(committee, proof.votes.signers)) return false;
  TermAnchor path[TERM_PROOF_RANGES + 1];
  path[0] = target;
  for (uint32_t i = 0; i < proof.count; ++i) {
    const auto& range = proof.path[i];
    if (range.term != target.term || !term_range_anchor(committee.genesis, market, path[i], range, path[i + 1]))
      return false;
  }
  for (uint32_t signer = 0; signer < N; ++signer) {
    if (!(proof.votes.signers & (uint64_t(1) << signer))) continue;
    const uint32_t at = proof.signed_index[signer];
    if (at > proof.count || !term_verify_vote(committee, market, signer, phase, path[at],
                                               proof.votes.signatures[signer], scratch)) return false;
  }
  return true;
}

struct TermVoteState {
  uint64_t installed, promised, sequence;
  TermAnchor prepared, locked;
};
struct TermPrepareIntent {
  uint64_t sequence;
  TermAnchor from, tip;
};
struct TermOrderSeal {
  uint32_t orders;
  uint8_t root[32];
};

// The roots and counts belong to retained spans checked by the local data path.
template<uint32_t N>
TC_FN bool term_prepare_extension(const Committee<N>& committee, uint32_t market, const TermVoteState& state,
                                  const TermRange* ranges, const TermOrderSeal* seals, uint32_t count, TermAnchor& tip) {
  if (!count || count > TERM_PROOF_RANGES || !state.installed || state.installed != state.promised ||
      state.sequence == UINT64_MAX || !term_fixed_authority(committee))
    return false;
  tip = state.prepared;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& range = ranges[i];
    const auto& seal = seals[i];
    if (range.term != state.installed || !equal(seal.root, range.orders, 32) ||
        !term_range_anchor(committee.genesis, market, tip, range, tip) || range.end - range.begin != seal.orders)
      return false;
  }
  const uint32_t leader = uint32_t((state.installed - 1) % N);
  return committee.weights[leader] != 0;
}

// The leader signature on the resulting tip binds the entire extension.
template<uint32_t N>
__device__ __noinline__ bool term_prepare_intent(const Committee<N>& committee, uint32_t market, const TermVoteState& state,
                                                const TermRange* ranges, const TermOrderSeal* seals, uint32_t count,
                                                const uint8_t proposal[64], TermPrepareIntent& intent, CryptoScratch& scratch) {
  TermAnchor tip{};
  if (!term_prepare_extension(committee, market, state, ranges, seals, count, tip) ||
      !term_verify_vote(committee, market, uint32_t((state.installed - 1) % N), TERM_PROPOSE, tip, proposal, scratch))
    return false;
  intent = {state.sequence + 1, state.prepared, tip};
  return true;
}

// The journal adapter may call this only after an exact durable ack. A new
// promise invalidates outstanding prepare intents before they can be sent.
TC_FN bool term_prepare_ack(TermVoteState& state, const TermPrepareIntent& intent) {
  if (!state.installed || state.installed != state.promised || intent.tip.term != state.installed ||
      state.sequence == UINT64_MAX || zero32(intent.tip.id) ||
      intent.sequence != state.sequence + 1 || !term_same_anchor(intent.from, state.prepared) ||
      intent.tip.position <= intent.from.position) return false;
  state.sequence = intent.sequence;
  state.prepared = intent.tip;
  return true;
}

template<uint32_t N> struct TermCommitIntent {
  uint64_t sequence;
  TermAnchor from, tip;
  TermPrefixCertificate<N> prepare;
};

// A COMMIT can cover an earlier prefix of the local prepared tip. The suffix
// proves that this replica checked its complete payload before PREPARE.
TC_FN bool term_commit_extension(const uint8_t genesis[32], uint32_t market, const TermVoteState& state,
                                const TermAnchor& target, const TermRange* suffix, uint32_t count) {
  if (!state.installed || state.installed != state.promised || target.term != state.installed ||
      (state.locked.term == target.term && target.position <= state.locked.position) ||
      state.sequence == UINT64_MAX || count > TERM_PROOF_RANGES)
    return false;
  TermAnchor tip = target;
  for (uint32_t i = 0; i < count; ++i)
    if (suffix[i].term != state.installed || !term_range_anchor(genesis, market, tip, suffix[i], tip))
      return false;
  return term_same_anchor(tip, state.prepared);
}

template<uint32_t N>
__device__ __noinline__ bool term_commit_intent(const Committee<N>& committee, uint32_t market, const TermVoteState& state,
                                               const TermAnchor& target, const TermRange* suffix, uint32_t count,
                                               const TermPrefixCertificate<N>& prepare, TermCommitIntent<N>& intent,
                                               CryptoScratch& scratch) {
  if (!term_commit_extension(committee.genesis, market, state, target, suffix, count) ||
      !term_verify_prefix(committee, market, TERM_PREPARE, target, prepare, scratch))
    return false;
  intent.sequence = state.sequence + 1;
  intent.from = state.locked;
  intent.tip = target;
  intent.prepare = prepare;
  return true;
}

// The durable record must contain the verified PREPARE proof and the handle
// of its recoverable payload. The adapter supplies that ack before signing.
template<uint32_t N>
TC_FN bool term_commit_ack(TermVoteState& state, const TermCommitIntent<N>& intent) {
  if (!state.installed || state.installed != state.promised || intent.tip.term != state.installed ||
      state.sequence == UINT64_MAX || intent.sequence != state.sequence + 1 || !term_same_anchor(intent.from, state.locked) ||
      (state.locked.term == intent.tip.term && intent.tip.position <= state.locked.position) ||
      intent.tip.position > state.prepared.position) return false;
  state.sequence = intent.sequence;
  state.locked = intent.tip;
  return true;
}

constexpr uint32_t TERM_REPORT_BYTES = 160;
template<uint32_t N> struct TermReport {
  TermAnchor lock;
  TermPrefixCertificate<N> prepare;
  uint8_t signature[64];
};
template<uint32_t N> struct TermReportSet {
  uint64_t term, signers;
  TermReport<N> reports[N];
};
struct TermInstallIntent {
  uint64_t sequence, from_term, from_promise, term;
  TermAnchor base;
};
struct TermPromiseIntent {
  uint64_t sequence, from_promise, term;
  TermAnchor lock;
};

TC_FN bool term_promise_intent(const TermVoteState& state, uint64_t term, TermPromiseIntent& intent) {
  if (term <= state.promised || term <= state.installed || term == UINT64_MAX || state.sequence == UINT64_MAX)
    return false;
  intent = {state.sequence + 1, state.promised, term, state.locked.term ? state.locked : TermAnchor{}};
  return true;
}

// The promised term and lock evidence are durable before releasing the
// signed report. This closes both vote paths until the new term installs.
TC_FN bool term_promise_ack(TermVoteState& state, const TermPromiseIntent& intent) {
  const TermAnchor lock = state.locked.term ? state.locked : TermAnchor{};
  if (state.sequence == UINT64_MAX || intent.sequence != state.sequence + 1 || intent.from_promise != state.promised ||
      intent.term <= state.promised || intent.term <= state.installed || intent.term == UINT64_MAX ||
      !term_same_anchor(lock, intent.lock)) return false;
  state.sequence = intent.sequence;
  state.promised = intent.term;
  return true;
}

template<uint32_t N>
TC_FN void term_report_message(uint8_t message[TERM_REPORT_BYTES], const Committee<N>& committee, uint32_t market,
                               uint32_t signer, uint64_t term, const TermAnchor& lock) {
  const uint8_t domain[32] = "amoeba/tensor/term-report/v1";
  copy32(message, domain);
  copy32(message + 32, committee.genesis);
  copy32(message + 64, committee.grant_ids[signer]);
  auth::write32(message + 96, market);
  auth::write32(message + 100, signer);
  auth::write64(message + 104, term);
  auth::write64(message + 112, lock.term);
  auth::write64(message + 120, lock.position);
  copy32(message + 128, lock.id);
}

template<uint32_t N>
__device__ __noinline__ bool term_report_valid(const Committee<N>& committee, uint32_t market, uint32_t signer,
                                               uint64_t term, const TermAnchor& epoch_base, const TermReport<N>& report,
                                               CryptoScratch& scratch) {
  if (!term || term == UINT64_MAX || signer >= N || !committee.weights[signer] ||
      !(committee.hot_purposes[signer] & HOT_VOTES) || !term_fixed_authority(committee)) return false;
  const auto& lock = report.lock;
  term_report_message(scratch.message, committee, market, signer, term, lock);
  if (!hot_vote_signature_valid(committee.hot[signer], committee.hot_tables[signer],
                                scratch.message, TERM_REPORT_BYTES, report.signature, scratch)) return false;
  if (!lock.term) return !lock.position && zero32(lock.id) && !report.prepare.votes.signers && !report.prepare.count;
  return lock.term < term && lock.position > epoch_base.position &&
         term_verify_prefix(committee, market, TERM_PREPARE, lock, report.prepare, scratch);
}

// The caller supplies the certified epoch start. Previous locks stay in the
// journal across installations so a later report can still carry their proof.
template<uint32_t N>
__device__ __noinline__ bool term_install_intent(const Committee<N>& committee, uint32_t market, const TermVoteState& state,
                                                const TermAnchor& epoch_base, const TermReportSet<N>& reports,
                                                TermInstallIntent& intent, CryptoScratch& scratch) {
  if (reports.term <= state.installed || reports.term < state.promised || reports.term == UINT64_MAX ||
      state.sequence == UINT64_MAX || !term_quorum(committee, reports.signers)) return false;
  TermAnchor chosen = epoch_base;
  for (uint32_t signer = 0; signer < N; ++signer) {
    if (!(reports.signers & (uint64_t(1) << signer))) continue;
    const auto& report = reports.reports[signer];
    const auto& lock = report.lock;
    if (!term_report_valid(committee, market, signer, reports.term, epoch_base, report, scratch)) return false;
    if (!lock.term) continue;
    if (lock.term == chosen.term && lock.position == chosen.position && !equal(lock.id, chosen.id, 32)) return false;
    if (lock.term > chosen.term || (lock.term == chosen.term && lock.position > chosen.position)) chosen = lock;
  }
  intent = {state.sequence + 1, state.installed, state.promised, reports.term, chosen};
  return true;
}

// Installation releases voting only after the selected base has been
// restored with its authenticated bodies or a certified state checkpoint.
TC_FN bool term_install_ack(TermVoteState& state, const TermInstallIntent& intent, const TermAnchor& recovered_base) {
  if (state.sequence == UINT64_MAX || intent.sequence != state.sequence + 1 || intent.from_term != state.installed ||
      intent.from_promise != state.promised || intent.term <= state.installed || intent.term < state.promised ||
      intent.term == UINT64_MAX || zero32(intent.base.id) || !term_same_anchor(intent.base, recovered_base)) return false;
  state.sequence = intent.sequence;
  state.installed = state.promised = intent.term;
  state.prepared = intent.base;
  return true;
}

}  // namespace tc::consensus::coreb
