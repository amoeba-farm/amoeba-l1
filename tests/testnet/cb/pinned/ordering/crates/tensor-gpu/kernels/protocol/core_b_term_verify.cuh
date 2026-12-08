#pragma once
#include "core_b_term_prefix.cuh"

namespace tc::consensus::coreb {

template<uint32_t N> struct TermVerifyBlock {
  static_assert(N > 0 && N <= 32, "one warp per fixed-committee signer");
  static constexpr uint32_t threads = 32 * N;
  TermAnchor anchors[TERM_PROOF_RANGES + 1];
  uint32_t verified[N], result;
  uint8_t message[N][TERM_VOTE_BYTES];
  crypto::ed25519::VerifyScratch signature[N];
};

// One block checks a decoded certificate. Range names use the supplied parent
// bytes, so each can be hashed at once. Adjacent checks bind those names into
// exactly one path, while each signer independently checks its own endpoint.
// The caller gives each block private scratch and every thread participates.
template<uint32_t N, bool AllowIdleWarps = false>
__device__ __noinline__ bool term_verify_prefix_block(const Committee<N>& committee, uint32_t market, TermPhase phase,
                                                      const TermAnchor& target, const TermPrefixCertificate<N>& proof,
                                                      TermVerifyBlock<N>& s) {
  if ((AllowIdleWarps ? blockDim.x < TermVerifyBlock<N>::threads : blockDim.x != TermVerifyBlock<N>::threads) ||
      blockDim.x % 32 || blockDim.y != 1 || blockDim.z != 1 ||
      (phase != TERM_PREPARE && phase != TERM_COMMIT) || !target.term || target.term == UINT64_MAX ||
      !target.position || target.position == UINT64_MAX || zero32(target.id) ||
      proof.count > TERM_PROOF_RANGES || proof.votes.signers >> N ||
      !committee.total || committee.quorum != committee.total - (committee.total - 1) / 3 ||
      committee.regime || committee.falcon_votes || committee.sunset_committed) return false;

  const uint32_t rank = threadIdx.x;
  uint32_t bad = 0;
  if (!rank) s.anchors[0] = target;
  if (rank < proof.count) {
    const auto& range = proof.path[rank];
    auto& anchor = s.anchors[rank + 1];
    bad = range.term != target.term || !term_range_name(committee.genesis, market, range, anchor);
    if (bad) anchor = {};
  }
  __syncthreads();

  if (rank < proof.count && !term_range_follows(s.anchors[rank], proof.path[rank])) bad = 1;
  const uint32_t signer = rank / 32, lane = rank % 32;
  const bool signed_share = signer < N && (proof.votes.signers & (uint64_t(1) << signer)) != 0;
  const uint32_t index = signed_share ? proof.signed_index[signer] : 0;
  bool verified = false;
  if (signed_share && index <= proof.count && committee.weights[signer] && (committee.hot_purposes[signer] & HOT_VOTES)) {
    const auto& tip = s.anchors[index];
    if (!zero32(tip.id)) {
      if (!lane) term_vote_message(s.message[signer], committee, market, signer, phase, tip);
      __syncwarp();
      verified = crypto::ed25519::fast::verify_prepared_warp<2>(committee.hot[signer], 32, committee.hot_tables[signer],
          s.message[signer], TERM_VOTE_BYTES, proof.votes.signatures[signer], 64, s.signature[signer]);
    }
  }
  if (!lane && signer < N) s.verified[signer] = verified;
  __syncthreads();

  if (rank < 32) {
    uint64_t member = 0, weight = 0;
    if (rank < N) {
      member = committee.weights[rank];
#if TC_NODISK
      if (committee.key_epoch[rank]) bad = 1;
#endif
      if (proof.votes.signers & (uint64_t(1) << rank)) {
        if (!s.verified[rank]) bad = 1;
        else weight = member;
      }
    }
    for (uint32_t stride = 16; stride; stride >>= 1) {
      const uint64_t other_total = __shfl_down_sync(0xffffffff, member, stride);
      const uint64_t other_signed = __shfl_down_sync(0xffffffff, weight, stride);
      const uint32_t other_bad = __shfl_down_sync(0xffffffff, bad, stride);
      if (rank < stride) {
        bad |= other_bad | uint32_t(member > UINT64_MAX - other_total);
        member += other_total;
        weight += other_signed;
      }
    }
    if (!rank) s.result = !bad && member == committee.total && weight >= committee.quorum;
  }
  __syncthreads();
  return s.result != 0;
}

}  // namespace tc::consensus::coreb
