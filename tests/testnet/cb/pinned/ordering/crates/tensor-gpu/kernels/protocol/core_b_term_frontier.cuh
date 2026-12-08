#pragma once
#if defined(TC_CB_TERM_SHADOW_WIRE) && TC_CB_TERM_SHADOW_WIRE
#include "core_b_term_wire.cuh"

namespace tc::consensus::coreb::term_frontier {

// One actor owns its table. It can move its local retained path window forward
// without invalidating the other signers' shares. Unknown tips can be retried
// after their ancestry arrives. Only actual verified shares enter the table.
struct Path {
  uint8_t genesis[32]; uint32_t market, count; uint64_t term;
  TermRange ranges[TERM_PROOF_RANGES];
  TermAnchor anchors[TERM_PROOF_RANGES + 1];
};

TC_FN bool path_from(const uint8_t genesis[32], uint32_t market, uint64_t term, const TermAnchor& base,
                     const TermRange* retained, uint32_t count, Path& path) {
  path.term = 0;
  if (!term || term == UINT64_MAX || base.term > term || base.position == UINT64_MAX ||
      zero32(base.id) || count > TERM_PROOF_RANGES) return false;
  path.anchors[0] = base;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& r = retained[i];
    if (r.term != term || !term_range_anchor(genesis, market, path.anchors[i], r, path.anchors[i + 1])) return false;
    path.ranges[i] = r;
  }
  copy32(path.genesis, genesis); path.market = market; path.count = count; path.term = term;
  return true;
}

TC_FN uint32_t index_of(const Path& path, const TermAnchor& tip) {
  uint32_t lo = 0, hi = path.count + 1;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (path.anchors[mid].position < tip.position) lo = mid + 1;
    else hi = mid;
  }
  return lo <= path.count && term_same_anchor(tip, path.anchors[lo]) ? lo : TERM_PROOF_RANGES + 1;
}

struct Share { TermAnchor tip; uint8_t grant[32], signature[64]; };
template<uint32_t N> struct PhaseShares { uint64_t present; Share retained[N]; };
template<uint32_t N> struct Table {
  uint8_t genesis[32]; uint32_t market; uint64_t term;
  PhaseShares<N> prepare, commit;
};

template<uint32_t N>
TC_FN void begin(Table<N>& table, const Committee<N>& committee, uint32_t market, uint64_t installed) {
  copy32(table.genesis, committee.genesis); table.market = market; table.term = installed;
  table.prepare.present = table.commit.present = 0;
}

template<uint32_t N>
TC_FN bool same_scope(const Table<N>& table, const Committee<N>& committee, const Path& path) {
  return table.term && table.term != UINT64_MAX && table.term == path.term && table.market == path.market &&
         path.count <= TERM_PROOF_RANGES && equal(table.genesis, committee.genesis, 32) &&
         equal(table.genesis, path.genesis, 32) && term_fixed_authority(committee);
}

// Only the owner calls this, with a vote whose signature it has checked under
// the supplied committee. The live path is checked again at installation.
template<uint32_t N>
TC_FN bool retain_verified(Table<N>& table, const Committee<N>& committee, const Path& path,
                           const term_wire::VoteFrame& vote) {
  const auto& target = vote.header.target;
  const uint32_t source = vote.signer;
  if (source >= N || !same_scope(table, committee, path) || target.term != table.term ||
      index_of(path, target) > path.count) return false;
  auto& shares = vote.header.phase == TERM_PREPARE ? table.prepare : table.commit;
  auto& slot = shares.retained[source];
  const uint64_t bit = uint64_t(1) << source;
  if ((shares.present & bit) && slot.tip.position >= target.position)
    return term_same_anchor(slot.tip, target);
  slot.tip = target; copy32(slot.grant, committee.grant_ids[source]);
  for (uint32_t k = 0; k < 64; ++k) slot.signature[k] = vote.signature[k];
  shares.present |= bit;
  return true;
}

template<uint32_t N>
TC_FN bool receive(Table<N>& table, const Committee<N>& committee, const Path& path,
                   uint32_t source, const uint8_t* packet, uint32_t bytes, term_wire::VoteFrame& scratch,
                   CryptoScratch& crypto) {
  return same_scope(table, committee, path) &&
         term_wire::take_vote(packet, bytes, source, committee, table.market, scratch, crypto) &&
         retain_verified(table, committee, path, scratch);
}

// Count each signer at its signed endpoint. The greatest index whose suffix
// contains a weighted quorum is the greatest certifiable target on this
// locally known path. Emit the shortest suffix that reaches quorum at it.
// Quorum validity is checked before adding weights, including overflow bounds.
template<uint32_t N>
TC_FN bool highest(const Table<N>& table, const Committee<N>& committee, const Path& path, TermPhase phase,
                   term_wire::ProofFrame<N>& out) {
  if ((phase != TERM_PREPARE && phase != TERM_COMMIT) || !same_scope(table, committee, path)) return false;
  const auto& shares = phase == TERM_PREPARE ? table.prepare : table.commit;
  if (!term_quorum(committee, shares.present)) return false;
  uint64_t weight[TERM_PROOF_RANGES + 1]{};
  uint32_t endpoint[N]; uint64_t eligible = 0;
  for (uint32_t i = 0; i < N; ++i) {
    endpoint[i] = TERM_PROOF_RANGES + 1;
    if (!(shares.present & (uint64_t(1) << i))) continue;
    const auto& vote = shares.retained[i];
    if (!(committee.hot_purposes[i] & HOT_VOTES) || !equal(vote.grant, committee.grant_ids[i], 32)) continue;
    endpoint[i] = index_of(path, vote.tip);
    if (endpoint[i] > path.count) continue;
    eligible |= uint64_t(1) << i;
    weight[endpoint[i]] += committee.weights[i];
  }
  uint64_t total = 0;
  uint32_t selected = path.count;
  for (;;) {
    total += weight[selected];
    if (total >= committee.quorum) break;
    if (!selected) return false;
    --selected;
  }
  if (path.anchors[selected].term != table.term || !path.anchors[selected].position) return false;
  uint32_t last = selected;
  uint64_t taken = weight[selected];
  while (taken < committee.quorum) taken += weight[++last];
  auto& proof = out.certificate;
  proof.count = last - selected; proof.votes.signers = 0;
  for (uint32_t i = 0; i < proof.count; ++i) proof.path[i] = path.ranges[selected + i];
  for (uint32_t i = 0; i < N; ++i) {
    const uint64_t bit = uint64_t(1) << i;
    if (!(eligible & bit) || endpoint[i] < selected || endpoint[i] > last) continue;
    proof.votes.signers |= bit;
    proof.signed_index[i] = endpoint[i] - selected;
    for (uint32_t b = 0; b < 64; ++b) proof.votes.signatures[i][b] = shares.retained[i].signature[b];
  }
  out.header = {phase, path.anchors[selected]};
  return true;
}

} // namespace tc::consensus::coreb::term_frontier
#endif
