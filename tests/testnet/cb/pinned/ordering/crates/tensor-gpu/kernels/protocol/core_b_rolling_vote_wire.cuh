#pragma once
#include "core_b_rolling_tree.cuh"
#include "hot_key.cuh"

namespace tc::consensus::coreb {
constexpr uint32_t ROLLING_PREFIX_BYTES = 88;
constexpr uint32_t ROLLING_VOTE_MESSAGE = 72 + ROLLING_PREFIX_BYTES;

TC_FN void rolling_write_prefix(uint8_t* bytes, const RollingPrefix& prefix) {
  auth::write64(bytes, prefix.ordered);
  auth::write64(bytes + 8, prefix.applied);
  auth::write64(bytes + 16, prefix.view);
  copy32(bytes + 24, prefix.anchor);
  copy32(bytes + 56, prefix.root);
}

TC_FN bool rolling_parse(const uint8_t* bytes, RollingPrefix& prefix) {
  prefix.ordered = auth::read64(bytes);
  prefix.applied = auth::read64(bytes + 8);
  prefix.view = auth::read64(bytes + 16);
  copy32(prefix.anchor, bytes + 24);
  copy32(prefix.root, bytes + 56);
  // `applied` is the market's position, `ordered` the term's: a term that opens on the chain's carried state
  // continues the positions, so applied may exceed ordered.
  return prefix.ordered && prefix.view && prefix.view != UINT64_MAX &&
         !zero32(prefix.anchor) && !zero32(prefix.root);
}

TC_FN void rolling_vote_message(uint8_t* message, const uint8_t genesis[32], uint32_t market, uint32_t signer,
                                const RollingPrefix& prefix) {
  const uint8_t domain[] = TC_ROLL_RECEIPT_DOMAIN;
  copy32(message, domain);
  copy32(message + 32, genesis);
  auth::write32(message + 64, market);
  auth::write32(message + 68, signer);
  rolling_write_prefix(message + 72, prefix);
}

TC_FN bool rolling_same(const RollingPrefix& a, const RollingPrefix& b) {
  return a.ordered == b.ordered && a.applied == b.applied && a.view == b.view &&
         equal(a.anchor, b.anchor, 32) && equal(a.root, b.root, 32);
}
}  // namespace tc::consensus::coreb
