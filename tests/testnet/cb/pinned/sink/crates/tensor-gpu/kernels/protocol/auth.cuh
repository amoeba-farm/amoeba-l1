#pragma once
#include "auth_wire.cuh"
#include "../crypto/falcon_verify.cuh"
// A paired root's backup signature, checked piece by piece (docs/keys-and-identity.md): a copy of
// crates/tensor-gpu/kernels/crypto/slh_dsa.cuh as of ebf8a833a (sha256 064866381d55e384...).
#include "../crypto/slh_dsa.cuh"
#include "../crypto/ed25519.cuh"
#include "../crypto/ed25519_fast.cuh"
#include "../commitment/market.cuh"
#if TC_MAKER_SLOTS
// The slot layer (crates/tensor-gpu/slots, the guard layer checked against
// tests/slots_model/reference.py). Kept in its own directory: the guard fixture
// and its broken builds compile it alone.
#include "../../slots/commit.cuh"
#endif
#if TC_WORM_GUARD
#if TC_MAKER_SLOTS
#error "the worm guard (TC_WORM_GUARD) places worm quotes as ordinary orders: it replaces the slot layer in core B"
#endif
// The worm guard in core B (crates/tensor-gpu/worm; worm_auth.cuh below).
#include "../../worm/worm.cuh"
#endif
#if TC_SETTLEMENT
// Settlement and the oracle imports (crates/tensor-gpu/settle; chain_auth.cuh below).
#include "../../settle/chain.cuh"
#endif

namespace tc::auth {
#include "auth/sessions.cuh"
#include "auth/state.cuh"
#include "auth/falcon_scratch.cuh"
#include "auth/record.cuh"
#if TC_SETTLEMENT
} // namespace tc::auth
#include "../../settle/chain_auth.cuh"
namespace tc::auth {
#endif
#include "auth/key_open.cuh"
} // namespace tc::auth
#include "bridge_chain.cuh"  // kind 12: a deposit the validators observed (docs/bridge.md)
namespace tc::auth {
#if TC_WORM_GUARD
} // namespace tc::auth
#include "../../worm/worm_auth.cuh"
namespace tc::auth {
#endif
#include "auth/backup.cuh"
#include "auth/apply_with.cuh"
#include "auth/commitment.cuh"
} // namespace tc::auth
