#pragma once
#include "auth_wire.cuh"
#include "../crypto/falcon_verify.cuh"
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
// The worm events' format (crates/tensor-gpu/worm/worm.cuh, the sink's copy): the leader places them (core B
// ordering) and names them (receipts.cuh request_identity); only the sink executes them.
#include "../../worm/worm.cuh"
#include "../../worm/worm_inbox.cuh"
#endif
#if TC_SETTLEMENT
// Settlement and the oracle imports (crates/tensor-gpu/settle; chain_auth.cuh below).
#include "../../settle/chain.cuh"
#endif

namespace tc::auth {
#include "auth/state.cuh"
#include "auth/record.cuh"
#if TC_SETTLEMENT
} // namespace tc::auth
#include "../../settle/chain_auth.cuh"
namespace tc::auth {
#endif
#include "auth/apply_with.cuh"
#include "auth/commitment.cuh"
} // namespace tc::auth
