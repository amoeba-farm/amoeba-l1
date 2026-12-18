#pragma once
#include "auth_wire.cuh"
#include "../crypto/falcon_verify.cuh"
// A paired root's backup signature, checked piece by piece (docs/keys-and-identity.md): a copy of
// crates/tensor-gpu/kernels/crypto/slh_dsa.cuh as of ebf8a833a (sha256 064866381d55e384...).
#include "../crypto/slh_dsa.cuh"
#include "../crypto/ed25519.cuh"
#include "../crypto/ed25519_fast.cuh"
#if TC_UNIFIED
// The unified engine's commitments (the unified contract sections 13 and 14.8): the engine
// root in the market root's place.
#include "../commitment/unified.cuh"
#else
#include "../commitment/market.cuh"
#endif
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
#if TC_WORM_VM
#if TC_MAKER_SLOTS
#error "Worm VM v2 (TC_WORM_VM) runs in core B, which has no maker slots"
#endif
// Worm VM v2 in core B (docs/worm.md, section 6): the machine and its core B embedding
// (crates/tensor-gpu/worm_vm, a copy of crates/tensor-gpu/kernels/worm_vm that tensor/scripts/worm_vm_pinned_sync.sh
// checks); the ordered effects are worm/worm_vm_auth.cuh below.
#if !TC_COLLATERAL || !TC_FORMAT_B
#error "Worm VM v2 (TC_WORM_VM) settles on the collateral rows (TC_COLLATERAL, TC_FORMAT_B)"
#endif
// The tick's working book holds the whole order pool (a tick that does not fit is refused), and the state arena every
// registered worm at its tier's largest state (80 x 16 KiB), so the registry's capacity binds first, as the reference's.
#ifndef TC_WORM_VM_BOOK
#define TC_WORM_VM_BOOK TC_MARKET_ORDERS
#endif
#ifndef TC_WORM_VM_STATE_BYTES
#define TC_WORM_VM_STATE_BYTES (80u * 16384u)
#endif
#include "../../worm_vm/coreb/coreb.cuh"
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
#if TC_WORM_VM
} // namespace tc::auth
#include "../../worm/worm_vm_auth.cuh"
#if !TC_UNIFIED_WORM_VM
// (A unified chain's kind 23 is BRIDGE_IN of AMBA into the row: bridge_chain.cuh; the stake is the row's, STAKE 15.)
#include "../../worm/worm_vm_fund.cuh"
#endif
namespace tc::auth {
#endif
#include "auth/backup.cuh"
#include "auth/apply_with.cuh"
#include "auth/commitment.cuh"
} // namespace tc::auth
