#pragma once
// WORM_FUND (kind 23): bridged AMBA into an owner's worm-stake funds (docs/worm.md).
// The validators' quorum orders it as kind 12 orders a USDC deposit (protocol/bridge_chain.cuh): each signer's figure is
// its observation of the owner's AMBA ledger (deposited - staked: carryover AMBA a Claim marked staked counts in the
// credit pool, never here), signed under "amoeba/bridge/deposit-amba/v1". The request is kind 12's form under kind 23:
// the header (nonce 0, session 0, body length 64), the body `total u64` then 56 zero bytes, then the u16 length and
// 3..8 entries {signer u8, observed u64, signature 64}; its id covers header and body. Applied: one position, the bank's
// coreb fund (total - received to funds[account].available, received = total), the v2 leaf binding the manifest head
// after it (worm_vm_positioned_at), the receipt (root 2, nonce total: no retry matches it).
namespace tc::auth {
#if TC_COLLATERAL && TC_FORMAT_B
// Its admission, on a state, no change: MALFORMED (form), WRONG_GENESIS, WRONG_MARKET, UNKNOWN_ACCOUNT (out of range,
// or a slot with no key: the bridge credits a keyed owner, there is no opening form), CORRUPT_STATE, BAD_SIGNATURE (fewer
// than QUORUM granted hot signers whose AMBA figures, at or above the request's total, verify), ALREADY_EXECUTED (the
// total is not above what the bridge credited the owner). Each holds on every state up to the owner's next applied fund,
// as kind 12's do (the parallel admission takes a refused one inside a run: parallel/admit/stage_a.cuh).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission fund_refusal(const State<R,S,H>& s, const Genesis<R>& genesis,
                                                      const uint8_t* bytes, uint32_t length, Scratch& scratch) {
  namespace bc = tc::bridge_chain;
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  constexpr uint32_t SIGNED = HEADER_BYTES + 64;
  if (length < SIGNED + 2 || !bc::same(bytes, domain, 32) || bc::rd32(bytes + 64) != bc::FUND_KIND ||
      bc::rd32(bytes + 76) || bc::rd64(bytes + 80) || bc::rd64(bytes + 88) || bc::rd32(bytes + 96) != 64 ||
      bc::rd32(bytes + 100)) return MALFORMED;
  const uint8_t* body = bytes + HEADER_BYTES;
  for (uint32_t i = 8; i < 64; ++i) if (body[i]) return MALFORMED;
  const uint32_t signature_length = uint32_t(bytes[SIGNED]) | uint32_t(bytes[SIGNED + 1]) << 8;
  const uint32_t entries = signature_length / bc::ENTRY_BYTES;
  if (length != SIGNED + 2 + signature_length || signature_length % bc::ENTRY_BYTES || entries < bc::QUORUM ||
      entries > bc::hot_count) return MALFORMED;
  if (!equal(bytes + 32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;  // the chain id (decision 1)
  const uint32_t market = bc::rd32(bytes + 68), account = bc::rd32(bytes + 72);
  if (market != s.market.market) return WRONG_MARKET;
  if (account >= R || !root_keyed(s, account)) return UNKNOWN_ACCOUNT;
  if (!consistent(s)) return CORRUPT_STATE;
  const uint64_t total = bc::rd64(body);
  // Every entry: a granted signer (strictly increasing, so each counts once), its figure at or above the request's,
  // its signature over its own figure.
  uint8_t message[bc::MESSAGE_BYTES];
  int last = -1;
  for (uint32_t e = 0; e < entries; ++e) {
    const uint8_t* entry = bytes + SIGNED + 2 + e * bc::ENTRY_BYTES;
    const uint32_t signer = entry[0];
    const uint64_t observed = bc::rd64(entry + 1);
    if (int(signer) <= last || signer >= bc::hot_count || !(bc::hot_purposes[signer] & 1u /* HOT_RECEIPTS */) ||
        observed < total) return BAD_SIGNATURE;
    last = int(signer);
    bc::deposit_amba_message(message, bytes + 32, market, account, observed);
    // The hot keys were found canonical and of prime order when their grants were accepted.
    if (!crypto::ed25519::verify_valid_key(bc::hot[signer], 32, message, bc::MESSAGE_BYTES, entry + 9, 64, scratch.ed))
      return BAD_SIGNATURE;
  }
  if (total <= tc_worm::coreb::amba_received(s.worm_vm, account)) return ALREADY_EXECUTED;
  return APPLIED;
}
// Applied after fund_refusal: the bank's rules (a bank this market never opened: wrong-market; no room for a new owner:
// registry-full; available past u64: stake-overflow) refuse it as WORM_REFUSED (no position, nothing changed), else the
// credit, one position and the v2 event.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_fund(State<R,S,H>& s, const Genesis<R>& genesis,
                                                            const uint8_t* bytes, uint32_t length, Result& result,
                                                            Scratch& scratch) {
  namespace bc = tc::bridge_chain;
  result = {};
  const Admission refused = fund_refusal(s, genesis, bytes, length, scratch);
  if (refused != APPLIED) return refused;
#if TC_MAKER_SLOTS
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  const uint32_t account = bc::rd32(bytes + 72);
  const uint64_t total = bc::rd64(bytes + HEADER_BYTES);
  if (s.worm_vm.market != s.market.market) {   // a bank this market never opened
    result.control = uint32_t(tc_worm::coreb::CLASS_REFUSED) << 8 | tc_worm::coreb::R_WRONG_MARKET;
    return WORM_REFUSED;
  }
  uint64_t credited = 0;
  const tc_worm::coreb::Outcome o = tc_worm::coreb::fund(s.worm_vm, account, total, &credited);
  if (o.cls == 3) return CORRUPT_STATE;
  if (o.cls != 0) { result.control = uint32_t(o.cls) << 8 | o.code; return WORM_REFUSED; }
  uint8_t id[32];
  worm_vm_request_id(bytes, HEADER_BYTES + 64, id);
  ++s.market.executed;
  const WormVmRequest q{bc::FUND_KIND, account, 0, total};
  return worm_vm_positioned_at(s, genesis, q, id, 2u, result, 0u, s.market.executed, WORM_VM_UNTIMED, nullptr);
}
#endif
}  // namespace tc::auth
