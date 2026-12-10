#pragma once
// The ordering module's half of the bridge board (tests/core_b_bridge_board.cuh).
// Included at the end of core_b_term_stream_fixture.cuh. This module holds the validator's keys:
//
// - its term hot key (keys[who], derived on the card at identity): signs a deposit observation the sink checked,
//   under the receipts purpose (hot_key.cuh hot_permits admits "amoeba/bridge/deposit/v1", 80 bytes); the chain
//   checks it against the genesis hot keys (bridge_chain.cuh); with the worm VM also an AMBA observation
//   ("amoeba/bridge/deposit-amba/v1", 80 bytes, purpose HOT_DEPOSIT_AMBA: a kind-23 WORM_FUND's figure, or on a spot
//   market its base side's deposit) and a spot market's AMBA opening deposit ("amoeba/bridge/open-amba/v1", 112 bytes);
// - its bridge key: an Ed25519 key derived here, the same in every term and every market chain (Solana's attester
//   set names it once); the host never computes it. From the validator's key holder's bridge secret (production,
//   pinned/bundle/driver/validator_keys.py: 32 bytes of getrandom() that live as long as the holder, not the
//   Falcon identity),
//       seed = SHA-256("amoeba/bridge/attester-key/v2" zero-padded to 32 || the bridge secret (32 bytes)),
//   or, for the TEST recipe validators, from the Falcon private key alone,
//       seed = SHA-256("amoeba/bridge/attester-key/v1" zero-padded to 32 || the Falcon private key (1281 bytes)).
//   It signs only a release message the sink checked ("amoeba/bridge/release/v1", 176 bytes) and the sink's
//   withdraw facts ("amoeba/bridge/withdraw-fact/v1", 128 bytes); a release from a fact needs the fact signed by
//   this same key.
//
// tc_term_bridge_turn (one thread, on the order stream after the pump, as the result turn) signs every CHECKED
// job of the board whose verdict the sink left in device memory (core_b_bridge_board.cuh Verdicts): the message
// signed is the verdict's, never the mapped board's; a CHECKED job with no verdict is refused (NOT_CHECKED).
#if TC_CB_TERM_FUNDED_STREAM
#include "../../../../tests/core_b_bridge_board.cuh"
namespace bridge_sign {
namespace bb = tc::bridge_board;
__device__ bb::Board* board;
__device__ bb::Verdicts* verdicts;   // the sink module's (device memory)
__device__ uint8_t verdict_message[bb::MESSAGE_BYTES];   // the verdict being signed, copied out
#if TC_MARKET_TRANSFER
__device__ const bb::Registry* registry;
__device__ uint8_t verdict_fact[bb::MAX_SIGNED_FACT_BYTES];
__device__ uint32_t verdict_fact_length;
#else
__device__ uint8_t verdict_fact[bb::FACT_BYTES + 64];
#endif    // its withdraw fact and signature (a release from a fact)
__device__ uint32_t verdict_has_fact;
__device__ HotKey bridge_key;
__device__ uint32_t attached, have_bridge_key;
__device__ crypto::ed25519::ExpandedScratch expanded;
__device__ crypto::ed25519::VerifyScratch verify_scratch;
__device__ unsigned long long counts[5];   // deposit signatures, release signatures, refused, fact signatures, turns

__device__ inline bool same(const uint8_t* a, const uint8_t* b, uint32_t n) {
  uint8_t d = 0; for (uint32_t i = 0; i < n; ++i) d |= a[i] ^ b[i]; return d == 0;
}
__device__ inline uint32_t rd32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
// Whether a checked message (the verdict's) is one this purpose may sign: its domain, its length, this chain and
// market. A deposit observation names the chain id (the request's genesis field, decision 1: term 1's genesis id),
// which the sink writes (bridge_chain deposit_message); from term 2 on it is not this term's genesis id.
__device__ inline bool permitted(uint32_t purpose, const uint8_t* m, uint32_t length) {
#if TC_MARKET_TRANSFER
  if (purpose==bb::BRIDGE_TRANSFER_FACT || purpose==bb::HOT_TRANSFER_IN) {
    bool inbound=purpose==bb::HOT_TRANSFER_IN;
    const uint8_t* f=inbound ? verdict_fact : m;
    const uint8_t domain[32]="amoeba/xfer/fact/v1";
    if (!have_bridge_key || length!=(inbound?200:bb::TRANSFER_FACT_BYTES) ||
        verdict_fact_length!=(inbound?bb::MAX_SIGNED_FACT_BYTES:0) ||
        !same(f,domain,32) || !auth::read64(f+112) || !auth::read64(f+120)) return false;
    const auto sm=rd32(f+96), dm=rd32(f+100);
    if (sm==dm || same(f+32,f+64,32) || (inbound?dm:sm)!=MARKET ||
        !same(f+(inbound?64:32),auth::signing_chain(members.genesis),32)) return false;
    bool src=false,dest=false;
    for (unsigned i=0;i<registry->count;++i) {
      const auto* p=registry->peers[i];
      src |= rd32(p)==sm && same(p+8,f+32,32) && rd32(f+104)<rd32(p+4);
      dest |= rd32(p)==dm && same(p+8,f+64,32) && rd32(f+108)<rd32(p+4);
    }
    if (!src || !dest || !inbound) return src && dest;
    if (!hot_granted(members,stream_fixture::live.who,HOT_RECEIPTS) || !hot_permits(HOT_RECEIPTS,m,length) ||
        !same(keys[stream_fixture::live.who].public_key,members.hot[stream_fixture::live.who],32) ||
        !crypto::ed25519::verify_valid_key(bridge_key.public_key,32,f,bb::TRANSFER_FACT_BYTES,f+bb::TRANSFER_FACT_BYTES,64,
                                           verify_scratch)) return false;
    const uint8_t observation[32]="amoeba/xfer/in/v1";
    uint8_t derived[200]={};
    __builtin_memcpy(derived,observation,32); __builtin_memcpy(derived+32,f+64,32);
    __builtin_memcpy(derived+64,f+32,32); __builtin_memcpy(derived+96,members.genesis,32);
    auth::write32(derived+128,dm); auth::write32(derived+132,sm); auth::write32(derived+136,rd32(f+108));
    __builtin_memcpy(derived+144,f+112,16);
    Sha256 h; sha_init(&h); sha_update(&h,f,bb::TRANSFER_FACT_BYTES); sha_final(&h,derived+160);
    __builtin_memcpy(derived+192,f+176,8);   // the open tag (the shared-USDC spec, section 10)
    return same(derived,m,200);
  }
#endif
  if (purpose == bb::HOT_DEPOSIT) {
    // A deposit observation (80 bytes), or an opening deposit's (112: the key hash after the total; bridge_chain.cuh).
    const uint8_t domain[32] = "amoeba/bridge/deposit/v1", opening[32] = "amoeba/bridge/deposit-key/v1";
    return ((length == 80 && same(m, domain, 32)) || (length == 112 && same(m, opening, 32))) &&
           same(m + 32, auth::signing_chain(members.genesis), 32) && rd32(m + 64) == MARKET;
  }
#if TC_WORM_VM
  if (purpose == bb::HOT_DEPOSIT_AMBA) {
    // A bridged-AMBA observation (80 bytes, bridge_chain.cuh deposit_amba_message: worm stake,
    // docs/worm.md), the hot key's third domain (hot_key.cuh hot_permits); or a spot market's
    // AMBA opening deposit (112 bytes, open_amba_message: the key hash after the figure; amba-spot design 11.2).
    const uint8_t domain[32] = "amoeba/bridge/deposit-amba/v1", opening[32] = "amoeba/bridge/open-amba/v1";
    return ((length == 80 && same(m, domain, 32)) || (length == 112 && same(m, opening, 32))) &&
           hot_permits(HOT_RECEIPTS, m, length) && same(m + 32, auth::signing_chain(members.genesis), 32) &&
           rd32(m + 64) == MARKET;
  }
#endif
  if (purpose == bb::BRIDGE_FACT) {
    const uint8_t domain[32] = "amoeba/bridge/withdraw-fact/v1";
    return length == bb::FACT_BYTES && same(m, domain, 32) && same(m + 32, auth::signing_chain(members.genesis), 32) &&
           rd32(m + 64) == MARKET;
  }
  if (purpose == bb::BRIDGE_RELEASE) {
    const uint8_t domain[] = "amoeba/bridge/release/v1";
    if (length != 176 || !same(m, domain, sizeof(domain) - 1)) return false;
    // A release from a withdraw fact (tests/core_b_bridge_sink.cuh): the fact the sink checked it against, copied
    // into the verdict off the board, must be this validator's own, signed by its bridge key. Without one the sink
    // checked the release against the receipt ring.
#if TC_MARKET_TRANSFER
    if (verdict_fact_length && verdict_fact_length!=bb::FACT_BYTES+64) return false;
#endif
    if (!verdict_has_fact) return true;
    return crypto::ed25519::verify_valid_key(bridge_key.public_key, 32, verdict_fact, bb::FACT_BYTES,
                                             verdict_fact + bb::FACT_BYTES, 64, verify_scratch);
  }
  return false;
}
// The sink's verdict for slot `s`, copied out whole (seqlock): 1 taken (purpose and length set, `verdict_message` holds
// it), 0 none (refuse), -1 the sink is writing it (try again next turn).
__device__ inline int take_verdict(uint32_t s, uint32_t& purpose, uint32_t& length) {
  const auto& v = verdicts->slots[s];
  const volatile uint32_t* sequence = &v.sequence;
  const uint32_t before = *sequence;
  if (before & 1) return -1;
  __threadfence();
  if (!*reinterpret_cast<const volatile uint32_t*>(&v.armed)) return 0;
  purpose = *reinterpret_cast<const volatile uint32_t*>(&v.purpose);
  length = *reinterpret_cast<const volatile uint32_t*>(&v.message_length);
  if (length > bb::MESSAGE_BYTES) return 0;
  for (uint32_t i = 0; i < length; ++i) verdict_message[i] = reinterpret_cast<const volatile uint8_t*>(v.message)[i];
#if TC_MARKET_TRANSFER
  verdict_fact_length=*reinterpret_cast<const volatile uint32_t*>(&v.fact_length);
  // A release's signed withdraw fact (FACT_BYTES + 64), or an inbound observation's signed transfer fact.
  if (verdict_fact_length!=0 && verdict_fact_length!=bb::FACT_BYTES+64 && verdict_fact_length!=bb::MAX_SIGNED_FACT_BYTES)
    return 0;
  verdict_has_fact=verdict_fact_length!=0;
  for (unsigned i=0;i<verdict_fact_length;++i) verdict_fact[i]=reinterpret_cast<const volatile uint8_t*>(v.signed_fact)[i];
#else
  verdict_has_fact = *reinterpret_cast<const volatile uint32_t*>(&v.has_fact);
  for (uint32_t i = 0; i < bb::FACT_BYTES + 64; ++i) verdict_fact[i] = reinterpret_cast<const volatile uint8_t*>(v.fact)[i];
#endif
  __threadfence();
  return *sequence == before ? 1 : -1;
}
} // namespace bridge_sign

// The board this validator's sink and host share, the sink's verdicts (its device address, from
// tc_live_sink_bridge_config), and the secret its bridge key derives from (erased by the host after): `key_bytes`
// 32, the key holder's bridge secret (v2); 1281, a TEST recipe validator's Falcon private key (v1). Once. out
// (bytes): [status u32 (0 attached), the bridge public key (32), the term hot public key (32)].
#if TC_MARKET_TRANSFER
extern "C" __global__ void tc_term_transfer_profile(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=tc::bridge_board::VERSION; out[1]=sizeof(tc::bridge_board::Board); out[2]=sizeof(tc::bridge_board::Verdict); out[3]=MAX_TRANSFER_MARKETS;
}
#endif
extern "C" __global__ void tc_term_bridge_attach(tc::bridge_board::Board* target, const uint8_t* key, uint32_t key_bytes,
                                                 tc::bridge_board::Verdicts* sink_verdicts, uint8_t* out
#if TC_MARKET_TRANSFER
                                                 ,const tc::bridge_board::Registry* group,uint64_t board_bytes
#endif
                                                 ) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace bridge_sign;
  using stream_fixture::live;
  auth::write32(out, 1);
  if (!target || !sink_verdicts || live.who >= N || attached) return;
#if TC_MARKET_TRANSFER
  if (!group || !group->count || group->count>MAX_TRANSFER_MARKETS || target->version!=bb::VERSION ||
      target->slots!=bb::SLOTS || board_bytes!=sizeof(bb::Board) || live.who>=4 || !key) return;
#endif
  verdicts = sink_verdicts;
  if (key) {
    const bool v2 = key_bytes == 32;
    if (!v2 && key_bytes != crypto::falcon::PRIVATE_BYTES) return;
    const uint8_t recipe[32] = "amoeba/bridge/attester-key/v1", holder[32] = "amoeba/bridge/attester-key/v2";
    uint8_t seed[32];
    Sha256 h; sha_init(&h); sha_update(&h, v2 ? holder : recipe, 32);
    sha_update(&h, key, key_bytes); sha_final(&h, seed);
    crypto::ed25519::keypair(seed, bridge_key.secret, bridge_key.public_key, expanded);
    crypto::ed25519::erase(seed, 32); crypto::ed25519::erase(&h, sizeof(h));
    crypto::ed25519::erase(&expanded, sizeof(expanded));
#if TC_MARKET_TRANSFER
    if (!same(group->keys[live.who],bridge_key.public_key,32)) return;
    registry=group;
#endif
    have_bridge_key = 1;
  }
  board = target; attached = 1;
  for (uint32_t i = 0; i < 32; ++i) { out[4 + i] = have_bridge_key ? bridge_key.public_key[i] : 0; out[36 + i] = keys[live.who].public_key[i]; }
  auth::write32(out, 0);
}
extern "C" __global__ void tc_term_bridge_turn() {
  if (blockIdx.x || threadIdx.x) return;
  using namespace bridge_sign;
  using stream_fixture::live;
  if (!attached || !board || live.who >= N) return;
  ++counts[4];
  for (uint32_t s = 0; s < bb::SLOTS; ++s) {
    auto& j = board->jobs[s];
    if (bb::load_state(j) != bb::CHECKED) continue;
    __threadfence_system();
    uint32_t purpose = 0, length = 0;
    const int taken = take_verdict(s, purpose, length);
    if (taken < 0) continue;                      // the sink is writing this slot's verdict: next turn
    if (!taken) {
      j.status = bb::NOT_CHECKED; ++counts[2];
      bb::publish_state(j, bb::REFUSED); continue;
    }
    const HotKey* key = purpose == bb::HOT_DEPOSIT ? &keys[live.who] : (purpose == bb::BRIDGE_RELEASE || purpose == bb::BRIDGE_FACT) && have_bridge_key ? &bridge_key
                      : nullptr;
#if TC_MARKET_TRANSFER
    if (purpose==bb::HOT_TRANSFER_IN) key=&keys[live.who];
    if (purpose==bb::BRIDGE_TRANSFER_FACT && have_bridge_key) key=&bridge_key;
#endif
#if TC_WORM_VM
    if (purpose == bb::HOT_DEPOSIT_AMBA) key = &keys[live.who];   // an AMBA observation: the hot key, as a deposit's
#endif
    if (!key || !permitted(purpose, verdict_message, length)) {
      *reinterpret_cast<volatile uint32_t*>(&verdicts->slots[s].armed)=0;
      j.status = key ? bb::BAD_MESSAGE : bb::NO_KEY; ++counts[2];
      bb::publish_state(j, bb::REFUSED); continue;
    }
    crypto::ed25519::sign_expanded(key->secret, key->public_key, verdict_message, length, j.signature, expanded);
    // The verdict is spent; the board gets the host's copy of exactly what was signed.
    *reinterpret_cast<volatile uint32_t*>(&verdicts->slots[s].armed) = 0;
    for (uint32_t i = 0; i < bb::MESSAGE_BYTES; ++i) j.message[i] = i < length ? verdict_message[i] : 0;
    j.message_length = length; j.purpose = purpose;
    for (uint32_t i = 0; i < 32; ++i) j.signer_key[i] = key->public_key[i];
    j.signer = live.who; j.status = bb::OK;
#if TC_WORM_VM
    ++counts[purpose == bb::HOT_DEPOSIT || purpose == bb::HOT_DEPOSIT_AMBA ? 0 : purpose == bb::BRIDGE_RELEASE ? 1 : 3];
#else
    ++counts[purpose == bb::HOT_DEPOSIT ? 0 : purpose == bb::BRIDGE_RELEASE ? 1 : 3];
#endif
    bb::publish_state(j, bb::SIGNED);
  }
  ++board->sign_turns;
}
extern "C" __global__ void tc_term_bridge_sign_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace bridge_sign;
  out[0] = attached; out[1] = have_bridge_key;
  for (uint32_t i = 0; i < 5; ++i) out[2 + i] = counts[i];
}
#endif
