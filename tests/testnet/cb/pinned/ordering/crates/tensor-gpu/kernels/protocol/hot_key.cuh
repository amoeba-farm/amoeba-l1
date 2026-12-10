#pragma once
#include "committee.cuh"

namespace tc::consensus {
// A validator's hot key: an Ed25519 key its Falcon root grants, once, to sign
// some kinds of message in its place.
//
//
// - Derived on the device from the validator's Falcon private key with a
//   domain-separated hash (hot_derive), so no new provisioning path exists and
//   the host never holds the hot private key. The host does hold the Falcon
//   key it provisions, as before; it never computes this derivation.
// - Granted by a Falcon signature over a statement under its own domain that
//   names the genesis configuration (Committee::configuration), the
//   validator, the hot public key and what the key may sign (`purposes`, a
//   set of bits). The grants travel in the committee description and are
//   verified once on the device when it is loaded (accept_hot_grants). The
//   chain's genesis id then commits to them (bind_grants, below; spec 2.1:
//   "The genesis hash must hash the grants too").
// - What a purpose lets the key sign is enforced on both sides: hot_sign and
//   hot_verify refuse a purpose the validator was not granted, and a message
//   that does not begin with that purpose's own domain.
//
// Purposes are bits of one field, so a later purpose is a new bit and a new
// domain here, not a new grant format or grant domain. Two exist: receipts,
// and votes (proposals, phase votes, timeouts and new-view reports, statement
// v2 in certificates.cuh). A grant naming
// any other bit is refused at load. A grant without HOT_VOTES signs receipts
// and nothing else.
//
// No expiry, rotation, revocation or limit: those are open decisions
// and not built.
enum HotPurpose : uint64_t { HOT_RECEIPTS = 1, HOT_VOTES = 2 };
constexpr uint64_t HOT_PURPOSES = HOT_RECEIPTS | HOT_VOTES; // every purpose this code knows
// The domain of a tentative receipt's head (receipts.cuh, format 3).
#if TC_FORMAT_B
// Format 5 (receipts.cuh): the step head's own domain, merkle::b::EARLY_RECEIPT_DOMAIN.
#define TC_HOT_RECEIPT_DOMAIN "amoeba/tensor/early-receipt/b1"
#else
#define TC_HOT_RECEIPT_DOMAIN "amoeba/tensor/tentative/v4"
#endif
#if TC_CB_CHAIN_RECEIPT_VOTES || TC_CB_TERM_LIVE_RECEIPTS
#define TC_ROLL_RECEIPT_DOMAIN "amoeba/tensor/rolling-receipt/v1"
#endif
// The domain of a hot-key vote (certificates.cuh, encode_vote). v1 stays Falcon's.
#define TC_HOT_VOTE_DOMAIN "amoeba/tensor/vote/v2"
// Whether a message may be signed or accepted for this purpose: one known
// purpose, and the message begins with that purpose's own domain. A later
// purpose adds its bit and its domain here.
TC_FN bool hot_permits(uint64_t purpose, const uint8_t* message, size_t length) {
  const uint8_t receipts[32] = TC_HOT_RECEIPT_DOMAIN, votes[32] = TC_HOT_VOTE_DOMAIN;
  if (purpose == HOT_VOTES) return length >= 32 && equal(message, votes, 32);
#if TC_BATCH_PATH
  // The batch path (batch_intake.cuh): a batch's root is a receipt (the leader's early promise for every
  // request in it), signed under the receipts purpose with its own domain, so it never reads as a head.
  const uint8_t batch_roots[32] = "amoeba/tensor/batch-root/v1";
  if (purpose == HOT_RECEIPTS && length >= 32 && equal(message, batch_roots, 32)) return true;
#endif
#if TC_BATCH_RECEIPTS
  // S4: a node's receipt root (batch_intake.cuh receipts_queue), its own domain.
  const uint8_t node_receipts[32] = "amoeba/tensor/node-receipts/v1";
  if (purpose == HOT_RECEIPTS && length >= 32 && equal(message, node_receipts, 32)) return true;
#endif
#if TC_CORE_B
  // Core B: a result vote (core_b.cuh TC_COREB_RESULT_DOMAIN, core_b_result.cuh), its own domain.
  { const uint8_t results[32] = "amoeba/tensor/core-b/result/v1"; if (purpose == HOT_RECEIPTS && length >= 32 && equal(message, results, 32)) return true; }
  // The term pipeline's result certificate (core_b_result_certificate.cuh):
  // 204 bytes under its own domain.
  { const uint8_t certified[32] = "amoeba/tensor/result-cert/v1"; if (purpose == HOT_RECEIPTS && length == 204 && equal(message, certified, 32)) return true; }
  // The term-end statement (core_b_result_certificate.cuh tc_term_end_sign):
  // 232 bytes under its own domain; the next term's sink checks it.
  { const uint8_t ended[32] = "amoeba/tensor/term-end/v1"; if (purpose == HOT_RECEIPTS && length == 232 && equal(message, ended, 32)) return true; }
#endif
#if TC_CORE_B_AVAIL
  // Core B's availability promise (batch_intake.cuh, TC_CORE_B_AVAIL), its own domain.
  { const uint8_t avail[32] = "amoeba/tensor/batch-avail/v1"; if (purpose == HOT_RECEIPTS && length >= 32 && equal(message, avail, 32)) return true; }
#endif
#if TC_CB_CHAIN_RECEIPT_VOTES || TC_CB_TERM_LIVE_RECEIPTS
  const uint8_t rolling[] = TC_ROLL_RECEIPT_DOMAIN;
  if (purpose == HOT_RECEIPTS && length == 160 && equal(message, rolling, 32)) return true;
#endif
  // A bridge deposit observation (bridge_chain.cuh): 80 bytes under its
  // own domain, checked on the chain against the genesis hot keys.
#if TC_MARKET_TRANSFER
  { const uint8_t domain[32]="amoeba/xfer/in/v1"; if (purpose==HOT_RECEIPTS && length==200 && equal(message,domain,32)) return true; }
#endif
  { const uint8_t deposit[32] = "amoeba/bridge/deposit/v1"; if (purpose == HOT_RECEIPTS && length == 80 && equal(message, deposit, 32)) return true; }
  // An opening deposit's observation (bridge_chain.cuh deposit_key_message): 112 bytes, the key hash after the total.
  { const uint8_t opening[32] = "amoeba/bridge/deposit-key/v1"; if (purpose == HOT_RECEIPTS && length == 112 && equal(message, opening, 32)) return true; }
#if TC_WORM_VM
  // A bridged-AMBA observation (bridge_chain.cuh deposit_amba_message; worm stake, a kind-23 WORM_FUND's figure): 80 bytes
  // under its own domain, checked on the chain against the genesis hot keys as a deposit's.
  { const uint8_t amba[32] = "amoeba/bridge/deposit-amba/v1"; if (purpose == HOT_RECEIPTS && length == 80 && equal(message, amba, 32)) return true; }
  // A spot market's AMBA opening deposit (bridge_chain.cuh open_amba_message, the sink's TC_SPOT): 112 bytes, the key
  // hash after the figure, under its own domain (docs/markets.md).
  { const uint8_t open[32] = "amoeba/bridge/open-amba/v1"; if (purpose == HOT_RECEIPTS && length == 112 && equal(message, open, 32)) return true; }
#endif
  return purpose == HOT_RECEIPTS && length >= 32 && equal(message, receipts, 32);
}

struct HotKey {
  uint8_t secret[64];     // the expanded Ed25519 key: clamped scalar, nonce prefix
  uint8_t public_key[32];
};
static_assert(sizeof(HotKey) % 16 == 0, "a hot key's size must stay a multiple of 16");
struct HotGrant {
  uint8_t key[32];
  uint64_t purposes;
  uint32_t length, pad;
  uint8_t signature[crypto::falcon::SIGNATURE_MAX_BYTES];
};
// On the wire (the committee description): key, purposes, signature length,
// and the signature padded with zeros to its largest size.
constexpr uint32_t HOT_GRANT_BYTES = 32 + 8 + 4 + crypto::falcon::SIGNATURE_MAX_BYTES;
struct HotScratch {
  crypto::ed25519::ExpandedScratch expanded;
  crypto::ed25519::VerifyScratch verify;
  uint8_t statement[HOT_STATEMENT_BYTES], seed[32];
  uint32_t pad;
  crypto::ed25519::fast::PrepareScratch prepare; // for a granted key's table
};
static_assert(sizeof(HotScratch) % 16 == 0, "hot key scratch: keep a multiple of 16 (Arrival::layout)");

// The hot key of validator `identity` on chain `genesis`, from its Falcon
// private key. Deterministic: the same validator derives the same key at
// every start, and no secret but the Falcon key needs keeping.
static __device__ __noinline__ void hot_derive(const uint8_t* falcon_private, const uint8_t genesis[32],
                                               uint32_t identity, HotKey& out, HotScratch& s) {
  const uint8_t domain[32] = "amoeba/tensor/hot-key/v1";
  uint8_t id[4]; auth::write32(id, identity);
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32); sha_update(&h, id, 4);
  sha_update(&h, falcon_private, crypto::falcon::PRIVATE_BYTES); sha_final(&h, s.seed);
  crypto::ed25519::keypair(s.seed, out.secret, out.public_key, s.expanded);
  crypto::ed25519::erase(s.seed, 32); crypto::ed25519::erase(&h, sizeof(h));
}
TC_FN void hot_statement(const uint8_t genesis[32], uint32_t identity, const uint8_t key[32],
                         uint64_t purposes, uint8_t out[HOT_STATEMENT_BYTES]) {
  const uint8_t domain[32] = "amoeba/tensor/hot-grant/v1";
  copy32(out, domain); copy32(out+32, genesis); auth::write32(out+64, identity);
  copy32(out+68, key); auth::write64(out+100, purposes);
}
TC_FN void encode_grant(const HotGrant& g, uint8_t out[HOT_GRANT_BYTES]) {
  copy32(out, g.key); auth::write64(out+32, g.purposes); auth::write32(out+40, g.length);
  for (unsigned i = 0; i < crypto::falcon::SIGNATURE_MAX_BYTES; ++i) out[44+i] = i < g.length ? g.signature[i] : 0;
}
TC_FN bool decode_grant(const uint8_t in[HOT_GRANT_BYTES], HotGrant& g) {
  g = {}; copy32(g.key, in); g.purposes = auth::read64(in+32); g.length = auth::read32(in+40);
  if (g.length < 2 || g.length > crypto::falcon::SIGNATURE_MAX_BYTES) return false;
  uint8_t padding = 0;
  for (unsigned i = 0; i < crypto::falcon::SIGNATURE_MAX_BYTES; ++i) {
    if (i < g.length) g.signature[i] = in[44+i]; else padding |= in[44+i];
  }
  return padding == 0; // one encoding per grant
}
#if TC_NODISK
// A fast key that nothing on disk gives back.
// Made from `seed` (32 bytes of the host's getrandom(), never kept), the card's %globaltimer and the
// Falcon private key, under its own domain; the seed is erased by the caller. The Falcon key alone
// (on disk) does not give it, and neither does the seed alone (the host's): the key lives in card
// memory and in the ring's key slot (tmpfs) only.
static __device__ __noinline__ void hot_fresh(const uint8_t* falcon_private, const uint8_t genesis[32], uint32_t identity,
                                              const uint8_t seed[32], HotKey& out, HotScratch& s) {
  const uint8_t domain[32] = "amoeba/tensor/hot-key-fresh/v1";
  uint8_t id[4], t[8]; auth::write32(id, identity);
  uint64_t now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); auth::write64(t, now);
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32); sha_update(&h, id, 4);
  sha_update(&h, seed, 32); sha_update(&h, t, 8);
  sha_update(&h, falcon_private, crypto::falcon::PRIVATE_BYTES); sha_final(&h, s.seed);
  crypto::ed25519::keypair(s.seed, out.secret, out.public_key, s.expanded);
  crypto::ed25519::erase(s.seed, 32); crypto::ed25519::erase(&h, sizeof(h));
  crypto::ed25519::erase(&s.expanded, sizeof(s.expanded));
}
// The grant for a given hot key (hot_fresh's), signed with the Falcon root and checked.
template<uint32_t N>
static __device__ __noinline__ bool make_hot_grant_for(const Committee<N>& c, const uint8_t* falcon_private, uint32_t identity,
                                                       uint64_t purposes, const HotKey& key, HotGrant& grant, CryptoScratch& crypto,
                                                       HotScratch& s) {
  if (identity >= N) return false;
  grant = {}; copy32(grant.key, key.public_key); grant.purposes = purposes;
  hot_statement(c.configuration, identity, grant.key, purposes, s.statement);
  grant.length = crypto::falcon::sign(falcon_private, crypto::falcon::PRIVATE_BYTES, s.statement, HOT_STATEMENT_BYTES,
                                      grant.signature, sizeof(grant.signature), crypto.sign);
  return grant.length && crypto::falcon::verify(c.keys[identity], crypto::falcon::PUBLIC_BYTES, s.statement,
                                                HOT_STATEMENT_BYTES, grant.signature, grant.length, crypto.verify);
}
#endif
// The grant validator `identity` makes for its own hot key, signed with its
// Falcon root. Checked against the committee's Falcon key before it is given
// out. The hot key itself is not kept.
template<uint32_t N>
static __device__ __noinline__ bool make_hot_grant(const Committee<N>& c, const uint8_t* falcon_private, uint32_t identity,
                                                   uint64_t purposes, HotGrant& grant, CryptoScratch& crypto,
                                                   HotScratch& s) {
  if (identity >= N) return false;
  HotKey key; hot_derive(falcon_private, c.configuration, identity, key, s);
  grant = {}; copy32(grant.key, key.public_key); grant.purposes = purposes;
  crypto::ed25519::erase(&key, sizeof(key));
  hot_statement(c.configuration, identity, grant.key, purposes, s.statement);
  grant.length = crypto::falcon::sign(falcon_private, crypto::falcon::PRIVATE_BYTES, s.statement, HOT_STATEMENT_BYTES,
                                      grant.signature, sizeof(grant.signature), crypto.sign);
  return grant.length && crypto::falcon::verify(c.keys[identity], crypto::falcon::PUBLIC_BYTES, s.statement,
                                                HOT_STATEMENT_BYTES, grant.signature, grant.length, crypto.verify);
}
// One validator's grant, checked and recorded in the committee: purposes this
// code knows, a Falcon signature by that validator's root over this genesis,
// a hot key that is a canonical point of prime order (checked here once, so a
// receipt's verification need not) and no other validator's hot key.
template<uint32_t N>
static __device__ __noinline__ bool accept_hot_grant(Committee<N>& c, uint32_t identity, const HotGrant& g,
                                                     CryptoScratch& crypto, HotScratch& s) {
  if (identity >= N || !g.purposes || (g.purposes & ~HOT_PURPOSES) ||
      g.length < 2 || g.length > crypto::falcon::SIGNATURE_MAX_BYTES) return false;
  hot_statement(c.configuration, identity, g.key, g.purposes, s.statement);
  if (!crypto::falcon::verify(c.keys[identity], crypto::falcon::PUBLIC_BYTES, s.statement, HOT_STATEMENT_BYTES,
                              g.signature, g.length, crypto.verify)) return false;
  if (!crypto::ed25519::public_key_valid(g.key, s.verify)) return false;
  // The fast verifier's table for this key (it refuses exactly the keys the check above refuses).
  if (!crypto::ed25519::fast::prepare<2>(g.key, c.hot_tables[identity], s.prepare)) return false;
  for (unsigned j = 0; j < N; ++j) if (j != identity && c.hot_purposes[j] && equal(c.hot[j], g.key, 32)) return false;
  copy32(c.hot[identity], g.key); c.hot_purposes[identity] = g.purposes;
  // grant_id = SHA-256("amoeba/tensor/vote-grant-id/v1" || the signed grant
  // bytes), kept beside the key: a hot vote binds it (spec section 2.1).
  const uint8_t domain[32] = "amoeba/tensor/vote-grant-id/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, s.statement, HOT_STATEMENT_BYTES);
  sha_final(&h, c.grant_ids[identity]);
  return true;
}
template<uint32_t N> TC_FN void clear_hot_grants(Committee<N>& c) {
  for (unsigned i = 0; i < N; ++i) for (unsigned j = 0; j < 32; ++j) c.hot[i][j] = c.grant_ids[i][j] = 0;
  for (auto& p : c.hot_purposes) p = 0;
}
// Every validator's grant, in committee order, from the committee
// description's encoding: all of them or none. A grant of HOT_GRANT_BYTES
// zero bytes is absent (because
// a validator named in the set whose key holder restarted after the handover
// cannot grant a hot key for this term): it sits the term out (no hot key, so
// none of its votes, certificates or statements verify), its grant id is 32
// zero bytes in the genesis id, and the granted validators' weight must still
// reach the quorum, else the genesis is refused.
template<uint32_t N>
static __device__ __noinline__ bool accept_hot_grants(Committee<N>& c, const uint8_t* bytes, CryptoScratch& crypto,
                                                      HotScratch& s, HotGrant& grant) {
  clear_hot_grants(c);
  uint64_t granted = 0;
  for (uint32_t i = 0; i < N; ++i) {
    uint8_t any = 0;
    for (uint32_t b = 0; b < HOT_GRANT_BYTES; ++b) any |= bytes[i * HOT_GRANT_BYTES + b];
    if (!any) continue;
    if (!decode_grant(bytes + i * HOT_GRANT_BYTES, grant) || !accept_hot_grant(c, i, grant, crypto, s)) {
      clear_hot_grants(c); return false;
    }
    granted += c.weights[i];
  }
  if (granted < c.quorum) { clear_hot_grants(c); return false; }
  return true;
}
// The genesis id of a chain loaded from a committee description: the
// configuration's identity and every validator's grant, so that two networks
// that differ only in their grants (a key, or what a key may sign) have two
// genesis ids, and neither accepts the other's votes, certificates, requests,
// receipts, nodes or journals (each binds the genesis id). Byte order:
//   SHA-256( "amoeba/tensor/genesis/v2" zero-padded to 32 bytes
//          || configuration (32: configure's identity, "amoeba/tensor/genesis/v1")
//          || N as u32, little-endian
//          || grant_ids[0] || ... || grant_ids[N-1] )   (32 bytes each, committee order)
// where grant_ids[i] = SHA-256("amoeba/tensor/vote-grant-id/v1" || the
// statement validator i's root signed: "amoeba/tensor/hot-grant/v1",
// configuration, i as u32 LE, hot public key, purposes as u64 LE), the id a
// hot vote already binds (accept_hot_grant). The signature bytes are not
// hashed: a grant is what its root signed. An absent grant (accept_hot_grants)
// has the id of 32 zero bytes; the granted weight must reach the quorum,
// otherwise nothing is bound and false is returned. Computed here, on the
// device; the host only provisions the description's bytes.
template<uint32_t N>
static __device__ __noinline__ bool bind_grants(Committee<N>& c) {
  uint64_t granted = 0;
  for (uint32_t i = 0; i < N; ++i) if (c.hot_purposes[i]) granted += c.weights[i];
  if (granted < c.quorum) return false;
  const uint8_t domain[32] = "amoeba/tensor/genesis/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, c.configuration, 32);
  hash_u32(h, N);
  for (uint32_t i = 0; i < N; ++i) sha_update(&h, c.grant_ids[i], 32);
  sha_final(&h, c.genesis);
  return true;
}
#if TC_NODISK
// ---- KEY: a fresh fast key, admitted by the chain ----
// Validator `validator`'s Falcon root grants key `key` for `purposes` as its epoch `epoch` (the one after its
// decided epoch). A node carries it (Node::key_*, bound in the id; the signature in Command::key_grant).
struct alignas(16) KeyGrant {
  uint32_t validator, epoch;
  uint64_t purposes;
  uint8_t key[32];
  uint32_t length, pad;
  uint8_t signature[crypto::falcon::SIGNATURE_MAX_BYTES];
};
// "amoeba/tensor/key-grant/v1", the configuration, validator, epoch, key, purposes (112 bytes).
constexpr uint32_t KEY_STATEMENT_BYTES = 32 + 32 + 4 + 4 + 32 + 8;
TC_FN void key_statement(const uint8_t configuration[32], uint32_t validator, uint32_t epoch, const uint8_t key[32],
                         uint64_t purposes, uint8_t out[KEY_STATEMENT_BYTES]) {
  const uint8_t domain[32] = "amoeba/tensor/key-grant/v1";
  copy32(out, domain); copy32(out+32, configuration); auth::write32(out+64, validator); auth::write32(out+68, epoch);
  copy32(out+72, key); auth::write64(out+104, purposes);
}
// The grant id a vote under this key binds (as accept_hot_grant's, over the KEY statement).
TC_FN void key_grant_id(const uint8_t statement[KEY_STATEMENT_BYTES], uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/key-grant-id/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, statement, KEY_STATEMENT_BYTES); sha_final(&h, out);
}
// Whether `g` is a KEY grant its validator's root made for this committee, of a key that is a canonical point
// of prime order, no validator's key in force, and purposes this code knows. Not the epoch: that is the chain's
// (replica.cuh key_epoch_on_chain), checked where the node is admitted.
template<uint32_t N>
static __device__ __noinline__ bool key_grant_valid(const Committee<N>& c, const KeyGrant& g, CryptoScratch& crypto) {
  if (g.validator >= N || !g.epoch || !g.purposes || (g.purposes & ~HOT_PURPOSES) ||
      g.length < 2 || g.length > crypto::falcon::SIGNATURE_MAX_BYTES || g.signature[1]) return false;
  for (unsigned j = 0; j < N; ++j) if (equal(c.hot[j], g.key, 32) || equal(c.prev_hot[j], g.key, 32)) return false;
  if (!crypto::ed25519::public_key_valid(g.key, crypto.ed)) return false;
  uint8_t* m = crypto.message;
  key_statement(c.configuration, g.validator, g.epoch, g.key, g.purposes, m);
  return crypto::falcon::verify(c.keys[g.validator], crypto::falcon::PUBLIC_BYTES, m, KEY_STATEMENT_BYTES,
                                g.signature, g.length, crypto.verify);
}
// This validator's KEY grant for its fresh key (the card's; the Falcon key never leaves it).
template<uint32_t N>
static __device__ __noinline__ bool make_key_grant(const Committee<N>& c, const uint8_t* falcon_private, uint32_t validator,
                                                   uint32_t epoch, const uint8_t key[32], uint64_t purposes, KeyGrant& g,
                                                   CryptoScratch& crypto) {
  if (validator >= N || !epoch) return false;
  g = {}; g.validator = validator; g.epoch = epoch; g.purposes = purposes; copy32(g.key, key);
  key_statement(c.configuration, validator, epoch, key, purposes, crypto.message);
  g.length = crypto::falcon::sign(falcon_private, crypto::falcon::PRIVATE_BYTES, crypto.message, KEY_STATEMENT_BYTES,
                                  g.signature, sizeof(g.signature), crypto.sign);
  return g.length >= 2;
}
// The node's fields from a grant, and whether a node's fields are this grant's.
TC_FN void key_fields(Node& n, const KeyGrant& g) {
  n.key_validator = g.validator; n.key_epoch = g.epoch; n.key_purposes = g.purposes; copy32(n.key_pub, g.key);
}
TC_FN bool key_fields_match(const Node& n, const KeyGrant& g) {
  return n.key_validator == g.validator && n.key_epoch == g.epoch && n.key_purposes == g.purposes && equal(n.key_pub, g.key, 32);
}
#endif
// ---- Accessors ----------------------------------------------------------------
#if TC_NODISK
// The key in force for a statement of view `view`: the
// one admitted last when `view` is above the admitting node's view + 1, the one before up to the admitting node's
// view, none at the view between (hot_switch_gap; key_view, from the holder's decided state). One key a
// (validator, view); a certificate, all of one view, cannot mix two.
// view ~0 (the default): the key in force now.
template<uint32_t N> TC_FN bool hot_before_switch(const Committee<N>& c, uint32_t signer, uint64_t view) {
  return signer < N && c.key_epoch[signer] && view != ~0ull && view <= c.key_view[signer];
}
// The view just above the switch, view(G) + 1 (section 35): no key of the signer counts there, neither the one
// before (its signatures of that view may predate the machine loss) nor the fresh one (its holder abstains).
// A validator that has not decided G still checks that view against the key before; one that has counts
// nothing of the signer there, so no two validators count the signer under two keys in one view.
// TC_BREAK_KEY_NO_GAP (BROKEN, key_rotation_selftest.cu must catch it): the fresh key counts from view(G) + 1.
template<uint32_t N> TC_FN bool hot_switch_gap(const Committee<N>& c, uint32_t signer, uint64_t view) {
#if defined(TC_BREAK_KEY_NO_GAP)
  return false;
#else
  return signer < N && c.key_epoch[signer] && view != ~0ull && view == c.key_view[signer] + 1;
#endif
}
template<uint32_t N> TC_FN const uint8_t* hot_key_at(const Committee<N>& c, uint32_t signer, uint64_t view) {
  return hot_before_switch(c, signer, view) ? c.prev_hot[signer] : c.hot[signer];
}
template<uint32_t N> TC_FN const uint8_t* grant_id_at(const Committee<N>& c, uint32_t signer, uint64_t view) {
  return hot_before_switch(c, signer, view) ? c.prev_grant_ids[signer] : c.grant_ids[signer];
}
template<uint32_t N> TC_FN uint64_t hot_purposes_at(const Committee<N>& c, uint32_t signer, uint64_t view) {
  if (signer >= N || hot_switch_gap(c, signer, view)) return 0;  // no purpose: hot_granted refuses every check and signing
  return hot_before_switch(c, signer, view) ? c.prev_purposes[signer] : c.hot_purposes[signer];
}
// Whether `key` is the signer's key in force at `view` (actor.cuh key_in_force: the holder signs nothing else).
template<uint32_t N> TC_FN bool hot_key_in_force(const Committee<N>& c, uint32_t signer, const uint8_t key[32], uint64_t view) {
  return signer < N && !hot_switch_gap(c, signer, view) && equal(key, hot_key_at(c, signer, view), 32);
}
// Whether the key in force at `view` is the genesis key, whose fast table is hot_tables[signer].
template<uint32_t N> TC_FN bool hot_table_at(const Committee<N>& c, uint32_t signer, uint64_t view) {
  if (signer >= N) return false;
  if (!c.key_epoch[signer]) return true;                      // never rotated: the genesis key
  return hot_before_switch(c, signer, view) && c.key_epoch[signer] == 1;  // the one before the first rotation
}
// Fast-verifier tables of the keys admitted after the genesis (the genesis keys' are Committee::hot_tables, built
// when their grants were accepted). Built on the card between leases (tc_runtime_nodisk_tables, off every turn)
// when a key comes into force: slot epoch % ND_TABLE_SLOTS of its signer, so the key in force, the one before
// it and a peer's one ahead have a table each. Found by the key bytes (a table's key is written last, when
// it is whole); a key with no table yet is checked by the scalar verifier, as before, never refused for it.
constexpr unsigned ND_TABLE_SIGNERS = 8, ND_TABLE_SLOTS = 3;
__device__ crypto::ed25519::fast::KeyTable<2> tc_nd_tables[ND_TABLE_SIGNERS][ND_TABLE_SLOTS];
// 0 tables built, 1 checks by a built table, 2 checks by the scalar verifier (a rotated key with no table yet).
__device__ unsigned long long tc_nd_table_counts[4];
template<uint32_t N>
TC_FN const crypto::ed25519::fast::KeyTable<2>* hot_table_for(const Committee<N>& c, uint32_t signer, uint64_t view) {
  if (signer >= N) return nullptr;
  if (hot_table_at(c, signer, view)) return &c.hot_tables[signer];
  const uint8_t* key = hot_key_at(c, signer, view);
  if (signer < ND_TABLE_SIGNERS)
    for (unsigned s = 0; s < ND_TABLE_SLOTS; ++s)
      if (equal(tc_nd_tables[signer][s].key, key, 32)) {
        if (!(threadIdx.x & 31)) atomicAdd(&tc_nd_table_counts[1], 1ull);  // once a warp
        return &tc_nd_tables[signer][s];
      }
  if (!(threadIdx.x & 31)) atomicAdd(&tc_nd_table_counts[2], 1ull);
  return nullptr;
}
// Every key `c` holds in force after the genesis (the current one and the one before, each at its epoch's slot)
// gets its table when its slot holds another key. Returns the tables built. Nothing to build: a few compares.
template<uint32_t N>
static __device__ __noinline__ uint32_t nd_build_tables(const Committee<N>& c, crypto::ed25519::fast::PrepareScratch& w) {
  uint32_t built = 0;
  for (unsigned i = 0; i < N && i < ND_TABLE_SIGNERS; ++i) {
    if (!c.key_epoch[i]) continue;
    for (unsigned k = 0; k < 2; ++k) {
      const uint64_t epoch = c.key_epoch[i] - k; if (!epoch) continue;  // epoch 0: the genesis key, Committee::hot_tables
      const uint8_t* key = k ? c.prev_hot[i] : c.hot[i];
      auto& t = tc_nd_tables[i][epoch % ND_TABLE_SLOTS];
      if (equal(t.key, key, 32)) continue;
      // The key was found canonical and of prime order when its KEY grant was admitted; prepare checks it again.
      if (crypto::ed25519::fast::prepare<2>(key, t, w)) { ++tc_nd_table_counts[0]; ++built; }
    }
  }
  return built;
}
template<uint32_t N>
TC_FN bool hot_granted(const Committee<N>& c, uint32_t signer, uint64_t purpose, uint64_t view = ~0ull) {
  return signer < N && (hot_purposes_at(c, signer, view) & purpose) == purpose && purpose;
}
#else
template<uint32_t N>
TC_FN bool hot_granted(const Committee<N>& c, uint32_t signer, uint64_t purpose) {
  return signer < N && (c.hot_purposes[signer] & purpose) == purpose && purpose;
}
#endif
template<uint32_t N>
TC_FN const uint8_t* hot_public(const Committee<N>& c, uint32_t signer) {
  return signer < N && c.hot_purposes[signer] ? c.hot[signer] : nullptr;
}
// A validator's own hot key, derived again from its Falcon key at start, and
// accepted only if it is the key the committee holds for it.
template<uint32_t N>
static __device__ __noinline__ bool hot_private(const Committee<N>& c, const uint8_t* falcon_private, uint32_t identity,
                                                HotKey& out, HotScratch& s) {
  if (!hot_public(c, identity)) return false;
  hot_derive(falcon_private, c.configuration, identity, out, s);
  if (equal(out.public_key, c.hot[identity], 32)) return true;
  crypto::ed25519::erase(&out, sizeof(out)); return false;
}
// Sign `message` with this validator's hot key for `purpose`. Refused unless
// the purpose was granted to this key and the message is that purpose's.
template<uint32_t N>
#if TC_NODISK
static __device__ __noinline__ bool hot_sign(const Committee<N>& c, uint32_t signer, const HotKey& key, uint64_t purpose,
                                             const uint8_t* message, size_t length, uint8_t signature[64], HotScratch& s,
                                             uint64_t view = ~0ull) {
  if (!hot_granted(c, signer, purpose, view) || !equal(key.public_key, hot_key_at(c, signer, view), 32) ||
#else
static __device__ __noinline__ bool hot_sign(const Committee<N>& c, uint32_t signer, const HotKey& key, uint64_t purpose,
                                             const uint8_t* message, size_t length, uint8_t signature[64], HotScratch& s) {
  if (!hot_granted(c, signer, purpose) || !equal(key.public_key, c.hot[signer], 32) ||
#endif
      !hot_permits(purpose, message, length)) return false;
  crypto::ed25519::sign_expanded(key.secret, key.public_key, message, length, signature, s.expanded);
  return true;
}
template<uint32_t N>
static __device__ __noinline__ bool hot_verify(const Committee<N>& c, uint32_t signer, uint64_t purpose,
#if TC_NODISK
                                               const uint8_t* message, size_t length, const uint8_t signature[64],
                                               HotScratch& s, uint64_t view = ~0ull) {
  if (!hot_granted(c, signer, purpose, view) || !hot_permits(purpose, message, length)) return false;
  // The key was found canonical and of prime order when its grant (or KEY grant) was accepted.
  return crypto::ed25519::verify_valid_key(hot_key_at(c, signer, view), 32, message, length, signature, 64, s.verify);
#else
                                               const uint8_t* message, size_t length, const uint8_t signature[64],
                                               HotScratch& s) {
  if (!hot_granted(c, signer, purpose) || !hot_permits(purpose, message, length)) return false;
  // The key was found canonical and of prime order when its grant was accepted.
  return crypto::ed25519::verify_valid_key(c.hot[signer], 32, message, length, signature, 64, s.verify);
#endif
}
} // namespace tc::consensus
