#pragma once
#include "committee.cuh"
#include "hot_key.cuh"
#include "../runtime/round_trace.cuh"

namespace tc::consensus {
// Votes: proposals, prepare/pre-commit/commit votes, timeouts and new-view
// reports. What was
// built: docs/consensus.md.
//
// Two schemes, chosen by the verifier's committee and the chain it holds,
// never by the message (node_scheme, committee.cuh; spec 2.12):
// - the hot keys (a node with no sunset node at or below it on its chain):
//   each validator's hot key (hot_key.cuh), under its grant's HOT_VOTES
//   purpose, over statement v2: the vote/v2 domain, the shared fields and the
//   signer's grant_id (180 bytes).
// - the Falcon roots (the sunset's node and its descendants; everything
//   after a halt or in a Falcon-only regime): statement v1, the vote/v1
//   domain, the shared fields and the regime (156 bytes).
// A signature of the other scheme is refused, whatever its length.

// What signs a validator's votes: its Falcon private key and its hot key. The
// committee's scheme picks one. Neither leaves the device.
struct VoteKey { const uint8_t* falcon; const HotKey* hot; };

// One function for each kind of signature check, so that a faster verifier
// replaces each in one place.
// Hot-key votes use the fixed-sequence verifier on the key's table, built when
// its grant was accepted (the same decision as
// verify_valid_key on every input tried there). One thread a check here.
static __device__ __noinline__ bool hot_vote_signature_valid(const uint8_t key[32], const crypto::ed25519::fast::KeyTable<2>& table,
                                                            const uint8_t* message, uint32_t length,
                                                            const uint8_t signature[64], CryptoScratch& s) {
  return crypto::ed25519::fast::verify_prepared<2>(key, 32, table, message, length, signature, 64, s.ed);
}
static __device__ __noinline__ bool falcon_vote_signature_valid(const uint8_t key[897], const uint8_t* message, uint32_t length,
                                                               const uint8_t* signature, uint32_t signature_length,
                                                               CryptoScratch& s) {
  return crypto::falcon::verify(key, 897, message, length, signature, signature_length, s.verify);
}
// v2: a hot-key vote (180 bytes).
#if TC_NODISK
__device__ unsigned long long tc_nd_vote_refused[8];
#endif
template<uint32_t N>
TC_FN void encode_vote(uint8_t* out, const Committee<N>& c, const Statement& s, uint32_t signer) {
  const uint8_t domain[32] = TC_HOT_VOTE_DOMAIN;
#if TC_NODISK
  encode_statement_fields(out, domain, c.genesis, s, signer); copy32(out+148, grant_id_at(c, signer, s.view));  // section 18
#else
  encode_statement_fields(out, domain, c.genesis, s, signer); copy32(out+148, c.grant_ids[signer]);
#endif
}
// A hot-key signature over `message` as validator `signer`'s vote: its grant
// names votes, the message is a vote's, and the signature verifies.
template<uint32_t N>
static __device__ __noinline__ bool hot_vote_valid(const Committee<N>& c, uint32_t signer, const uint8_t* message,
                                                  uint32_t length, const uint8_t signature[64], CryptoScratch& s) {
#if TC_NODISK
  // The key in force at the vote's view (section 18; the view is the statement's, bytes 72..79 of
  // encode_statement_fields' message): the genesis key by its fast table, a key admitted later by the scalar verifier.
  const uint64_t view = length >= 80 ? auth::read64(message + 72) : ~0ull;
  if (!hot_granted(c, signer, HOT_VOTES, view)) return false; // the grant names votes
  if (!hot_permits(HOT_VOTES, message, length)) return false; // the message is a vote's
  const auto* table = hot_table_for(c, signer, view);
  const bool ok = table ? hot_vote_signature_valid(hot_key_at(c, signer, view), *table, message, length, signature, s)
                        : crypto::ed25519::verify_valid_key(hot_key_at(c, signer, view), 32, message, length, signature, 64, s.ed);
  // Count (section 18.5): fast-key votes whose signature did not verify under the key in force here, by signer;
  // in a rejoin, the new key's votes seen by a validator that has not decided its admission yet.
  if (!ok) atomicAdd(&tc_nd_vote_refused[signer & 7], 1ull);
  return ok;
#else
  if (!hot_granted(c, signer, HOT_VOTES)) return false; // the grant names votes
  if (!hot_permits(HOT_VOTES, message, length)) return false; // the message is a vote's
  return hot_vote_signature_valid(c.hot[signer], c.hot_tables[signer], message, length, signature, s);
#endif
}
template<uint32_t N>
static __device__ __noinline__ bool hot_vote_sign(const Committee<N>& c, uint32_t signer, const HotKey& key,
                                                 const uint8_t* message, uint32_t length, uint8_t signature[64],
                                                 CryptoScratch& s) {
#if TC_NODISK
  // Only with the key in force at the vote's view (section 18): a validator whose new key is not yet in force
  // (its KEY not yet decided, or a view not above the admitting node's) signs nothing.
  const uint64_t view = length >= 80 ? auth::read64(message + 72) : ~0ull;
  if (!hot_granted(c, signer, HOT_VOTES, view) || !equal(key.public_key, hot_key_at(c, signer, view), 32) ||
      !hot_permits(HOT_VOTES, message, length)) return false;
#else
  if (!hot_granted(c, signer, HOT_VOTES) || !equal(key.public_key, c.hot[signer], 32) ||
      !hot_permits(HOT_VOTES, message, length)) return false;
#endif
  crypto::ed25519::sign_expanded(key.secret, key.public_key, message, length, signature, s.expanded);
  return true;
}
// Single signatures already checked: the key of a vote's check is its exact
// statement and signature and everything in the committee the check depends
// on (as certificate_key). Checking is a pure function of these, so a key held
// is the same answer. Only check jobs put keys here (precheck_finish), and the
// cache is consulted only where an actor enabled it at start: a scratch
// nobody enabled (a job's lanes, a fixture, a client) checks every time.
constexpr uint32_t VOTE_CACHE_ON = 0x564f5445u;
TC_FN void vote_cache_enable(CryptoScratch& s) { cache_clear(s.votes); s.votes.pad[0] = VOTE_CACHE_ON; }
template<uint32_t N>
TC_FN void configuration_hash(Sha256& h, const Committee<N>& c) {
  sha_update(&h, c.genesis, 32); hash_u64(h, c.quorum); hash_u64(h, c.regime); hash_u32(h, c.falcon_votes); for (unsigned i = 0; i < N; ++i) { hash_u64(h, c.weights[i]); hash_u64(h, c.hot_purposes[i]); sha_update(&h, c.hot[i], 32); sha_update(&h, c.grant_ids[i], 32); }
  hash_u64(h, c.base_view); sha_update(&h, c.base, 32); // the regime's base (fallback branch)
  hash_u32(h, c.sunset_committed); sha_update(&h, c.sunset, 32);
#if TC_NODISK
  // The keys admitted after the genesis and where each switch is (section 18): a cached check is of one key.
  for (unsigned i = 0; i < N; ++i) { hash_u64(h, c.key_epoch[i]); hash_u64(h, c.key_view[i]); sha_update(&h, c.prev_hot[i], 32); }
#endif
}
// The keys below bind the scheme each signature was checked under
// (checked_scheme of its node's scheme): the chain a scheme is read from is
// not hashed, and a node's scheme never changes once the holder holds it.
template<uint32_t N>
TC_FN void vote_key(const Committee<N>& c, const Statement& s, const Signature& sig, uint8_t out[32],
                    uint32_t scheme = SCHEME_OF_NODE) {
  const uint8_t domain[32] = "amoeba/tensor/checked-vote/v1";
  if (scheme == SCHEME_OF_NODE) scheme = node_scheme(c, s.node);
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); configuration_hash(h, c);
  hash_u32(h, s.market); hash_u32(h, s.phase); hash_u64(h, s.view); sha_update(&h, s.node, 32); sha_update(&h, s.justify, 32);
  hash_u32(h, checked_scheme(scheme, sig.length));
  hash_u32(h, sig.signer); hash_u32(h, sig.length);
  sha_update(&h, sig.bytes, sig.length <= sizeof(sig.bytes) ? sig.length : 0);
  sha_final(&h, out);
}
TC_FN bool cache_has(const CertificateCache& cache, const uint8_t key[32]) {
  for (unsigned i = 0; i < cache.count && i < CACHE_ENTRIES; ++i) if (equal(cache.keys[i], key, 32)) return true;
  return false;
}
TC_FN void cache_put(CertificateCache& cache, const uint8_t key[32]) {
  if (cache_has(cache, key)) return;
  copy32(cache.keys[cache.next % CACHE_ENTRIES], key); cache.next = (cache.next + 1) % CACHE_ENTRIES;
  if (cache.count < CACHE_ENTRIES) ++cache.count;
}
// The check itself, every time, under `scheme` (by default its node's).
template<uint32_t N>
static __device__ __noinline__ bool check_vote(const Committee<N>& c, const Statement& s,
                                              const Signature& sig, CryptoScratch& scratch,
                                              uint32_t scheme = SCHEME_OF_NODE) {
  TC_ROUND_SPAN(CHECKING);
#if TC_S5C_DIAG_CHECKS
  TC_CHECK_SITE(1);
#endif
  if (!valid_statement(s) || sig.signer >= N) return false;
  if (scheme == SCHEME_OF_NODE) scheme = node_scheme(c, s.node);
  if (checked_scheme(scheme, sig.length) == FAST_KEY) {
    if (sig.length != 64) return false;
    encode_vote(scratch.message, c, s, sig.signer);
    return hot_vote_valid(c, sig.signer, scratch.message, VOTE_V2_BYTES, sig.bytes, scratch);
  }
  if (sig.length < 2 || sig.length > sizeof(sig.bytes) || sig.bytes[1]) return false;
  encode_statement(scratch.message, c.genesis, s, sig.signer, c.regime);
  return falcon_vote_signature_valid(c.keys[sig.signer], scratch.message, VOTE_V1_BYTES, sig.bytes, sig.length, scratch);
}
#if TC_CHECK_WARP
// check_vote by a whole warp: all 32 lanes call it with the
// same arguments and the same scratch, and all get check_vote's answer. A fast-key vote is verified
// by verify_prepared_warp (the same decision as verify_prepared, ed25519_fast.cuh; ed25519_selftest),
// a Falcon one by lane 0 alone.
template<uint32_t N>
static __device__ __noinline__ bool check_vote_warp(const Committee<N>& c, const Statement& s,
                                                   const Signature& sig, CryptoScratch& scratch) {
  const unsigned lane = threadIdx.x & 31;
  if (!valid_statement(s) || sig.signer >= N) return false;
  const uint32_t scheme = node_scheme(c, s.node);
  if (checked_scheme(scheme, sig.length) == FAST_KEY) {
    if (sig.length != 64) return false;
    if (!lane) encode_vote(scratch.message, c, s, sig.signer);
    __syncwarp();
#if TC_NODISK
    if (!hot_granted(c, sig.signer, HOT_VOTES, s.view) || !hot_permits(HOT_VOTES, scratch.message, VOTE_V2_BYTES)) { __syncwarp(); return false; }
    const auto* table = hot_table_for(c, sig.signer, s.view);
    if (!table) {  // a key admitted later whose table is not built yet (section 18): lane 0, the scalar verifier
      bool ok = false;
      if (!lane) ok = hot_vote_valid(c, sig.signer, scratch.message, VOTE_V2_BYTES, sig.bytes, scratch);
      __syncwarp();
      return __shfl_sync(0xffffffffu, ok ? 1 : 0, 0) != 0;
    }
    const bool ok = crypto::ed25519::fast::verify_prepared_warp<2>(hot_key_at(c, sig.signer, s.view), 32, *table, scratch.message,
                                                                    VOTE_V2_BYTES, sig.bytes, 64, scratch.ed);
#else
    if (!hot_granted(c, sig.signer, HOT_VOTES) || !hot_permits(HOT_VOTES, scratch.message, VOTE_V2_BYTES)) { __syncwarp(); return false; }
    const bool ok = crypto::ed25519::fast::verify_prepared_warp<2>(c.hot[sig.signer], 32, c.hot_tables[sig.signer], scratch.message,
                                                                    VOTE_V2_BYTES, sig.bytes, 64, scratch.ed);
#endif
    __syncwarp(); // the message is read by every lane before the scratch is used again
    return ok;
  }
  bool ok = false;
  if (!lane) ok = check_vote(c, s, sig, scratch, scheme);
  return __shfl_sync(0xffffffffu, ok ? 1 : 0, 0) != 0;
}
#endif
// A vote's signature: from the cache of single signatures where enabled,
// else checked here (check_vote).
template<uint32_t N>
static __device__ __noinline__ bool verify_vote(const Committee<N>& c, const Statement& s,
                                               const Signature& sig, CryptoScratch& scratch,
                                               uint32_t scheme = SCHEME_OF_NODE) {
  if (scheme == SCHEME_OF_NODE) scheme = node_scheme(c, s.node);
  if (scratch.votes.pad[0] == VOTE_CACHE_ON) {
    uint8_t key[32]; vote_key(c, s, sig, key, scheme);
    if (cache_has(scratch.votes, key)) { ++scratch.votes.hits; return true; }
    ++scratch.votes.misses;
  }
  return check_vote(c, s, sig, scratch, scheme);
}
// The node runtime calls signing only for a journaled intent whose durable I/O
// acknowledgement the GPU has checked. This primitive alone grants no vote.
#if TC_SIGN_JOB
// A signature the signing job beside the turn made AND checked (runtime.cu, sign job: split over
// a warp, then verify_prepared_warp, before anything is released),
// for exactly this signer and statement. sign_vote takes it instead of signing on
// the dispatch lane; it is the same 64 bytes (RFC 8032 is deterministic), already checked.
__device__ uint32_t tc_presign_valid, tc_presign_signer;
__device__ Statement tc_presign_statement;
__device__ uint8_t tc_presign_bytes[64];
TC_FN bool presign_matches(const Statement& a, const Statement& b) {
  return a.market == b.market && a.phase == b.phase && a.view == b.view && equal(a.node, b.node, 32) && equal(a.justify, b.justify, 32);
}
TC_FN void presign_clear() { tc_presign_valid = 0; for (unsigned i = 0; i < 64; ++i) tc_presign_bytes[i] = 0; }
#endif
#if TC_SIGN_CHECK_AFTER
// The fast-key self-check after sending: a vote signed with
// `defer_check` is checked by selfcheck_after once its frames have left (runtime.cu, the end of the
// turn) instead of before. A bad own signature then stops the validator after one bad vote went out,
// which every receiver refuses (each checks every vote); before, it stopped it before sending.
__device__ uint32_t tc_selfcheck_pending[8];
__device__ Statement tc_selfcheck_statement[8];
__device__ Signature tc_selfcheck_signature[8];
template<uint32_t N>
static __device__ __noinline__ bool sign_vote(const Committee<N>& c, const Statement& s,
                                             uint32_t signer, const VoteKey& key,
                                             Signature& sig, CryptoScratch& scratch, bool defer_check) {
#else
template<uint32_t N>
static __device__ __noinline__ bool sign_vote(const Committee<N>& c, const Statement& s,
                                             uint32_t signer, const VoteKey& key,
                                             Signature& sig, CryptoScratch& scratch) {
#endif
  TC_ROUND_SPAN(SIGNING);
  if (signer >= N || !valid_statement(s)) return false;
  sig = {}; sig.signer = signer;
  const uint32_t scheme = signs_falcon(c, s.node) ? FALCON_ROOT : FAST_KEY; // its node's (spec 2.12)
  if (scheme == FAST_KEY) { // the hot key
    if (!key.hot) return false;
#if TC_SIGN_JOB
    if (tc_presign_valid && tc_presign_signer == signer && presign_matches(tc_presign_statement, s)) {
      for (unsigned i = 0; i < 64; ++i) sig.bytes[i] = tc_presign_bytes[i];
      sig.length = 64; presign_clear();
      return true;  // signed and checked before release, on a warp
    }
#endif
    encode_vote(scratch.message, c, s, signer);
    if (!hot_vote_sign(c, signer, *key.hot, scratch.message, VOTE_V2_BYTES, sig.bytes, scratch)) return false;
    sig.length = 64;
#if TC_SIGN_CHECK_AFTER
    if (defer_check && signer < 8) {
      tc_selfcheck_statement[signer] = s; tc_selfcheck_signature[signer] = sig; tc_selfcheck_pending[signer] = 1;
      return true;
    }
#endif
  } else {
    if (!key.falcon) return false;
    encode_statement(scratch.message, c.genesis, s, signer, c.regime);
    sig.length = crypto::falcon::sign(key.falcon, crypto::falcon::PRIVATE_BYTES,
                                     scratch.message, VOTE_V1_BYTES, sig.bytes, sizeof(sig.bytes), scratch.sign);
  }
  return sig.length && check_vote(c, s, sig, scratch, scheme); // its own signature, checked afresh
}
#if TC_SIGN_CHECK_AFTER
template<uint32_t N>
static __device__ __noinline__ bool sign_vote(const Committee<N>& c, const Statement& s,
                                             uint32_t signer, const VoteKey& key,
                                             Signature& sig, CryptoScratch& scratch) {
  return sign_vote(c, s, signer, key, sig, scratch, false);
}
// The deferred check of `signer`'s last fast-key signature, if one waits: true when none waits or it checks.
template<uint32_t N>
static __device__ __noinline__ bool selfcheck_after(const Committee<N>& c, uint32_t signer, CryptoScratch& scratch) {
  if (signer >= 8 || !tc_selfcheck_pending[signer]) return true;
  tc_selfcheck_pending[signer] = 0;
  return check_vote(c, tc_selfcheck_statement[signer], tc_selfcheck_signature[signer], scratch, FAST_KEY);
}
#endif
// The cache key of a certificate checked under committee `c`: its exact
// bytes, every signature included, and everything the check depends on in the
// committee (identity, keys through the genesis, weights and quorum, granted
// hot keys, grant ids and purposes, scheme and regime). Checking is a pure
// function of these, so a key seen before is the same answer. A certificate a
// leader assembled from votes it checked, and the same certificate received,
// have the same bytes (signers in ascending order), so the same key.
template<uint32_t N>
TC_FN void certificate_key(const Committee<N>& c, const Certificate<N>& qc, uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/checked-qc/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  // the configuration it is checked under
  configuration_hash(h, c);
  hash_u32(h, qc.statement.market); hash_u32(h, qc.statement.phase); hash_u64(h, qc.statement.view);
  sha_update(&h, qc.statement.node, 32); sha_update(&h, qc.statement.justify, 32); hash_u32(h, qc.count);
  const uint32_t scheme = node_scheme(c, qc.statement.node); // the scheme each signature is checked under
  for (unsigned i = 0; i < qc.count && i < N; ++i) {
    hash_u32(h, checked_scheme(scheme, qc.signatures[i].length));
    hash_u32(h, qc.signatures[i].signer); hash_u32(h, qc.signatures[i].length);
    sha_update(&h, qc.signatures[i].bytes, qc.signatures[i].length <= sizeof(qc.signatures[i].bytes) ? qc.signatures[i].length : 0); // the signatures
  }
  sha_final(&h, out);
}
// Every signature checked, signers ascending, weight to a quorum. One rule,
// two ways to get each signature's answer: `signature_ok(i)` checks signature
// i there and then (check_certificate, one after the other), or reads what a
// check job's lanes found for it (precheck_finish). Signature i is asked for
// exactly when the serial loop would check it, so `rejected` names the same
// signature either way: the first in the certificate's order whose signer is
// out of order or whose signature fails (N when the shape or the weight fails).
template<uint32_t N, typename SignatureOk>
TC_FN bool certificate_verdict(const Committee<N>& c, const Certificate<N>& qc, SignatureOk signature_ok, uint32_t& rejected) {
  rejected = N;
  if (!c.quorum || !qc.count || qc.count > N || qc.statement.phase > TIMEOUT) return false;
  // On a node the verifier does not hold, one scheme for the whole
  // certificate: every signature of the first one's form (node_scheme).
  const uint32_t scheme = node_scheme(c, qc.statement.node);
  uint64_t weight = 0;
  for (unsigned i = 0; i < qc.count; ++i) {
    const auto& sig = qc.signatures[i];
    if ((i && sig.signer <= qc.signatures[i-1].signer) || (i && checked_scheme(scheme, sig.length) != checked_scheme(scheme, qc.signatures[0].length)) || !signature_ok(i)) { rejected = i; return false; }
    if (c.weights[sig.signer] > UINT64_MAX - weight) return false;
    weight += c.weights[sig.signer];
  }
  return weight >= c.quorum;
}
template<uint32_t N>
static __device__ __noinline__ bool check_certificate(const Committee<N>& c, const Certificate<N>& qc,
                                                     CryptoScratch& scratch) {
  uint32_t rejected; const uint32_t scheme = node_scheme(c, qc.statement.node);
  return certificate_verdict(c, qc, [&](unsigned i) { return verify_vote(c, qc.statement, qc.signatures[i], scratch, scheme); }, rejected);
}
// A certificate this validator has already checked (or assembled from votes
// it checked one by one: cache_assembled) is not checked again. The cache is
// the caller's own (its CryptoScratch), per validator.
template<uint32_t N>
static __device__ __noinline__ bool verify_certificate(const Committee<N>& c, const Certificate<N>& qc,
                                                      CryptoScratch& scratch) {
  uint8_t key[32]; certificate_key(c, qc, key);
  auto& cache = scratch.cache;
  if (cache_has(cache, key)) { ++cache.hits; return true; }
  ++cache.misses;
  if (!check_certificate(c, qc, scratch)) return false;
  cache_put(cache, key); return true;
}
// A leader's certificate, made from votes it checked as it collected them.
template<uint32_t N>
TC_FN void cache_assembled(const Committee<N>& c, const Certificate<N>& qc, CryptoScratch& scratch) {
  uint8_t key[32]; certificate_key(c, qc, key); cache_put(scratch.cache, key);
}
TC_FN bool identical(const Signature& x, const Signature& y) {
  return x.signer == y.signer && x.length == y.length && x.length <= sizeof(x.bytes) && equal(x.bytes, y.bytes, x.length);
}
// Byte-for-byte the same certificate, signatures included. A certificate this
// actor has already verified need not be verified again when it arrives again.
template<uint32_t N>
TC_FN bool identical(const Certificate<N>& a, const Certificate<N>& b) {
  if (!same(a.statement, b.statement) || a.count != b.count || a.count > N) return false;
  for (unsigned i = 0; i < a.count; ++i) if (!identical(a.signatures[i], b.signatures[i])) return false;
  return true;
}
enum AddVote : uint32_t { ADDED, DUPLICATE, CONFLICT, INVALID, FULL };
// Falcon equivocation by votes (spec 2.11, the fallback review's finding 12):
// two Falcon votes under one key for the same regime (the committee's, bound
// in both signatures), market, phase and view, on different nodes. Kept as a
// proof by whoever collects the second (collect, `pair`); counted toward the
// stop-for-good threshold only under variant B (replica.cuh, STOP).
struct VotePair { Vote first, second; };
template<uint32_t N>
TC_FN void keep_vote_pair(const Committee<N>& c, const Certificate<N>& qc, const Vote& vote, VotePair& pair, uint32_t& kept) {
  const auto& a = qc.statement; const auto& b = vote.statement;
  if (a.market != b.market || a.phase != b.phase || a.view != b.view || equal(a.node, b.node, 32) ||
      checked_scheme(node_scheme(c, b.node), vote.signature.length) != FALCON_ROOT) return;
  for (unsigned i = 0; i < qc.count && i < N; ++i)
    if (qc.signatures[i].signer == vote.signature.signer && checked_scheme(node_scheme(c, a.node), qc.signatures[i].length) == FALCON_ROOT) {
      pair.first.statement = a; pair.first.signature = qc.signatures[i]; pair.second = vote; kept = 1; return;
    }
}
// `pair`, when given: a conflicting Falcon vote whose signer's vote this
// certificate holds is kept with that vote (`kept` set).
template<uint32_t N>
static __device__ __noinline__ AddVote collect(const Committee<N>& c, Certificate<N>& qc,
                                              const Vote& vote, CryptoScratch& scratch,
                                              VotePair* pair = nullptr, uint32_t* kept = nullptr) {
  if (qc.count > N || vote.statement.phase > TIMEOUT) return INVALID;
  // A retransmitted vote already collected, byte for byte, was verified when it
  // was first added: it is a duplicate without verifying it again.
  if (qc.count && same(qc.statement, vote.statement))
    for (unsigned i = 0; i < qc.count; ++i) if (identical(qc.signatures[i], vote.signature)) return DUPLICATE;
  if (!verify_vote(c, vote.statement, vote.signature, scratch)) return INVALID;
  if (qc.count && !same(qc.statement, vote.statement)) {
    if (pair && kept) keep_vote_pair(c, qc, vote, *pair, *kept);
    return CONFLICT;
  }
  unsigned at = 0;
  while (at < qc.count && qc.signatures[at].signer < vote.signature.signer) ++at;
  if (at < qc.count && qc.signatures[at].signer == vote.signature.signer) return DUPLICATE;
  if (qc.count == N) return FULL;
  for (unsigned i = qc.count; i > at; --i) qc.signatures[i] = qc.signatures[i-1];
  if (!qc.count) qc.statement = vote.statement;
  qc.signatures[at] = vote.signature; ++qc.count;
  return ADDED;
}
} // namespace tc::consensus
