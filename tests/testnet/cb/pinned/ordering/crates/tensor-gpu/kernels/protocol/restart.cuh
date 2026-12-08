#pragma once
#include "checkpoint_statement.cuh"

namespace tc::consensus {
// The restart report and the sunset's order: the messages of spec 2.11 step 3
// and 2.12 that journal records carry (replica.cuh). What is done with them is
// in fallback.cuh.

// ---- The restart report (spec 2.11, steps 2 and 3) -------------------------------
// Sent by a validator whose HALT is durable, signed by its Falcon root, once
// a regime. It carries the sender's highest checkpoint certificate of the
// regime (with the headers of its committed chain, so that reports can be
// placed against each other), its own newest checkpoint, and every
// checkpoint it holds past that certificate's node. `view` is the highest view
// the sender used: the regime's first view is one more than the highest
// view in the reports the first proposal carries.
constexpr uint32_t RESTART_HEADERS = 24;
template<uint32_t N> using HeldCertificate = CheckpointCertificate<N, RESTART_HEADERS>; // catch-up's name for the held certificate
template<uint32_t N> struct alignas(16) RestartReport {
  uint32_t market, signer;
  uint64_t regime, view;
  uint8_t base[32];                 // the regime's base: zero for regime 0 (genesis), else F's id
  uint32_t own_valid, past_count, pad[2];
  CheckpointCertificate<N,RESTART_HEADERS> certificate; // count 0: none held (the base)
  Checkpoint own;
  Checkpoint past[N];
  Signature signature;              // Falcon, by the sender's root
  uint32_t pad2[1];
};
template<uint32_t N> struct alignas(16) RestartSet {
  uint32_t count, pad[3];
  RestartReport<N> reports[N];      // ascending signers, one a validator
};
// "amoeba/tensor/restart/v1", genesis, market, signer, regime, view, base,
// and the SHA-256 of everything the report carries.
constexpr uint32_t RESTART_BYTES = 32 + 32 + 4 + 4 + 8 + 8 + 32 + 32;
static_assert(RESTART_BYTES <= sizeof(CryptoScratch::message), "restart statement fits the scratch");
TC_FN void hash_checkpoint(Sha256& h, const Checkpoint& cp) {
  hash_u32(h, cp.market); hash_u32(h, cp.signer); hash_u64(h, cp.regime); sha_update(&h, cp.base, 32);
  sha_update(&h, cp.node.id, 32); sha_update(&h, cp.decision, 32); sha_update(&h, cp.held, 32);
  hash_u32(h, cp.signature.signer); hash_u32(h, cp.signature.length);
  sha_update(&h, cp.signature.bytes, cp.signature.length <= sizeof(cp.signature.bytes) ? cp.signature.length : 0);
}
TC_FN void hash_header(Sha256& h, const Node& n) {
  hash_u32(h, n.market); hash_u32(h, n.sunset); hash_u64(h, n.view); hash_u64(h, n.position);
  sha_update(&h, n.parent, 32); sha_update(&h, n.history, 32); sha_update(&h, n.state, 32); sha_update(&h, n.id, 32);
#if TC_NODISK
  if (n.key_epoch) { hash_u32(h, n.key_validator); hash_u32(h, n.key_epoch); hash_u64(h, n.key_purposes); sha_update(&h, n.key_pub, 32); }
#endif
}
template<uint32_t N>
TC_FN bool restart_shape(const RestartReport<N>& r) {
  return r.signer < N && r.past_count <= N && r.own_valid <= 1 && r.certificate.count <= N &&
         r.certificate.header_count <= RESTART_HEADERS;
}
template<uint32_t N>
TC_FN void encode_restart(uint8_t* out, const uint8_t genesis[32], const RestartReport<N>& r) {
  const uint8_t domain[32] = "amoeba/tensor/restart/v1";
  copy32(out, domain); copy32(out+32, genesis);
  auth::write32(out+64, r.market); auth::write32(out+68, r.signer);
  auth::write64(out+72, r.regime); auth::write64(out+80, r.view); copy32(out+88, r.base);
  const uint8_t inner[32] = "amoeba/tensor/restart-body/v1";
  Sha256 h; sha_init(&h); sha_update(&h, inner, 32);
  hash_u32(h, r.own_valid); hash_u32(h, r.past_count);
  hash_u32(h, r.certificate.count); hash_u32(h, r.certificate.header_count);
  for (unsigned i = 0; i < r.certificate.count && i < N; ++i) hash_checkpoint(h, r.certificate.checkpoints[i]);
  for (unsigned i = 0; i < r.certificate.header_count && i < RESTART_HEADERS; ++i) hash_header(h, r.certificate.headers[i]);
  if (r.own_valid) hash_checkpoint(h, r.own);
  for (unsigned i = 0; i < r.past_count && i < N; ++i) hash_checkpoint(h, r.past[i]);
  sha_final(&h, out+120);
}
// The report's own Falcon signature only; its contents are checked by
// restart_valid (fallback.cuh).
template<uint32_t N>
static __device__ __noinline__ bool restart_signature_valid(const Committee<N>& c, const RestartReport<N>& r,
                                                           CryptoScratch& s) {
  if (!restart_shape(r) || r.signature.signer != r.signer || r.signature.length < 2 ||
      r.signature.length > sizeof(r.signature.bytes) || r.signature.bytes[1]) return false;
  encode_restart(s.message, c.genesis, r);
  return crypto::falcon::verify(c.keys[r.signer], 897, s.message, RESTART_BYTES, r.signature.bytes, r.signature.length, s.verify);
}
template<uint32_t N>
static __device__ __noinline__ bool sign_restart(const Committee<N>& c, const uint8_t* falcon, RestartReport<N>& r,
                                                CryptoScratch& s) {
  if (!falcon || !restart_shape(r)) return false;
  r.signature = {}; r.signature.signer = r.signer;
  encode_restart(s.message, c.genesis, r);
  r.signature.length = crypto::falcon::sign(falcon, crypto::falcon::PRIVATE_BYTES, s.message, RESTART_BYTES,
                                            r.signature.bytes, sizeof(r.signature.bytes), s.sign);
  return r.signature.length && restart_signature_valid(c, r, s);
}

// Falcon equivocation proofs found in a quorum of restart reports, kept by
// the replica that found them for the STOP record it stages next.
template<uint32_t N> struct RestartProofs {
  uint32_t count, pad[3];
  Checkpoint evidence[2 * N];   // pairs (2i, 2i+1) under one key, as a STOP record carries them
};

// ---- Falcon equivocation by votes (spec 2.11, the fallback review's finding 12) -----
// The compile-time switch the specification asks for until the choice is made:
//   0, variant A (the specification as written, the default): the stop-for-good
//      threshold counts keys with a pair of conflicting checkpoints only;
//   1, variant B (recommended): it counts, by weight and each key once, keys
//      with a checkpoint pair or a Falcon vote pair.
// In both, a validator keeps a conflicting pair of Falcon votes as a proof
// (collect, certificates.cuh; Replica::vote_pairs) and a STOP record may carry
// such pairs, each checked on evaluation and on replay. Fast-key vote pairs
// never count: they are forgeable once Ed25519 is in doubt.
// Variant B, decided 12 November (spec section 4a.2): conflicting
// Falcon votes count toward stop-for-good beside checkpoint pairs, each key once.
// 0 builds variant A (checkpoint pairs only), kept as the comparison build;
// the fixture requires B, so A is caught (tests/consensus_mutations.py).
#ifndef TC_STOP_COUNTS_VOTE_PAIRS
#define TC_STOP_COUNTS_VOTE_PAIRS 1
#endif
// A pair of one root's votes for the same market, phase and view on different
// nodes, each signature checked as a Falcon root's under committee `c` (so of
// its regime, which v1 binds), whatever the nodes' scheme is here.
template<uint32_t N>
static __device__ __noinline__ bool falcon_vote_pair(const Committee<N>& c, uint32_t market, const Vote& x, const Vote& y,
                                                    CryptoScratch& s) {
  const auto& a = x.statement; const auto& b = y.statement;
  if (x.signature.signer >= N || x.signature.signer != y.signature.signer || a.market != market || b.market != market ||
      a.phase != b.phase || a.phase < PREPARE || a.phase > COMMIT || a.view != b.view || equal(a.node, b.node, 32)) return false;
  return verify_vote(c, a, x.signature, s, FALCON_ROOT) && verify_vote(c, b, y.signature, s, FALCON_ROOT);
}

// ---- The halt shared by one validator's markets (spec 2.11 step 1, F7) ------------
// One per validator identity, in device memory, shared by every market that
// validator runs (the host allocates it and hands each actor its pointer,
// once; it decides nothing). `stop` is set first, the moment halt evidence is
// held in any market: from then on no fast-key signature is made in any of
// them, checked at the signing call itself. `claim` lets one market write the
// evidence; `ready` is set last, after a fence, so a reader that sees `stop`
// before the evidence never takes a half-written copy. Another market stages
// its own HALT from the evidence (re-verified there); a word set without
// valid evidence stops this validator's own fast signing and halts nothing.
template<uint32_t N, uint32_t H> struct alignas(16) HaltShare;
TC_FN bool word_set(const uint32_t* word) {
  return word && *(const volatile uint32_t*)word;
}

// ---- The sunset's order (spec 2.12, A7) ------------------------------------------
// Falcon v1 votes (the vote/v1 encoding, bound to the regime) from at least a
// quorum of the weight, over the market's sunset statement: phase SUNSET,
// view 1, node the market's sunset id. A node that enters the sunset (its
// `sunset` flag, bound in its id) is admitted only with a valid order beside
// it in its proposal. The prototype has no stake stream: the order is entered
// under the genesis configuration, in each market (spec A7).
template<uint32_t N> using SunsetOrder = Certificate<N>;
TC_FN Statement sunset_statement(const uint8_t genesis[32], uint32_t market) {
  Statement s = {}; s.market = market; s.phase = SUNSET; s.view = 1;
  const uint8_t domain[32] = "amoeba/tensor/sunset/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32); hash_u32(h, market); sha_final(&h, s.node);
  return s;
}
template<uint32_t N>
static __device__ __noinline__ bool sign_sunset(const Committee<N>& c, const uint8_t* falcon, uint32_t signer,
                                               uint32_t market, Signature& sig, CryptoScratch& s) {
  if (!falcon || signer >= N) return false;
  sig = {}; sig.signer = signer;
  encode_statement(s.message, c.genesis, sunset_statement(c.genesis, market), signer, c.regime);
  sig.length = crypto::falcon::sign(falcon, crypto::falcon::PRIVATE_BYTES, s.message, VOTE_V1_BYTES,
                                    sig.bytes, sizeof(sig.bytes), s.sign);
  return sig.length != 0;
}
// Every signature a Falcon root's (a 64-byte hot-key signature is refused by
// Falcon's own decoding), signers ascending, weight to a quorum.
template<uint32_t N>
static __device__ __noinline__ bool verify_sunset(const Committee<N>& c, uint32_t market, const SunsetOrder<N>& q,
                                                 CryptoScratch& s) {
  auto expected = sunset_statement(c.genesis, market);
  if (!c.quorum || !q.count || q.count > N || !same(q.statement, expected)) return false;
  uint64_t weight = 0;
  for (unsigned i = 0; i < q.count; ++i) {
    const auto& sig = q.signatures[i];
    if (sig.signer >= N || (i && sig.signer <= q.signatures[i-1].signer) || sig.length < 2 ||
        sig.length > sizeof(sig.bytes) || sig.bytes[1]) return false;
    encode_statement(s.message, c.genesis, expected, sig.signer, c.regime);
    if (!crypto::falcon::verify(c.keys[sig.signer], 897, s.message, VOTE_V1_BYTES, sig.bytes, sig.length, s.verify)) return false;
    if (c.weights[sig.signer] > UINT64_MAX - weight) return false;
    weight += c.weights[sig.signer];
  }
  return weight >= c.quorum;
}

namespace wire {
template<uint32_t N> TC_FN void encode(Writer& w, const RestartReport<N>& r, bool signature = true) {
  if (!restart_shape(r)) { w.ok = false; return; }
  w.u32(r.market); w.u32(r.signer); w.u64(r.regime); w.u64(r.view); w.bytes(r.base, 32);
  w.u32(r.own_valid); w.u32(r.past_count);
  encode(w, r.certificate);
  if (r.own_valid) encode(w, r.own);
  for (unsigned i = 0; i < r.past_count; ++i) encode(w, r.past[i]);
  w.u32(signature ? 1 : 0);
  if (signature) encode(w, r.signature);
}
template<uint32_t N> TC_FN void decode(Reader& r, RestartReport<N>& x) {
  x.market = r.u32(); x.signer = r.u32(); x.regime = r.u64(); x.view = r.u64(); r.bytes(x.base, 32);
  x.own_valid = r.u32(); x.past_count = r.u32(); x.pad[0] = x.pad[1] = 0;
  if (x.own_valid > 1 || x.past_count > N) { r.ok = false; return; }
  decode(r, x.certificate);
  x.own = {}; if (x.own_valid) decode(r, x.own);
  for (unsigned i = 0; i < x.past_count; ++i) decode(r, x.past[i]);
  x.signature = {};
  auto signed_ = r.u32();
  if (signed_ > 1) { r.ok = false; return; }
  if (signed_) decode(r, x.signature);
}
template<uint32_t N> TC_FN void encode(Writer& w, const RestartSet<N>& s) {
  if (s.count > N) { w.ok = false; return; }
  w.u32(s.count);
  for (unsigned i = 0; i < s.count; ++i) encode(w, s.reports[i]);
}
template<uint32_t N> TC_FN void decode(Reader& r, RestartSet<N>& s) {
  s.count = r.u32(); s.pad[0] = s.pad[1] = s.pad[2] = 0;
  if (s.count > N) { r.ok = false; return; }
  for (unsigned i = 0; i < s.count; ++i) decode(r, s.reports[i]);
}
} // namespace wire
} // namespace tc::consensus
