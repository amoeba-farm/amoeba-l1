#pragma once
#include "ed25519_arithmetic.cuh"
#include "ed25519_ref10.cuh"
#include "ed25519_scalar_fold.cuh"
#include "ed25519_public_sha.cuh"

namespace tc::crypto::ed25519 {
// Incremental SHA-512 around the pinned compression function. The 128-bit byte
// counter preserves SHA-512's length encoding across multiple input segments.
struct Hash512 {
  uint8_t state[64], block[128];
  uint64_t bytes, high;
  uint32_t used;
};
TC_FN void hash_init(Hash512& h) {
  for (unsigned i = 0; i < 64; ++i) h.state[i] = iv[i];
  h.bytes = h.high = h.used = 0;
}
TC_FN void hash_absorb(Hash512& h, const uint8_t* in, size_t len) {
  auto old = h.bytes;
  h.bytes += len; h.high += h.bytes < old;
  while (len) {
    if (!h.used && len >= 128) {
      auto whole = len & ~size_t(127);
      crypto_hashblocks(h.state, in, whole);
      in += whole; len -= whole;
    } else {
      h.block[h.used++] = *in++; --len;
      if (h.used == 128) { crypto_hashblocks(h.state, h.block, 128); h.used = 0; }
    }
  }
}
TC_FN void hash_finish(Hash512& h, uint8_t out[64]) {
  h.block[h.used++] = 128;
  if (h.used > 112) {
    while (h.used < 128) h.block[h.used++] = 0;
    crypto_hashblocks(h.state, h.block, 128); h.used = 0;
  }
  while (h.used < 112) h.block[h.used++] = 0;
  ts64(h.block + 112, (h.high << 3) | (h.bytes >> 61));
  ts64(h.block + 120, h.bytes << 3);
  crypto_hashblocks(h.state, h.block, 128);
  for (unsigned i = 0; i < 64; ++i) out[i] = h.state[i];
}
TC_FN bool identity(const uint8_t point[32]) {
  uint8_t difference = point[0] ^ 1;
  for (unsigned i = 1; i < 32; ++i) difference |= point[i];
  return difference == 0;
}
TC_FN bool canonical_scalar(const uint8_t scalar[32]) {
  for (int i = 31; i >= 0; --i) {
    if (scalar[i] < L[i]) return true;
    if (scalar[i] > L[i]) return false;
  }
  return false; // S == L is not canonical.
}

struct VerifyScratch {
  Hash512 hash;
#if TC_COMPACT_STACK
  // The reference verifier and the ref10 scalar fallbacks use this workspace at disjoint times.
  union {
    struct { gf point[4], other[4], subgroup[4]; };
    struct { ref10::ge_cached multiples[8]; signed char digits[256]; } radix;
  };
  static_assert(sizeof(radix) == 12 * sizeof(gf));
#else
  gf point[4], other[4], subgroup[4];
#endif
  uint8_t digest[64], encoded[32], order[32];
};

// Verification runs on the ref10 arithmetic (ed25519_ref10.cuh), about twenty
// times faster on a GPU thread than TweetNaCl's: a sliding-window double-scalar
// multiplication instead of two bit-by-bit ladders. Verification handles only
// public values, so its running time may depend on them: never give it a
// secret. Session-key signing (`sign`, used by fixtures and the demo client)
// stays on the constant-time TweetNaCl code; a validator's hot key signs with
// `sign_expanded` below, over ref10's constant-time fixed-base multiplication.
// The TweetNaCl verifier is kept below, in `reference`, and the fixtures
// require the two to agree on every input.
//
// The rule is stricter than the original TweetNaCl API: canonical S/A/R,
// prime-order A, non-identity A/R. Since A and B are in the prime subgroup,
// equality to the canonical encoding of [S]B-[H]A also proves R is a canonical
// subgroup point.
TC_FN bool malformed(size_t key_len, const uint8_t* signature, size_t signature_len) {
  return key_len != 32 || signature_len != 64 || !canonical_scalar(signature + 32) || identity(signature);
}
// H(R, A, M) as a scalar, in s.digest.
template<bool FoldScalar = false, bool PublicSchedule = false, class Workspace>
static __device__ __noinline__ void challenge(const uint8_t* key, const uint8_t* message, size_t message_len,
                                              const uint8_t* signature, Workspace& s) {
  bool stream = true;
  if constexpr (PublicSchedule) {
    // The direct padding geometry uses a 32-bit byte offset.
    if (message_len <= UINT32_MAX - 208u) {
      public_sha::digest(signature, key, message, static_cast<unsigned>(message_len), s.digest);
      stream = false;
    }
  }
  if (stream) {
    hash_init(s.hash); hash_absorb(s.hash, signature, 32); hash_absorb(s.hash, key, 32);
    hash_absorb(s.hash, message, message_len); hash_finish(s.hash, s.digest);
  }
  if constexpr (FoldScalar) scalar_fold::reduce(s.digest);
  else reduce(s.digest);
}

// Decode exactly the canonical non-identity encodings. The caller also
// checks prime-order membership before using the point for authentication.
static __device__ __noinline__ bool canonical_key_point(const uint8_t key[32], ref10::ge_p3& negated,
                                                         VerifyScratch& s) {
  if (identity(key) || ref10::ge_frombytes_negate_vartime(&negated, key)) return false;
  ref10::fe_tobytes(s.encoded, negated.Y);
  for (unsigned i = 0; i < 32; ++i)
    if (s.encoded[i] != (key[i] & (i == 31 ? 127 : 255))) return false;
  if ((key[31] & 128) && !ref10::fe_isnonzero(negated.X)) return false;
  return true;
}

// On success `negated` holds -A in the prime-order subgroup.
static __device__ __noinline__ bool public_key_point(const uint8_t key[32], ref10::ge_p3& negated, VerifyScratch& s) {
  if (!canonical_key_point(key, negated, s)) return false;
  for (unsigned i = 0; i < 32; ++i) { s.order[i] = L[i]; s.digest[i] = 0; }
  ref10::ge_p2 multiple;
#if TC_COMPACT_STACK
  ref10::ge_double_scalarmult_scratch(&multiple, s.order, &negated, s.digest, s.radix.multiples, s.radix.digits); // [L](-A) + [0]B
#else
  ref10::ge_double_scalarmult_vartime(&multiple, s.order, &negated, s.digest); // [L](-A) + [0]B
#endif
  ref10::ge_tobytes(s.encoded, &multiple);
  return identity(s.encoded); // prime order
}
static __device__ __noinline__ bool public_key_valid(const uint8_t key[32], VerifyScratch& s) {
  ref10::ge_p3 negated;
  return public_key_point(key, negated, s);
}
// The signature equation: R == [S]B - [H(R, A, M)]A.
static __device__ __noinline__ bool equation(const uint8_t* key, const uint8_t* message, size_t message_len,
                                             const uint8_t* signature, const ref10::ge_p3& negated,
                                             VerifyScratch& s) {
  challenge(key, message, message_len, signature, s);
  ref10::ge_p2 sum;
#if TC_COMPACT_STACK
  ref10::ge_double_scalarmult_scratch(&sum, s.digest, &negated, signature + 32, s.radix.multiples, s.radix.digits);
#else
  ref10::ge_double_scalarmult_vartime(&sum, s.digest, &negated, signature + 32);
#endif
  ref10::ge_tobytes(s.encoded, &sum);
  return crypto_verify_32(s.encoded, signature) == 0;
}
// Pure Ed25519 over the complete, domain-separated protocol message.
static __device__ __noinline__ bool verify(const uint8_t* key, size_t key_len,
                              const uint8_t* message, size_t message_len,
                              const uint8_t* signature, size_t signature_len,
                              VerifyScratch& s) {
  ref10::ge_p3 negated;
  if (malformed(key_len, signature, signature_len) || !public_key_point(key, negated, s)) return false;
  return equation(key, message, message_len, signature, negated, s);
}
// The same decision as verify() for a key that has already passed
// public_key_valid(): a session key did, when its grant was admitted, and that
// is a property of the key alone. Checking that the key is in the prime-order
// subgroup costs a whole scalar multiplication, so it is not repeated for
// every order the session signs. Everything about the signature is still
// checked. Never call this with a key that has not passed.
static __device__ __noinline__ bool verify_valid_key(const uint8_t* key, size_t key_len,
                              const uint8_t* message, size_t message_len,
                              const uint8_t* signature, size_t signature_len,
                              VerifyScratch& s) {
  ref10::ge_p3 negated;
  if (malformed(key_len, signature, signature_len) || identity(key)) return false;
  if (ref10::ge_frombytes_negate_vartime(&negated, key)) return false;
  return equation(key, message, message_len, signature, negated, s);
}

// The TweetNaCl verifier this file used before the ref10 import, unchanged in
// what it accepts. Test fixtures compare the verifier above with it; protocol
// code does not call it.
namespace reference {
static __device__ __noinline__ bool public_key_valid(const uint8_t key[32], VerifyScratch& s) {
  if (identity(key) || unpackneg(s.point, key)) return false;
  pack25519(s.encoded, s.point[1]);
  for (unsigned i = 0; i < 32; ++i)
    if (s.encoded[i] != (key[i] & (i == 31 ? 127 : 255))) return false;
  if ((key[31] & 128) && !neq25519(s.point[0], gf0)) return false;
  for (unsigned i = 0; i < 4; ++i) set25519(s.other[i], s.point[i]);
  for (unsigned i = 0; i < 32; ++i) s.order[i] = L[i];
  scalarmult(s.subgroup, s.other, s.order);
  pack(s.encoded, s.subgroup);
  bool prime_order = identity(s.encoded);
  return prime_order;
}
static __device__ __noinline__ bool verify(const uint8_t* key, size_t key_len,
                              const uint8_t* message, size_t message_len,
                              const uint8_t* signature, size_t signature_len,
                              VerifyScratch& s) {
  if (malformed(key_len, signature, signature_len) || !reference::public_key_valid(key, s)) return false;
  challenge(key, message, message_len, signature, s);
  scalarmult(s.other, s.point, s.digest); // unpackneg supplied -A.
  scalarbase(s.point, signature + 32);
  add(s.other, s.point); pack(s.encoded, s.other);
  return crypto_verify_32(s.encoded, signature) == 0;
}
} // namespace reference

struct SignScratch {
  Hash512 hash;
  uint8_t digest[64], nonce[64], challenge[64];
  i64 product[64];
  gf point[4];
};
static __device__ __noinline__ void sign(const uint8_t seed[32], const uint8_t* message, size_t message_len,
                            uint8_t signature[64], uint8_t public_key[32], SignScratch& s) {
  hash_init(s.hash); hash_absorb(s.hash, seed, 32); hash_finish(s.hash, s.digest);
  s.digest[0] &= 248; s.digest[31] &= 127; s.digest[31] |= 64;
  scalarbase(s.point, s.digest); pack(public_key, s.point);
  hash_init(s.hash); hash_absorb(s.hash, s.digest + 32, 32);
  hash_absorb(s.hash, message, message_len); hash_finish(s.hash, s.nonce);
  reduce(s.nonce); scalarbase(s.point, s.nonce); pack(signature, s.point);
  hash_init(s.hash); hash_absorb(s.hash, signature, 32); hash_absorb(s.hash, public_key, 32);
  hash_absorb(s.hash, message, message_len); hash_finish(s.hash, s.challenge);
  reduce(s.challenge);
  for (unsigned i = 0; i < 64; ++i) s.product[i] = i < 32 ? s.nonce[i] : 0;
  for (unsigned i = 0; i < 32; ++i)
    for (unsigned j = 0; j < 32; ++j) s.product[i+j] += s.challenge[i] * (u64)s.digest[j];
  modL(signature + 32, s.product);
  volatile uint8_t* clear = (volatile uint8_t*)&s;
  for (size_t i = 0; i < sizeof(s); ++i) clear[i] = 0;
}

// ---- Signing with an expanded key (a validator's hot key) -------------------
// RFC 8032 Ed25519, the same signatures as `sign` above for the same seed, with
// two differences: the key is expanded once (keypair) and kept, so a signature
// costs one multiplication of the base point and not two; and that
// multiplication is ref10's ge_scalarmult_base, which reads every entry of a
// row of its fixed table for each digit and keeps the one it needs with
// conditional moves, in a fixed sequence of operations whatever the scalar.
// The scalar arithmetic (reduce, modL) and SHA-512 are TweetNaCl's, as in
// `sign`; they too run in a fixed sequence of operations.
//
// secret[0..32) is the clamped scalar, secret[32..64) the nonce prefix.
struct ExpandedScratch {
  Hash512 hash;
  uint8_t nonce[64], challenge[64];
  i64 product[64];
  ref10::ge_p3 point;
};
TC_FN void erase(void* bytes, size_t length) {
  volatile uint8_t* clear = (volatile uint8_t*)bytes;
  for (size_t i = 0; i < length; ++i) clear[i] = 0;
}
static __device__ __noinline__ void keypair(const uint8_t seed[32], uint8_t secret[64], uint8_t public_key[32],
                                            ExpandedScratch& s) {
  hash_init(s.hash); hash_absorb(s.hash, seed, 32); hash_finish(s.hash, secret);
  secret[0] &= 248; secret[31] &= 127; secret[31] |= 64;
  ref10::ge_scalarmult_base(&s.point, secret);
  ref10::ge_p3_tobytes(public_key, &s.point);
  erase(&s, sizeof(s));
}
static __device__ __noinline__ void sign_expanded(const uint8_t secret[64], const uint8_t public_key[32],
                                                  const uint8_t* message, size_t message_len,
                                                  uint8_t signature[64], ExpandedScratch& s) {
  hash_init(s.hash); hash_absorb(s.hash, secret + 32, 32);
  hash_absorb(s.hash, message, message_len); hash_finish(s.hash, s.nonce);
  reduce(s.nonce);  // r < L < 2^253, as ge_scalarmult_base requires
  ref10::ge_scalarmult_base(&s.point, s.nonce); ref10::ge_p3_tobytes(signature, &s.point);
  hash_init(s.hash); hash_absorb(s.hash, signature, 32); hash_absorb(s.hash, public_key, 32);
  hash_absorb(s.hash, message, message_len); hash_finish(s.hash, s.challenge);
  reduce(s.challenge);
  for (unsigned i = 0; i < 64; ++i) s.product[i] = i < 32 ? s.nonce[i] : 0;
  for (unsigned i = 0; i < 32; ++i)
    for (unsigned j = 0; j < 32; ++j) s.product[i+j] += s.challenge[i] * (u64)secret[j];
  modL(signature + 32, s.product);
  erase(&s, sizeof(s));
}
} // namespace tc::crypto::ed25519
