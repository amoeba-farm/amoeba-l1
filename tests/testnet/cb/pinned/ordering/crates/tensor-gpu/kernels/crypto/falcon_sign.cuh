#pragma once
#include "falcon_verify.cuh"
#include "falcon_sign_arithmetic.cuh"

namespace tc::crypto::falcon {
constexpr uint32_t PRIVATE_BYTES = 1281;
struct SignScratch {
  int8_t f[DEGREE], g[DEGREE], F[DEGREE], G[DEGREE];
  uint16_t point[DEGREE];
  int16_t signature[DEGREE];
  uint64_t workspace[9 * DEGREE]; // Upstream sign_dyn requires 72*N bytes.
};
TC_FN void clear_sign_scratch(SignScratch& s) {
  volatile uint8_t* bytes = (volatile uint8_t*)&s;
  for (size_t i = 0; i < sizeof(s); ++i) bytes[i] = 0;
}

// Four FFT basis polynomials plus the (logn+1)*N LDL tree: 57,344 bytes.
// The SHAKE prefix is secret too. Keeping it after logn || encoded key saves
// nine Keccak permutations per signature without changing the RNG transcript.
struct alignas(16) ExpandedKey {
  fpr values[(9 + 5) * DEGREE];
  Shake256 rng_prefix;
  uint32_t ready;
  uint32_t padding[3];
};
static_assert(sizeof(ExpandedKey) == 57568 && sizeof(ExpandedKey) % 16 == 0,
              "expanded Falcon key vector-copy stride");
TC_FN void clear_expanded(ExpandedKey& key) {
  volatile uint8_t* bytes = (volatile uint8_t*)&key;
  for (size_t i = 0; i < sizeof(key); ++i) bytes[i] = 0;
}

// Exact det512 v0 transcript from the pinned deterministic512.c. Key provision
// is setup; every message hash, sampler, signature and encoding runs on the GPU.
// Compressed signing reports an encoding failure; it does not change the RNG,
// float mode or signature scheme to manufacture a successful result.
// Several lanes of one warp may sign at once since the tree sampling has no
// recursion (merged with its build guard against call-graph
// cycles): compiled as relocatable code, the recursive form gave a wrong
// signature with two lanes of a warp and hung with four (11 November). The
// runtime's signers still sign one a warp (defence in depth, at no
// cost).
static __device__ __noinline__ size_t sign(const uint8_t* key, size_t key_len,
                             const uint8_t* message, size_t message_len,
                             uint8_t* output, size_t capacity, SignScratch& s) {
  if (key_len != PRIVATE_BYTES || key[0] != 0x59 || capacity < SIGNATURE_MAX_BYTES) return 0;
  size_t used = 1;
  const uint32_t widths[] = {6, 6, 8}; // Pinned max_fg_bits[9], max_FG_bits[9].
  int8_t* parts[] = {s.f, s.g, s.F};
  for (uint32_t i = 0; i < 3; ++i) {
    auto n = trim_i8_decode(parts[i], 9, widths[i], key + used, key_len - used);
    if (!n) { clear_sign_scratch(s); return 0; }
    used += n;
  }
  if (used != key_len || !complete_private(s.G, s.f, s.g, s.F, 9, (uint8_t*)s.workspace)) {
    clear_sign_scratch(s); return 0;
  }
  Shake256 rng, hash;
  const uint8_t logn = 9;
  shake_init(rng); shake_absorb(rng, &logn, 1);
  shake_absorb(rng, key, key_len); shake_absorb(rng, message, message_len); shake_flip(rng);
  uint8_t salt[40] = {};
  salt[1] = 9;
  const uint8_t domain[] = "FALCON_DET";
  for (unsigned i = 0; i < sizeof(domain) - 1; ++i) salt[2 + i] = domain[i];
  shake_init(hash); shake_absorb(hash, salt, sizeof(salt));
  shake_absorb(hash, message, message_len); shake_flip(hash);
  for (uint32_t i = 0; i < DEGREE;) {
    uint32_t w = uint32_t(shake_byte(hash)) << 8;
    w |= shake_byte(hash);
    if (w < 61445) s.point[i++] = uint16_t(w % Q);
  }
  sign_dyn(s.signature, &rng, s.f, s.g, s.F, s.G, s.point, 9, (uint8_t*)s.workspace);
  output[0] = 0xb9; output[1] = 0;
  auto length = comp_encode(output + 2, SIGNATURE_MAX_BYTES - 2, s.signature, 9);
  clear_sign_scratch(s);
  volatile uint8_t* rng_bytes = (volatile uint8_t*)&rng;
  for (size_t i = 0; i < sizeof(rng); ++i) rng_bytes[i] = 0;
  return length ? length + 2 : 0;
}

// Caller-owned device storage only; never put ExpandedKey on a thread's stack.
// As with sign(), decode/complete_private validates the encoded private key.
// Publish the completed key before any sign_expanded readers can use it.
static __device__ __noinline__ bool expand_private(const uint8_t* key, size_t key_len,
                                                  ExpandedKey& out, SignScratch& s) {
  clear_expanded(out);
  if (key_len != PRIVATE_BYTES || key[0] != 0x59) { clear_sign_scratch(s); return false; }
  size_t used = 1;
  const uint32_t widths[] = {6, 6, 8};
  int8_t* parts[] = {s.f, s.g, s.F};
  for (uint32_t i = 0; i < 3; ++i) {
    auto n = trim_i8_decode(parts[i], 9, widths[i], key + used, key_len - used);
    if (!n) { clear_sign_scratch(s); return false; }
    used += n;
  }
  if (used != key_len || !complete_private(s.G, s.f, s.g, s.F, 9, (uint8_t*)s.workspace)) {
    clear_sign_scratch(s); return false;
  }
  expand_privkey(out.values, s.f, s.g, s.F, s.G, 9, (uint8_t*)s.workspace);
  const uint8_t logn = 9;
  shake_init(out.rng_prefix); shake_absorb(out.rng_prefix, &logn, 1);
  shake_absorb(out.rng_prefix, key, key_len);
  out.ready = 1;
  clear_sign_scratch(s);
  return true;
}

static __device__ __noinline__ size_t sign_expanded(const ExpandedKey& key,
                             const uint8_t* message, size_t message_len,
                             uint8_t* output, size_t capacity, SignScratch& s) {
  if (!key.ready || capacity < SIGNATURE_MAX_BYTES) { clear_sign_scratch(s); return 0; }
  Shake256 rng, hash;
  rng = key.rng_prefix;
  shake_absorb(rng, message, message_len); shake_flip(rng);
  uint8_t salt[40] = {};
  salt[1] = 9;
  const uint8_t domain[] = "FALCON_DET";
  for (unsigned i = 0; i < sizeof(domain) - 1; ++i) salt[2 + i] = domain[i];
  shake_init(hash); shake_absorb(hash, salt, sizeof(salt));
  shake_absorb(hash, message, message_len); shake_flip(hash);
  for (uint32_t i = 0; i < DEGREE;) {
    uint32_t w = uint32_t(shake_byte(hash)) << 8;
    w |= shake_byte(hash);
    if (w < 61445) s.point[i++] = uint16_t(w % Q);
  }
  sign_tree(s.signature, &rng, key.values, s.point, 9, (uint8_t*)s.workspace);
  output[0] = 0xb9; output[1] = 0;
  auto length = comp_encode(output + 2, SIGNATURE_MAX_BYTES - 2, s.signature, 9);
  clear_sign_scratch(s);
  volatile uint8_t* rng_bytes = (volatile uint8_t*)&rng;
  for (size_t i = 0; i < sizeof(rng); ++i) rng_bytes[i] = 0;
  return length ? length + 2 : 0;
}
} // namespace tc::crypto::falcon
