#pragma once
#include "falcon_arithmetic.cuh"
#include "shake.cuh"

namespace tc::crypto::falcon {
constexpr uint32_t PUBLIC_BYTES = 897, SIGNATURE_MAX_BYTES = 713, DEGREE = 512;
struct VerifyScratch {
  uint16_t key[DEGREE], point[DEGREE], product[DEGREE];
  int16_t signature[DEGREE];
};

// Algorand det512 compressed format, not randomized/padded Falcon. The full
// signed message is hashed on the GPU. Public-input rejection sampling follows
// upstream's compressed verification path; no signing secret is handled here.
static __device__ __noinline__ bool verify(const uint8_t* key, size_t key_len, const uint8_t* message, size_t message_len,
                  const uint8_t* signature, size_t signature_len, VerifyScratch& scratch) {
  if (key_len != PUBLIC_BYTES || signature_len < 2 || signature_len > SIGNATURE_MAX_BYTES ||
      key[0] != 0x09 || signature[0] != 0xb9) return false;
  if (modq_decode(scratch.key, 9, key + 1, key_len - 1) != key_len - 1) return false;
  auto used = comp_decode(scratch.signature, 9, signature + 2, signature_len - 2);
  if (!used || used != signature_len - 2) return false;

  uint8_t salt[40] = {};
  salt[0] = signature[1]; salt[1] = 9;
  const uint8_t domain[] = "FALCON_DET";
  for (unsigned i = 0; i < sizeof(domain) - 1; ++i) salt[2 + i] = domain[i];
  Shake256 hash;
  shake_init(hash); shake_absorb(hash, salt, sizeof(salt));
  shake_absorb(hash, message, message_len); shake_flip(hash);
  for (uint32_t i = 0; i < DEGREE;) {
    uint32_t w = uint32_t(shake_byte(hash)) << 8;
    w |= shake_byte(hash);
    if (w < 61445) scratch.point[i++] = uint16_t(w % Q);
  }
  to_ntt_monty(scratch.key, 9);
  return verify_raw(scratch.point, scratch.signature, scratch.key, 9,
                    (uint8_t*)scratch.product) != 0;
}
} // namespace tc::crypto::falcon
