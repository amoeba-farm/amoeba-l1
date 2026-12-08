#pragma once
#include "falcon_arithmetic.cuh"
#include "shake.cuh"

namespace tc::crypto::falcon {
constexpr uint32_t PUBLIC_BYTES = 897, SIGNATURE_MAX_BYTES = 713, DEGREE = 512;
struct VerifyScratch {
  static constexpr bool SHARED_KEY_POINT = false;
  uint16_t key[DEGREE], point[DEGREE], product[DEGREE];
  int16_t signature[DEGREE];
};

// A queued row keeps its point and signature until the NTT warp takes it.
// A scalar fallback consumes its decoded key before hashing into those bytes.
struct RowVerifyScratch {
  static constexpr bool SHARED_KEY_POINT = true;
  union { uint16_t key[DEGREE], point[DEGREE]; };
  uint16_t product[DEGREE];
  int16_t signature[DEGREE];
};

// Algorand det512 compressed format, not randomized/padded Falcon. The full
// signed message is hashed on the GPU. Public-input rejection sampling follows
// upstream's compressed verification path; no signing secret is handled here.
template<class Scratch>
static __device__ __noinline__ bool verify(const uint8_t* key, size_t key_len, const uint8_t* message, size_t message_len,
                  const uint8_t* signature, size_t signature_len, Scratch& scratch) {
  if (key_len != PUBLIC_BYTES || signature_len < 2 || signature_len > SIGNATURE_MAX_BYTES ||
      key[0] != 0x09 || signature[0] != 0xb9) return false;
  if (modq_decode(scratch.key, 9, key + 1, key_len - 1) != key_len - 1) return false;
  auto used = comp_decode(scratch.signature, 9, signature + 2, signature_len - 2);
  if (!used || used != signature_len - 2) return false;

  if constexpr (Scratch::SHARED_KEY_POINT) {
    to_ntt_monty(scratch.key, 9);
    for (unsigned i = 0; i < DEGREE; ++i) {
      const int32_t z = scratch.signature[i];
      scratch.product[i] = uint16_t(z < 0 ? z + int32_t(Q) : z);
    }
    mq_NTT(scratch.product, 9);
    mq_poly_montymul_ntt(scratch.product, scratch.key, 9);
    mq_iNTT(scratch.product, 9);
  }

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
  if constexpr (Scratch::SHARED_KEY_POINT) {
    // The same centered residual and saturating norm as verify_raw. Its
    // product survives SHAKE and the point now occupies the dead key buffer.
    mq_poly_sub(scratch.product, scratch.point, 9);
    auto* residual = reinterpret_cast<int16_t*>(scratch.product);
    for (unsigned i = 0; i < DEGREE; ++i) {
      const int32_t z = scratch.product[i];
      residual[i] = int16_t(z > int32_t(Q / 2) ? z - int32_t(Q) : z);
    }
    return is_short(residual, scratch.signature, 9);
  } else {
    to_ntt_monty(scratch.key, 9);
    return verify_raw(scratch.point, scratch.signature, scratch.key, 9,
                      (uint8_t*)scratch.product) != 0;
  }
}
} // namespace tc::crypto::falcon
