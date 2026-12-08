#pragma once
#include "../crypto/falcon_verify.cuh"
#include "../crypto/falcon_fast.cuh"

#if TC_PACKED_PENDING_REPLACE
#include "../engine/lanes.cuh"
#endif

namespace tc::parallel {
// The scalar decoder writes only the two polynomials needed by the warp.
template<class Scratch>
static __device__ __noinline__ bool falcon_hash_decode(const uint8_t* message, size_t message_len,
    const uint8_t* signature, size_t length, Scratch& s) {
  using namespace crypto::falcon;
  if (length < 2 || length > SIGNATURE_MAX_BYTES || signature[0] != 0xb9 ||
      !fast::comp_decode_fast(s.signature, signature + 2, length - 2)) return false;
  if (message_len == 104 || message_len == 136 || message_len == 168)
    fast::hash_auth_frame(message, message_len, signature[1], s.point);
  else
    fast::shake256_hash_to_point_fast(message, message_len, signature[1], s.point,
                                      reinterpret_cast<uint8_t*>(s.product));
  return true;
}

template<class Scratch>
static __device__ __noinline__ bool falcon_ntt_norm(const uint8_t* key, Scratch& s) {
  // Each warp owns both polynomial buffers through the inverse transform.
#if TC_PACKED_PENDING_REPLACE
  auto& tile = engine::range_workspace.falcon_tile;
#else
  __shared__ uint16_t tile[8][2 * crypto::falcon::DEGREE];
#endif
  unsigned warp = threadIdx.x / 32;
  if (warp < 8)
    return crypto::falcon::fast::warp_norm(key, s.signature, s.point, tile[warp], tile[warp] + crypto::falcon::DEGREE);
  // The finishing warp reads each s2 coefficient once before converting it
  // to a residue. Its own input buffer can hold the transform for large CTAs.
  if constexpr (Scratch::SHARED_KEY_POINT)
    return crypto::falcon::fast::warp_norm(key, s.signature, s.point,
        reinterpret_cast<uint16_t*>(s.signature), s.product);
  return crypto::falcon::fast::warp_norm(key, s.signature, s.point, s.key, s.product);
}

// One full warp, identical inputs in every lane, one disjoint scratch per job.
// Non-auth callers may verify any salt version supported by det512.
template<class Scratch>
static __device__ __noinline__ bool falcon_verify_warp(const uint8_t* key, size_t key_len,
    const uint8_t* message, size_t message_len, const uint8_t* signature, size_t signature_len,
    Scratch& s) {
  if (key_len != crypto::falcon::PUBLIC_BYTES) return false;
  int decoded = 0;
  if (!(threadIdx.x & 31)) decoded = falcon_hash_decode(message, message_len, signature, signature_len, s);
  __syncwarp();
  return __shfl_sync(0xffffffffu, decoded, 0) && falcon_ntt_norm(key, s);
}
} // namespace tc::parallel
