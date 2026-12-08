#pragma once
#include "../tc.cuh"

namespace tc::crypto {
// SHAKE256 / Keccak-f[1600], FIPS 202. Byte ordering is explicit. No host hash
// calls or host-provided prehash can substitute for the device message hash.
static __device__ __constant__ const uint64_t KECCAK_RC[24] = {
  0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull,
  0x8000000080008000ull, 0x000000000000808bull, 0x0000000080000001ull,
  0x8000000080008081ull, 0x8000000000008009ull, 0x000000000000008aull,
  0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
  0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull,
  0x8000000000008003ull, 0x8000000000008002ull, 0x8000000000000080ull,
  0x000000000000800aull, 0x800000008000000aull, 0x8000000080008081ull,
  0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull
};
static __device__ __constant__ const uint8_t KECCAK_ROT[25] = {
  0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43,
  25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14
};
TC_FN uint64_t rol64(uint64_t x, unsigned n) {
  return n == 0 ? x : (x << n) | (x >> (64 - n));
}
TC_FN void keccak_f(uint64_t a[25]) {
  for (unsigned round = 0; round < 24; ++round) {
    uint64_t c[5], d[5], b[25];
    for (unsigned x = 0; x < 5; ++x)
      c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (unsigned x = 0; x < 5; ++x) d[x] = c[(x + 4) % 5] ^ rol64(c[(x + 1) % 5], 1);
    for (unsigned y = 0; y < 5; ++y)
      for (unsigned x = 0; x < 5; ++x)
        b[y + 5 * ((2 * x + 3 * y) % 5)] = rol64(a[x + 5 * y] ^ d[x], KECCAK_ROT[x + 5 * y]);
    for (unsigned y = 0; y < 5; ++y)
      for (unsigned x = 0; x < 5; ++x)
        a[x + 5 * y] = b[x + 5 * y] ^ (~b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
    a[0] ^= KECCAK_RC[round];
  }
}
struct Shake256 {
  uint64_t state[25];
  uint32_t position;
};
TC_FN void shake_init(Shake256& s) { s = {}; }
TC_FN void shake_absorb(Shake256& s, const uint8_t* data, size_t length) {
  for (size_t i = 0; i < length; ++i) {
    s.state[s.position >> 3] ^= uint64_t(data[i]) << (8 * (s.position & 7));
    if (++s.position == 136) { keccak_f(s.state); s.position = 0; }
  }
}
TC_FN void shake_flip(Shake256& s) {
  s.state[s.position >> 3] ^= uint64_t(0x1f) << (8 * (s.position & 7));
  s.state[16] ^= 0x8000000000000000ull;
  keccak_f(s.state); s.position = 0;
}
TC_FN uint8_t shake_byte(Shake256& s) {
  if (s.position == 136) { keccak_f(s.state); s.position = 0; }
  auto p = s.position++;
  return uint8_t(s.state[p >> 3] >> (8 * (p & 7)));
}
} // namespace tc::crypto
