// Part of tc.cuh, included only from there (inside namespace tc).
// SHA-256 (byte, fast and word forms).

// ---- SHA-256 ----------------------------------------------------------------

TC_CONST uint32_t SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

struct Sha256 {
  uint32_t h[8];
  uint8_t buf[64];
  uint32_t fill;
  uint64_t total;
};

TC_FN uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

#if defined(TC_SHA_FAST) && TC_SHA_FAST
// TC_SHA_FAST: the same SHA-256 (same struct, same bytes out) with full
// 64-byte blocks compressed straight from the input (no byte-by-byte copy into the buffer), the
// message schedule in 16 registers and the rounds unrolled; out of line, one copy of the code. The
// dispatching lane hashes on one thread (message ids, leaves, records), where the byte loop of
// sha_update, not the compression, was most of the cost (engine record P4.3: 25.9 -> ~2-3 us a request).
static __device__ __noinline__ void sha_compress(uint32_t* hs, const uint8_t* p) {
  const bool aligned = !(reinterpret_cast<uintptr_t>(p) & 3);
  uint32_t w[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (aligned) {
      const uint32_t x = *reinterpret_cast<const uint32_t*>(p + 4 * i);
      w[i] = x << 24 | (x & 0xff00) << 8 | (x >> 8 & 0xff00) | x >> 24;
    } else {
      w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
    }
  }
  uint32_t a = hs[0], b = hs[1], c = hs[2], d = hs[3], e = hs[4], f = hs[5], g = hs[6], h = hs[7];
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    uint32_t wi;
    if (i < 16) wi = w[i];
    else {
      const uint32_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
      const uint32_t s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3), s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10);
      wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
    }
    const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SHA_K[i] + wi;
    const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  hs[0] += a; hs[1] += b; hs[2] += c; hs[3] += d; hs[4] += e; hs[5] += f; hs[6] += g; hs[7] += h;
}

TC_FN void sha_block(Sha256* s, const uint8_t* p) { sha_compress(s->h, p); }

TC_FN void sha_init(Sha256* s) {
  s->h[0] = 0x6a09e667; s->h[1] = 0xbb67ae85; s->h[2] = 0x3c6ef372; s->h[3] = 0xa54ff53a;
  s->h[4] = 0x510e527f; s->h[5] = 0x9b05688c; s->h[6] = 0x1f83d9ab; s->h[7] = 0x5be0cd19;
  s->fill = 0;
  s->total = 0;
}

TC_FN void sha_update(Sha256* s, const void* data, uint32_t len) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(0, len); TC_LANE_K(len);
#endif
  const uint8_t* p = (const uint8_t*)data;
  s->total += len;
  if (s->fill) {
    while (len && s->fill < 64) { s->buf[s->fill++] = *p++; --len; }
    if (s->fill < 64) return;
    sha_compress(s->h, s->buf); s->fill = 0;
  }
  while (len >= 64) { sha_compress(s->h, p); p += 64; len -= 64; }
  while (len) { s->buf[s->fill++] = *p++; --len; }
}

TC_FN void sha_final(Sha256* s, uint8_t* out) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_FINAL();
#endif
  const uint64_t bits = s->total * 8;
  const uint32_t zeros = (55u + 64u - s->fill) % 64u;  // the byte path's padding: total grows by 1 + zeros + 8
  s->buf[s->fill++] = 0x80;
  if (s->fill > 56) { while (s->fill < 64) s->buf[s->fill++] = 0; sha_compress(s->h, s->buf); s->fill = 0; }
  while (s->fill < 56) s->buf[s->fill++] = 0;
  for (int i = 0; i < 8; i++) s->buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
  sha_compress(s->h, s->buf); s->fill = 0; s->total += 1 + zeros + 8;  // the state as the byte path leaves it
  for (int i = 0; i < 8; i++) {
    out[4 * i] = (uint8_t)(s->h[i] >> 24);
    out[4 * i + 1] = (uint8_t)(s->h[i] >> 16);
    out[4 * i + 2] = (uint8_t)(s->h[i] >> 8);
    out[4 * i + 3] = (uint8_t)s->h[i];
  }
}
#else
TC_FN void sha_block(Sha256* s, const uint8_t* p) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 |
           (uint32_t)p[4 * i + 3];
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
  uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SHA_K[i] + w[i];
    uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
  s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

TC_FN void sha_init(Sha256* s) {
  s->h[0] = 0x6a09e667; s->h[1] = 0xbb67ae85; s->h[2] = 0x3c6ef372; s->h[3] = 0xa54ff53a;
  s->h[4] = 0x510e527f; s->h[5] = 0x9b05688c; s->h[6] = 0x1f83d9ab; s->h[7] = 0x5be0cd19;
  s->fill = 0;
  s->total = 0;
}

TC_FN void sha_update(Sha256* s, const void* data, uint32_t len) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(0, len); TC_LANE_K(len);
#endif
  const uint8_t* p = (const uint8_t*)data;
  s->total += len;
  for (uint32_t i = 0; i < len; i++) {
    s->buf[s->fill++] = p[i];
    if (s->fill == 64) {
      sha_block(s, s->buf);
      s->fill = 0;
    }
  }
}

TC_FN void sha_final(Sha256* s, uint8_t* out) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_FINAL();
#endif
  uint64_t bits = s->total * 8;
  uint8_t pad = 0x80;
  sha_update(s, &pad, 1);
  pad = 0;
  while (s->fill != 56) sha_update(s, &pad, 1);
  uint8_t len[8];
  for (int i = 0; i < 8; i++) len[i] = (uint8_t)(bits >> (56 - 8 * i));
  sha_update(s, len, 8);
  for (int i = 0; i < 8; i++) {
    out[4 * i] = (uint8_t)(s->h[i] >> 24);
    out[4 * i + 1] = (uint8_t)(s->h[i] >> 16);
    out[4 * i + 2] = (uint8_t)(s->h[i] >> 8);
    out[4 * i + 3] = (uint8_t)s->h[i];
  }
}

#endif

#if defined(TC_SHA_WORDS) && TC_SHA_WORDS
// TC_SHA_WORDS (P4.3): SHA-256 of a 32-byte domain followed by
// n bytes, the same 32 bytes as sha_init / sha_update(domain, 32) / sha_update(b, n) / sha_final,
// with each message word read 4 bytes at a time where b is 4-aligned and the schedule in registers
// (sha_update copies byte by byte into a buffer in local memory). Out of line: one copy of the code.
static __device__ __noinline__ void sha_domain_words(const uint8_t* domain, const uint8_t* b, uint32_t n, uint8_t* out) {
  const uint64_t L = 32ull + n;
  const uint64_t blocks = (L + 9 + 63) / 64;
  const bool aligned = !(reinterpret_cast<uintptr_t>(b) & 3);
  uint32_t d[8];
  for (int i = 0; i < 8; ++i)
    d[i] = uint32_t(domain[4 * i]) << 24 | uint32_t(domain[4 * i + 1]) << 16 | uint32_t(domain[4 * i + 2]) << 8 | domain[4 * i + 3];
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  for (uint64_t blk = 0; blk < blocks; ++blk) {
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint64_t k = blk * 64 + 4 * i;
      uint32_t v;
      if (k < 32) v = d[k / 4];
      else if (k + 4 <= L && aligned) {
        const uint32_t x = *reinterpret_cast<const uint32_t*>(b + (k - 32));
        v = x << 24 | (x & 0xff00) << 8 | (x >> 8 & 0xff00) | x >> 24;
      } else {
        v = 0;
        for (uint32_t t = 0; t < 4; ++t) {
          const uint64_t q = k + t;
          const uint32_t byte = q < L ? b[q - 32] : q == L ? 0x80u : 0u;
          v = v << 8 | byte;
        }
      }
      w[i] = v;
    }
    if (blk + 1 == blocks) { w[14] = uint32_t(L * 8 >> 32); w[15] = uint32_t(L * 8); }
    uint32_t a = h[0], bb = h[1], c = h[2], dd = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      uint32_t wi;
      if (i < 16) wi = w[i];
      else {
        const uint32_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
        const uint32_t s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3), s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10);
        wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
      }
      const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SHA_K[i] + wi;
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
      hh = g; g = f; f = e; e = dd + t1; dd = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += dd; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = uint8_t(h[i] >> 24); out[4 * i + 1] = uint8_t(h[i] >> 16); out[4 * i + 2] = uint8_t(h[i] >> 8); out[4 * i + 3] = uint8_t(h[i]);
  }
}
#endif

