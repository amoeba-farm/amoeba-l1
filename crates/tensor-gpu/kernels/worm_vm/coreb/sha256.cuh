#pragma once
// A portable SHA-256 for the Core B embedding of Worm VM v2: one code path on the host
// (g++ differential tests) and the device (the sink). No endianness or alignment
// assumptions; FIPS 180-4. The compression is out of line on the device (one copy of the
// code), fully unrolled with the message schedule in 16 registers; sha_add compresses whole
// 64-byte blocks straight from the input and buffers only a partial block (the byte-at-a-time
// buffer was most of the cost on one GPU thread: about 7 us a block on the 9 December card run).
#include "../worm_abi.cuh"

#if defined(__CUDACC__) && !defined(TC_WORM_VM_HOST_ONLY)
#define SHA_FN __host__ __device__ inline __noinline__
#else
#define SHA_FN inline
#endif
// Full unrolling where the compiler takes it (nvcc's pragma; GCC's own spelling; else none).
#if defined(__CUDACC__)
#define COREB_UNROLL _Pragma("unroll")
#elif defined(__GNUC__) && !defined(__clang__)
#define COREB_UNROLL _Pragma("GCC unroll 64")
#else
#define COREB_UNROLL
#endif

namespace tc_worm::coreb {

struct Sha {
    uint32_t h[8];
    uint8_t block[64];
    uint32_t fill;
    uint64_t total;
};

#ifdef __CUDA_ARCH__
__device__ __constant__ static const uint32_t SHA_K[64] = {
#else
static const uint32_t SHA_K[64] = {
#endif
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

WORM_FN uint32_t sha_rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

// The big-endian word at p (any alignment).
WORM_FN uint32_t sha_word(const uint8_t *p) {
#ifdef __CUDA_ARCH__
    if (!(reinterpret_cast<uintptr_t>(p) & 3)) {
        const uint32_t x = *reinterpret_cast<const uint32_t *>(p);
        return __byte_perm(x, 0, 0x0123);
    }
#endif
    return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | uint32_t(p[3]);
}

// One 64-byte block into the chaining value hs[8].
SHA_FN void sha_compress(uint32_t *hs, const uint8_t *p) {
    uint32_t w[16];
    COREB_UNROLL
    for (unsigned i = 0; i < 16; ++i)
        w[i] = sha_word(p + 4 * i);
    uint32_t a = hs[0], b = hs[1], c = hs[2], d = hs[3], e = hs[4], f = hs[5], g = hs[6], h = hs[7];
    COREB_UNROLL
    for (unsigned i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            const uint32_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
            const uint32_t s0 = sha_rotr(x, 7) ^ sha_rotr(x, 18) ^ (x >> 3);
            const uint32_t s1 = sha_rotr(y, 17) ^ sha_rotr(y, 19) ^ (y >> 10);
            wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
        }
        const uint32_t t1 = h + (sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25)) +
                            ((e & f) ^ (~e & g)) + SHA_K[i] + wi;
        const uint32_t t2 = (sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22)) +
                            ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    hs[0] += a; hs[1] += b; hs[2] += c; hs[3] += d;
    hs[4] += e; hs[5] += f; hs[6] += g; hs[7] += h;
}

WORM_FN void sha_block(Sha &s, const uint8_t *p) { sha_compress(s.h, p); }

WORM_FN void sha_begin(Sha &s) {
    const uint32_t init[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (unsigned i = 0; i < 8; ++i)
        s.h[i] = init[i];
    s.fill = 0;
    s.total = 0;
}

// n (< 64) bytes from p into the block at `at`: eight loads at a time before their stores, so a
// thread waits on memory once per eight bytes, not once per byte.
WORM_FN void sha_copy(uint8_t *dst, const uint8_t *p, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint8_t b0 = p[i], b1 = p[i + 1], b2 = p[i + 2], b3 = p[i + 3];
        const uint8_t b4 = p[i + 4], b5 = p[i + 5], b6 = p[i + 6], b7 = p[i + 7];
        dst[i] = b0; dst[i + 1] = b1; dst[i + 2] = b2; dst[i + 3] = b3;
        dst[i + 4] = b4; dst[i + 5] = b5; dst[i + 6] = b6; dst[i + 7] = b7;
    }
    for (; i < n; ++i)
        dst[i] = p[i];
}

// The same bytes as feeding the data one byte at a time: the partial block first, then whole
// blocks straight from the input, then the rest into the buffer.
WORM_FN void sha_add(Sha &s, const void *data, uint64_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    s.total += len;
    if (s.fill) {
        const uint32_t take = len < 64 - s.fill ? uint32_t(len) : 64 - s.fill;
        sha_copy(s.block + s.fill, p, take);
        s.fill += take;
        if (s.fill < 64)
            return;
        p += take;
        len -= take;
        sha_compress(s.h, s.block);
        s.fill = 0;
    }
    while (len >= 64) {
        sha_compress(s.h, p);
        p += 64;
        len -= 64;
    }
    sha_copy(s.block, p, uint32_t(len));
    s.fill = uint32_t(len);
}
// v's n low bytes, little-endian (n <= 8): straight into the block, no buffer in between.
WORM_FN void sha_add_le(Sha &s, uint64_t v, uint32_t n) {
    s.total += n;
    if (s.fill + n <= 64) {
        for (uint32_t i = 0; i < n; ++i)
            s.block[s.fill + i] = uint8_t(v >> (8 * i));
        s.fill += n;
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            s.block[s.fill++] = uint8_t(v >> (8 * i));
            if (s.fill == 64) {
                sha_compress(s.h, s.block);
                s.fill = 0;
            }
        }
    }
    if (s.fill == 64) {
        sha_compress(s.h, s.block);
        s.fill = 0;
    }
}

WORM_FN void sha_end(Sha &s, uint8_t out[32]) {
    const uint64_t bits = s.total * 8;
    s.block[s.fill++] = 0x80;
    if (s.fill > 56) {
        while (s.fill < 64)
            s.block[s.fill++] = 0;
        sha_compress(s.h, s.block);
        s.fill = 0;
    }
    while (s.fill < 56)
        s.block[s.fill++] = 0;
    for (unsigned i = 0; i < 8; ++i)
        s.block[56 + i] = uint8_t(bits >> (56 - 8 * i));
    sha_compress(s.h, s.block);
    s.fill = 0;
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < 4; ++j)
            out[4 * i + j] = uint8_t(s.h[i] >> (24 - 8 * j));
}

// sha256 of a NUL-free ASCII domain followed by the data, as the specification hashes
// (no padding, no length prefix).
WORM_FN void sha_text(Sha &s, const char *text) {
    uint64_t n = 0;
    while (text[n])
        ++n;
    sha_add(s, text, n);
}

WORM_FN bool bytes_equal(const uint8_t *a, const uint8_t *b, uint32_t n) {
    uint8_t d = 0;
    for (uint32_t i = 0; i < n; ++i)
        d |= a[i] ^ b[i];
    return d == 0;
}
WORM_FN bool bytes_zero(const uint8_t *a, uint32_t n) {
    uint8_t d = 0;
    for (uint32_t i = 0; i < n; ++i)
        d |= a[i];
    return d == 0;
}
WORM_FN void bytes_copy(uint8_t *dst, const uint8_t *src, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i)
        dst[i] = src[i];
}
WORM_FN void bytes_fill(uint8_t *dst, uint8_t v, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i)
        dst[i] = v;
}
// Lexicographic unsigned byte order (the spec's digest comparison).
WORM_FN int bytes_cmp(const uint8_t *a, const uint8_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i)
        if (a[i] != b[i])
            return a[i] < b[i] ? -1 : 1;
    return 0;
}

} // namespace tc_worm::coreb
