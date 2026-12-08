#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define FF_INLINE __host__ __device__ __forceinline__
#define FF_UNROLL _Pragma("unroll")
#else
#define FF_INLINE inline
#define FF_UNROLL
#endif

namespace tc::crypto::falcon::fast {
constexpr unsigned Degree = 512, Q = 12289, Q0I = 12287, R = 4091, R2 = 10952;
constexpr unsigned NormBound = 34034726, InverseScale = 65536 / Degree;
// Montgomery twiddles R * 7^rev10(i) mod q, in Pornin table order.
// Generate both copies at compile time; the warp may read different roots per lane.
struct Roots {
    uint16_t forward[Degree]{}, inverse[Degree]{};
    constexpr Roots() {
        for (unsigned i = 0; i < Degree; ++i) {
            unsigned f = R, g = R, power = 7, inv = 8778; // 7^-1 mod q
            for (unsigned j = 0; j < 10; ++j) {
                if (i & (512 >> j)) {
                    f = f * power % Q;
                    g = g * inv % Q;
                }
                power = power * power % Q;
                inv = inv * inv % Q;
            }
            forward[i] = f;
            inverse[i] = g;
        }
    }
};
static_assert((7 * 8778) % Q == 1);
inline constexpr Roots host_roots{};
#ifdef __CUDACC__
static __device__ const Roots device_roots{};
#endif
template<bool Inverse>
FF_INLINE unsigned root(unsigned i) {
#ifdef __CUDA_ARCH__
    const auto& t = device_roots;
#else
    const auto& t = host_roots;
#endif
    return Inverse ? t.inverse[i] : t.forward[i];
}

FF_INLINE uint32_t mq_sub(uint32_t a, uint32_t b) {
    uint32_t d = a - b;
    return d + (Q & -(d >> 31));
}
FF_INLINE uint32_t mq_add(uint32_t a, uint32_t b) { return mq_sub(a + b, Q); }
FF_INLINE uint32_t mq_montymul(uint32_t a, uint32_t b) {
    uint32_t z = a * b;
    return mq_sub((z + ((z * Q0I) & 65535u) * Q) >> 16, Q);
}
template<bool Inverse, class T>
FF_INLINE void butterfly(T& lo, T& hi, unsigned twiddle) {
    unsigned a = lo, b = hi;
    if constexpr (Inverse) {
        lo = mq_add(a, b);
        hi = mq_montymul(mq_sub(a, b), twiddle);
    } else {
        b = mq_montymul(b, twiddle);
        lo = mq_add(a, b);
        hi = mq_sub(a, b);
    }
}
// 512 * 14 bits exhaust exactly 896 bytes; no unused tail bits. Fetch only
// bytes belonging to this coefficient (including the last two for index 511).
FF_INLINE unsigned public_coefficient(const uint8_t* body, unsigned i) {
    unsigned bit = 14 * i, shift = bit & 7;
    const uint8_t* p = body + (bit >> 3);
    unsigned bits = (unsigned(p[0]) << 16) | (unsigned(p[1]) << 8);
    if (shift > 2) bits |= p[2];
    return (bits >> (10 - shift)) & 0x3fff;
}
// Read an aligned big-endian word, padding only the last partial word with
// zeros. An offset past the end never forms an out-of-bounds pointer.
FF_INLINE uint32_t decode_word(const uint8_t* p, unsigned off, unsigned len) {
    uint32_t word = 0;
    if (off + 4 <= len) {
        memcpy(&word, __builtin_assume_aligned(p + off, 4), 4);
#ifdef __CUDA_ARCH__
        return __byte_perm(word, 0, 0x0123);
#else
        return __builtin_bswap32(word);
#endif
    }
    for (unsigned j = off; j < len; ++j)
        word |= uint32_t(p[j]) << (24 - 8 * (j - off));
    return word;
}

// The two-word reservoir advances sequentially, with one aligned load per
// 32 consumed bits. A coefficient needs at most 24 bits including its unary
// terminator. The shortest possible body has 512 nine-bit coefficients.
FF_INLINE bool comp_decode_fast(int16_t* s2, const uint8_t* p, size_t len) {
    if (len < Degree * 9 / 8 || len > 711) return false;
    unsigned prefix = -uintptr_t(p) & 3;
    uint32_t left = 0;
    unsigned shift = 0;
    if (prefix) {
        for (unsigned j = 0; j < prefix; ++j) left = (left << 8) | p[j];
        shift = 32 - 8 * prefix;
    } else {
        left = decode_word(p, 0, len);
        prefix = 4;
    }
    uint32_t right = decode_word(p, prefix, len);
    unsigned next = prefix + 4;
    for (unsigned i = 0; i < Degree; ++i) {
#ifdef __CUDA_ARCH__
        uint32_t window = __funnelshift_l(right, left, shift);
#else
        uint32_t window = uint32_t((((uint64_t(left) << 32) | right) << shift) >> 32);
#endif
        uint32_t unary = (window << 8) | 1u; // sentinel keeps clz defined
#ifdef __CUDA_ARCH__
        unsigned high = __clz(unary);
#else
        unsigned high = __builtin_clz(unary);
#endif
        unsigned magnitude = ((window >> 24) & 127) + 128 * high;
        bool negative = (window >> 31) != 0;
        if (magnitude > 2047 || (negative && !magnitude)) return false;
        s2[i] = negative ? -int(magnitude) : int(magnitude);
        shift += 9 + high;
        if (shift >= 32) {
            shift -= 32;
            left = right;
            right = decode_word(p, next, len);
            next += 4;
        }
    }
    unsigned bit = next * 8 + shift - 64;
    unsigned pad = -bit & 7;
    return bit + pad == 8 * len && (p[len - 1] & ((1u << pad) - 1)) == 0;
}

template<unsigned N>
FF_INLINE uint64_t rotl64(uint64_t a) {
    static_assert(N < 64);
    if constexpr (N == 0) return a;
    else {
#ifdef __CUDA_ARCH__
        unsigned lo = N < 32 ? unsigned(a) : unsigned(a >> 32);
        unsigned hi = N < 32 ? unsigned(a >> 32) : unsigned(a);
        return (uint64_t(__funnelshift_l(lo, hi, N & 31)) << 32)
             | __funnelshift_l(hi, lo, N & 31);
#else
        return (a << N) | (a >> (64 - N));
#endif
    }
}
// The corpus, x86 host test and sm_89 all use little-endian words. memcpy
// also supports unaligned messages through the general verifier API.
FF_INLINE uint64_t load64(const uint8_t* p) {
    uint64_t word;
    memcpy(&word, p, sizeof(word));
    return word;
}

struct Keccak {
    uint64_t a0{}, a1{}, a2{}, a3{}, a4{}, a5{}, a6{}, a7{}, a8{}, a9{},
             a10{}, a11{}, a12{}, a13{}, a14{}, a15{}, a16{}, a17{}, a18{},
             a19{}, a20{}, a21{}, a22{}, a23{}, a24{};

    FF_INLINE void permute() {
        constexpr uint64_t rc[] = {
            0x1, 0x8082, 0x800000000000808a, 0x8000000080008000,
            0x808b, 0x80000001, 0x8000000080008081, 0x8000000000008009,
            0x8a, 0x88, 0x80008009, 0x8000000a, 0x8000808b, 0x800000000000008b,
            0x8000000000008089, 0x8000000000008003, 0x8000000000008002,
            0x8000000000000080, 0x800a, 0x800000008000000a, 0x8000000080008081,
            0x8000000000008080, 0x80000001, 0x8000000080008008
        };
        FF_UNROLL
        for (unsigned round = 0; round < 24; ++round) {
            auto c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
            auto c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
            auto c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
            auto c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
            auto c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;
            auto d0 = c4 ^ rotl64<1>(c1), d1 = c0 ^ rotl64<1>(c2);
            auto d2 = c1 ^ rotl64<1>(c3), d3 = c2 ^ rotl64<1>(c4);
            auto d4 = c3 ^ rotl64<1>(c0);
            // Rho and Pi, named by destination. Each row feeds five Chi operations.
            auto b0 = rotl64<0>(a0 ^ d0);
            auto b1 = rotl64<44>(a6 ^ d1);
            auto b2 = rotl64<43>(a12 ^ d2);
            auto b3 = rotl64<21>(a18 ^ d3);
            auto b4 = rotl64<14>(a24 ^ d4);
            auto b5 = rotl64<28>(a3 ^ d3);
            auto b6 = rotl64<20>(a9 ^ d4);
            auto b7 = rotl64<3>(a10 ^ d0);
            auto b8 = rotl64<45>(a16 ^ d1);
            auto b9 = rotl64<61>(a22 ^ d2);
            auto b10 = rotl64<1>(a1 ^ d1);
            auto b11 = rotl64<6>(a7 ^ d2);
            auto b12 = rotl64<25>(a13 ^ d3);
            auto b13 = rotl64<8>(a19 ^ d4);
            auto b14 = rotl64<18>(a20 ^ d0);
            auto b15 = rotl64<27>(a4 ^ d4);
            auto b16 = rotl64<36>(a5 ^ d0);
            auto b17 = rotl64<10>(a11 ^ d1);
            auto b18 = rotl64<15>(a17 ^ d2);
            auto b19 = rotl64<56>(a23 ^ d3);
            auto b20 = rotl64<62>(a2 ^ d2);
            auto b21 = rotl64<55>(a8 ^ d3);
            auto b22 = rotl64<39>(a14 ^ d4);
            auto b23 = rotl64<41>(a15 ^ d0);
            auto b24 = rotl64<2>(a21 ^ d1);
            a0 = b0 ^ (~b1 & b2);
            a1 = b1 ^ (~b2 & b3);
            a2 = b2 ^ (~b3 & b4);
            a3 = b3 ^ (~b4 & b0);
            a4 = b4 ^ (~b0 & b1);
            a5 = b5 ^ (~b6 & b7);
            a6 = b6 ^ (~b7 & b8);
            a7 = b7 ^ (~b8 & b9);
            a8 = b8 ^ (~b9 & b5);
            a9 = b9 ^ (~b5 & b6);
            a10 = b10 ^ (~b11 & b12);
            a11 = b11 ^ (~b12 & b13);
            a12 = b12 ^ (~b13 & b14);
            a13 = b13 ^ (~b14 & b10);
            a14 = b14 ^ (~b10 & b11);
            a15 = b15 ^ (~b16 & b17);
            a16 = b16 ^ (~b17 & b18);
            a17 = b17 ^ (~b18 & b19);
            a18 = b18 ^ (~b19 & b15);
            a19 = b19 ^ (~b15 & b16);
            a20 = b20 ^ (~b21 & b22);
            a21 = b21 ^ (~b22 & b23);
            a22 = b22 ^ (~b23 & b24);
            a23 = b23 ^ (~b24 & b20);
            a24 = b24 ^ (~b20 & b21);
            a0 ^= rc[round];
        }
    }

    FF_INLINE void absorb_block(const uint8_t* p) {
        a0 ^= load64(p + 0);
        a1 ^= load64(p + 8);
        a2 ^= load64(p + 16);
        a3 ^= load64(p + 24);
        a4 ^= load64(p + 32);
        a5 ^= load64(p + 40);
        a6 ^= load64(p + 48);
        a7 ^= load64(p + 56);
        a8 ^= load64(p + 64);
        a9 ^= load64(p + 72);
        a10 ^= load64(p + 80);
        a11 ^= load64(p + 88);
        a12 ^= load64(p + 96);
        a13 ^= load64(p + 104);
        a14 ^= load64(p + 112);
        a15 ^= load64(p + 120);
        a16 ^= load64(p + 128);
    }
    FF_INLINE static void squeeze_word(uint64_t word, uint16_t* point, unsigned& count) {
        FF_UNROLL
        for (unsigned j = 0; j < 4; ++j) {
            unsigned pair = uint16_t(word >> (16 * j));
            unsigned w = ((pair & 255) << 8) | (pair >> 8);
            if (w < 5 * Q && count < Degree) {
                if (w >= 2 * Q) w -= 2 * Q;
                if (w >= 2 * Q) w -= 2 * Q;
                if (w >= Q) w -= Q;
                point[count++] = w;
            }
        }
    }
    FF_INLINE void squeeze_rate(uint16_t* point, unsigned& count) const {
        squeeze_word(a0, point, count);
        squeeze_word(a1, point, count);
        squeeze_word(a2, point, count);
        squeeze_word(a3, point, count);
        squeeze_word(a4, point, count);
        squeeze_word(a5, point, count);
        squeeze_word(a6, point, count);
        squeeze_word(a7, point, count);
        squeeze_word(a8, point, count);
        squeeze_word(a9, point, count);
        squeeze_word(a10, point, count);
        squeeze_word(a11, point, count);
        squeeze_word(a12, point, count);
        squeeze_word(a13, point, count);
        squeeze_word(a14, point, count);
        squeeze_word(a15, point, count);
        squeeze_word(a16, point, count);
    }
};

FF_INLINE uint64_t message_word(const uint8_t* bytes, unsigned i) { return load64(bytes + 8*i); }

// Signed REVOKE, GRANT and 64-byte bodies: absorb the salt and first 96 message bytes. Use
// one permutation site for absorb and squeeze, keeping all 25 lanes live.
FF_INLINE void hash_auth_frame(const uint8_t* msg, size_t len, uint8_t version, uint16_t* point) {
    Keccak s{};
    s.a0 = 0x4e4f434c41460900ull | version; // version, logn, "FALCON"
    s.a1 = 0x5445445full;                   // "_DET", then zeros up to byte 40
    s.a5 = message_word(msg, 0);
    s.a6 = message_word(msg, 1);
    s.a7 = message_word(msg, 2);
    s.a8 = message_word(msg, 3);
    s.a9 = message_word(msg, 4);
    s.a10 = message_word(msg, 5);
    s.a11 = message_word(msg, 6);
    s.a12 = message_word(msg, 7);
    s.a13 = message_word(msg, 8);
    s.a14 = message_word(msg, 9);
    s.a15 = message_word(msg, 10);
    s.a16 = message_word(msg, 11);
    unsigned count = 0;
    bool absorb_tail = true;
    do {
        s.permute();
        if (absorb_tail) {
            s.a0 ^= message_word(msg, 12);
            if (len == 104) {
                s.a1 ^= 0x1f;
            } else {
                s.a1 ^= message_word(msg, 13);
                s.a2 ^= message_word(msg, 14);
                s.a3 ^= message_word(msg, 15);
                s.a4 ^= message_word(msg, 16);
                if (len == 136) {
                    s.a5 ^= 0x1f;
                } else {
                    s.a5 ^= message_word(msg, 17);
                    s.a6 ^= message_word(msg, 18);
                    s.a7 ^= message_word(msg, 19);
                    s.a8 ^= message_word(msg, 20);
                    s.a9 ^= 0x1f;
                }
            }
            s.a16 ^= 1ull << 63;
            absorb_tail = false;
        } else {
            s.squeeze_rate(point, count);
        }
    } while (count < Degree);
}

// Other callers of the warp verifier may hash arbitrary messages. Use the row for padding.
FF_INLINE void shake256_hash_to_point_fast(const uint8_t* msg, size_t len,
                                            uint8_t version, uint16_t* point, uint8_t* block) {
    memset(block, 0, 40);
    block[0] = version;
    block[1] = 9;
    memcpy(block + 2, "FALCON_DET", 10);
    Keccak s{};
    size_t used = 40;
    while (len >= 136 - used) {
        size_t take = 136 - used;
        memcpy(block + used, msg, take);
        s.absorb_block(block);
        s.permute();
        msg += take;
        len -= take;
        used = 0;
    }
    if (len) memcpy(block + used, msg, len);
    used += len;
    memset(block + used, 0, 136 - used);
    block[used] = 0x1f;
    block[135] |= 0x80;
    s.absorb_block(block);
    unsigned count = 0;
    do {
        s.permute();
        s.squeeze_rate(point, count);
    } while (count < Degree);
}

FF_INLINE unsigned residue(int s) { return unsigned(s < 0 ? s + int(Q) : s); }
FF_INLINE unsigned square(int x) { return unsigned(x * x); }
FF_INLINE unsigned s1_square(unsigned point, unsigned unscaled) {
    unsigned w = mq_sub(point, mq_montymul(unscaled, InverseScale));
    return square(int(w) - (w > Q / 2 ? int(Q) : 0));
}
FF_INLINE unsigned clip_lane_norm(unsigned sum) {
    static_assert(16ull * (6144 * 6144 + 2047 * 2047) <= UINT32_MAX);
    static_assert(32ull * (NormBound + 1) <= UINT32_MAX);
    return sum > NormBound ? NormBound + 1 : sum;
}
#ifdef __CUDACC__
constexpr unsigned FullWarp = 0xffffffffu;

// A lane owns eight disjoint butterfly pairs per stage. All 32 lanes finish
// writing a stage before any lane reads its next partners.
template<bool Inverse>
__device__ __forceinline__ void warp_ntt(uint16_t* poly, unsigned lane) {
    #pragma unroll 1
    for (unsigned stage = 0; stage < 9; ++stage) {
        unsigned shift = Inverse ? stage : 8 - stage;
        unsigned half = 1u << shift, groups = (Degree / 2) >> shift;
        #pragma unroll 1
        for (unsigned pair = lane; pair < Degree / 2; pair += 32) {
            unsigned group = pair >> shift;
            unsigned i = pair + group * half;
            butterfly<Inverse>(poly[i], poly[i + half], root<Inverse>(groups + group));
        }
        __syncwarp();
    }
}

__device__ __forceinline__ bool warp_norm(const uint8_t* key, const int16_t* s2,
        const uint16_t* point, uint16_t* x, uint16_t* h) {
    unsigned lane = threadIdx.x & 31;
    bool legal = key[0] == 9;
    unsigned sum = 0;
    #pragma unroll 1
    for (unsigned i = lane; i < Degree; i += 32) {
        unsigned coeff = public_coefficient(key + 1, i);
        legal &= coeff < Q;
        h[i] = coeff;
        int sig = s2[i];
        x[i] = residue(sig);
        sum += square(sig);
    }
    if (!__all_sync(FullWarp, legal)) return false;
    __syncwarp();
    warp_ntt<false>(h, lane);
    warp_ntt<false>(x, lane);
    #pragma unroll 1
    for (unsigned i = lane; i < Degree; i += 32)
        x[i] = mq_montymul(x[i], mq_montymul(h[i], R2));
    __syncwarp();
    warp_ntt<true>(x, lane);
    #pragma unroll 1
    for (unsigned i = lane; i < Degree; i += 32)
        sum += s1_square(point[i], x[i]);
    sum = clip_lane_norm(sum);
    for (unsigned delta = 16; delta; delta >>= 1) sum += __shfl_xor_sync(FullWarp, sum, delta);
    return sum <= NormBound;
}

#endif
} // namespace tc::crypto::falcon::fast
#undef FF_INLINE
#undef FF_UNROLL
