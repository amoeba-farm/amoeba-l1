#pragma once

#include "worm_luts.cuh"
#include <string.h>

namespace tc_worm {

// Both addresses are naturally aligned. memcpy also permits copying the object
// representation of ABI records and byte buffers without type-punning.
WORM_FN void copy_word64(void *dst, const void *src) {
#ifdef __CUDA_ARCH__
    dst = __builtin_assume_aligned(dst, 8);
    src = __builtin_assume_aligned(src, 8);
#endif
    memcpy(dst, src, sizeof(uint64_t));
}

WORM_FN uint64_t load_le(const uint8_t *p, unsigned bytes) {
    uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i)
        value |= uint64_t(p[i]) << (8 * i);
    return value;
}

WORM_FN void store_le(uint8_t *p, unsigned bytes, uint64_t value) {
    for (unsigned i = 0; i < bytes; ++i)
        p[i] = uint8_t(value >> (8 * i));
}

// Convert a two's-complement bit string without an out-of-range signed cast.
WORM_FN int64_t signed64(uint64_t x) { return x <= INT64_MAX ? int64_t(x) : -1 - int64_t(~x); }
WORM_FN int32_t signed32(uint32_t x) { return x <= INT32_MAX ? int32_t(x) : -1 - int32_t(~x); }
WORM_FN int32_t signed_byte(uint8_t x) { return int32_t(x ^ 128) - 128; }

WORM_FN uint64_t sar64(uint64_t bits, unsigned k) {
    k &= 63;
    if (!k)
        return bits;
    const uint64_t fill = uint64_t(0) - (bits >> 63);
    return (bits >> k) | (fill << (64 - k));
}
WORM_FN int32_t sar32(int32_t value, unsigned k) {
    k &= 31;
    if (!k)
        return value;
    const uint32_t bits = uint32_t(value);
    const uint32_t fill = 0u - (bits >> 31);
    return signed32((bits >> k) | (fill << (32 - k)));
}

struct Memory {
    const uint8_t *context, *weights;
    uint8_t *state, *scratch;
    uint32_t weights_len, state_len, scratch_len;
};

struct Span {
    const uint8_t *read;
    uint8_t *write;
    uint32_t region, offset, len;
};

// Displacements come from an i32 immediate or a scaled u16 index (§3, §5.4).
WORM_FN Status resolve(const Memory &mem, uint64_t address, int64_t displacement, uint64_t len,
                       unsigned alignment, bool require_rw, Span &span) {
    if (address > UINT32_MAX)
        return Status::FAULT_MEM_OOB;
    const uint32_t region = uint32_t(address >> 30);
    const int64_t offset = int64_t(address & 0x3fffffff) + displacement;
    const uint32_t size = region == 0   ? uint32_t(sizeof(WormContext))
                          : region == 1 ? mem.weights_len
                          : region == 2 ? mem.state_len
                                        : mem.scratch_len;
    if (offset < 0 || uint64_t(offset) > size || len > size - uint64_t(offset) ||
        (uint64_t(offset) & (alignment - 1)))
        return Status::FAULT_MEM_OOB;
    if (require_rw && region < 2)
        return Status::FAULT_MEM_RO;
    uint8_t *rw = region == 2 ? mem.state : region == 3 ? mem.scratch : nullptr;
    const uint8_t *ro = region == 0 ? mem.context : region == 1 ? mem.weights : rw;
    span = {ro ? ro + offset : nullptr, rw ? rw + offset : nullptr, region, uint32_t(offset),
            uint32_t(len)};
    return Status::OK;
}

WORM_FN bool overlaps(const Span &a, const Span &b) {
    return a.region == b.region && a.len && b.len && a.offset < b.offset + b.len &&
           b.offset < a.offset + a.len;
}

struct Charge {
    uint64_t cost;
    Status pending;
};

WORM_FN Charge precompile_charge(PrecompileId id, const uint64_t *r) {
    // For intervals starting at zero or one, unsigned upper bounds reject all
    // negative i64 bit strings as well. Compute only after checking the bounds.
    switch (id) {
    case PrecompileId::MATMUL_I8:
        if (r[4] >= 1 && r[4] <= 256 && r[5] >= 1 && r[5] <= 256 && r[6] >= 1 && r[6] <= 4096 &&
            r[7] <= 31)
            return {(r[4] * r[5] * r[6] + 63) / 64, Status::OK};
        break;
    case PrecompileId::LUT_ACT:
        if (r[2] <= INT64_MAX && r[3] <= 4)
            return {r[2] ? (r[2] + 7) / 8 : 1, Status::OK};
        break;
    case PrecompileId::SOFTMAX_Q:
        if (r[3] >= 1 && r[3] <= 256 && r[4] <= 31)
            return {4 * r[3], Status::OK};
        break;
    case PrecompileId::TREE_EVAL:
        if (r[3] >= 1 && r[3] <= 16)
            return {2 * r[3], Status::OK};
        break;
    }
    return {1, Status::FAULT_ARGUMENT};
}

struct Workers {
    unsigned lane, count;
    WORM_FN void sync() const {
#ifdef __CUDA_ARCH__
        if (count == 32)
            __syncwarp();
#endif
    }
};

WORM_FN uint8_t dot_i8(const uint8_t *a, const uint8_t *b, unsigned k, unsigned shift) {
    int32_t acc = 0;
    unsigned i = 0;
#ifdef __CUDA_ARCH__
    if (((uintptr_t(a) | uintptr_t(b)) & 3) == 0) {
#pragma unroll 4
        for (; i + 4 <= k; i += 4) {
            int32_t lhs, rhs;
            memcpy(&lhs, __builtin_assume_aligned(a + i, 4), 4);
            memcpy(&rhs, __builtin_assume_aligned(b + i, 4), 4);
            acc = __dp4a(lhs, rhs, acc);
        }
    } else {
#pragma unroll 4
        for (; i + 4 <= k; i += 4) {
            const int32_t lhs = signed32(uint32_t(load_le(a + i, 4)));
            const int32_t rhs = signed32(uint32_t(load_le(b + i, 4)));
            acc = __dp4a(lhs, rhs, acc);
        }
    }
#endif
    for (; i < k; ++i)
        acc += signed_byte(a[i]) * signed_byte(b[i]);
    const int32_t q = sar32(acc, shift);
    return uint8_t(q < -128 ? -128 : q > 127 ? 127 : q);
}

#ifdef __CUDA_ARCH__
__device__ __forceinline__ void matmul_i8_warp(const Span &a, const Span &b, const Span &c,
                                               unsigned n, unsigned k, unsigned shift) {
    for (unsigned i = threadIdx.x; i < c.len; i += 32)
        c.write[i] = dot_i8(a.read + (i / n) * k, b.read + (i % n) * k, k, shift);
}
#endif

WORM_FN Status matmul_i8(const Memory &mem, const uint64_t *r, Workers workers) {
    Span a, b, c;
    const unsigned m = unsigned(r[4]), n = unsigned(r[5]), k = unsigned(r[6]);
    const unsigned shift = unsigned(r[7]);
    Status s = resolve(mem, r[1], 0, m * k, 1, false, a);
    if (s != Status::OK)
        return s;
    s = resolve(mem, r[2], 0, n * k, 1, false, b);
    if (s != Status::OK)
        return s;
    s = resolve(mem, r[3], 0, m * n, 1, true, c);
    if (s != Status::OK)
        return s;
    if (overlaps(a, c) || overlaps(b, c))
        return Status::FAULT_ARGUMENT;
#ifdef __CUDA_ARCH__
    if (workers.count == 32) {
        matmul_i8_warp(a, b, c, n, k, shift);
        return Status::OK;
    }
#endif
    (void)workers;
    for (unsigned i = 0; i < m * n; ++i)
        c.write[i] = dot_i8(a.read + (i / n) * k, b.read + (i % n) * k, k, shift);
    return Status::OK;
}

WORM_FN Status lut_act(const Memory &mem, const uint64_t *r, Workers w, int8_t *cache) {
    Span vec;
    const Status s = resolve(mem, r[1], 0, r[2], 1, true, vec);
    if (s != Status::OK)
        return s;
    const int8_t *row = LUT_ACT[r[3]];
    if (cache) {
        for (unsigned i = 8 * w.lane; i < 256; i += 8 * w.count) {
            // The table's element type only requires byte alignment.
            if ((uintptr_t(row) & 7) == 0)
                copy_word64(cache + i, row + i);
            else
                memcpy(cache + i, row + i, 8);
        }
        w.sync();
        row = cache;
    }
    for (unsigned i = w.lane; i < vec.len; i += w.count)
        vec.write[i] = uint8_t(row[vec.read[i] ^ 128]);
    return Status::OK;
}

WORM_FN Status softmax_q(const Memory &mem, const uint64_t *r, Workers workers) {
    Span in, out;
    const unsigned len = unsigned(r[3]), shift = unsigned(r[4]);
    Status s = resolve(mem, r[1], 0, len, 1, false, in);
    if (s != Status::OK)
        return s;
    s = resolve(mem, r[2], 0, len * 2, 2, true, out);
    if (s != Status::OK)
        return s;
    if (overlaps(in, out))
        return Status::FAULT_ARGUMENT;
    int32_t h = -128;
    for (unsigned i = workers.lane; i < len; i += workers.count) {
        const int32_t x = signed_byte(in.read[i]);
        if (x > h)
            h = x;
    }
#ifdef __CUDA_ARCH__
    if (workers.count == 32) {
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            h = max(h, __shfl_xor_sync(0xffffffff, h, offset));
    }
#endif
    uint32_t sum = 0;
    for (unsigned i = workers.lane; i < len; i += workers.count)
        sum += EXP2_LUT[uint32_t(h - signed_byte(in.read[i])) >> shift];
#ifdef __CUDA_ARCH__
    // len <= 256 and every weight <= 65535: every reduction order has the
    // same exact sum (at most 16,776,960). The maximal input gives a nonzero weight.
    if (workers.count == 32) {
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
#endif
    for (unsigned i = workers.lane; i < len; i += workers.count) {
        const uint32_t weight = EXP2_LUT[uint32_t(h - signed_byte(in.read[i])) >> shift];
        store_le(out.write + 2 * i, 2, weight * 65535u / sum);
    }
    return Status::OK;
}

WORM_FN Status tree_eval(const Memory &mem, const uint64_t *r, uint64_t &value) {
    Span node, feature;
    Status s = resolve(mem, r[1], 0, 0, 4, false, feature);
    if (s != Status::OK)
        return s;
    s = resolve(mem, r[2], 0, 0, 4, false, node);
    if (s != Status::OK)
        return s;
    unsigned index = 0;
    for (unsigned decisions = 0;; ++decisions) {
        s = resolve(mem, r[2], 16 * index, 16, 4, false, node);
        if (s != Status::OK)
            return s;
        const unsigned flags = unsigned(load_le(node.read + 2, 2));
        if (flags == 1) {
            value = uint64_t(signed32(uint32_t(load_le(node.read + 12, 4))));
            return Status::OK;
        }
        if (flags != 0 || decisions == r[3])
            return Status::FAULT_ARGUMENT;
        s = resolve(mem, r[1], int64_t(4 * load_le(node.read, 2)), 4, 4, false, feature);
        if (s != Status::OK)
            return s;
        const int32_t x = signed32(uint32_t(load_le(feature.read, 4)));
        const int32_t threshold = signed32(uint32_t(load_le(node.read + 4, 4)));
        const unsigned child = x <= threshold ? 8 : 10;
        index = unsigned(load_le(node.read + child, 2));
    }
}

WORM_FN Status run_parallel_precompile(PrecompileId id, const Memory &mem, uint64_t *r,
                                       Workers workers, int8_t *lut_cache) {
    Status status;
    switch (id) {
    case PrecompileId::MATMUL_I8:
        status = matmul_i8(mem, r, workers);
        break;
    case PrecompileId::LUT_ACT:
        status = lut_act(mem, r, workers, lut_cache);
        break;
    case PrecompileId::SOFTMAX_Q:
        status = softmax_q(mem, r, workers);
        break;
    default:
        return Status::FAULT_ARGUMENT;
    }
    if (status == Status::OK && !workers.lane)
        r[0] = 0;
    return status;
}

} // namespace tc_worm
