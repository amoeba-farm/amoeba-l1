#pragma once
// Building blocks for the tick's phases on a group of lanes (tick_lanes.cuh). G is any type with
//   unsigned rank() const;  unsigned size() const;  void sync() const;
// sync() is a barrier of every lane after which each lane sees the others' writes: in the sink, the
// threads of one block of the execution walk's grid (__syncthreads); in the host self-tests, threads
// with a barrier. Every lane calls each function here with the same arguments, and each function
// returns after a sync with its result visible to (and the same for) every lane. Nothing depends on
// the number of lanes or their timing: work is split by index, combined in index order, and the
// only atomics are integer sums and ors (whose result does not depend on their order).
#include "common.cuh"

namespace tc_worm::coreb {

WORM_FN void lane_add32(uint32_t *p, uint32_t v) {
#ifdef __CUDA_ARCH__
    atomicAdd(p, v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
WORM_FN void lane_add64(uint64_t *p, uint64_t v) {
#ifdef __CUDA_ARCH__
    atomicAdd(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(v));
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
WORM_FN void lane_or32(uint32_t *p, uint32_t v) {
#ifdef __CUDA_ARCH__
    atomicOr(p, v);
#else
    __atomic_fetch_or(p, v, __ATOMIC_RELAXED);
#endif
}
WORM_FN void lane_min32(uint32_t *p, uint32_t v) {
#ifdef __CUDA_ARCH__
    atomicMin(p, v);
#else
    uint32_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < cur && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
#endif
}
// A word other lanes wrote before the last sync (read once, not kept in a register across syncs).
WORM_FN uint32_t lane_read(const uint32_t &v) { return *reinterpret_cast<const volatile uint32_t *>(&v); }

// Chunks a prefix pass splits its range into (each one lane's, in index order): the sink runs the
// lanes on a block of 128 threads.
#ifndef TC_WORM_VM_LANE_PARTS
#define TC_WORM_VM_LANE_PARTS 128
#endif
#ifndef TC_WORM_VM_LANE_RUN
#define TC_WORM_VM_LANE_RUN 16
#endif
constexpr uint32_t LANE_PARTS = TC_WORM_VM_LANE_PARTS;
WORM_FN uint32_t lane_parts(uint32_t n) { return n < LANE_PARTS ? n : LANE_PARTS; }
WORM_FN uint32_t lane_part_lo(uint32_t n, uint32_t parts, uint32_t c) {
    return uint32_t(uint64_t(n) * c / parts);
}

// For i < n in ascending order: weight(i) (a pure function of i: it is called twice), then
// emit(i, before) with `before` the sum of weight(j) for j < i. Returns the sum of all weights.
// Several counts can share one pass packed in the 64-bit weight. `part` holds LANE_PARTS + 1
// words. Three syncs (every lane makes them, whatever n is).
template <class G, class Wt, class Em>
COREB_FN uint64_t lanes_prefix(const G &g, uint32_t n, uint64_t *part, Wt weight, Em emit) {
    const uint32_t R = g.rank(), P = g.size();
    const uint32_t parts = lane_parts(n);
    for (uint32_t c = R; c < parts; c += P) {
        const uint32_t lo = lane_part_lo(n, parts, c), hi = lane_part_lo(n, parts, c + 1);
        uint64_t s = 0;
        for (uint32_t i = lo; i < hi; ++i)
            s += weight(i);
        part[c] = s;
    }
    g.sync();
    if (R == 0) {
        uint64_t run = 0;
        for (uint32_t c = 0; c < parts; ++c) {
            const uint64_t x = part[c];
            part[c] = run;
            run += x;
        }
        part[parts] = run;
    }
    g.sync();
    for (uint32_t c = R; c < parts; c += P) {
        const uint32_t lo = lane_part_lo(n, parts, c), hi = lane_part_lo(n, parts, c + 1);
        uint64_t run = part[c];
        for (uint32_t i = lo; i < hi; ++i) {
            const uint64_t x = weight(i);
            emit(i, run);
            run += x;
        }
    }
    const uint64_t total = part[parts];
    g.sync();
    return total;
}

// Stable sort of a[0..n) by `less` (a strict weak order) with tmp[0..n): runs of 16 sorted by
// one lane each (insertion; TC_WORM_VM_LANE_RUN), then merge passes in which every element finds its place by a
// binary search in the other run (a left element after the right ones strictly less than it, a
// right one after the left ones not greater). The result is the one stable order, merge_sort's,
// for any number of lanes. Ends with a sync; the result is in a.
template <class G, class T, class Less>
COREB_FN void lanes_sort(const G &g, T *a, T *tmp, uint32_t n, Less less) {
    const uint32_t R = g.rank(), P = g.size();
    constexpr uint32_t RUN = TC_WORM_VM_LANE_RUN;
    for (uint64_t lo64 = uint64_t(R) * RUN; lo64 < n; lo64 += uint64_t(P) * RUN) {
        const uint32_t lo = uint32_t(lo64), hi = lo + RUN < n ? lo + RUN : n;
        for (uint32_t i = lo + 1; i < hi; ++i) {
            const T x = a[i];
            uint32_t j = i;
            while (j > lo && less(x, a[j - 1])) {
                a[j] = a[j - 1];
                --j;
            }
            a[j] = x;
        }
    }
    g.sync();
    T *src = a, *dst = tmp;
    for (uint32_t width = RUN; width < n; width *= 2) {
        for (uint32_t i = R; i < n; i += P) {
            const uint32_t run = i / width, lo = run * width;
            const T x = src[i];
            uint32_t at;
            if (!(run & 1)) {
                const uint32_t rlo = lo + width;
                if (rlo >= n) {
                    at = i;
                } else {
                    const uint32_t rhi = n - rlo > width ? rlo + width : n;
                    uint32_t l = rlo, h = rhi;
                    while (l < h) {
                        const uint32_t m = l + (h - l) / 2;
                        if (less(src[m], x))
                            l = m + 1;
                        else
                            h = m;
                    }
                    at = i + (l - rlo);
                }
            } else {
                const uint32_t llo = lo - width;
                uint32_t l = llo, h = lo;
                while (l < h) {
                    const uint32_t m = l + (h - l) / 2;
                    if (!less(x, src[m]))
                        l = m + 1;
                    else
                        h = m;
                }
                at = llo + (i - lo) + (l - llo);
            }
            dst[at] = x;
        }
        g.sync();
        T *const t = src;
        src = dst;
        dst = t;
        if (width > n / 2)
            break; // the run covered everything (also keeps width from overflowing)
    }
    if (src != a) {
        for (uint32_t i = R; i < n; i += P)
            a[i] = src[i];
        g.sync();
    }
}

// dst[0..n) = src[0..n) by every lane (no sync: the caller's next sync publishes it). In 8-byte
// words when both are 8-byte aligned.
template <class G> WORM_FN void lanes_copy(const G &g, uint8_t *dst, const uint8_t *src, uint64_t n) {
    const uint32_t R = g.rank(), P = g.size();
    if (!(reinterpret_cast<uintptr_t>(dst) & 7) && !(reinterpret_cast<uintptr_t>(src) & 7)) {
        const uint64_t words = n / 8;
        uint64_t *d = reinterpret_cast<uint64_t *>(dst);
        const uint64_t *s = reinterpret_cast<const uint64_t *>(src);
        for (uint64_t i = R; i < words; i += P)
            d[i] = s[i];
        for (uint64_t i = words * 8 + R; i < n; i += P)
            dst[i] = src[i];
    } else {
        for (uint64_t i = R; i < n; i += P)
            dst[i] = src[i];
    }
}

} // namespace tc_worm::coreb
