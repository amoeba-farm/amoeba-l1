#pragma once
#include <stdint.h>
namespace mixed_rx_prefix {
enum Action : uint32_t { FALLBACK, COPY, PRESENT, VERIFIED };
struct Piece { uint32_t range, index; Action action; };

#ifdef __CUDACC__
#define TC_MIXED_RX_HD __host__ __device__ inline
#else
#define TC_MIXED_RX_HD inline
#endif
// COPY always refers to the single guarded, owner-exclusive partial entry.
// Only the earliest instance of a newly present index writes payload. Leave the
// last missing fragment to the scalar owner, which validates the complete body.
template<unsigned W> TC_MIXED_RX_HD uint32_t take(Piece (&p)[W], uint32_t n, uint32_t missing) {
  uint32_t copies = 0, i = 0;
  for (; i < n && p[i].action != FALLBACK; ++i) {
    if (p[i].action != COPY) continue;
    for (uint32_t j = 0; j < i; ++j)
      if (p[j].action == COPY && p[j].index == p[i].index) p[i].action = PRESENT;
    if (p[i].action == COPY && ++copies >= missing) break;
  }
  return i;
}
#undef TC_MIXED_RX_HD
}
