#pragma once
#include <stdint.h>
namespace tc_mixed_lease {
#ifdef __CUDACC__
#define TC_MIXED_HD __host__ __device__ inline
#else
#define TC_MIXED_HD inline
#endif
constexpr uint32_t MAX_DATAGRAMS = 32;
constexpr uint32_t READY_ROWS = 512;
constexpr uint64_t IDLE_NS = 2000000ull;
TC_MIXED_HD bool close_ready(uint32_t rows, uint64_t position, uint64_t terminal,
                             bool queued, uint64_t last_admitted, uint64_t now) {
  if (!rows) return false;
  if (terminal && position == terminal) return true;
  if (queued) return false;
  return rows >= READY_ROWS || (last_admitted && now >= last_admitted && now - last_admitted >= IDLE_NS);
}
// Bounded wait: close_ready above waits while
// any datagram is queued, so under steady traffic that arrives faster than a receive turn the open range only ever
// ends full (8,192 rows: ~27 ms of filling at 300k/s). wait_due closes it once its first request has waited wait_ns,
// queue or not, if it holds at least wait_rows. The caller still requires an empty flight window (every proposed
// range committed), so this adds at most one short range per commit round trip, as stage B's close does; at loads
// where the window never empties ranges still fill. wait_ns 0: off (close_ready alone, the build before).
TC_MIXED_HD bool wait_due(uint32_t rows, uint64_t opened_at, uint64_t now, uint32_t wait_rows, uint64_t wait_ns) {
  return wait_ns && rows && rows >= wait_rows && opened_at && now >= opened_at && now - opened_at >= wait_ns;
}
TC_MIXED_HD bool exhausted(uint32_t next_slot, uint32_t slots, uint64_t position, uint64_t terminal) {
  return next_slot >= slots && terminal && position < terminal;
}
#undef TC_MIXED_HD
}
