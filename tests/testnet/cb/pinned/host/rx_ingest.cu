// The card's ingest kernel for the mapped receive ring (not in production;
// layout and ordering rules in rx_ring_abi.h). Built separately from the ordering cubin:
//   nvcc -cubin -arch=sm_86 -O3 rx_ingest.cu -o rx-ingest.cubin
// The bridge library loads it and launches it once, on its own stream, beside everything else the
// process runs (one block per inbound ring by default); it returns when the host sets `stop`.
//
// Per ring and batch: read the producer's head; read each ready slot's header once (bypassing the
// caches: mapped host memory is not coherent with them) and keep it; count the device records the
// batch makes and keep the longest prefix of slots whose records fit the device ring's room; read
// the rest of each of those slots once, with 16-byte loads; write the records into the device ring
// the existing card code consumes; device fence; publish the device ring's head; system fence;
// release the slots (tail). Groups (format 2) are copied whole into a VRAM staging area first and
// split there into one record per datagram (segment size from the group header), so no host byte
// is read twice. Nothing here parses a frame: this is the copy the host-to-device DMA used to do.
#include <stdint.h>

#include "rx_ring_abi.h"

namespace {
constexpr uint32_t REC = TC_RX_SLOT_BYTES;
constexpr uint32_t FRAME_MAX = TC_RX_SLOT_BYTES - TC_RX_HEADER_BYTES;
constexpr uint32_t BATCH = 128;  // slots per batch (format 1): four per lane of warp 0's scan
constexpr uint32_t GROUPS = TC_RX_GROUP_BATCH;
static_assert(GROUPS <= 32, "one lane per group in the scan");

__device__ __forceinline__ uint64_t ld_volatile(const uint64_t* p) { return *reinterpret_cast<const volatile uint64_t*>(p); }
__device__ __forceinline__ void st_volatile(uint64_t* p, uint64_t v) { *reinterpret_cast<volatile uint64_t*>(p) = v; }
__device__ __forceinline__ uint64_t clock_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t bucket(uint64_t ns) {
  uint32_t b = 0;
  for (uint64_t v = ns >> 7; v && b + 1 < TC_RX_HIST; v >>= 1) ++b;
  return b;
}

struct Local {  // per ring, in shared memory (copied to the mapped diag now and then)
  uint64_t consumed, dhead, last_poll, full_since;
  uint32_t dirty;  // a maximum moved since the last copy to the host
  tc_rx_diag d;
};
struct Group {  // format 2: one slot's header, and where its records and staged bytes go
  uint32_t size, stride, lane, addr, port, records, first, words, word0;
};
}  // namespace

extern "C" __global__ void __launch_bounds__(1024) tc_rx_ingest(const tc_rx_ring_desc* rings, uint32_t nrings,
                                                                uint32_t sleep_max_ns) {
  __shared__ Local local[TC_RX_RINGS_MAX];
  __shared__ uint4 head_words[BATCH];
  __shared__ uint32_t pos[BATCH];
  __shared__ Group group[GROUPS];
  __shared__ uint64_t s_n, s_m, s_kept, s_bytes, s_room, s_t0, s_words;
  __shared__ int s_stop, s_moved;
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const uint32_t first = blockIdx.x;
  if (first >= nrings) return;
  if (tid == 0) {
    for (uint32_t r = first, k = 0; r < nrings; r += gridDim.x, ++k) {
      const tc_rx_ring_desc& x = rings[r];
      auto* ctrl = reinterpret_cast<tc_rx_ctrl*>(x.ctrl);
      Local& l = local[k];
      l = Local{};
      l.consumed = ld_volatile(const_cast<const uint64_t*>(&ctrl->tail));
      l.dhead = ld_volatile(reinterpret_cast<const uint64_t*>(x.d_head));
      l.d.started_ns = clock_ns();
    }
    __threadfence_system();
    st_volatile(const_cast<uint64_t*>(&reinterpret_cast<tc_rx_ctrl*>(rings[first].ctrl)->running), 1);
  }
  __syncthreads();
  uint32_t sleep = 0;
  for (;;) {
    if (tid == 0) {
      s_stop = ld_volatile(const_cast<const uint64_t*>(&reinterpret_cast<tc_rx_ctrl*>(rings[first].ctrl)->stop)) != 0;
      s_moved = 0;
    }
    __syncthreads();
    if (s_stop) break;
    for (uint32_t r = first, k = 0; r < nrings; r += gridDim.x, ++k) {
      const tc_rx_ring_desc& x = rings[r];
      auto* ctrl = reinterpret_cast<tc_rx_ctrl*>(x.ctrl);
      Local& l = local[k];
      const bool groups = x.format == 2;
      __syncthreads();  // every thread is done with the previous ring's shared values
      if (tid == 0) {
        const uint64_t t = clock_ns();
        if (l.last_poll && t - l.last_poll > l.d.gap_max_ns) { l.d.gap_max_ns = t - l.last_poll; l.dirty = 1; }
        l.last_poll = t;
        ++l.d.polls;
        const uint64_t head = ld_volatile(const_cast<const uint64_t*>(&ctrl->head));
        const uint64_t avail = head - l.consumed, most = groups ? GROUPS : BATCH;
        s_n = avail < most ? avail : most;
        s_room = x.d_capacity - (l.dhead - ld_volatile(reinterpret_cast<const uint64_t*>(x.d_tail)));
        s_t0 = t;
      }
      __syncthreads();
      const uint32_t n = uint32_t(s_n);
      if (!n) continue;  // uniform: every thread read the same s_n
      __threadfence();   // the head was read before any slot byte below
      const uint8_t* slots = reinterpret_cast<const uint8_t*>(x.slots);
      const uint64_t smask = x.slot_count - 1, dmask = x.d_capacity - 1;
      uint8_t* const records = reinterpret_cast<uint8_t*>(x.d_records);
      if (!groups) {
        // ---- format 1: one datagram per slot ----
        for (uint32_t i = tid; i < n; i += blockDim.x)
          head_words[i] = __ldcv(reinterpret_cast<const uint4*>(slots + ((l.consumed + i) & smask) * REC));
        __syncthreads();
        if (warp == 0) {
          // Exclusive prefix of "delivers a record" over the batch (four slots per lane), then the
          // longest prefix of slots whose records fit the device ring's room.
          uint32_t f[4], len[4], sum = 0, bytes = 0;
          for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t i = lane * 4 + j;
            len[j] = i < n ? head_words[i].x : 0;
            f[j] = len[j] > 0 && len[j] <= FRAME_MAX;
            sum += f[j];
          }
          uint32_t incl = sum;
          for (uint32_t o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
          }
          uint32_t p = incl - sum, fits = 0, kept = 0;
          for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t i = lane * 4 + j;
            if (i < n) {
              pos[i] = p;
              if (p + f[j] <= s_room) { ++fits; kept += f[j]; bytes += f[j] ? len[j] : 0; }
              p += f[j];
            }
          }
          for (uint32_t o = 16; o; o >>= 1) {
            fits += __shfl_xor_sync(0xffffffffu, fits, o);
            kept += __shfl_xor_sync(0xffffffffu, kept, o);
            bytes += __shfl_xor_sync(0xffffffffu, bytes, o);
          }
          if (lane == 0) { s_m = fits; s_kept = kept; s_bytes = bytes; }
        }
        __syncthreads();
        const uint32_t m = uint32_t(s_m);
        // Copy: one warp per slot; each lane issues all its loads before its stores.
        for (uint32_t i = warp; i < m; i += warps) {
          const uint32_t len = head_words[i].x;
          if (!len || len > FRAME_MAX) continue;
          const uint32_t words = (TC_RX_HEADER_BYTES + len + 15) / 16;
          const uint4* src = reinterpret_cast<const uint4*>(slots + ((l.consumed + i) & smask) * REC);
          uint4* dst = reinterpret_cast<uint4*>(records + ((l.dhead + pos[i]) & dmask) * REC);
          uint4 v[3];
#pragma unroll
          for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t w = lane + 32 * j;
            if (w && w < words) v[j] = __ldcv(src + w);
          }
#pragma unroll
          for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t w = lane + 32 * j;
            if (w < words) dst[w] = w ? v[j] : head_words[i];
          }
        }
      } else {
        // ---- format 2: one coalesced group per slot ----
        if (tid < n) {
          const uint4* h = reinterpret_cast<const uint4*>(slots + ((l.consumed + tid) & smask) * uint64_t(x.slot_bytes));
          const uint4 a = __ldcv(h), b = __ldcv(h + 1);  // [0] size, [1] stride | lane, [2] address | port
          Group g{};
          g.size = a.x <= TC_RX_GROUP_BYTES ? a.x : 0;
          g.stride = a.z ? a.z : g.size;
          g.lane = a.w & 0xffffu;
          g.addr = b.x;
          g.port = b.y & 0xffffu;
          // A segment longer than a record cannot be a frame: the group delivers nothing (a size).
          g.records = g.size && g.stride <= FRAME_MAX ? (g.size + g.stride - 1) / g.stride : 0;
          g.words = g.records ? (g.size + 15) / 16 : 0;
          group[tid] = g;
        }
        __syncthreads();
        if (warp == 0) {
          const Group g = lane < n ? group[lane] : Group{};
          uint32_t incl = g.records, winc = g.words;
          for (uint32_t o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o), w = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) { incl += v; winc += w; }
          }
          const uint32_t before = incl - g.records;
          const bool fits = lane < n && incl <= s_room;  // monotone in lane: a prefix of groups
          if (lane < n) { group[lane].first = before; group[lane].word0 = winc - g.words; }
          const uint32_t mask = __ballot_sync(0xffffffffu, fits);
          const uint32_t m = __popc(mask);
          uint32_t bytes = fits && g.records ? g.size : 0;
          for (uint32_t o = 16; o; o >>= 1) bytes += __shfl_xor_sync(0xffffffffu, bytes, o);
          const uint32_t kept = __shfl_sync(0xffffffffu, incl, m ? m - 1 : 0);
          const uint32_t words = __shfl_sync(0xffffffffu, winc, m ? m - 1 : 0);
          if (lane == 0) { s_m = m; s_kept = m ? kept : 0; s_words = m ? words : 0; s_bytes = bytes; }
        }
        __syncthreads();
        const uint32_t m = uint32_t(s_m);
        // Pass 1: the groups' bytes, once, from host memory into the VRAM staging (16-byte loads,
        // four in flight per thread before their stores).
        const uint32_t total = uint32_t(s_words);
        uint4* const staging = reinterpret_cast<uint4*>(x.staging);
        constexpr uint32_t SLOT_WORDS = TC_RX_GROUP_SLOT_BYTES / 16, HEADER_WORDS = TC_RX_GROUP_HEADER / 16;
        for (uint32_t base = tid; base < total; base += 4 * blockDim.x) {
          uint4 v[4];
          uint32_t at[4];
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t w = base + j * blockDim.x;
            at[j] = ~0u;
            if (w < total) {
              uint32_t gi = 0;
              while (gi + 1 < m && group[gi + 1].word0 <= w) ++gi;
              const uint32_t in = w - group[gi].word0;
              const uint4* src = reinterpret_cast<const uint4*>(slots + ((l.consumed + gi) & smask) * uint64_t(x.slot_bytes));
              v[j] = __ldcv(src + HEADER_WORDS + in);
              at[j] = gi * SLOT_WORDS + in;
            }
          }
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j)
            if (at[j] != ~0u) staging[at[j]] = v[j];
        }
        __syncthreads();  // the block's staging stores are visible to the block
        // Pass 2: one warp per record: the 16-byte record header, then the segment's bytes as
        // 4-byte words (a segment starts at any byte of the group: two aligned words, funnel-shifted).
        const uint32_t recs = uint32_t(s_kept);
        for (uint32_t k2 = warp; k2 < recs; k2 += warps) {
          uint32_t gi = 0;
          while (gi + 1 < m && group[gi + 1].first <= k2) ++gi;
          const Group& g = group[gi];
          const uint32_t seg = k2 - g.first, off = seg * g.stride;
          const uint32_t len = g.size - off < g.stride ? g.size - off : g.stride;
          uint8_t* rec = records + ((l.dhead + k2) & dmask) * REC;
          if (lane == 0) *reinterpret_cast<uint4*>(rec) = make_uint4(len, g.lane, g.addr, g.port);
          const uint32_t* src = reinterpret_cast<const uint32_t*>(staging + gi * SLOT_WORDS);
          uint32_t* dst = reinterpret_cast<uint32_t*>(rec + TC_RX_HEADER_BYTES);
          const uint32_t shift = (off & 3) * 8, q0 = off >> 2, nw = (len + 3) / 4;
          for (uint32_t d = lane; d < nw; d += 32) {
            const uint32_t lo = src[q0 + d], hi = src[q0 + d + 1];
            dst[d] = __funnelshift_r(lo, hi, shift);
          }
        }
      }
      const uint32_t m = uint32_t(s_m);
      if (!m) {  // slots ready, no room in the device ring: wait for its consumers
        if (tid == 0 && !l.full_since) { l.full_since = s_t0; ++l.d.device_full; }
        __syncthreads();
        continue;
      }
      __threadfence();  // every record visible on the card before its head
      __syncthreads();
      if (tid == 0) {
        l.dhead += s_kept;
        st_volatile(reinterpret_cast<uint64_t*>(x.d_head), l.dhead);
        __threadfence_system();  // every slot read (its bytes were stored above) before the release
        l.consumed += m;
        st_volatile(const_cast<uint64_t*>(&ctrl->tail), l.consumed);
        st_volatile(const_cast<uint64_t*>(&ctrl->published), l.dhead);
        const uint64_t t1 = clock_ns(), spent = t1 - s_t0;
        if (l.full_since) {
          if (s_t0 - l.full_since > l.d.device_full_max_ns) { l.d.device_full_max_ns = s_t0 - l.full_since; l.dirty = 1; }
          l.full_since = 0;
        }
        ++l.d.batches;
        l.d.slots += m;
        l.d.records += s_kept;
        l.d.bytes += s_bytes;
        if (!groups) l.d.empty += m - s_kept;
        else for (uint32_t i = 0; i < m; ++i) l.d.empty += group[i].records == 0;
        if (spent > l.d.batch_max_ns) { l.d.batch_max_ns = spent; l.d.batch_max_at = s_t0; l.d.batch_max_slots = m; l.dirty = 1; }
        ++l.d.hist[bucket(spent)];
        // The diagnostics go to the host's copy when a maximum moved and every 64 batches (posted
        // writes; the driver reads them while the kernel still runs, so counts may trail by 63).
        if (l.dirty || (l.d.batches & 63) == 1) { ctrl->diag = l.d; l.dirty = 0; }
        s_moved = 1;
      }
      __syncthreads();
    }
    if (tid == 0) {
      if (s_moved) {
        sleep = 0;
      } else if (sleep_max_ns) {
        sleep = sleep ? (sleep * 2 < sleep_max_ns ? sleep * 2 : sleep_max_ns) : 32;
        __nanosleep(sleep);
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (uint32_t r = first, k = 0; r < nrings; r += gridDim.x, ++k) {
      auto* ctrl = reinterpret_cast<tc_rx_ctrl*>(rings[r].ctrl);
      local[k].d.stopped_ns = clock_ns();
      ctrl->diag = local[k].d;
    }
    __threadfence_system();
    st_volatile(const_cast<uint64_t*>(&reinterpret_cast<tc_rx_ctrl*>(rings[first].ctrl)->running), 0);
  }
}
