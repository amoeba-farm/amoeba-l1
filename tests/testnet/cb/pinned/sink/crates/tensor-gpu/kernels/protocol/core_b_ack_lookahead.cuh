#pragma once

// Included inside coreb. This memo owns verdicts and key bytes. Request bytes
// remain in an immutable ordering-module extent for the life of either bank.
namespace ack_lookahead {
struct Verdict {
  const uint8_t* bytes;
  uint8_t key[32];
  uint32_t length, answer;  // 0 unavailable, 1 invalid, 2 valid
};
enum Wave : uint32_t { NONE, MARKET, ROOT };
enum Placement : uint32_t { DISABLED, ROOT_ONLY, MARKET_FIRST };

struct Bank {
  uint64_t begin;
  uint32_t count;
  Wave wave;
  Verdict rows[TC_HISTORY];
};
__device__ Bank banks[2];
__device__ Descriptor* descriptors;
__device__ const Descriptor* next;
__device__ uint32_t next_ordinal = UINT32_MAX;
__device__ uint32_t placement, newest, reading, writing;
__device__ bool observed, market_complete;
__device__ Wave projected;
__device__ unsigned long long available, unavailable, checked, negatives;
__device__ unsigned long long waves[ROOT + 1], hits[ROOT + 1];

#if TC_CB_FOREGROUND_PROJECTION
// Only the optional producer reads this signal. Canonical admission always
// verifies a missing verdict. At most one in-flight check per lane can finish
// after the foreground completion becomes visible.
__device__ uint32_t foreground_only, finished[ROOT + 1];
__device__ unsigned long long skipped;

TC_FN void foreground_done(Wave wave) {
  if (foreground_only)
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(finished[wave]).store(1, cuda::memory_order_relaxed);
}
#endif

// The sink uses the execution ordinal only to select a candidate. Each cache
// lookup also requires the canonical range, ordinal, complete bytes and key.
TC_FN void begin(uint64_t start, uint32_t count) {
  reading = 2;
  next = nullptr;
  projected = NONE;
  observed = market_complete = false;
  if (!descriptors || next_ordinal == UINT32_MAX) return;
  if (banks[newest].count == count && banks[newest].begin == start) reading = newest;
  writing = newest ^ 1u;
#if TC_CB_FOREGROUND_PROJECTION
  finished[MARKET] = finished[ROOT] = 0;
#endif
}

// Called at existing market and root rendezvous. A miss at the market
// stage leaves any subsequent durable acknowledgment eligible at the root.
TC_FN void observe(uint64_t successor) {
  if (!descriptors || next_ordinal == UINT32_MAX || next) return;
  observed = 1;
  if (next_ordinal < DESCRIPTORS) {
    auto& row = descriptors[next_ordinal];
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(
        row.ready);
    if (ready.load(cuda::memory_order_acquire) && row.begin == successor &&
        row.address && row.count && row.count <= TC_HISTORY && row.size >= 8ull + 8ull * row.count)
      next = &row;
  }
}

TC_FN uint32_t answer(uint64_t position, const parallel::VerificationFact& fact) {
  if (reading == 2 || fact.profile != 2) return 0;
  const auto& bank = banks[reading];
  if (position < bank.begin || position - bank.begin >= bank.count) return 0;
  const auto& saved = bank.rows[position - bank.begin];
  const auto& wire = fact.wire();
  if (!saved.answer || saved.length != wire.length ||
      !auth::equal(saved.key, fact.key, 32) || !auth::equal(saved.bytes, wire.bytes, wire.length)) return 0;
  const unsigned lanes = __activemask();
  const unsigned invalid = __ballot_sync(lanes, saved.answer == 1);
  if (threadIdx.x % 32 == __ffs(lanes) - 1) {
    atomicAdd(&hits[bank.wave], static_cast<unsigned long long>(__popc(lanes)));
    if (invalid) atomicAdd(&negatives, static_cast<unsigned long long>(__popc(invalid)));
  }
  return saved.answer;
}

#if TC_CB_PROJECT_POINTS
// Only the producer writes this scratch; retained banks hold completed verdicts.
// Use the same generator table for every key, including a newly arrived signer.
namespace point = crypto::ed25519::ref10;
__device__ point::ge_p2 projected_points[TC_HISTORY];
constexpr uint32_t FINISH_MAX_BLOCKS = 128;
// Per-CTA 256-leaf balanced Montgomery inversion tree (20 KB/CTA in VRAM, 0 B SMEM).
__device__ point::fe finish_tree[FINISH_MAX_BLOCKS][512];
constexpr uint32_t NEEDS_ENCODING = 3;

TC_FN bool encoded_matches(const Verdict& row, const point::ge_p2& p, const point::fe inverse) {
  point::fe x, y;
  point::fe_mul(x, p.X, inverse);
  point::fe_mul(y, p.Y, inverse);
  uint8_t encoded[32];
  point::fe_tobytes(encoded, y);
  encoded[31] ^= point::fe_isnegative(x) << 7;
  return crypto::ed25519::crypto_verify_32(encoded, row.bytes + row.length - 64) == 0;
}

__device__ __noinline__ void finish_points(parallel::GridGroup g) {
  // The grid joined after the last producer. An unfinished market wave is
  // never published. When blockDim.x == 256, each CTA normalizes 256-row tiles
  // with a single fe_invert via a balanced binary Montgomery tree (0 B SMEM).
  if (!next || projected == NONE) return;
  const uint32_t count = next->count;
  if (blockDim.x == 256) {
    const uint32_t active_blocks = gridDim.x < FINISH_MAX_BLOCKS ? gridDim.x : FINISH_MAX_BLOCKS;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x < active_blocks) {
      auto* products = finish_tree[blockIdx.x];
      for (uint32_t tile = blockIdx.x; tile * 256u < count; tile += active_blocks) {
        const uint32_t i = tile * 256u + tid;
        const bool active = i < count && banks[writing].rows[i].answer == NEEDS_ENCODING;
        if (!__syncthreads_or(active)) continue;
        const bool nz = active && point::fe_isnonzero(projected_points[i].Z);
        if (nz) point::fe_copy(products[256u + tid], projected_points[i].Z);
        else point::fe_1(products[256u + tid]);
        __syncthreads();
        for (uint32_t width = 128u; width; width >>= 1) {
          if (tid < width) {
            const uint32_t node = width + tid;
            point::fe_mul(products[node], products[2u * node], products[2u * node + 1u]);
          }
          __syncthreads();
        }
        if (!tid) point::fe_invert(products[1], products[1]);
        __syncthreads();
        for (uint32_t width = 1u; width < 256u; width <<= 1) {
          if (tid < width) {
            const uint32_t node = width + tid;
            point::fe left, right;
            point::fe_mul(left, products[node], products[2u * node + 1u]);
            point::fe_mul(right, products[node], products[2u * node]);
            point::fe_copy(products[2u * node], left);
            point::fe_copy(products[2u * node + 1u], right);
          }
          __syncthreads();
        }
        if (active) {
          point::fe z_inverse;
          if (nz) point::fe_copy(z_inverse, products[256u + tid]);
          else point::fe_0(z_inverse);  // matches fe_invert(0) == 0
          auto& row = banks[writing].rows[i];
          row.answer = encoded_matches(row, projected_points[i], z_inverse) ? 2 : 1;
        }
        __syncthreads();
      }
    }
    g.sync();
    return;
  }
  const uint32_t stride = (count + 3) / 4;
  for (uint32_t j = g.rank(); j < stride; j += g.size()) {
    point::fe product, inverse, prefix[4];
    point::fe_1(product);
    uint32_t used = 0;
    for (uint32_t k = 0; k < 4; ++k) {
      const uint32_t i = j + k * stride;
      if (i >= count || banks[writing].rows[i].answer != NEEDS_ENCODING) continue;
      used |= 1u << k;
      point::fe_copy(prefix[k], product);
      point::fe_mul(product, product, projected_points[i].Z);
    }
    if (!used) continue;
    const bool nonzero = point::fe_isnonzero(product);
    if (nonzero) point::fe_invert(inverse, product);
    for (int k = 3; k >= 0; --k) {
      if (!(used & (1u << k))) continue;
      const uint32_t i = j + k * stride;
      auto& row = banks[writing].rows[i];
      const auto& p = projected_points[i];
      point::fe z_inverse;
      if (nonzero) {
        point::fe_mul(z_inverse, prefix[k], inverse);
        point::fe_mul(inverse, inverse, p.Z);
      } else {
        // Also preserves the reference encoding when a denominator is zero.
        point::fe_invert(z_inverse, p.Z);
      }
      row.answer = encoded_matches(row, p, z_inverse) ? 2 : 1;
    }
  }
  g.sync();
}
#endif

template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ void project(const auth::State<R,S,H>& opening,
                                    const parallel::SessionIndex<S>& index,
                                    auth::Scratch* work_scratch,
                                    uint32_t rank, uint32_t lanes, Wave wave) {
  const auto row = *next;
  const auto* body = reinterpret_cast<const uint8_t*>(row.address);
  const uint32_t head = 8 + 8 * row.count;
  const bool header = auth::read32(body) == batch::BODY_KEPT && auth::read32(body + 4) == row.count;
  // Stripe warps evenly across all participating CTAs so large grids (e.g. 64
  // blocks on RTX 4080) spread 8,192 rows across all SMs (~4 warps/SM) instead
  // of packing onto the first 32 SMs and leaving the remaining SMs idle.
  uint32_t start = rank;
  if (blockDim.x % 32u == 0u) {
    if (lanes % blockDim.x == 0u) {
      const uint32_t nblocks = lanes / blockDim.x;
      const uint32_t blk = rank / blockDim.x;
      const uint32_t warp_in_blk = (rank % blockDim.x) >> 5;
      start = ((warp_in_blk * nblocks + blk) << 5) | (rank & 31u);
    } else if (lanes % 32u == 0u) {
      const uint32_t warps_per_blk = blockDim.x >> 5;
      const uint32_t total_warps = lanes >> 5;
      if ((total_warps + 1u) % warps_per_blk == 0u) {
        const uint32_t nblocks = (total_warps + 1u) / warps_per_blk;
        const uint32_t abs_warp = (rank >> 5) + 1u;
        const uint32_t blk = abs_warp / warps_per_blk;
        const uint32_t warp_in_blk = abs_warp % warps_per_blk;
        start = ((warp_in_blk * nblocks + blk - 1u) << 5) | (rank & 31u);
      }
    }
  }
  uint32_t verified = 0;
  for (uint32_t i = start; i < row.count; i += lanes) {
    auto& verdict = banks[writing].rows[i];
    verdict.answer = 0;
#if TC_CB_FOREGROUND_PROJECTION
    if (foreground_only && cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            finished[wave]).load(cuda::memory_order_relaxed)) {
      // This bank may still hold a previous range. Invalidate the entire
      // unvisited stripe before it is made available to the canonical walk.
      for (uint32_t left = i + lanes; left < row.count; left += lanes)
        banks[writing].rows[left].answer = 0;
      const unsigned count = 1 + (row.count - 1 - i) / lanes;
      const unsigned peers = __match_any_sync(__activemask(), count);
      if (threadIdx.x % 32 == __ffs(peers) - 1)
        atomicAdd(&skipped, static_cast<unsigned long long>(count) * __popc(peers));
      break;
    }
#endif
    if (!header || !opening.session_count) continue;
    const uint32_t at = auth::read32(body + 8 + 4 * i);
    const uint32_t end = i + 1 < row.count ? auth::read32(body + 12 + 4 * i) : row.size;
    if (at < head || end > row.size || at > end || end - at < 5) continue;
    const uint32_t length = auth::read32(body + at);
    const auto* bytes = body + at + 4;
    auth::Parsed parsed;
    if (length != end - at - 4 || length > auth::MAX_REQUEST_BYTES ||
        !auth::parse(bytes, length, parsed) || parsed.kind != auth::TRADE || parsed.account >= R) continue;
    const uint32_t slot = parallel::fact_session<true>(opening, parsed, &index);
    if (slot >= opening.session_count || slot >= S) continue;
    const auto& session = opening.sessions[slot];
    // Ed25519 verdicts only: a Falcon session's TRADE (auth.cuh session_falcon) or a signature that is not 64 bytes
    // stays unavailable (0), and ordered admission checks it by its session's scheme.
    if (!auth::session_ed25519(session) || parsed.signature_len != 64) continue;
    verdict.bytes = bytes;
    verdict.length = length;
    copy32(verdict.key, session.key);
    auto& scratch = work_scratch[i].ed;
#if TC_CB_LAZY_KEY_TABLES
    const auto* hot = auth::lazy_table_if_hot(slot, session.key);
    const auto* pt = hot ? nullptr : auth::lazy_point_if_ready(slot, session.key);
#if TC_CB_PROJECT_POINTS
    if (hot) {
      const bool computed = crypto::ed25519::fast::verify_fixed_radix<10>(
          session.key, *hot, bytes, parsed.signed_len, parsed.signature, parsed.signature_len,
          scratch, crypto::ed25519::fast::RADIX_10_ROWS, &projected_points[i]);
      verdict.answer = computed ? NEEDS_ENCODING : 1;
    } else if (pt) {
      const bool computed = crypto::ed25519::fast::verify_fixed_radix_point<10>(
          session.key, *pt, bytes, parsed.signed_len, parsed.signature, parsed.signature_len,
          scratch, crypto::ed25519::fast::RADIX_10_ROWS, &projected_points[i]);
      verdict.answer = computed ? NEEDS_ENCODING : 1;
    } else {
      verdict.answer = 0;
      continue;
    }
#else
    if (hot) {
      verdict.answer = crypto::ed25519::fast::verify_prepared<auth::SESSION_TABLE>(
          session.key, 32, *hot, bytes, parsed.signed_len, parsed.signature, parsed.signature_len, scratch) ? 2 : 1;
    } else {
      verdict.answer = crypto::ed25519::verify_valid_key(
          session.key, 32, bytes, parsed.signed_len, parsed.signature, parsed.signature_len, scratch) ? 2 : 1;
    }
#endif
#elif TC_CB_PROJECT_POINTS
    const bool computed = crypto::ed25519::fast::verify_fixed_radix<10>(
        session.key, session.table, bytes, parsed.signed_len, parsed.signature, parsed.signature_len,
        scratch, crypto::ed25519::fast::RADIX_10_ROWS, &projected_points[i]);
    verdict.answer = computed ? NEEDS_ENCODING : 1;
#else
    verdict.answer = crypto::ed25519::fast::verify_prepared<auth::SESSION_TABLE>(
        session.key, 32, session.table, bytes, parsed.signed_len, parsed.signature, parsed.signature_len, scratch) ? 2 : 1;
#endif
    ++verified;
  }
  if (verified) atomicAdd(&checked, static_cast<unsigned long long>(verified));
}

// Rank zero runs after the grid joins. A failed private job still leaves valid
// signature facts, but only a completed wave can publish its scratch bank.
TC_FN void publish() {
  if (observed) {
    if (next) ++available;
    else ++unavailable;
  }
  if (!next || projected == NONE) return;
  banks[writing].wave = projected;
  banks[writing].begin = next->begin;
  banks[writing].count = next->count;
  newest = writing;
  ++waves[projected];
  next = nullptr;
}
} // namespace ack_lookahead
