// Included inside api_source after verify_ingress_row. One input turn owns the
// arrived records. Receive and close continue after an optional bounded copy;
// neither waits for a verifier-owned slot or lends it a packet address.
constexpr uint32_t INGRESS_AUTH_TILES = 128;
static_assert(arrival::TILE == 64);
struct IngressAuthTile {
  uint64_t position, published_ns;
  uint32_t range, state;
  uint8_t present[arrival::TILE];
  uint8_t bytes[arrival::TILE][ia::TRADE_BYTES];
};
using IngressAuthSignal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
__device__ IngressAuthTile ingress_auth_tiles[INGRESS_AUTH_TILES];
__device__ unsigned long long ingress_auth_published, ingress_auth_occupied, ingress_auth_expired, ingress_auth_worked;
__device__ unsigned long long ingress_auth_wait_ns, ingress_auth_wait_max, ingress_auth_work_ns, ingress_auth_work_max;

template<class Record>
TC_FN void publish_ingress_tile(uint32_t range, uint64_t position, uint32_t first,
                                uint32_t lane, Record record) {
  auto& tile = ingress_auth_tiles[(position / arrival::TILE) % INGRESS_AUTH_TILES];
  IngressAuthSignal state(tile.state);
  unsigned claimed = 0;
  if (!lane) {
    uint32_t free = ia::FREE;
    claimed = state.compare_exchange_strong(free, ia::WRITING, cuda::memory_order_acquire);
    if (!claimed) atomicAdd(&ingress_auth_occupied, 1ull);
  }
  if (!__shfl_sync(0xffffffffu, claimed, 0)) return;
  __syncwarp();
  for (uint32_t row = lane; row < arrival::TILE; row += 32) {
    const auto* src = record(first + row);
    const bool supported = auth::read32(src) == ia::TRADE_BYTES;
    tile.present[row] = supported;
    if (supported)
      for (uint32_t i = 0; i < ia::TRADE_BYTES; ++i) tile.bytes[row][i] = src[4 + i];
  }
  __threadfence();
  __syncwarp();
  if (!lane) {
    tile.range = range;
    tile.position = position;
    tile.published_ns = now_ns();
    state.store(ia::READY, cuda::memory_order_release);
    atomicAdd(&ingress_auth_published, 1ull);
  }
}

extern "C" __global__ void tc_term_ingress_auth_worker() {
  if (ingress_auth_enabled < 2 || blockDim.x != arrival::TILE) return;
  __shared__ uint32_t selected;
  __shared__ uint64_t started;
  if (!threadIdx.x) {
    selected = INGRESS_AUTH_TILES;
    for (uint32_t i = blockIdx.x; i < INGRESS_AUTH_TILES; i += gridDim.x) {
      auto& tile = ingress_auth_tiles[i];
      IngressAuthSignal state(tile.state);
      if (state.load(cuda::memory_order_relaxed) != ia::READY) continue;
      uint32_t ready = ia::READY;
      if (!state.compare_exchange_strong(ready, ia::READING, cuda::memory_order_acquire)) continue;
      // Closed bodies can still wait for older ranges. Check received
      // bytes until agreement passes them. A miss uses canonical verification.
      const bool expired = ingress_auth_enabled == 3
          ? tile.range < atomicAdd(&live.verified_commit, 0u)
          : atomicAdd(&ingress_auth_closed[tile.range], 0ull) != 0;
      if (expired) {
        atomicAdd(&ingress_auth_expired, 1ull);
        state.store(ia::FREE, cuda::memory_order_release);
        continue;
      }
      selected = i;
      started = now_ns();
      const auto wait = static_cast<unsigned long long>(started - tile.published_ns);
      atomicAdd(&ingress_auth_wait_ns, wait);
      atomicMax(&ingress_auth_wait_max, wait);
      break;
    }
  }
  __syncthreads();
  if (selected == INGRESS_AUTH_TILES) return;
  auto& tile = ingress_auth_tiles[selected];
  const uint32_t range = tile.range;
  const uint32_t row = threadIdx.x;
  const uint32_t result = tile.present[row] ? verify_ingress_row(range, tile.position + row,
                                                                 tile.bytes[row], ia::TRADE_BYTES) : 0;
  const unsigned checked = __reduce_add_sync(0xffffffffu, unsigned(result == 1 || result == 4));
  const unsigned negative = __reduce_add_sync(0xffffffffu, unsigned(result == 4));
  const unsigned missing = __reduce_add_sync(0xffffffffu, unsigned(result == 2));
  const unsigned conflict = __reduce_add_sync(0xffffffffu, unsigned(result == 3));
  if (threadIdx.x % 32 == 0) {
    if (checked) {
      atomicAdd(&ingress_auth_checked[range], static_cast<unsigned long long>(checked));
      atomicMax(&ingress_auth_last[range], static_cast<unsigned long long>(now_ns()));
    }
    if (negative) atomicAdd(&ingress_auth_negative, static_cast<unsigned long long>(negative));
    if (missing) atomicAdd(&ingress_auth_missing, static_cast<unsigned long long>(missing));
    if (conflict) atomicAdd(&ingress_auth_conflict, static_cast<unsigned long long>(conflict));
  }
  __syncthreads();
  if (!threadIdx.x) {
    const auto elapsed = static_cast<unsigned long long>(now_ns() - started);
    atomicAdd(&ingress_auth_work_ns, elapsed);
    atomicMax(&ingress_auth_work_max, elapsed);
    atomicAdd(&ingress_auth_worked, 1ull);
    IngressAuthSignal(tile.state).store(ia::FREE, cuda::memory_order_release);
  }
}

extern "C" __global__ void tc_term_ingress_auth_worker_stats(uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  uint64_t pending = 0;
  for (auto& tile : ingress_auth_tiles)
    pending += IngressAuthSignal(tile.state).load(cuda::memory_order_acquire) == ia::READY;
  out[0] = INGRESS_AUTH_TILES;
  out[1] = ingress_auth_published;
  out[2] = ingress_auth_occupied;
  out[3] = ingress_auth_expired;
  out[4] = ingress_auth_worked;
  out[5] = pending;
  out[6] = ingress_auth_wait_ns;
  out[7] = ingress_auth_wait_max;
  out[8] = ingress_auth_work_ns;
  out[9] = ingress_auth_work_max;
}
