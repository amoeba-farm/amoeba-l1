// One execution grid publishes keys from its checked public state. Once a
// cell becomes READY its key and arithmetic table stay immutable. When physical
// storage fills, further identities defer to ordered admission. Only Ed25519 sessions are published: a
// Falcon session (auth.cuh session_falcon, docs/keys-and-identity.md) is never
// in the registry, so the leader's edge check never checks or refuses its requests
// (its TRADEs go to ordered admission; spec section 2, "Fast paths").
namespace ia = tc::consensus::coreb::ingress_auth;
static_assert(auth::SESSION_TABLE == ia::TABLE_GEOMETRY, "ingress key rows must match the admitted key table");
__device__ ia::Registry* ingress_registry;
__device__ uint32_t registry_rows;
#if TC_CB_LAZY_KEY_TABLES
__device__ uint32_t registry_published_slots;
__device__ uint32_t registry_hot_slots;
#endif
__device__ uint64_t registry_position;
__device__ unsigned long long registry_published, registry_collisions;

extern "C" __global__ void tc_live_ingress_auth_owned_kat(uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  ia::Fact saved{};
  uint8_t source[ia::TRADE_BYTES], canonical[ia::TRADE_BYTES], key[32];
  saved.position = 17;
  for (uint32_t i = 0; i < ia::TRADE_BYTES; ++i)
    saved.bytes[i] = canonical[i] = source[i] = uint8_t(i * 7 + 13);
  for (uint32_t i = 0; i < 32; ++i) saved.key[i] = key[i] = uint8_t(i * 13);
  uint64_t failures = 0;
  for (uint32_t i = 0; i < ia::TRADE_BYTES; ++i) source[i] ^= 1;
  if (!ia::matches(saved, 17, canonical, sizeof(canonical), key)) failures |= 1;
  if (ia::matches(saved, 17, source, sizeof(source), key)) failures |= 2;
  if (ia::matches(saved, 18, canonical, sizeof(canonical), key)) failures |= 4;
  if (ia::matches(saved, 17, canonical, sizeof(canonical) - 1, key)) failures |= 8;
  for (uint32_t i = 0; i < ia::TRADE_BYTES; ++i) {
    canonical[i] ^= 1;
    if (ia::matches(saved, 17, canonical, sizeof(canonical), key)) failures |= 16;
    canonical[i] ^= 1;
  }
  for (uint32_t i = 0; i < 32; ++i) {
    key[i] ^= 1;
    if (ia::matches(saved, 17, canonical, sizeof(canonical), key)) failures |= 32;
    key[i] ^= 1;
  }
  out[0] = failures;
}

extern "C" __global__ void tc_live_ingress_auth_config(ia::Registry* keys, ia::Fact* facts,
                                                        uint32_t mode, uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  if (keys && facts && mode <= 1 && local.queue && local.role == 0 && !local.rows) {
    ingress_registry = keys;
    ia::facts = facts;
    ia::consume_enabled = mode;
  }
  out[0] = sizeof(ia::Registry); out[1] = sizeof(ia::Fact);
  out[2] = ia::CAP; out[3] = ia::consume_enabled;
}

extern "C" __global__ void tc_live_ingress_auth_stats(uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  out[0] = registry_published; out[1] = registry_collisions;
  out[2] = registry_rows; out[3] = registry_position;
  out[4] = ia::hits; out[5] = ia::negative_hits; out[6] = ia::preclose_hits; out[7] = ia::preclose_negative_hits;
}

__device__ __noinline__ void publish_ingress_keys(parallel::GridGroup g) {
  if (!ia::consume_enabled || !ingress_registry || local.role || local.error ||
      !local.rows || registry_rows == local.rows) return;
  const auto* mark = local.private_mode ? public_mark() : nullptr;
  if (local.private_mode && (!mark || mark->bank >= LIVE_STATE_BANKS ||
                             !term_same_anchor(mark->anchor, local.applied))) return;
  const auto& state = mark ? live_bank(validator, mark->bank) : live_committed(validator);
  if (!auth::consistent(state) || state.market.executed < registry_position) return;
  // Each preceding ordered row can fill at most one vacant session slot.
  // A slot cannot be evicted until a grant starts with the table already full.
  // This bound includes revoked sessions still present in the committed state.
  const uint64_t commit = local.applied.position;
  const uint64_t extra = uint64_t(Validator::SESSIONS_ - state.session_count) + 1;
  const uint64_t present_through = UINT64_MAX - commit < extra ? UINT64_MAX : commit + extra;
#if TC_CB_LAZY_KEY_TABLES
  // O(new_grants_in_range): only publish newly appended session slots (plus full
  // scan only if the session table wrapped and reused an evicted slot), and advance
  // the single shared horizon when no eviction has occurred yet.
  if (!g.rank() && state.session_count < Validator::SESSIONS_) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(ingress_registry->global_present_through)
        .store(present_through, cuda::memory_order_release);
  }
  const uint32_t start_slot = state.session_count < Validator::SESSIONS_ ? registry_published_slots : 0u;
  const uint32_t lane = threadIdx.x % 32;
  for (uint32_t i = start_slot + g.rank() / 32; i < state.session_count; i += g.size() / 32) {
    const auto& session = state.sessions[i];
    if (!auth::session_ed25519(session)) continue;   // a Falcon session: never in the registry
    const auto* neg_pt = auth::lazy_point_if_ready(i, session.key);
    if (!session.active || !neg_pt) continue;
    uint32_t claimed = ia::KEY_CAP;
    bool overflow = false;  // lane zero owns the claim and publishes the link
    if (!lane) {
      const bool install = session.granted_at > registry_position;
      const uint32_t first = ia::key_index(session.account, session.id);
      for (uint32_t probe = 0; probe < ia::KEY_PROBES; ++probe) {
        const uint32_t slot = (first + probe) & (ia::KEY_CAP - 1);
        auto& cell = ingress_registry->keys[slot];
        using Signal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
        Signal signal(cell.ready);
        uint32_t st = signal.load(cuda::memory_order_acquire);
        if (st == ia::FREE) {
          if (!install) break;
          if (signal.compare_exchange_strong(st, ia::WRITING, cuda::memory_order_acq_rel)) {
            claimed = slot;
            break;
          }
        }
        if (st == ia::READY && cell.account == session.account && cell.session == session.id) {
          if (auth::equal(cell.key, session.key, 32)) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(cell.present_through)
                .store(present_through, cuda::memory_order_release);
          }
          break;
        }
        if (probe + 1 == ia::KEY_PROBES) {
#if TC_CB_EDGE_REGISTRY_PROBE
          const ia::Key* old = ia::lookup_overflow(*ingress_registry, first, session.account, session.id);
          if (old && auth::equal(old->key, session.key, 32)) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(const_cast<uint64_t&>(old->present_through))
                .store(present_through, cuda::memory_order_release);
          } else if (!old && install) {
            claimed = ia::claim_overflow(*ingress_registry);
            overflow = claimed != ia::KEY_CAP;
            if (!overflow) atomicAdd(&registry_collisions, 1ull);
          }
#else
          if (install) atomicAdd(&registry_collisions, 1ull);
#endif
        }
      }
    }
    claimed = __shfl_sync(0xffffffffu, claimed, 0);
    if (claimed == ia::KEY_CAP) continue;
    auto& out = ingress_registry->keys[claimed];
    out.key[lane] = session.key[lane];
    if (!lane) {
      out.account = session.account;
      out.session = session.id;
      out.first_commit = commit;
      out.present_through = present_through;
      out.neg_point = *neg_pt;
      out.hot_slot = ia::HOT_CAP;
      out.uses = 0;
    }
    __threadfence();
    __syncwarp();
    if (!lane) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(out.ready).store(ia::READY, cuda::memory_order_release);
#if TC_CB_EDGE_REGISTRY_PROBE
      if (overflow) ia::publish_overflow(*ingress_registry, ia::key_index(out.account, out.session), claimed);
#endif
      atomicAdd(&registry_published, 1ull);
    }
  }
  g.sync();
  if (!g.rank()) {
    registry_rows = local.rows;
    registry_published_slots = state.session_count;
    registry_position = state.market.executed;
  }
  g.sync();
#else
  const uint32_t lane = threadIdx.x % 32;
  for (uint32_t i = g.rank() / 32; i < state.session_count; i += g.size() / 32) {
    const auto& session = state.sessions[i];
    // Each committed snapshot contains at most one row per account/session.
    // Only this grid publishes. Concurrent writers are distinct identities.
    uint32_t claimed = ia::KEY_CAP;
    if (!lane) {
      const bool install = session.active && session.granted_at > registry_position &&
          auth::session_ed25519(session) &&   // a Falcon session: never in the registry
          crypto::ed25519::fast::matches(session.key, 32, session.table);
      const uint32_t first = ia::key_index(session.account, session.id);
      for (uint32_t probe = 0; probe < ia::KEY_PROBES; ++probe) {
        const uint32_t slot = (first + probe) & (ia::KEY_CAP - 1);
        auto& cell = ingress_registry->keys[slot];
        using Signal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
        Signal signal(cell.ready);
        uint32_t state = signal.load(cuda::memory_order_acquire);
        if (state == ia::FREE) {
          if (!install) break;
          if (signal.compare_exchange_strong(state, ia::WRITING, cuda::memory_order_acq_rel)) {
            claimed = slot;
            break;
          }
        }
        if (state == ia::READY && cell.account == session.account && cell.session == session.id) {
          if (auth::session_ed25519(session) && auth::equal(cell.key, session.key, 32))
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(cell.present_through)
                .store(present_through, cuda::memory_order_release);
          break;
        }
        if (install && probe + 1 == ia::KEY_PROBES) atomicAdd(&registry_collisions, 1ull);
      }
    }
    claimed = __shfl_sync(0xffffffffu, claimed, 0);
    if (claimed == ia::KEY_CAP) continue;
    auto& out = ingress_registry->keys[claimed];
    static_assert(sizeof(ia::Table) % sizeof(uint32_t) == 0);
    const auto* source = reinterpret_cast<const uint32_t*>(&session.table);
    auto* dest = reinterpret_cast<uint32_t*>(&out.table);
    for (unsigned word = lane; word < sizeof(ia::Table) / sizeof(uint32_t); word += 32)
      dest[word] = source[word];
    out.key[lane] = session.key[lane];
    if (!lane) {
      out.account = session.account;
      out.session = session.id;
      out.first_commit = commit;
      out.present_through = present_through;
    }
    __threadfence();
    __syncwarp();
    if (!lane) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(out.ready).store(ia::READY, cuda::memory_order_release);
      atomicAdd(&registry_published, 1ull);
    }
  }
  g.sync();
  if (!g.rank()) {
    registry_rows = local.rows;
    registry_position = state.market.executed;
  }
  g.sync();
#endif
}

#if TC_CB_LAZY_KEY_TABLES
// After lazy_promote_new_sessions populates sink's lazy_hot[h] tables in
// parallel, copy those newly built KeyTable<2>s into the leader's edge
// registry so project_edge_radix10_hot runs without blocking initial key
// visibility.
__device__ __noinline__ void publish_ingress_hot_tables(parallel::GridGroup g) {
  if (!ia::consume_enabled || !ingress_registry || local.role || local.error || !local.rows) return;
  const auto* mark = local.private_mode ? public_mark() : nullptr;
  if (local.private_mode && (!mark || mark->bank >= LIVE_STATE_BANKS ||
                             !term_same_anchor(mark->anchor, local.applied))) return;
  const auto& state = mark ? live_bank(validator, mark->bank) : live_committed(validator);
  const uint32_t count = state.session_count;
  const uint32_t start = count < registry_hot_slots ? 0u : registry_hot_slots;
  if (start < count) {
    const uint32_t lane = threadIdx.x % 32;
    // The allocation counter may reach HOT_CAP while other warps enter.
    // Keep the grid join unconditional and the decision uniform within each warp.
    const uint32_t used = !lane ? atomicAdd(&ingress_registry->hot_next, 0u) : 0u;
    const bool full = __shfl_sync(0xffffffffu, used, 0) >= ia::HOT_CAP;
    for (uint32_t i = start + g.rank() / 32; !full && i < count; i += g.size() / 32) {
      const auto& session = state.sessions[i];
      if (!session.active || !auth::session_ed25519(session)) continue;
      const auto* hot_tbl = auth::lazy_table_if_hot(i, session.key);
      if (!hot_tbl) continue;
      uint32_t eh = ia::HOT_CAP;
      const ia::Key* found = nullptr;
      if (!lane) {
        found = ia::lookup(*ingress_registry, session.account, session.id);
        if (found && found->hot_slot == ia::HOT_CAP && auth::equal(found->key, session.key, 32)) {
          const uint32_t next = atomicAdd(&ingress_registry->hot_next, 1u);
          if (next < ia::HOT_CAP) eh = next;
        }
      }
      eh = __shfl_sync(0xffffffffu, eh, 0);
      if (eh >= ia::HOT_CAP) continue;
      static_assert(sizeof(ia::Table) % sizeof(uint32_t) == 0);
      const auto* src = reinterpret_cast<const uint32_t*>(hot_tbl);
      auto* dst = reinterpret_cast<uint32_t*>(&ingress_registry->hot_tables[eh]);
      for (unsigned word = lane; word < sizeof(ia::Table) / sizeof(uint32_t); word += 32)
        dst[word] = src[word];
      __threadfence();
      __syncwarp();
      if (!lane && found) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            const_cast<uint32_t&>(found->hot_slot)).store(eh, cuda::memory_order_release);
      }
    }
    g.sync();
  }
  if (!g.rank()) registry_hot_slots = count;
  g.sync();
}
#endif
