#pragma once

#if TC_CB_EDGE_STRIPED_CRYPTO
#include "sink/crates/tensor-gpu/kernels/crypto/ed25519_public_sha.cuh"
#include "sink/crates/tensor-gpu/kernels/crypto/ed25519_scalar_fold.cuh"
#include "sink/crates/tensor-gpu/kernels/crypto/ed25519_radix10_table.cuh"
#endif

// This storage belongs to one leader process and one stream from genesis.
// A published key identity and table stay immutable. The sink only extends its
// bound on ordered positions at which that identity is still present.
namespace tc::consensus::coreb::ingress_auth {
constexpr uint32_t TABLE_GEOMETRY = 2;
using Table = crypto::ed25519::fast::KeyTable<TABLE_GEOMETRY>;
#ifndef TC_INGRESS_KEY_CAP
#if TC_CB_LAZY_KEY_TABLES
#define TC_INGRESS_KEY_CAP 131072
#else
#define TC_INGRESS_KEY_CAP 16384
#endif
#endif
#ifndef TC_INGRESS_FACT_CAP
#if TC_CB_LAZY_KEY_TABLES
#define TC_INGRESS_FACT_CAP (1u << 17)
#else
#define TC_INGRESS_FACT_CAP (1u << 18)
#endif
#endif
constexpr uint32_t KEY_CAP = TC_INGRESS_KEY_CAP, CAP = TC_INGRESS_FACT_CAP;
static_assert(KEY_CAP >= 16384 && !(KEY_CAP & (KEY_CAP - 1)), "key index mask");
static_assert(CAP && !(CAP & (CAP - 1)), "fact ring mask");
enum Status : uint32_t { FREE, WRITING, READY, READING };

#if TC_CB_LAZY_KEY_TABLES
#ifndef TC_LAZY_HOT_CAP
#define TC_LAZY_HOT_CAP 1024
#endif
constexpr uint32_t HOT_CAP = TC_LAZY_HOT_CAP;
static_assert(HOT_CAP >= 64 && !(HOT_CAP & (HOT_CAP - 1)));
constexpr uint32_t HOT_PROMOTE_AT = 4;
constexpr uint32_t PROMOTE_CAP = 4096;
struct alignas(16) Key {
  uint32_t ready, account, hot_slot, uses;
  uint64_t session, first_commit, present_through;
  uint8_t key[32];
  crypto::ed25519::ref10::ge_p3 neg_point;
  // One-based links in the alignment padding. head belongs to this home
  // bucket, next belongs to the immutable identity occupying this cell.
  uint32_t overflow_head, overflow_next;
};
static_assert(sizeof(Key) == 240);
struct Registry {
  uint64_t global_present_through;
  uint32_t hot_next, promote_head, promote_tail, overflow_cursor;
  uint32_t promote_queue[PROMOTE_CAP];
  Key keys[KEY_CAP];
  Table hot_tables[HOT_CAP];
};
#else
struct Key {
  uint32_t ready, account;
  uint64_t session, first_commit, present_through;
  uint8_t key[32];
  Table table;
};
struct Registry {
  Key keys[KEY_CAP];
};
#endif
// Fixed native TRADE shape. All other lengths take ordinary verification.
constexpr uint32_t TRADE_BYTES = 234;
struct Fact {
  const unsigned long long* closed_at; // timing only; never participates in the verdict
  uint64_t position, checked_ns;
  uint32_t state;
  uint8_t bytes[TRADE_BYTES];
  uint8_t key[32];
  uint8_t answer;
};
static_assert(sizeof(Fact) == 296);

TC_FN bool matches(const Fact& row, uint64_t position, const uint8_t* bytes, uint32_t length,
                   const uint8_t* key) {
  return length == TRADE_BYTES && row.position == position &&
         auth::equal(row.key, key, 32) && auth::equal(row.bytes, bytes, TRADE_BYTES);
}
__host__ __device__ inline uint32_t key_index(uint32_t account, uint64_t session) {
  uint64_t mixed = (session ^ (uint64_t(account) << 32)) * 0x9e3779b97f4a7c15ull;
  mixed = (mixed ^ (mixed >> 31)) * 0xbf58476d1ce4e5b9ull;
  return uint32_t(mixed ^ (mixed >> 29)) & (KEY_CAP - 1);
}
// Published entries never move. A vacant cell terminates a read, while a
// writer in progress may conceal a different identity farther down the probe.
#if TC_CB_EDGE_REGISTRY_PROBE
constexpr uint32_t KEY_PROBES = 8;
#else
constexpr uint32_t KEY_PROBES = 1;
#endif
#if TC_CB_LAZY_KEY_TABLES && TC_CB_EDGE_REGISTRY_PROBE
using SlotSignal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

__host__ __device__ inline const Key* lookup_overflow(const Registry& r, uint32_t first, uint32_t account, uint64_t session) {
  uint32_t link = SlotSignal(const_cast<uint32_t&>(r.keys[first].overflow_head)).load(cuda::memory_order_acquire);
  while (link) {
    const auto& k = r.keys[link - 1];
    if (k.account == account && k.session == session) return &k;
    link = k.overflow_next;
  }
  return nullptr;
}

// Only entered when all eight primary cells are occupied. Cells never become
// vacant again, so all spill allocations together inspect at most KEY_CAP
// cells, including failed allocations after the registry fills.
__host__ __device__ inline uint32_t claim_overflow(Registry& r) {
  SlotSignal cursor(r.overflow_cursor);
  while (cursor.load(cuda::memory_order_relaxed) < KEY_CAP) {
    const uint32_t ticket = cursor.fetch_add(1u, cuda::memory_order_relaxed);
    if (ticket >= KEY_CAP) break;
    // Permute the cursor so spills do not fill a contiguous run of home buckets.
    const uint32_t slot = (ticket * 0x9e3779b9u) & (KEY_CAP - 1);
    uint32_t free = FREE;
    if (SlotSignal(r.keys[slot].ready).compare_exchange_strong(free, WRITING, cuda::memory_order_acq_rel))
      return slot;
  }
  return KEY_CAP;
}

__host__ __device__ inline void publish_overflow(Registry& r, uint32_t first, uint32_t slot) {
  SlotSignal head(r.keys[first].overflow_head);
  uint32_t old = head.load(cuda::memory_order_acquire);
  do {
    r.keys[slot].overflow_next = old;
  } while (!head.compare_exchange_weak(old, slot + 1, cuda::memory_order_acq_rel, cuda::memory_order_acquire));
}
#endif
__host__ __device__ inline const Key* lookup(const Registry& registry, uint32_t account, uint64_t session) {
  const uint32_t first = key_index(account, session);
  for (uint32_t i = 0; i < KEY_PROBES; ++i) {
    const auto& cell = registry.keys[(first + i) & (KEY_CAP - 1)];
    using Signal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
    const uint32_t state = Signal(const_cast<uint32_t&>(cell.ready)).load(cuda::memory_order_acquire);
    if (state == FREE) return nullptr;
    if (state == READY && cell.account == account && cell.session == session) return &cell;
  }
#if TC_CB_LAZY_KEY_TABLES && TC_CB_EDGE_REGISTRY_PROBE
  return lookup_overflow(registry, first, account, session);
#else
  return nullptr;
#endif
}

}
