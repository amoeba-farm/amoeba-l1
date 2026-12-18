// Included inside api_source after the ingress registry and fact ring.
#if TC_CB_INGRESS_AUTH
struct EdgeSignature {
  const ia::Key* key;
  const uint8_t* bytes;
  uint64_t checked_ns;
  bool valid;
};

TC_FN EdgeSignature bind_edge_signature(const uint8_t* bytes, uint32_t length) {
  if (!ingress_keys || length != ia::TRADE_BYTES || auth::read32(bytes + 64) != auth::TRADE) return {};

  auth::Parsed parsed;
  const auto& genesis_roots = roots_ref();
#if TC_UNIFIED_INGRESS
  // The unified chain (contract 14.1): a request's market names a section (any nonzero); the chain id binds the chain.
  if (!auth::parse(bytes, length, parsed) || parsed.kind != auth::TRADE ||
      !auth::equal(bytes + 32, auth::signing_chain(genesis_roots.id), 32) || !parsed.market ||
      parsed.account >= sizeof(genesis_roots.keys) / sizeof(genesis_roots.keys[0])) return {};
#else
  if (!auth::parse(bytes, length, parsed) || parsed.kind != auth::TRADE ||
      !auth::equal(bytes + 32, auth::signing_chain(genesis_roots.id), 32) || parsed.market != MARKET ||
      parsed.account >= sizeof(genesis_roots.keys) / sizeof(genesis_roots.keys[0])) return {};
#endif

  const ia::Key* found = ia::lookup(*ingress_keys, parsed.account, parsed.session);
#if TC_CB_LAZY_KEY_TABLES
  if (!found) return {nullptr, bytes, 0, false};
#else
  if (!found || !crypto::ed25519::fast::matches(found->key, 32, found->table))
    return {nullptr, bytes, 0, false};
#endif
  return {found, bytes, 0, false};
}

__device__ __noinline__ EdgeSignature check_edge_signature(const uint8_t* bytes, uint32_t length) {
  auto checked = bind_edge_signature(bytes, length);
  if (!checked.key) return checked;
  static_assert(ia::TRADE_BYTES == auth::HEADER_BYTES + sizeof(TxVector) + 2 + 64);
  constexpr uint32_t signed_bytes = auth::HEADER_BYTES + sizeof(TxVector);
  crypto::ed25519::VerifyScratch scratch;
#if TC_CB_LAZY_KEY_TABLES
  const uint32_t hot = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
      const_cast<uint32_t&>(checked.key->hot_slot)).load(cuda::memory_order_acquire);
  if (hot < ia::HOT_CAP &&
      crypto::ed25519::fast::matches(checked.key->key, 32, ingress_keys->hot_tables[hot])) {
    checked.valid = crypto::ed25519::fast::verify_prepared<ia::TABLE_GEOMETRY>(
        checked.key->key, 32, ingress_keys->hot_tables[hot], bytes, signed_bytes,
        bytes + signed_bytes + 2, 64, scratch);
  } else {
    checked.valid = crypto::ed25519::verify_valid_key(
        checked.key->key, 32, bytes, signed_bytes, bytes + signed_bytes + 2, 64, scratch);
  }
#else
  checked.valid = crypto::ed25519::fast::verify_prepared<ia::TABLE_GEOMETRY>(
      checked.key->key, 32, checked.key->table, bytes, signed_bytes,
      bytes + signed_bytes + 2, 64, scratch);
#endif
  checked.checked_ns = now_ns();
  return checked;
}

#if TC_CB_EDGE_STRIPED_CRYPTO
#include "core_b_external_api_edge_subgroup.cuh"
#endif

// Count every possible authority-changing row. The native TRADE family
// cannot install a session, even when its body or signature is rejected.
TC_FN bool edge_grant_candidate(const uint8_t* bytes, uint32_t length) {
#if TC_MARKET_TRANSFER
  if (auth::transfer_request(bytes, length)) return false;
#endif
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  return length != ia::TRADE_BYTES || auth::read32(bytes + 64) != auth::TRADE ||
         !auth::equal(bytes, domain, 32);
}

// The intake owner supplies a one-based upper bound on the next position
// this row could occupy. It has not ordered this row yet. Discarding earlier
// candidates can only decrease the position the row would receive.
TC_FN bool definite_edge_bad_signature(const EdgeSignature& checked, uint64_t position_upper_bound,
                                       uint64_t potential_grants_since_genesis = UINT64_MAX) {
  if (!checked.key || checked.valid || position_upper_bound <= checked.key->first_commit) return false;
  // A tracked stream beginning at fresh genesis starts with zero sessions.
  // Every slot ever installed required one earlier grant. No eviction could
  // have occurred among at most capacity potential grant predecessors.
#if defined(TC_TRAFFIC_ROOTS)
  constexpr uint32_t capacity = runtime::SESSIONS;
#else
  constexpr uint32_t capacity = 8;
#endif
  if (potential_grants_since_genesis && potential_grants_since_genesis <= capacity) return true;
  using Horizon = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
  uint64_t horizon = Horizon(const_cast<uint64_t&>(checked.key->present_through)).load(cuda::memory_order_acquire);
#if TC_CB_LAZY_KEY_TABLES
  if (ingress_keys) {
    const uint64_t shared = Horizon(const_cast<uint64_t&>(ingress_keys->global_present_through))
        .load(cuda::memory_order_acquire);
    if (shared > horizon) horizon = shared;
  }
#endif
  return position_upper_bound <= horizon;
}

TC_FN bool definite_edge_bad_signature(const uint8_t* bytes, uint32_t length,
                                       uint64_t position_upper_bound) {
  return definite_edge_bad_signature(check_edge_signature(bytes, length), position_upper_bound);
}

// The same immutable RX bytes must remain owned from check through publication.
// Only call for a placed row. The sink rebinds its zero-based position, bytes
// and actual admission key before consuming this positive cryptographic fact.
__device__ __noinline__ bool publish_edge_signature(const EdgeSignature& checked, uint32_t range,
                                                      uint64_t position) {
  if (!checked.key || !checked.valid || !ingress_facts || (!RANGE_RING_ON && range >= MAX_RANGES)) return false;
  auto& memo = ingress_facts[position & (ia::CAP - 1)];
  using Signal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  Signal state(memo.state);
  uint32_t old = state.load(cuda::memory_order_relaxed);
  if ((old != ia::FREE && old != ia::READY) ||
      !state.compare_exchange_strong(old, ia::WRITING, cuda::memory_order_acquire)) return false;
  if (old == ia::READY && memo.position >= position) {
    state.store(ia::READY, cuda::memory_order_release);
    return false;
  }

  net::wide_copy(memo.bytes, checked.bytes, ia::TRADE_BYTES);
  net::wide_copy(memo.key, checked.key->key, 32);
  memo.position = position;
  memo.closed_at = &ingress_auth_closed[range];
  memo.checked_ns = checked.checked_ns;
  memo.answer = 2;
  state.store(ia::READY, cuda::memory_order_release);
  return true;
}
#endif
