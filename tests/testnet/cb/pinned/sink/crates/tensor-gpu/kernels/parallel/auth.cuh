#pragma once
#include <cuda/atomic>
#include "market.cuh"
#include "scan.cuh"
#include "falcon.cuh"
#include "../protocol/auth.cuh"
#if TC_S5A_WALK
#include "walk.cuh"
#endif

#ifndef TC_CB_ADAPTIVE_OPENING_VERIFY
#define TC_CB_ADAPTIVE_OPENING_VERIFY 0
#endif

#ifndef TC_CB_FRAME_FACTS
#define TC_CB_FRAME_FACTS 0
#endif
#ifndef TC_CB_FROZEN_TRADE_FACTS
#define TC_CB_FROZEN_TRADE_FACTS 0
#endif
namespace tc::parallel {
// A fact's profile: 1 a root's Falcon-512 signature (key: the root's 897 bytes), 2 an Ed25519 session's (key: 32
// bytes), 3 a Falcon-512 session's (key: the session's 897 bytes from auth::falcon_keys; docs/keys-and-identity.md).
// A profile 3 fact is used only after the scalar or batched verifier has marked it (session_pad
// FALCON_VERIFIED): admission (admit.cuh falcon_fact_decides) and apply_with (FactVerification::falcon_session) then
// take its answer for exactly its bytes, its session slot and that slot's current key; anything else is checked in
// order as before.
constexpr uint32_t FALCON_SESSION_PROFILE = 3, FALCON_VERIFIED = 0x666c6376u;
// GPU-internal facts only. Binding retains the exact complete request (including
// signature), public key and algorithm profile. Never serialized or peer-supplied.
struct VerificationFact {
#if TC_CB_FRAME_FACTS
  const auth::Request* frame;
#else
  auth::Request request;
#endif
  uint8_t key[crypto::falcon::PUBLIC_BYTES];
  alignas(4) uint8_t key_hash[32];  // Falcon session tag at the successful key read
  uint32_t profile,valid;
#if TC_CB_ADAPTIVE_OPENING_VERIFY
  uint32_t verified_opening_trade;
#endif
  // A grant in this window can supply a prepared table for its exact key.
  // Admission still needs to authorize the grant before using that key.
  uint32_t session, session_pad;
  const auth::SessionTable* grant_table;
  const uint8_t* falcon_key_ptr;  // Valid only during the joined exec_facts verification wave.
  TC_FN const uint8_t* falcon_key() const { return falcon_key_ptr ? falcon_key_ptr : key; }
  static constexpr uint32_t FROZEN = 1u << 31;
  TC_FN bool falcon_verified() const {
    return profile == FALCON_SESSION_PROFILE && (session_pad & ~FROZEN) == FALCON_VERIFIED;
  }
  __host__ __device__ inline bool borrowed() const {
    return (profile == 2 || profile == FALCON_SESSION_PROFILE) && (session_pad & FROZEN);
  }
  __host__ __device__ inline void release_wire() {
#if TC_CB_FRAME_FACTS
    frame = nullptr;
    profile = valid = session_pad = 0;
#else
    if (borrowed() || (profile == FALCON_SESSION_PROFILE && falcon_key_ptr)) {
      profile = valid = session_pad = 0;
      request.length = 0;
    }
#endif
    falcon_key_ptr = nullptr;
  }
  __host__ __device__ inline const auth::Request& wire() const {
#if TC_CB_FRAME_FACTS
    return *frame;
#else
#if TC_CB_FROZEN_TRADE_FACTS
    if (borrowed()) {
      const auth::Request* row;
      __builtin_memcpy(&row, request.bytes, sizeof(row));
      return *row;
    }
#endif
    return request;
#endif
  }
  // The slim sink owns the frame until its grid joins. Other builds retain
  // value ownership except for explicitly frozen trades.
  __host__ __device__ inline void bind_request(const auth::Request& source, bool frozen) {
#if TC_CB_FRAME_FACTS
    frame = &source;
    if (frozen) session_pad = FROZEN;  // only a parsed TRADE may take the projection shortcut
#else
    request.length = source.length;
#if TC_CB_FROZEN_TRADE_FACTS
    if (frozen) {
      auto* row = &source;
      __builtin_memcpy(request.bytes, &row, sizeof(row));
      session_pad = FROZEN;
      return;
    }
#endif
    static_assert(alignof(auth::Request) >= 4 && offsetof(auth::Request, bytes) == 0);
    auto* dst = reinterpret_cast<uint32_t*>(request.bytes);
    const auto* src = reinterpret_cast<const uint32_t*>(source.bytes);
    for (uint32_t i = 0; i < source.length / 4; ++i) dst[i] = src[i];
    for (uint32_t i = source.length & ~3u; i < source.length; ++i) request.bytes[i] = source.bytes[i];
#endif
  }
};
struct FactVerification {
  const VerificationFact& fact;
  uint32_t hits=0,misses=0;
  TC_FN bool verify(bool root,const uint8_t* key,const uint8_t* bytes,uint32_t length,
                    const auth::Parsed& p,auth::Scratch& scratch,const auth::SessionTable* table=nullptr) {
    auto key_len=root?crypto::falcon::PUBLIC_BYTES:32u;
    if (fact.profile == (root ? 1u : 2u)) {
      const auto& wire = fact.wire();
      if (wire.length == length && auth::equal(fact.key,key,key_len) &&
          (wire.bytes == bytes || auth::equal(wire.bytes,bytes,length))) {
        ++hits; return fact.valid;
      }
    }
    ++misses;auth::ScalarVerification scalar;return scalar.verify(root,key,bytes,length,p,scratch,table);
  }
  // A Falcon session's signature (apply_with): the verified profile 3 fact of exactly these bytes and this key, else
  // the check itself (auth::falcon_session_valid).
  TC_FN bool falcon_session(const uint8_t* key,const uint8_t* bytes,uint32_t length,const auth::Parsed& p,
                            auth::FalconScratch& scratch) {
    // A later grant can replace bytes at the very same pool address.
    if (fact.falcon_verified() && !fact.falcon_key_ptr) {
      const auto& wire = fact.wire();
      if (wire.length == length && auth::same_bytes(fact.key, key, crypto::falcon::PUBLIC_BYTES) &&
          (wire.bytes == bytes || auth::same_bytes(wire.bytes, bytes, length))) {
        ++hits; return fact.valid;
      }
    }
    ++misses;return auth::falcon_session_valid(key,bytes,p,scratch);
  }
};
#if TC_VERIFY_ONCE
// Each request's signature verified once on this card:
// the leader verified every request at intake (request_checks.cuh), again in its execution window
// (preverify) and again in its own node's admission (preverify), each ~1 ms. A check that passed is
// remembered by SHA-256 over exactly what it read (the key, the signed bytes, the signature, with
// their lengths), and preverify takes a remembered key as that answer. The verification is a pure
// function of those bytes (the session table is the key's, the warp form the same decision), so
// the answer is the same. Only passes are kept, so a torn read of an entry being overwritten can
// only miss. Device memory of the process, its actors' memo of one function.
// Direct-mapped: an entry lives at the slot its own digest
// names (its first four bytes, modulo the size), so a lookup compares one slot, all 32 bytes; a
// later pass whose digest names the same slot replaces it (that request then misses and is verified
// again). 8,192 entries, 256 KB: a load's working set (the ring of 256 held about a fifth of it).
constexpr uint32_t VONCE_KEYS = 8192;
__device__ uint8_t tc_vonce[VONCE_KEYS][32];
__device__ unsigned int tc_vonce_next;  // unused since the table is direct-mapped (kept: layout of diagnostics)
__device__ unsigned long long tc_vonce_counts[3];  // remembered, taken, verified anyway
TC_FN uint32_t vonce_slot(const uint8_t d[32]) { return auth::read32(d) % VONCE_KEYS; }
TC_FN void vonce_digest(Sha256& h, const uint8_t* key, uint32_t key_len, const uint8_t* message, uint32_t message_len,
                        const uint8_t* signature, uint32_t signature_len, uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/verified-once/v1";
  uint8_t lens[12]; auth::write32(lens, key_len); auth::write32(lens + 4, message_len); auth::write32(lens + 8, signature_len);
  sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, lens, 12); sha_update(&h, key, key_len);
  sha_update(&h, message, message_len); sha_update(&h, signature, signature_len); sha_final(&h, out);
}
TC_FN void vonce_digest(const uint8_t* key, uint32_t key_len, const uint8_t* message, uint32_t message_len,
                        const uint8_t* signature, uint32_t signature_len, uint8_t out[32]) {
  Sha256 h;
  vonce_digest(h, key, key_len, message, message_len, signature, signature_len, out);
}
TC_FN bool vonce_known(const uint8_t d[32]) { return auth::equal(tc_vonce[vonce_slot(d)], d, 32); }
TC_FN void vonce_remember(const uint8_t d[32]) {
  const uint32_t at = vonce_slot(d);
  for (unsigned i = 0; i < 32; ++i) tc_vonce[at][i] = d[i];
  __threadfence(); atomicAdd(&tc_vonce_counts[0], 1ull);
}
#endif

// The job owns one row per input until both stages join. The warp reads the
// exact key used for the memo digest, with no decoded-key cache.
enum class FalconStart { invalid, remembered, decoded };
static __device__ __noinline__ FalconStart start_falcon(const uint8_t* key, const auth::Request& wire,
                                                        auth::Scratch& row, bool lookup, bool already_parsed = false) {
  auto& p = row.parsed;
  if ((!already_parsed && !auth::parse(wire.bytes, wire.length, p)) || p.signature_len < 2 || p.signature[0] != 0xb9 ||
      p.signature[1] != 0 || key[0] != 9) return FalconStart::invalid;
#if TC_VERIFY_ONCE
  if (lookup) {
    auto* digest = row.memo_digest;
    vonce_digest(row.memo_hash, key, crypto::falcon::PUBLIC_BYTES, wire.bytes, p.signed_len, p.signature, p.signature_len, digest);
    if (vonce_known(digest)) {
      atomicAdd(&tc_vonce_counts[1], 1ull);
      return FalconStart::remembered;
    }
  }
  const unsigned mask = __activemask();
  if ((threadIdx.x & 31) == unsigned(__ffs(mask) - 1)) atomicAdd(&tc_vonce_counts[2], (unsigned long long)__popc(mask));
#endif
  return falcon_hash_decode(wire.bytes, p.signed_len, p.signature, p.signature_len, row.falcon)
      ? FalconStart::decoded : FalconStart::invalid;
}
TC_FN bool finish_falcon(const uint8_t* key, auth::Scratch& row, bool lookup) {
  const bool valid = falcon_ntt_norm(key, row.falcon);
#if TC_VERIFY_ONCE
  if (lookup && valid && !(threadIdx.x & 31)) vonce_remember(row.memo_digest);
#endif
  return valid;
}
template<uint32_t H> struct FalconQueue {
  uint32_t count, session_count, rows[H];
#if TC_CB_GROUP_OBSERVED_SIGNERS || TC_CB_PARALLEL_SIGNATURE_FAMILIES
  uint32_t root_count;  // signature scheduler diagnostics count profile 1 only, including memo hits
#endif
  TC_FN void clear() {
    count = session_count = 0;
#if TC_CB_GROUP_OBSERVED_SIGNERS || TC_CB_PARALLEL_SIGNATURE_FAMILIES
    root_count = 0;
#endif
  }
  TC_FN void append(uint32_t i) {
    const unsigned mask = __activemask(), lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
    uint32_t start = lane == leader ? atomicAdd(&count, uint32_t(__popc(mask))) : 0;
    start = __shfl_sync(mask, start, leader);
    rows[start + __popc(mask & ((1u << lane) - 1))] = i;
  }
};

template<uint32_t S> struct SessionIndex {
  static constexpr uint32_t CAPACITY = 2 * S;
  static constexpr uint32_t PROBES = 16;
  uint32_t slots[CAPACITY];
  uint32_t overflow;
  uint32_t built_count;
  uint64_t last_granted_at;

  TC_FN static uint32_t start(uint32_t account, uint64_t session) {
    uint64_t hash = session ^ (uint64_t(account) << 32);
    hash ^= hash >> 30;
    hash *= 0xbf58476d1ce4e5b9ull;
    hash ^= hash >> 27;
    hash *= 0x94d049bb133111ebull;
    return uint32_t((hash ^ (hash >> 31)) % CAPACITY);
  }

  template<uint32_t R, uint32_t H, class Group>
  __device__ __noinline__ void build(const auth::State<R,S,H>& state, Group group) {
    const uint32_t rank = group.rank(), lanes = group.size(), count = state.session_count;
    // Fast incremental path: while session_count < S, existing slots never move.
    const bool can_incremental = !overflow && count < S && built_count > 0 && built_count <= count &&
        state.sessions[built_count - 1].granted_at == last_granted_at;
    if (can_incremental && built_count == count) return;
    const uint32_t first_new = can_incremental ? built_count : 0u;
    if (!can_incremental) {
      if (!rank) overflow = 0;
      for (uint32_t i = rank; i < CAPACITY; i += lanes) slots[i] = S;
      group.sync();
    }
    if (count <= S) {
      for (uint32_t i = first_new + rank; i < count; i += lanes) {
        const auto& session = state.sessions[i];
        const uint32_t first = start(session.account, session.id);
        bool stored = false;
        for (uint32_t step = 0; step < PROBES; ++step) {
          auto* slot = &slots[(first + step) % CAPACITY];
          const uint32_t old = atomicCAS(slot, S, i);
          if (old == S) { stored = true; break; }
          const auto& existing = state.sessions[old];
          if (existing.account == session.account && existing.id == session.id) {
            atomicMin(slot, i);
            stored = true;
            break;
          }
        }
        if (!stored) atomicOr(&overflow, 1u);
      }
    }
    group.sync();
    if (!rank) {
      built_count = count <= S ? count : 0u;
      last_granted_at = (built_count && built_count <= S) ? state.sessions[built_count - 1].granted_at : 0ull;
    }
    group.sync();
  }
};

// The index is a hint derived from the same immutable opening state. An
// overflow retains the authoritative scan, including its first-slot ordering.
template<bool FrozenOpening = false, uint32_t R, uint32_t S, uint32_t H>
TC_FN uint32_t fact_session(const auth::State<R,S,H>& state, const auth::Parsed& p, const SessionIndex<S>* index) {
  if (index && (FrozenOpening || !index->overflow)) {
    const uint32_t first = SessionIndex<S>::start(p.account, p.session);
    for (uint32_t step = 0; step < SessionIndex<S>::PROBES; ++step) {
      const uint32_t slot = index->slots[(first + step) % SessionIndex<S>::CAPACITY];
      if (slot == S) return S;
      const auto& session = state.sessions[slot];
      if (session.account == p.account && session.id == p.session) return slot;
    }
    // A spill touched all of this key's probe positions. Other keys still
    // have their first-slot answer in the completed, immutable opening index.
    if (!FrozenOpening || !index->overflow) return S;
  }
  for (uint32_t i = 0; i < state.session_count; ++i)
    if (state.sessions[i].account == p.account && state.sessions[i].id == p.session) return i;
  return S;
}

// Only key hypotheses. Signature facts still rebind to admitted session state.
// Each entry retains the first syntactically valid grant for (account, nonce).
enum class GrantDispatch { empty, ordinary, provisional };

template<uint32_t H> struct GrantIndex {
  static constexpr uint32_t CAPACITY = SessionIndex<H>::CAPACITY;
  static constexpr uint32_t PROBES = SessionIndex<H>::PROBES;
#if TC_CB_LAZY_KEY_TABLES
  // Cover ceiling (4), steady (10), and onboarding stampedes (250) in one
  // warp-parallel GrantIndex::build pass so same-range trades never fall back
  // to scalar verify_valid_key and admit never repeats public_key_point.
  static constexpr uint32_t PREPARED = 256;
  const auth::Request* source;
  uint32_t slots[CAPACITY], overflow, table_count;
  uint32_t deferred_count, deferred_bad;
  enum : uint32_t { ARMED = 2, BUILDING, PROVED, REJECTED };  // row_ready in deferred mode
  using TableSignal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  uint16_t prepared[H];
#else
  static constexpr uint32_t PREPARED = 32;
  const auth::Request* source;
  uint32_t slots[CAPACITY], overflow, table_count;
  uint32_t deferred_count, deferred_bad;
  enum : uint32_t { ARMED = 2, BUILDING, PROVED, REJECTED };  // row_ready in deferred mode
  using TableSignal = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  uint8_t prepared[H];
#endif
#if TC_CB_SLIM_LIVE_SINK
  // Each deferred grant has at most one Falcon warp (deferred_falcon CAS).
  // Use its task ordinal, independent of the block or grid geometry. The Ed
  // table warp for that same grant can use its ordinary row concurrently.
  crypto::falcon::VerifyScratch falcon_verify_scratch[PREPARED];
#endif
  auth::SessionTable tables[PREPARED];
  uint32_t grant_event[PREPARED], row_ready[PREPARED], deferred_falcon[PREPARED];
  crypto::ed25519::fast::ge_p3 bases[PREPARED][auth::SessionTable::ROWS];
  crypto::ed25519::fast::LadderRow ladder[PREPARED][4 * auth::SESSION_TABLE * (auth::SessionTable::ROWS - 1) + 1];

  TC_FN static bool same(const auth::Request& request, uint32_t account, uint64_t nonce) {
    return auth::read32(request.bytes + 72) == account && auth::read64(request.bytes + 80) == nonce;
  }

  template<bool Deferred, class Group>
  TC_FN void index_events(const auth::Request* events, uint32_t count, Group group) {
    const uint32_t rank = group.rank(), lanes = group.size();
    if (!rank) {
      source = events; overflow = 0; table_count = 0; deferred_count = 0;
      if constexpr (Deferred) deferred_bad = 0;
    }
    for (uint32_t i = rank; i < CAPACITY; i += lanes) slots[i] = H;
    group.sync();
    for (uint32_t i = group.task_rank(); i < count; i += lanes) {
      prepared[i] = PREPARED;
      const auto& event = events[i];
      const uint32_t kind = event.length >= auth::HEADER_BYTES ? auth::read32(event.bytes + 64) : 0;
      if (kind != auth::GRANT) {
        // The provisional fact phase still parses and binds every trade.
        if constexpr (Deferred) if (kind != auth::TRADE) atomicOr(&deferred_bad, 1u);
        continue;
      }
      auth::Parsed grant;
      if (!auth::parse(event.bytes, event.length, grant)) {
        if constexpr (Deferred) atomicOr(&deferred_bad, 1u);
        continue;
      }
      const uint32_t first = SessionIndex<H>::start(grant.account, grant.nonce);
      bool stored = false;
      for (uint32_t step = 0; step < PROBES; ++step) {
        auto* slot = &slots[(first + step) % CAPACITY];
        const uint32_t old = atomicCAS(slot, H, i);
        if (old == H) { stored = true; break; }
        if (same(events[old], grant.account, grant.nonce)) {
          atomicMin(slot, i);
          stored = true;
          break;
        }
      }
      if (!stored) atomicOr(&overflow, 1u);
      const uint32_t at = atomicAdd(&table_count, 1u);
      if (at < PREPARED) {
        grant_event[at] = i;
        if constexpr (Deferred) {
          row_ready[at] = 0;
          deferred_falcon[at] = 0;
        }
      }
    }
    group.sync();
  }

  template<class Group>
  __device__ __noinline__ void build(const auth::Request* events, uint32_t count,
                                      auth::Scratch* scratch, Group group) {
    index_events<false>(events, count, group);
    const uint32_t rank = group.rank(), lanes = group.size();
    const uint32_t active = min(table_count, PREPARED);
    if (!active) return;
    constexpr uint32_t rows = auth::SessionTable::ROWS;
    const bool recover = rows <= 32 && !(blockDim.x % 32);
    const bool columns = auth::SESSION_TABLE == 2 && recover && lanes >= blockDim.x && lanes % blockDim.x == 0;
    if (columns) {
      const uint32_t blocks = lanes / blockDim.x;
      const uint32_t warp = rank / blockDim.x + (threadIdx.x / 32) * blocks;
      for (uint32_t at = warp; at < active; at += lanes / 32) {
        const uint32_t i = grant_event[at];
        auto& work = scratch[i];
        uint32_t ok = 0;
        if (!(threadIdx.x & 31)) {
          const uint8_t* key = events[i].bytes + auth::HEADER_BYTES;
          ok = crypto::ed25519::canonical_key_point(key, work.prepare_work.row, work.ed);
          row_ready[at] = ok;
        }
        __syncwarp();
        if (__shfl_sync(0xffffffffu, ok, 0))
          crypto::ed25519::fast::key_ladder_columns<auth::SESSION_TABLE>(work.prepare_work.row, ladder[at]);
      }
    } else {
      for (uint32_t at = group.task_rank(); at < active; at += lanes) {
        const uint32_t i = grant_event[at];
        auto& work = scratch[i];
        const uint8_t* key = events[i].bytes + auth::HEADER_BYTES;
        row_ready[at] = crypto::ed25519::canonical_key_point(key, work.prepare_work.row, work.ed);
        if (row_ready[at]) {
          if (recover) crypto::ed25519::fast::key_ladder<auth::SESSION_TABLE>(work.prepare_work.row, ladder[at]);
          else crypto::ed25519::fast::prepare_bases<auth::SESSION_TABLE>(bases[at], work.prepare_work.row);
        }
      }
    }
    group.sync();
    if constexpr (rows <= 32) {
      if (recover) {
        for (uint32_t at = rank / 32; at < active; at += lanes / 32)
          if (row_ready[at])
            crypto::ed25519::fast::recover_key_bases<auth::SESSION_TABLE>(
                scratch[grant_event[at]].prepare_work.row, ladder[at], bases[at]);
        group.sync();
      }
    }
    for (uint32_t r = group.task_rank(); r < active * rows; r += lanes) {
      const uint32_t at = r / rows, row = r % rows;
      if (row_ready[at]) crypto::ed25519::fast::prepare_row(tables[at].rows[row], bases[at][row]);
    }
    group.sync();
    for (uint32_t at = group.task_rank(); at < active; at += lanes) {
      const uint32_t i = grant_event[at];
      auto& table = tables[at];
      if (!row_ready[at] || !crypto::ed25519::fast::prepared_prime_order(
            table, crypto::ed25519::fast::digit_space(scratch[i].ed))) {
        // A failed rebuild leaves this event on the scalar path. Also clear
        // the previous key so the scratch slot cannot advertise its old rows.
        for (auto& byte : table.key) byte = 0;
        continue;
      }
      const uint8_t* key = events[i].bytes + auth::HEADER_BYTES;
      for (uint32_t j = 0; j < 32; ++j) table.key[j] = key[j];
      prepared[i] = at;
    }
    group.sync();
  }

  // The private caller exclusively owns this index, the immutable requests and
  // the grant events' scratch until its full grid has rejoined every worker.
  template<class Group>
  __device__ __noinline__ GrantDispatch discover_deferred(
      const auth::Request* events, uint32_t count, Group group) {
    if (!events || !count || count > H || blockDim.x % 32) {
      if (!group.rank()) deferred_count = 0;
      group.sync();
      return GrantDispatch::ordinary;
    }
    index_events<true>(events, count, group);
    const uint32_t grants = table_count;
    if (!grants) return GrantDispatch::empty;
    const bool complete = !deferred_bad && !overflow && grants <= PREPARED;
    if (complete && !group.rank()) deferred_count = count;
    // Every rank has taken its own stable dispatch snapshot before an
    // ordinary rebuild may reset the old count or flags.
    group.sync();
    return complete ? GrantDispatch::provisional : GrantDispatch::ordinary;
  }

  // Require each provisional grant fact to bind the original frame and
  // genesis key. Falcon and the session-key proof both finish before seal.
  template<uint32_t R, class Group>
  __device__ __noinline__ bool arm_deferred(const auth::Request* events, uint32_t count,
      const auth::Genesis<R>& genesis, const VerificationFact* facts, Group group) {
    if (!facts || !count || source != events || count != deferred_count) return false;
    for (uint32_t at = group.rank(); at < table_count; at += group.size()) {
      const uint32_t i = grant_event[at];
      const auto& event = events[i];
      const auto& fact = facts[i];
      const uint32_t account = auth::read32(event.bytes + 72);
      if (account >= R || fact.profile != 1 || !fact.valid || fact.wire().length != event.length ||
          !auth::equal(fact.key, genesis.keys[account], crypto::falcon::PUBLIC_BYTES) ||
          !auth::equal(fact.wire().bytes, event.bytes, event.length))
        atomicOr(&deferred_bad, 1u);
    }
    group.sync();
    const bool valid = !deferred_bad;
    if (valid) {
      for (uint32_t at = group.rank(); at < table_count; at += group.size()) {
        uint32_t empty = 0;
        TableSignal(row_ready[at]).compare_exchange_strong(empty, ARMED, cuda::memory_order_release);
      }
    } else if (!group.rank()) deferred_count = 0;
    group.sync();
    return valid;
  }

  // All 32 lanes take the same grant. A repeated dispatch after a grid join
  // can claim an omitted grant without rebuilding a ready or rejected one.
  __device__ __noinline__ void prepare_deferred_warp(uint32_t at, auth::Scratch* scratch) {
    if (!deferred_count || at >= table_count || !scratch) return;
    const uint32_t lane = threadIdx.x % 32;
    uint32_t owner = 0;
    if (!lane) {
      uint32_t expected = ARMED;
      owner = TableSignal(row_ready[at]).compare_exchange_strong(expected, BUILDING, cuda::memory_order_acq_rel);
    }
    if (!__shfl_sync(0xffffffffu, owner, 0)) return;

    const uint32_t i = grant_event[at];
    auto& work = scratch[i];
    auto& table = tables[at];
    const uint8_t* key = source[i].bytes + auth::HEADER_BYTES;
    constexpr uint32_t rows = auth::SessionTable::ROWS;
    uint32_t valid = 0;
    if (!lane) {
      valid = crypto::ed25519::canonical_key_point(key, work.prepare_work.row, work.ed);
      if (valid) {
        if constexpr (auth::SESSION_TABLE != 2) {
          if constexpr (rows <= 32)
            crypto::ed25519::fast::key_ladder<auth::SESSION_TABLE>(work.prepare_work.row, ladder[at]);
          else crypto::ed25519::fast::prepare_bases<auth::SESSION_TABLE>(bases[at], work.prepare_work.row);
        }
      }
    }
    valid = __shfl_sync(0xffffffffu, valid, 0);
    __syncwarp();
    if (valid) {
      if constexpr (auth::SESSION_TABLE == 2) {
        crypto::ed25519::fast::key_ladder_columns<auth::SESSION_TABLE>(work.prepare_work.row, ladder[at]);
        // Every recovery lane reads column data written by its peers.
        __syncwarp();
      }
      if constexpr (rows <= 32) crypto::ed25519::fast::recover_key_bases<auth::SESSION_TABLE>(
          work.prepare_work.row, ladder[at], bases[at]);
      for (uint32_t row = lane; row < rows; row += 32)
        crypto::ed25519::fast::prepare_row(table.rows[row], bases[at][row]);
    }
    __syncwarp();
    if (!lane) {
      valid = valid && crypto::ed25519::fast::prepared_prime_order(table, crypto::ed25519::fast::digit_space(work.ed));
      for (uint32_t b = 0; b < 32; ++b) table.key[b] = valid ? key[b] : 0;
      TableSignal(row_ready[at]).store(valid ? PROVED : REJECTED, cuda::memory_order_release);
    }
  }

  // Ordinary table(event) remains null throughout this mode. A private reader
  // must name the original grant and acquire its completed subgroup proof.
  TC_FN const auth::SessionTable* deferred_table(const auth::Request* events, uint32_t at, uint32_t event) {
    if (source != events || event >= deferred_count || at >= table_count || grant_event[at] != event) return nullptr;
    if (TableSignal(row_ready[at]).load(cuda::memory_order_acquire) != PROVED) return nullptr;
    const auto& table = tables[at];
    return crypto::ed25519::fast::matches(events[event].bytes + auth::HEADER_BYTES, 32, table) ? &table : nullptr;
  }

  TC_FN const auth::SessionTable* table(uint32_t event) const {
    const uint32_t at = prepared[event];
    return at < PREPARED ? &tables[at] : nullptr;
  }

  TC_FN uint32_t before(uint32_t index, const auth::Parsed& trade) const {
    const uint32_t first = SessionIndex<H>::start(trade.account, trade.session);
    for (uint32_t step = 0; step < PROBES; ++step) {
      const uint32_t event = slots[(first + step) % CAPACITY];
      if (event == H) break;
      if (same(source[event], trade.account, trade.session))
        return event < index ? event : H;
    }
    return H;
  }
};

TC_FN bool session_signed_kind(uint32_t kind) {
#if TC_MAKER_SLOTS
  return auth::session_kind(kind);
#else
  return kind == auth::TRADE;
#endif
}

#if TC_WORM_GUARD
// A WORM's signature (its sender validator's hot key, from the worm table) is checked here, in the parallel signature
// stage with every other row's, not on rank 0 where the WORM is applied as a barrier (outside review, 11-30, item 3).
// Worm facts have a separate profile from both session schemes. apply_worm takes the answer when the fact binds the same bytes and the same
// key (worm_verified), and checks the signature itself otherwise.
// The verification's scratch is a small global pool, not the stack (a stack frame here would grow every thread of
// the pipeline kernels by its 1.6 KB): one slot a row index, taken with a lock. A row whose slot is busy gets no
// fact (profile 0), and apply_worm then checks its signature itself.
constexpr uint32_t WORM_PROFILE = 4, WORM_SCRATCH = 64;
__device__ crypto::ed25519::VerifyScratch tc_worm_fact_scratch[WORM_SCRATCH];
__device__ uint32_t tc_worm_fact_busy[WORM_SCRATCH];
template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void worm_fact(const auth::State<R,S,H>& parent, const auth::Request& request,
                                              uint32_t index, VerificationFact& fact) {
  worm::Parsed w;
  if (!worm::parse(request.bytes, request.length, w) || w.kind != worm::WORM_KIND) return;
  const uint32_t at = index % WORM_SCRATCH;
  if (atomicCAS(&tc_worm_fact_busy[at], 0u, 1u) != 0u) return;
  __threadfence();
  const uint8_t* key = parent.worm.senders[w.sender];
  fact.bind_request(request, false);
  for (uint32_t i = 0; i < 32; ++i) fact.key[i] = key[i];
  fact.valid = crypto::ed25519::verify_valid_key(key, 32, request.bytes, w.signed_len, w.signature,
                                                 worm::SIGNATURE_BYTES, tc_worm_fact_scratch[at]);
  fact.profile = WORM_PROFILE;
  __threadfence();
  atomicExch(&tc_worm_fact_busy[at], 0u);
}
TC_FN bool worm_verified(FactVerification& v, const uint8_t* key, const uint8_t* bytes, uint32_t length,
                         const auth::Parsed& p, auth::Scratch& scratch) {
  const auto& f = v.fact;
  if (f.profile == WORM_PROFILE && f.wire().length == length && auth::equal(f.key, key, 32) &&
      (f.wire().bytes == bytes || auth::equal(f.wire().bytes, bytes, length))) { ++v.hits; return f.valid; }
  ++v.misses; auth::ScalarVerification scalar; return scalar.verify(false, key, bytes, length, p, scratch);
}
#endif
template<bool Frozen = false,uint32_t R,uint32_t S,uint32_t H>
TC_FN void prepare_fact(const auth::State<R,S,H>& parent,const auth::Genesis<R>& genesis,
    const auth::Request* requests,uint32_t index,VerificationFact& fact,const SessionIndex<S>* directory=nullptr,
    const GrantIndex<H>* grants=nullptr, bool frozen_falcon=Frozen, bool borrow_falcon_key=false,
    auth::Parsed* parsed_out=nullptr) {
  fact.falcon_key_ptr = nullptr;
  fact.session_pad = 0;   // FROZEN (a frozen trade's) or FALCON_VERIFIED (a checked Falcon session fact): neither yet
#if TC_CB_ADAPTIVE_OPENING_VERIFY
  fact.verified_opening_trade = 0;
#endif
  fact.profile=fact.valid=0;fact.session=S;fact.grant_table=nullptr;auth::Parsed p{};
  const auto& request=requests[index];
  const uint32_t request_length=request.length;
  auto save_parse = [&] {
    if (!parsed_out || (fact.profile != 1 && fact.profile != FALCON_SESSION_PROFILE)) return;
    *parsed_out = p;
    // A value-owned fact may outlive the input row. Bind both views to
    // exactly the bytes that start_falcon will hash.
    const auto* bytes = fact.wire().bytes;
    parsed_out->body = bytes + auth::HEADER_BYTES;
    parsed_out->signature = bytes + p.signed_len + 2;
  };
#if TC_WORM_GUARD
  if (worm::is_worm(request.bytes, request_length)) { worm_fact(parent, request, index, fact); return; }
#endif
  if(!auth::parse(request.bytes,request_length,p)||p.account>=R||parent.session_count>S)return;
  const uint8_t* key=nullptr;
  const bool indexed = grants && grants->source == requests;
  if (indexed && p.kind == auth::GRANT) fact.grant_table = grants->table(index);
  if (p.kind == auth::KEY || p.kind == auth::OPEN) return;  // apply_key verifies an OPEN with its joined key
#if TC_WORM_VM
  // Worm VM v2: parts and the leader's rows are unsigned (no fact); a hot WORM_CONTROL (authority byte 0) is signed by
  // its session like a trade, by the signed byte, never by its signature's length.
  if (auth::worm_vm_kind(p.kind) && auth::unsigned_kind(p.kind)) return;
  if (!session_signed_kind(p.kind) && !(p.kind == auth::WORM_CONTROL && p.body[1] == 0)) {
    key = auth::root_key(parent, genesis, p.account); if (!key) return;
  }
#else
  if (!session_signed_kind(p.kind)) { key = auth::root_key(parent, genesis, p.account); if (!key) return; }
#endif
  else {
    fact.session=fact_session<true>(parent,p,directory);
    if(fact.session<S&&auth::session_falcon(parent.sessions[fact.session])) {
      const auto& signer = parent.sessions[fact.session];
      auth::FalconKeyRead read;
      if (!auth::falcon_key_read(signer, fact.session, read)) return;
      if (!borrow_falcon_key) {
        static_assert(offsetof(auth::FalconKey, key) % 4 == 0 && offsetof(VerificationFact, key) % 4 == 0);
        auto* dst = reinterpret_cast<uint32_t*>(fact.key);
        const auto* src = reinterpret_cast<const uint32_t*>(read.key);
        constexpr uint32_t words = crypto::falcon::PUBLIC_BYTES / 4;
        // Freeze the key too: the verifier and scalar fallback can outlive this seqlock read.
        // The two ABIs guarantee word alignment, but their 16-byte offsets can differ.
        uint32_t i = 0;
        for (; reinterpret_cast<uintptr_t>(dst + i) % alignof(uint4); ++i) dst[i] = src[i];
        for (; i + 4 <= words; i += 4) {
          uint4 chunk;
          __builtin_memcpy(&chunk, src + i, sizeof(chunk));
          *reinterpret_cast<uint4*>(dst + i) = chunk;
        }
        for (; i < words; ++i) dst[i] = src[i];
        for (uint32_t i = words * 4; i < crypto::falcon::PUBLIC_BYTES; ++i) fact.key[i] = read.key[i];
      }
      if (!auth::falcon_key_kept(read)) return;
      if (borrow_falcon_key) fact.falcon_key_ptr = read.key;
      __builtin_memcpy(fact.key_hash, signer.key, sizeof(fact.key_hash));
      fact.bind_request(request, frozen_falcon && p.kind == auth::TRADE);
      fact.profile=FALCON_SESSION_PROFILE;
      save_parse();
      return;
    }
    // Facts are Ed25519 for the other sessions (profile 2): a signature an Ed25519 session cannot have (not 64 bytes)
    // gets none, and neither does a slot of another scheme (apply_with refuses it).
    if(fact.session<S&&(!auth::session_ed25519(parent.sessions[fact.session])||p.signature_len!=64))return;
    if(fact.session<S) key=parent.sessions[fact.session].key;
    // This is only a key hypothesis. The original ordered apply must actually
    // authorize the grant and select this exact key before the fact can be used.
    if (!key) {
      if (indexed && !grants->overflow) {
        const uint32_t grant = grants->before(index, p);
        if (grant < H) {
          key = requests[grant].bytes + auth::HEADER_BYTES;
          fact.grant_table = grants->table(grant);
        }
      }
      else for (uint32_t i = 0; i < index; ++i) {
        auth::Parsed grant;
        if (auth::parse(requests[i].bytes, requests[i].length, grant) && grant.kind == auth::GRANT &&
            grant.account == p.account && grant.nonce == p.session) { key = grant.body; break; }
      }
      // A hypothesis from a GRANT (Ed25519) only; a 64-byte signature only. A GRANT_KEYED's session gets no fact.
      if (key && p.signature_len != 64) return;
    }
  }
  if(!key)return;
  fact.profile = session_signed_kind(p.kind) ? 2 : 1;
  fact.bind_request(request, Frozen && p.kind == auth::TRADE);
  save_parse();
  auto length=fact.profile==1?crypto::falcon::PUBLIC_BYTES:32u;
  for(unsigned i=0;i<length;++i)fact.key[i]=key[i];
}
// A Falcon session fact's signature on this thread: one signature a thread (auth::falcon_session_valid is the whole
// det512 check, decode, SHAKE256 sampling, NTTs and norm, on one thread), so a grid checks as many at once as it has
// threads; the verify-once memo first (a pass is remembered by what it read). Marks the fact checked.
TC_FN void verify_falcon_session_fact(VerificationFact& f, auth::Scratch& scratch) {
  const auto& wire = f.wire();
  auth::Parsed p;
  bool ok = false;
  if (f.profile == FALCON_SESSION_PROFILE && auth::parse(wire.bytes, wire.length, p)) {
#if TC_VERIFY_ONCE
    uint8_t d[32];
    vonce_digest(f.falcon_key(), crypto::falcon::PUBLIC_BYTES, wire.bytes, p.signed_len, p.signature, p.signature_len, d);
    if (vonce_known(d)) { ok = true; atomicAdd(&tc_vonce_counts[1], 1ull); }
    else {
      atomicAdd(&tc_vonce_counts[2], 1ull);
      ok = auth::falcon_session_valid(f.falcon_key(), wire.bytes, p, scratch.falcon);
      if (ok) vonce_remember(d);
    }
#else
    ok = auth::falcon_session_valid(f.falcon_key(), wire.bytes, p, scratch.falcon);
#endif
  }
  f.valid = ok;
  f.session_pad |= FALCON_VERIFIED;
}
template<uint32_t R,uint32_t S,uint32_t H,typename Group=BlockGroup>
__device__ __noinline__ void preverify(const auth::State<R,S,H>& parent,const auth::Genesis<R>& genesis,
    const auth::Request* requests,uint32_t count,VerificationFact* facts,auth::Scratch* scratch,bool warp_falcon,Group group={}) {
  for(unsigned i=group.task_rank();i<count;i+=group.size()) {
    prepare_fact(parent,genesis,requests,i,facts[i]);
    if(facts[i].profile==FALCON_SESSION_PROFILE){verify_falcon_session_fact(facts[i],scratch[i]);continue;}
    if(facts[i].profile==2||(facts[i].profile==1&&!warp_falcon)) {
      const auto& wire = facts[i].wire();
      auto& p=scratch[i].parsed;auth::parse(wire.bytes,wire.length,p);
#if TC_VERIFY_ONCE
      uint8_t d[32];const uint32_t kl=facts[i].profile==1?crypto::falcon::PUBLIC_BYTES:32u;
      vonce_digest(facts[i].key,kl,wire.bytes,p.signed_len,p.signature,p.signature_len,d);
      if(vonce_known(d)){facts[i].valid=1;atomicAdd(&tc_vonce_counts[1],1ull);continue;}
      atomicAdd(&tc_vonce_counts[2],1ull);
#endif
      auth::ScalarVerification scalar;
#if TC_CB_LAZY_KEY_TABLES
      facts[i].valid=scalar.verify(facts[i].profile==1,facts[i].key,wire.bytes,wire.length,p,scratch[i],
        facts[i].profile==2&&facts[i].session<S?auth::lazy_table_if_hot(facts[i].session, parent.sessions[facts[i].session].key):nullptr);
#else
      facts[i].valid=scalar.verify(facts[i].profile==1,facts[i].key,wire.bytes,wire.length,p,scratch[i],
        facts[i].profile==2&&facts[i].session<S?&parent.sessions[facts[i].session].table:nullptr);
#endif
#if TC_VERIFY_ONCE
      if(facts[i].valid)vonce_remember(d);
#endif
    }
  }
  group.sync();
  if(warp_falcon)for(unsigned i=group.rank()/32;i<count;i+=group.size()/32) {
    if(facts[i].profile!=1)continue;
    // Parsed pointers refer only to the immutable fact copy. Each warp's lanes
    // see the same input; only lane zero stores its result.
    const auto& wire = facts[i].wire();
    auth::Parsed p;auth::parse(wire.bytes,wire.length,p);
#if TC_VERIFY_ONCE
    {uint8_t d[32];vonce_digest(facts[i].key,crypto::falcon::PUBLIC_BYTES,wire.bytes,p.signed_len,p.signature,p.signature_len,d);
     // lane 0 decides for the warp (the verifier below is the whole warp's)
     if(__shfl_sync(0xffffffffu,vonce_known(d)?1:0,0)){if(!(group.rank()%32)){facts[i].valid=1;atomicAdd(&tc_vonce_counts[1],1ull);}continue;}}
#endif
    bool ok=falcon_verify_warp(facts[i].key,crypto::falcon::PUBLIC_BYTES,wire.bytes,
      p.signed_len,p.signature,p.signature_len,scratch[i].falcon);
    if(!(group.rank()%32))facts[i].valid=ok&&p.signature[1]==0;
#if TC_VERIFY_ONCE
    if(!(group.rank()%32)&&ok&&p.signature[1]==0){uint8_t d[32];vonce_digest(facts[i].key,crypto::falcon::PUBLIC_BYTES,wire.bytes,p.signed_len,p.signature,p.signature_len,d);vonce_remember(d);}
#endif
  }
  group.sync();
}
#if TC_ADMIT_PAR
namespace wadmit {
struct ReceiptLease;
template<uint32_t R,uint32_t S,uint32_t H> struct Work;
template<bool Deferred,uint32_t R,uint32_t S,uint32_t H,typename Out,typename W>
static __device__ __noinline__ void window(auth::State<R,S,H>* s, const auth::Genesis<R>* genesis, const auth::Request* requests,
    uint32_t begin, uint32_t end, Out outputs, W* w, const VerificationFact* facts, auth::Scratch* scratch, GridGroup grid,
    ReceiptLease* lease=nullptr, uint32_t prepared_slots=0, bool cached_falcon_parses=false);
template<uint32_t R,uint32_t S,uint32_t H> TC_FN void work_reset(Work<R,S,H>& a);
}
#endif
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
// P4.4 (TC_ADMIT_REPLAY): a follower's replay admits a proposal's requests with the execution job's
// parallel admission (admit.cuh, included at the end of this file), on the same candidate, to the
// same bytes as the in-order loop.
#if !TC_S5A_WALK || !(defined(TC_ADMIT_PAR) && TC_ADMIT_PAR)
#error "TC_ADMIT_REPLAY needs the S5a walk (the replay's deferred trades) and TC_ADMIT_PAR (admit.cuh)"
#endif
struct ReplayOut { auth::Result result; auth::Admission admission; uint8_t hash[32]; uint32_t error; };
template<typename G> struct IsGrid { static constexpr bool value = false; };
template<> struct IsGrid<GridGroup> { static constexpr bool value = true; };
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t Tile> struct ReplayWork {
  auth::State<R,S,H> candidate;
  VerificationFact facts[Tile];auth::Scratch scratch[Tile];
#if !(TC_CB_SLIM_LIVE_SINK && TC_ADMIT_REPLAY && TC_S5A_WALK)
  MarketWork<Tile> market;
  SegmentedWork<Tile,64> scan;
#endif
  auth::Admission admissions[Tile];
#if TC_FORMAT_B
  TxVector trades[Tile];uint64_t positions[Tile];uint32_t trade_to_event[Tile],trade_count;
  uint8_t requests[Tile][32]; // format B: each trade's request hash, which its leaf binds
#else
  TxVector trades[Tile];uint64_t positions[Tile];uint32_t trade_to_event[Tile],trade_count;
#endif
  auth::Result results[Tile];auth::Admission admission;
  uint64_t cycles[5];uint32_t hits,misses;
#if TC_S5A_WALK
  // S5a: the batched walk's fills and outcomes (walk.cuh); 16-byte aligned.
  alignas(16) WalkWork<Tile> walk;
#endif
#if defined(TC_SETTLE_REPLAY_PAR) && TC_SETTLE_REPLAY_PAR
  // The settlement replay's run bookkeeping and the transcript
  // the node starts from (after its section). Scheduling only; nothing here is state.
  struct SettleRun {
    uint32_t begin, end, imports, stop;
    uint64_t executed;
    auth::Admission adm; uint32_t pad;
    merkle::Transcript transcript; uint8_t history[32];
  } srun;
#endif
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
  // P4.4: the parallel admission's scratch and outputs (scheduling only; nothing here is state).
  alignas(16) wadmit::Work<R,S,H> admit;
  ReplayOut outs[Tile];
  uint64_t applications;
#if !TC_CB_SLIM_LIVE_SINK
  uint64_t event_positions[Tile];uint32_t event_trades[Tile];
#endif  // The slim replay uses window<false>, which has no prefix outputs.
#endif
};
template<typename Work> struct DeferredExecution {
  Work& work;uint32_t event;
#if TC_UNIFIED
  // The unified engine (TC_UNIFIED): the same deferral; the walk applies the trade at its chain position (walk.cuh).
  TC_FN void apply(uni::Engine* market,const TxVector* tx,Outcome* out,const uint8_t* request) {
    auto i=work.trade_count++;work.trades[i]=*tx;work.positions[i]=++market->executed;
    for(unsigned j=0;j<32;++j)work.requests[i][j]=request[j];
    work.trade_to_event[i]=event;*out={};out->position=market->executed;
  }
#elif TC_FORMAT_B
  TC_FN void apply(MarketState* market,const TxVector* tx,Outcome* out,const uint8_t* request) {
    auto i=work.trade_count++;work.trades[i]=*tx;work.positions[i]=++market->executed;
    for(unsigned j=0;j<32;++j)work.requests[i][j]=request[j];
    work.trade_to_event[i]=event;*out={};out->position=market->executed;
  }
#else
  TC_FN void apply(MarketState* market,const TxVector* tx,Outcome* out) {
    auto i=work.trade_count++;work.trades[i]=*tx;work.positions[i]=++market->executed;
    work.trade_to_event[i]=event;*out={};out->position=market->executed;
  }
#endif
};
// Collective, explicitly selected historical replay. The candidate is private;
// callers must discard it unless APPLIED is returned. No tentative receipts are
// emitted here, and no partial candidate becomes visible on admission failure.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t Tile,typename Group=BlockGroup>
__device__ __noinline__ auth::Admission replay(const auth::State<R,S,H>& parent,const auth::Genesis<R>& genesis,
    const auth::Request* requests,uint32_t count,ReplayWork<R,S,H,Tile>& work,bool warp_falcon=true,Group group={},
    bool scan=false,bool require_applied=true,const VerificationFact* verified=nullptr) {
  if(count>Tile||group.size()<32||group.size()%32)return auth::CAPACITY_UNAVAILABLE;
  uint64_t stamp=0;if(!group.rank()){stamp=clock64();work.admission=auth::APPLIED;work.trade_count=work.hits=work.misses=0;}
  copy_market(parent.market,work.candidate.market,group);
  for(unsigned i=group.rank();i<R;i+=group.size())work.candidate.roots[i]=parent.roots[i];
  for(unsigned i=group.rank();i<S;i+=group.size())work.candidate.sessions[i]=parent.sessions[i];
  for(unsigned i=group.rank();i<H;i+=group.size())work.candidate.receipts[i]=parent.receipts[i];
  for(unsigned i=group.rank();i<32;i+=group.size())work.candidate.history[i]=parent.history[i];
  auth::copy_pending(parent,work.candidate,group);
  if(!group.rank()){work.candidate.session_count=parent.session_count;work.candidate.receipt_count=parent.receipt_count;
    work.candidate.transcript=parent.transcript;}
  group.sync();if(!group.rank()){work.cycles[0]=clock64()-stamp;stamp=clock64();}
  if(!verified)preverify(parent,genesis,requests,count,work.facts,work.scratch,warp_falcon,group);
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
  static_assert(Tile<=H,"the parallel admission's arrays are H long");
  if constexpr(IsGrid<Group>::value) {
    // P4.4: every request admitted (the in-order loop's break at the first refusal only stops work on
    // a candidate the caller then discards); results and admissions as the loop leaves them, and
    // work.admission the first refusal with require_applied, else the last request's.
    if(!group.rank()){work.cycles[1]=clock64()-stamp;stamp=clock64();wadmit::work_reset(work.admit);work.applications=0;}
    group.sync();
    wadmit::window<false>(&work.candidate,&genesis,requests,0,count,work.outs,&work,verified?verified:work.facts,work.scratch,group);
    for(unsigned i=group.rank();i<count;i+=group.size()){work.results[i]=work.outs[i].result;work.admissions[i]=work.outs[i].admission;}
    if(!group.rank()) {
      work.admission=count?work.outs[count-1].admission:auth::APPLIED;
      if(require_applied)for(unsigned i=0;i<count;++i)if(work.outs[i].admission!=auth::APPLIED){work.admission=work.outs[i].admission;break;}
      work.cycles[2]=clock64()-stamp;stamp=clock64();
    }
  } else
#endif
  if(!group.rank()) {
    work.cycles[1]=clock64()-stamp;stamp=clock64();
    for(unsigned i=0;i<count;++i) {
      FactVerification fact{verified?verified[i]:work.facts[i]};DeferredExecution<ReplayWork<R,S,H,Tile>> execution{work,i};
      work.admission=auth::apply_with(work.candidate,genesis,requests[i].bytes,requests[i].length,
        work.results[i],work.scratch[0],fact,execution);
      work.hits+=fact.hits;work.misses+=fact.misses;
      work.admissions[i]=work.admission;
      if(require_applied&&work.admission!=auth::APPLIED)break;
    }
    work.cycles[2]=clock64()-stamp;stamp=clock64();
  }
  group.sync();if(require_applied&&work.admission!=auth::APPLIED)return work.admission;
#if TC_S5A_WALK
  // S5a: the execution job's walk (walk.cuh), on the candidate's own market:
  // its book is still the parent's (deferred trades only moved its position).
  const uint64_t final_position=work.candidate.market.executed;
  group.sync();
#if TC_UNIFIED
  bool ok=walk_window<Tile>(work.candidate.market,work.trades,work.requests,work.positions,work.trade_count,work.walk,group,
                            auth::unified_marks(work.candidate));
#else
  bool ok=walk_window<Tile>(work.candidate.market,work.trades,work.requests,work.positions,work.trade_count,work.walk,group);
#endif
  if(!ok)return auth::CORRUPT_STATE;
  if(!group.rank())work.candidate.market.executed=final_position;
  group.sync();
#else
#if TC_FORMAT_B
  bool ok=scan ? segmented_window(parent.market,work.trades,work.requests,work.positions,work.trade_count,
    work.candidate.market.executed,work.scan,group) : market_window(parent.market,work.trades,work.requests,work.positions,
#else
  bool ok=scan ? segmented_window(parent.market,work.trades,work.positions,work.trade_count,
    work.candidate.market.executed,work.scan,group) : market_window(parent.market,work.trades,work.positions,
#endif
    work.trade_count,work.candidate.market.executed,work.market,0,false,group);
  if(!ok)return auth::CORRUPT_STATE;
  copy_market(scan?work.scan.candidate:work.market.candidate,work.candidate.market,group);
  group.sync();
#endif
  // The candidate's trees are the parent's with every leaf the window changed
  // marked. The lanes above are not asked what they wrote: the two states are
  // compared (commitment/market.cuh).
  merkle::kept_derive(parent.market,parent.kept,work.candidate.market,work.candidate.kept,group);
  if(!group.rank()) {
    work.cycles[3]=clock64()-stamp;stamp=clock64();
    // Admission recorded each trade before its outcome existed. Start again
    // from the parent's transcript and record every applied event, in stream
    // order, with its real outcome.
    auth::restore_transcript(work.candidate,parent);
#if TC_S5A_WALK
    for(unsigned i=0;i<work.trade_count;++i)work.results[work.trade_to_event[i]].trade=work.walk.outcomes[i];
#else
    for(unsigned i=0;i<work.trade_count;++i)work.results[work.trade_to_event[i]].trade=scan?work.scan.outcomes[i]:work.market.outcomes[i];
#endif
    for(unsigned i=0;i<count;++i) {
      auto& result=work.results[i];
      if(work.admissions[i]==auth::RETRY) {
        auto kept=auth::receipt_at(work.candidate,result.position);
        if(kept)result=kept->result;
        continue;
      }
      if(work.admissions[i]!=auth::APPLIED)continue;
      if(!auth::record(work.candidate,genesis,result))work.admission=auth::CORRUPT_STATE;
    }
    work.cycles[4]=clock64()-stamp;
  }
  group.sync();return work.admission==auth::CORRUPT_STATE?auth::CORRUPT_STATE:auth::APPLIED;
}
} // namespace tc::parallel
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
#include "admit.cuh"
#endif
