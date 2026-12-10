#pragma once
// Indexed pool admission (TC_INDEXED_ADMISSION; slice S2, item I1,
// ranked change 2 of the decision-time
// work). Scheduling only: no committed byte.
//
// pool_request (actor.cuh) scans the pool four times per request: for a byte
// copy, for a pooled session request with the same (account, session, nonce),
// for the root nonces that make a root request "next", and for a pooled grant
// that could authenticate a trade. Each scan visits pool positions 0..count-1
// in order and tests a condition on each. With the switch the loops and their
// bodies stay as they are; only the step from one position to the next goes
// through this index: `*_from(.., from)` gives the smallest position >= from
// whose entry could satisfy the condition, and the body tests the exact
// condition again on the request at that position. A position is skipped only
// when the index proves the condition false there (its summary differs in a
// field the condition compares), so every position the scan would accept is
// visited, in the same ascending order, with the same mutable state (the root
// walk's `next`, `authenticated`) as the scan: the same answer, the same
// counters, the same signature checks in the same order. Where order decides
// an outcome (which pooled grant authenticates a trade, so which keys are
// verified; the first copy found) it is the scan's ascending order.
//
// Storage: preallocated device globals, no heap and no Actor layout change.
// One Index per actor (claimed by its address, at most ACTORS actors; any
// further actor, or a pool larger than CAP, gets no index and scans as
// before). Per pool position a summary (bytes hash, length, kind, account,
// session, nonce); three open-addressing tables (linear probing, TABLE slots,
// at most CAP of them used, so a probe always ends at an empty slot) map a
// hash of a key to positions: bytes -> position, (account, session, nonce) of
// session-kind requests -> position, (account, nonce) of root requests ->
// position. Hashes only route; equality is always decided on the summary and
// then on the request itself.
//
// Validity: the index is valid for an actor while its `stamp` equals the
// actor's `term_pad` (an unused 64-bit pad of Actor; nonzero stamps only).
// Every change to the pool through pool_request takes a new stamp (added);
// actor_settle's compaction (removed) and actor_init (cleared, which already
// zeroes term_pad) make the actor's stamp 0, so the next use rebuilds the
// index from the pool. An actor's memory copied or restored over another
// carries a stamp its slot does not hold: rebuild. Deterministic: every
// lookup's result is a function of the pool alone.
#include "auth_wire.cuh"

namespace tc::consensus::admit_index {
#if defined(TC_HISTORY) && TC_HISTORY > 16384
constexpr uint32_t ACTORS = 16;  // H 32,768: an index is ~5.6 MB (64 of them would be 360 MB); a process runs at most 5 actors
#else
constexpr uint32_t ACTORS = 64;  // actors indexed at once; another scans
#endif
#if TC_PROPOSAL_FRAGMENTS
// S5b B: the pool (TC_POOL_WINDOWS x H; 2H by default) up to its positions; the table the power of two >= 4 x CAP.
constexpr uint32_t CAP = TC_POOL_WINDOWS * TC_HISTORY > 256 ? TC_POOL_WINDOWS * TC_HISTORY : 256;
constexpr uint32_t pow2_at_least(uint32_t x) { uint32_t p = 1; while (p < x) p <<= 1; return p; }
constexpr uint32_t TABLE = pow2_at_least(4 * CAP);
#else
constexpr uint32_t CAP = 256;    // pool positions an index holds (POOL <= CAP), 4x today's 64
constexpr uint32_t TABLE = 1024; // slots per table, a power of two, 4x CAP
#endif
constexpr uint32_t NONE = 0xffffffffu;
static_assert((TABLE & (TABLE - 1)) == 0 && TABLE > CAP, "a probe ends at an empty slot");
struct Index {
  unsigned long long owner; // the actor's address; 0: free
  uint64_t stamp;
  uint64_t hash[CAP], session[CAP], nonce[CAP];
  uint32_t length[CAP], kind[CAP], account[CAP], parsed[CAP];
  // pool position + 1; 0 empty
#if defined(TC_HISTORY) && TC_HISTORY > 16384
  // H 32,768: the pool's 65,536 positions + 1 need more than 16 bits.
  uint32_t by_bytes[TABLE], by_session[TABLE], by_root[TABLE];
#else
  uint16_t by_bytes[TABLE], by_session[TABLE], by_root[TABLE];
#endif
};

#if !TC_CB_SLIM_LIVE_SINK
__device__ Index indexes[ACTORS];
#endif
__device__ unsigned long long stamps;
__device__ unsigned long long rebuilds; // diagnostic only
#ifdef TC_ADMIT_TEST_HOOKS
// Test builds only (protocol/admission_index_selftest.cu): masks every hash,
// so that collisions can be forced (a mask of 0 puts every key in one chain).
__device__ uint64_t hash_mask = ~uint64_t(0);
#define TC_ADMIT_MASK(h) ((h) & hash_mask)
#else
#define TC_ADMIT_MASK(h) (h)
#endif

TC_FN bool session_class(uint32_t kind) {
#if TC_MAKER_SLOTS
  return auth::session_kind(kind);
#else
  return kind == auth::TRADE;
#endif
}
TC_FN uint64_t mix(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ (x >> 31);
}
// FNV-1a over the length and the bytes; out of line, no local buffer.
static __device__ __noinline__ uint64_t bytes_hash(const auth::Request& r) {
  uint64_t h = 0xcbf29ce484222325ull ^ r.length;
  const uint32_t n = r.length <= auth::MAX_REQUEST_BYTES ? r.length : auth::MAX_REQUEST_BYTES;
  for (uint32_t i = 0; i < n; ++i) { h ^= r.bytes[i]; h *= 0x100000001b3ull; }
  return TC_ADMIT_MASK(mix(h));
}
TC_FN uint64_t session_key(uint32_t account, uint64_t session, uint64_t nonce) {
  return TC_ADMIT_MASK(mix(mix(mix(account + 0x51ull) ^ session) ^ nonce));
}
TC_FN uint64_t root_key(uint32_t account, uint64_t nonce) {
  return TC_ADMIT_MASK(mix(mix(account + 0x7aull) ^ nonce));
}
#if defined(TC_HISTORY) && TC_HISTORY > 16384
TC_FN void put(uint32_t* table, uint64_t key, uint32_t position) {
  uint32_t s = uint32_t(key) & (TABLE - 1);
  while (table[s]) s = (s + 1) & (TABLE - 1);
  table[s] = position + 1;
}
#else
TC_FN void put(uint16_t* table, uint64_t key, uint32_t position) {
  uint32_t s = uint32_t(key) & (TABLE - 1);
  while (table[s]) s = (s + 1) & (TABLE - 1);
  table[s] = uint16_t(position + 1);
}
#endif
// Summarise pool position i (the request now there) and route it.
static __device__ __noinline__ void insert(Index& x, uint32_t i, const auth::Request& r, uint64_t h) {
  auth::Parsed p;
  const bool ok = auth::parse(r.bytes, r.length, p);
  x.hash[i] = h; x.length[i] = r.length; x.parsed[i] = ok;
  x.kind[i] = ok ? uint32_t(p.kind) : 0; x.account[i] = ok ? p.account : 0;
  x.session[i] = ok ? p.session : 0; x.nonce[i] = ok ? p.nonce : 0;
  put(x.by_bytes, h, i);
  if (!ok) return;
#if TC_WORM_VM
  // Worm VM v2: parts and leader rows have no nonce (their nonce field is a part index or a group number) and are found
  // by their bytes alone; a hot WORM_CONTROL (authority byte 0) is its session's, as a trade.
  if (auth::worm_vm_kind(p.kind) && auth::unsigned_kind(p.kind)) {}
  else if (session_class(p.kind) || (p.kind == auth::WORM_CONTROL && p.body[1] == 0))
    put(x.by_session, session_key(p.account, p.session, p.nonce), i);
  else put(x.by_root, root_key(p.account, p.nonce), i);
#else
  if (session_class(p.kind)) put(x.by_session, session_key(p.account, p.session, p.nonce), i);
  else put(x.by_root, root_key(p.account, p.nonce), i);
#endif
}
#if TC_BATCH_PATH
// The batch path's grid jobs (batch_intake.cuh): insert, from many threads at once. A slot is claimed by
// a 16-bit compare-and-swap; which empty slot a position lands in may vary, never which positions a
// lookup finds (the smallest at or after `from` whose summary matches, whatever the probe order).
#if defined(TC_HISTORY) && TC_HISTORY > 16384
TC_FN void put_shared(uint32_t* table, uint64_t key, uint32_t position) {
  uint32_t s = uint32_t(key) & (TABLE - 1);
  while (atomicCAS(reinterpret_cast<unsigned int*>(&table[s]), 0u, position + 1) != 0u) s = (s + 1) & (TABLE - 1);
}
#else
TC_FN void put_shared(uint16_t* table, uint64_t key, uint32_t position) {
  uint32_t s = uint32_t(key) & (TABLE - 1);
  while (atomicCAS(reinterpret_cast<unsigned short*>(&table[s]), (unsigned short)0, (unsigned short)(position + 1)) != 0)
    s = (s + 1) & (TABLE - 1);
}
#endif
static __device__ __noinline__ void insert_shared(Index& x, uint32_t i, const auth::Request& r, uint64_t h) {
  auth::Parsed p;
  const bool ok = auth::parse(r.bytes, r.length, p);
  x.hash[i] = h; x.length[i] = r.length; x.parsed[i] = ok;
  x.kind[i] = ok ? uint32_t(p.kind) : 0; x.account[i] = ok ? p.account : 0;
  x.session[i] = ok ? p.session : 0; x.nonce[i] = ok ? p.nonce : 0;
  put_shared(x.by_bytes, h, i);
  if (!ok) return;
#if TC_WORM_VM
  // Worm VM v2: parts and leader rows have no nonce (their nonce field is a part index or a group number) and are found
  // by their bytes alone; a hot WORM_CONTROL (authority byte 0) is its session's, as a trade.
  if (auth::worm_vm_kind(p.kind) && auth::unsigned_kind(p.kind)) {}
  else if (session_class(p.kind) || (p.kind == auth::WORM_CONTROL && p.body[1] == 0))
    put_shared(x.by_session, session_key(p.account, p.session, p.nonce), i);
  else put_shared(x.by_root, root_key(p.account, p.nonce), i);
#else
  if (session_class(p.kind)) put_shared(x.by_session, session_key(p.account, p.session, p.nonce), i);
  else put_shared(x.by_root, root_key(p.account, p.nonce), i);
#endif
}
#endif
static __device__ __noinline__ void clear(Index& x) {
  for (uint32_t i = 0; i < TABLE; ++i) x.by_bytes[i] = x.by_session[i] = x.by_root[i] = 0;
}
// The actor's index, claimed on first use; null: none (the pool is scanned).
template<typename A> static __device__ __noinline__ Index* slot(const A& a) {
  if (A::POOL > CAP) return nullptr;
  const auto self = reinterpret_cast<unsigned long long>(&a);
  uint32_t s = uint32_t(mix(self)) & (ACTORS - 1);
  for (uint32_t k = 0; k < ACTORS; ++k, s = (s + 1) & (ACTORS - 1)) {
    const auto owner = atomicAdd(&indexes[s].owner, 0ull);
    if (owner == self) return &indexes[s];
    if (!owner && atomicCAS(&indexes[s].owner, 0ull, self) == 0ull) return &indexes[s];
    if (atomicAdd(&indexes[s].owner, 0ull) == self) return &indexes[s];
  }
  return nullptr;
}
static_assert((ACTORS & (ACTORS - 1)) == 0, "actor slots are a power of two");
TC_FN uint64_t next_stamp() { return atomicAdd(&stamps, 1ull) + 1; }
// The index for the pool as it is now, rebuilt if it is not current.
template<typename A> static __device__ __noinline__ Index* ready(A& a) {
  Index* x = slot(a);
  if (!x) return nullptr;
  if (a.term_pad && x->stamp == a.term_pad) return x;
  clear(*x);
  for (uint32_t i = 0; i < a.request_count && i < CAP; ++i) insert(*x, i, a.requests[i], bytes_hash(a.requests[i]));
  atomicAdd(&rebuilds, 1ull);
  x->stamp = a.term_pad = next_stamp();
  return x;
}
// The index if it is current, else null (read-only callers: intake_key).
template<typename A> static __device__ __noinline__ const Index* peek(const A& a) {
  const Index* x = slot(a);
  return x && a.term_pad && x->stamp == a.term_pad ? x : nullptr;
}
// pool_request is about to place `r` at position a.request_count.
template<typename A> static __device__ __noinline__ void added(A& a, Index* x, const auth::Request& r, uint64_t h) {
  if (!x || a.request_count >= CAP) { a.term_pad = 0; return; }
  insert(*x, a.request_count, r, h);
  x->stamp = a.term_pad = next_stamp();
}
// Pool positions moved or were let go (actor_settle): rebuilt at next use.
template<typename A> static __device__ __noinline__ void removed(A& a) { a.term_pad = 0; }
// The pool was emptied (actor_init).
template<typename A> static __device__ __noinline__ void cleared(A& a) { a.term_pad = 0; }

// Smallest position >= from whose request could be a byte copy of `r`.
static __device__ __noinline__ uint32_t copy_from(const Index* x, const auth::Request& r, uint64_t h, uint32_t from) {
  if (!x) return from;
  uint32_t best = NONE;
  for (uint32_t s = uint32_t(h) & (TABLE - 1); x->by_bytes[s]; s = (s + 1) & (TABLE - 1)) {
    const uint32_t i = x->by_bytes[s] - 1u;
    if (i >= from && i < best && x->hash[i] == h && x->length[i] == r.length) best = i;
  }
  return best;
}
// Smallest position >= from holding a session-kind request of (account, session, nonce).
static __device__ __noinline__ uint32_t session_from(const Index* x, uint32_t account, uint64_t session, uint64_t nonce,
                                                     uint32_t from) {
  if (!x) return from;
  uint32_t best = NONE;
  for (uint32_t s = uint32_t(session_key(account, session, nonce)) & (TABLE - 1); x->by_session[s]; s = (s + 1) & (TABLE - 1)) {
    const uint32_t i = x->by_session[s] - 1u;
    if (i >= from && i < best && x->parsed[i] && session_class(x->kind[i]) && x->account[i] == account &&
        x->session[i] == session && x->nonce[i] == nonce) best = i;
  }
  return best;
}
// Smallest position >= from holding a root request (grant, revocation) of
// (account, nonce); grants only if `grants`.
static __device__ __noinline__ uint32_t root_from(const Index* x, uint32_t account, uint64_t nonce, bool grants, uint32_t from) {
  if (!x) return from;
  uint32_t best = NONE;
  for (uint32_t s = uint32_t(root_key(account, nonce)) & (TABLE - 1); x->by_root[s]; s = (s + 1) & (TABLE - 1)) {
    const uint32_t i = x->by_root[s] - 1u;
    if (i >= from && i < best && x->parsed[i] && !session_class(x->kind[i]) && x->account[i] == account &&
        x->nonce[i] == nonce && (!grants || x->kind[i] == auth::GRANT)) best = i;
  }
  return best;
}
} // namespace tc::consensus::admit_index
