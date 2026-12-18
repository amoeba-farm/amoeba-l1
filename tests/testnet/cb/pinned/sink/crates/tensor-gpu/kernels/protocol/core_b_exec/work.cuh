// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// The replay work area and the job's scratch, one each a process (Dims; the authority's grant order or its
// serialized stream; ExecScratch), the state banks (TC_CB_TEST_STATE_BANK), the committed and candidate
// states, and the grid's price-level packing (TC_CB_GRID_PRICE_PACK).

// ---- the replay work area and the job's own scratch, one each a process (runtime.cu sets the pointers) -------
template<typename T> struct Dims;
template<uint32_t R, uint32_t S, uint32_t H> struct Dims<auth::State<R,S,H>> {
  static constexpr uint32_t R_ = R, S_ = S, H_ = H;
  using Work = parallel::ReplayWork<R,S,H,H>;
};
#if TC_AUTH_MERKLE_AUTHORITY
template<uint32_t S> struct GrantOrder {
  uint32_t unused;
};
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN const uint32_t* order_grants(const auth::State<R,S,H>&, GrantOrder<S>&, parallel::GridGroup) {
  return nullptr;
}
#include "authority_tiles.cuh"
#else
__host__ __device__ constexpr uint32_t grant_sort_width(uint32_t count) {
  uint32_t width = 1;
  while (width < count) width *= 2;
  return width;
}

template<uint32_t S> struct GrantOrder {
  uint32_t slots[grant_sort_width(S)];
  uint32_t needs_sort;
};

// Most grants append to the table. When a revoked slot is reused, restore
// canonical grant order with a sorting network over slot indices. The end
// marker is a slot outside the table so no grant position is reserved.
template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ const uint32_t* order_grants(const auth::State<R,S,H>& state, GrantOrder<S>& order,
                                                   parallel::GridGroup g) {
  const uint32_t count = state.session_count;
  if (count <= 1 || count > S) return nullptr;
  const uint32_t rank = g.rank(), lanes = g.size(), width = grant_sort_width(count);
  if (!rank) order.needs_sort = 0;
  g.sync();
  for (uint32_t i = rank; i < width; i += lanes) {
    order.slots[i] = i < count ? i : S;
    if (i && i < count && state.sessions[i - 1].granted_at > state.sessions[i].granted_at)
      atomicOr(&order.needs_sort, 1u);
  }
  g.sync();
  if (order.needs_sort) {
    for (uint32_t span = 2; span <= width; span *= 2) {
      for (uint32_t stride = span / 2; stride; stride /= 2) {
        for (uint32_t pair = rank; pair < width / 2; pair += lanes) {
          const uint32_t left = (pair / stride) * (2 * stride) + pair % stride;
          const uint32_t right = left + stride;
          const uint32_t a = order.slots[left], b = order.slots[right];
          const bool out_of_order = b != S && (a == S || state.sessions[a].granted_at > state.sessions[b].granted_at);
          if (out_of_order == ((left & span) == 0)) {
            order.slots[left] = b;
            order.slots[right] = a;
          }
        }
        g.sync();
      }
    }
  }
  return order.slots;
}

template<uint32_t R, uint32_t S> struct AuthorityMessage {
  static constexpr uint32_t ROOT_WORDS = R * auth::AUTHORITY_CURSOR_WORDS;
  static constexpr uint32_t WORDS = 2 + ROOT_WORDS + S * auth::AUTHORITY_SESSION_WORDS;
  static_assert(uint64_t(8 + WORDS) * 32 <= UINT32_MAX, "authority SHA length must fit its low word");
  alignas(16) uint32_t words[WORDS];
  alignas(16) uint32_t schedule[(8 + WORDS + 3 + 15) / 16][64];
  uint8_t digest[32];
  uint32_t invalid, sealed;
};
#endif

// Prepared short waves leave their seal to the ordinary commitment lane.
template<class Packet>
TC_FN bool exec_short_seal(uint32_t prepared_slots, uint32_t sessions, uint32_t lanes) {
  const uint32_t words = 2 + Packet::ROOT_WORDS + sessions * auth::AUTHORITY_SESSION_WORDS;
#if TC_UNIFIED
  return prepared_slots && sha_domain_blocks(words) <= 32 && uni::ACCOUNT_GROUPS <= lanes / 32;
#else
  return prepared_slots && sha_domain_blocks(words) <= 32 && merkle::ACCOUNT_GROUPS <= lanes / 32;
#endif
}

#if !TC_AUTH_MERKLE_AUTHORITY
// Serialize independent records into the canonical little-endian stream.
// The original seal still authenticates the same SHA-256 message and serves
// as the independent unpacked state readback.
template<uint32_t R, uint32_t S, uint32_t H, class Group>
__device__ __noinline__ const uint32_t* pack_authority(const auth::State<R,S,H>& state,
    const uint32_t* order, AuthorityMessage<R,S>& packet, uint64_t executed, Group g) {
  constexpr uint32_t session_begin = 2 + R * auth::AUTHORITY_CURSOR_WORDS;
  const uint32_t count = state.session_count, rank = g.rank(), lanes = g.size();
  if (count > S) return nullptr;
  if (!rank) {
    packet.invalid = 0;
    packet.words[0] = R;
    packet.words[session_begin - 1] = count;
  }
  g.sync();
  for (uint32_t a = rank; a < R; a += lanes) {
    uint32_t* p = packet.words + 1 + a * auth::AUTHORITY_CURSOR_WORDS;
    const auto& root = state.roots[a];
    p[0] = uint32_t(root.next); p[1] = uint32_t(root.next >> 32); p[2] = root.exhausted;
    p[3] = uint32_t(root.revoked); p[4] = uint32_t(root.revoked >> 32);
  }
  for (uint32_t i = rank; i < count; i += lanes) {
    const uint32_t slot = order ? order[i] : i;
    const uint32_t prior = i ? (order ? order[i - 1] : i - 1) : 0;
    if (slot >= count || (i && prior >= count)) {
      atomicOr(&packet.invalid, 1u);
      continue;
    }
    const auto& v = state.sessions[slot];
    const uint64_t after = i ? state.sessions[prior].granted_at : 0;
    if (!auth::authority_session_valid_at<R>(v, after, executed)) {
      atomicOr(&packet.invalid, 1u);
      continue;
    }
    uint32_t* p = packet.words + session_begin + i * auth::AUTHORITY_SESSION_WORDS;
    p[0] = v.account; p[1] = auth::session_active_word(v);   // the scheme mark only when not Ed25519 (auth.cuh)
    p[2] = uint32_t(v.id); p[3] = uint32_t(v.id >> 32);
    p[4] = uint32_t(v.granted_at); p[5] = uint32_t(v.granted_at >> 32);
    for (uint32_t j = 0; j < 8; ++j) p[6 + j] = auth::read32(v.key + 4 * j);
    p[14] = uint32_t(v.nonce.top); p[15] = uint32_t(v.nonce.top >> 32);
    p[16] = uint32_t(v.nonce.used); p[17] = uint32_t(v.nonce.used >> 32);
  }
  g.sync();
  return packet.invalid ? nullptr : packet.words;
}

// One aligned load per lane supplies the 64 expanded words of one block.
// This warp alone consumes them. Stream through L2 without retaining the
// schedule in the L1 used by adjacent signature warps.
static __device__ __forceinline__ uint2 authority_word_pair(const uint32_t* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}

static __device__ __forceinline__ void authority_round(uint32_t kw, uint32_t a, uint32_t b, uint32_t c,
    uint32_t& d, uint32_t e, uint32_t f, uint32_t g, uint32_t& h) {
  const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + kw;
  const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
  d += t1;
  h = t1 + t2;
}

// The authority warp has already published every schedule after resume.
// Its lanes replicate the same state, exchanging only the two independent
// schedule words each fetched. Lane zero owns all persistent writes.
static __device__ __noinline__ void authority_warp_finish(const uint32_t (*rows)[64], uint32_t count,
    uint8_t* digest, uint32_t resume, uint32_t checkpoint, uint32_t* saved) {
  const uint32_t lane = threadIdx.x & 31;
  uint32_t s0 = resume ? saved[0] : 0x6a09e667u, s1 = resume ? saved[1] : 0xbb67ae85u;
  uint32_t s2 = resume ? saved[2] : 0x3c6ef372u, s3 = resume ? saved[3] : 0xa54ff53au;
  uint32_t s4 = resume ? saved[4] : 0x510e527fu, s5 = resume ? saved[5] : 0x9b05688cu;
  uint32_t s6 = resume ? saved[6] : 0x1f83d9abu, s7 = resume ? saved[7] : 0x5be0cd19u;
  uint2 words{};
  if (resume < count) words = authority_word_pair(rows[resume] + 2 * lane);
  for (uint32_t block = resume; block < count; ++block) {
    uint2 next{};
    if (block + 1 < count) next = authority_word_pair(rows[block + 1] + 2 * lane);
    uint32_t a = s0, b = s1, c = s2, d = s3, e = s4, f = s5, g = s6, h = s7;
    // Eight rounds restore the register names to their original roles.
#pragma unroll 1
    for (uint32_t src = 0; src < 32; src += 4) {
      const uint32_t w0 = __shfl_sync(~0u, words.x, src),     w1 = __shfl_sync(~0u, words.y, src);
      const uint32_t w2 = __shfl_sync(~0u, words.x, src + 1), w3 = __shfl_sync(~0u, words.y, src + 1);
      const uint32_t w4 = __shfl_sync(~0u, words.x, src + 2), w5 = __shfl_sync(~0u, words.y, src + 2);
      const uint32_t w6 = __shfl_sync(~0u, words.x, src + 3), w7 = __shfl_sync(~0u, words.y, src + 3);
      authority_round(w0, a,b,c,d,e,f,g,h); authority_round(w1, h,a,b,c,d,e,f,g);
      authority_round(w2, g,h,a,b,c,d,e,f); authority_round(w3, f,g,h,a,b,c,d,e);
      authority_round(w4, e,f,g,h,a,b,c,d); authority_round(w5, d,e,f,g,h,a,b,c);
      authority_round(w6, c,d,e,f,g,h,a,b); authority_round(w7, b,c,d,e,f,g,h,a);
    }
    words = next;
    s0 += a; s1 += b; s2 += c; s3 += d; s4 += e; s5 += f; s6 += g; s7 += h;
    if (!lane && block + 1 == checkpoint) {
      saved[0] = s0; saved[1] = s1; saved[2] = s2; saved[3] = s3;
      saved[4] = s4; saved[5] = s5; saved[6] = s6; saved[7] = s7;
    }
  }
  if (!lane) {
    const uint32_t state[8] = {s0,s1,s2,s3,s4,s5,s6,s7};
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      digest[4*i] = uint8_t(state[i] >> 24); digest[4*i+1] = uint8_t(state[i] >> 16);
      digest[4*i+2] = uint8_t(state[i] >> 8); digest[4*i+3] = uint8_t(state[i]);
    }
  }
}

template<bool ReleasePreparers = false, bool WarpInput = false,
         uint32_t R, uint32_t S, uint32_t H, class Group>
__device__ __noinline__ void prepare_authority_digest(const auth::State<R,S,H>& state,
    const uint32_t* order, AuthorityMessage<R,S>& packet, auth::AuthorityPrefixCheckpoint<R>& prefix,
    uint64_t executed, Group g) {
  const uint32_t* words = pack_authority(state, order, packet, executed, g);
  if (!words) return;
  using Prefix = auth::AuthorityPrefixCheckpoint<R>;
  constexpr uint32_t checkpoint = Prefix::BLOCKS;
  const uint32_t count = 2 + AuthorityMessage<R,S>::ROOT_WORDS + state.session_count * auth::AUTHORITY_SESSION_WORDS;
  const uint32_t blocks = sha_domain_blocks(count), rank = g.rank();
  uint32_t resume = 0;
  if constexpr (checkpoint) {
    if (prefix.valid) {
      if (!rank) prefix.mismatch = 0;
      g.sync();
      bool different = false;
      for (uint32_t i = rank; i < Prefix::MESSAGE_WORDS; i += g.size())
        different |= prefix.previous[i] != words[i];
      if (different) atomicOr(&prefix.mismatch, 1u);
      g.sync();
      if (!prefix.mismatch) resume = checkpoint;
    }
    if (!resume)
      for (uint32_t i = rank; i < Prefix::MESSAGE_WORDS; i += g.size())
        prefix.previous[i] = words[i];
  }
  for (uint32_t block = rank + resume; block < blocks; block += g.size())
    sha_domain_expand<true>(auth::AUTHORITY_DOMAIN, words, count, block, blocks, packet.schedule[block]);
  g.sync();
  if constexpr (WarpInput) {
    if (rank < 32) authority_warp_finish(packet.schedule, blocks, packet.digest, resume, checkpoint, prefix.state);
  } else if (!rank) {
    sha_expanded_finish<true>(packet.schedule, blocks, packet.digest, resume, prefix.state, checkpoint, prefix.state);
  }
  if (!rank) {
    prefix.valid = 1;
    packet.sealed = 1;
  }
  // During matching, the grid rendezvous publishes the digest and checkpoint.
  // Only lane zero reads the prepared schedules past their preceding barrier.
  if constexpr (!ReleasePreparers) g.sync();
}
#else
template<bool ReleasePreparers = false, bool WarpInput = false,
         uint32_t R, uint32_t S, uint32_t H, class Group>
TC_FN void prepare_authority_digest(const auth::State<R,S,H>&, const uint32_t*,
    AuthorityMessage<R,S>&, auth::AuthorityPrefixCheckpoint<R>&, uint64_t, Group) {}
#endif

template<uint32_t H, uint32_t R, uint32_t S> struct alignas(16) ExecScratch {
  using AuthorityCheckpoint = auth::AuthorityPrefixCheckpoint<R>;
#if TC_CB_EXEC_LEGACY
  auth::Request events[H];   // the node without its refused events (a rerun's input)
#endif
  uint32_t map[H];           // the node's index of each event walked
#if TC_CB_ARCHIVE_BODY
  uint32_t archive_sums[1024];
#endif
  uint8_t leaves[H][32], nodes[H][32];  // the receipt leaves and the tree's levels (window_level's layout)
#if TC_CB_CHAIN_RECEIPT_ROOTS
  RollingJob<H> rolling;
#endif
#if TC_CB_CHAIN_SPEC_EXEC
  uint64_t speculative_arrival[H];
  uint32_t speculative_slot[H];
#endif
#if TC_CB_PACKED_PRICE_LEAF && TC_SHA_WORDS && !TC_CHUNKED_LEVELS
  // Append so the receipt, archive and speculative arrays keep their offsets and alignment.
  merkle::PackedLevelMessage packed_level;
#endif
#if TC_CB_EXEC_OPENING_MAP
  parallel::book::Work opening_book;
  uint32_t opening_book_ok;
#endif
#if TC_CB_EXEC_OVERLAP_AUTH_ROOT
  uint32_t auth_fallback;
#if TC_CB_REFUSAL_EQUIVALENCE
  uint32_t normalized_failure, corrected_refusals;
#if TC_CB_PREVERIFY_NONCE_CONTENDERS
#if TC_CB_ADAPTIVE_OPENING_VERIFY
  uint32_t had_bad_signature, precheck_all;
#if TC_CB_VERIFY_FIRST_ON_REPLAY
  uint64_t failed_attempt_ns, verified_wave_ns;
#endif
#endif
  uint32_t contender_owner[2 * H], contender[H];
#endif
#endif
#if TC_CB_SPARSE_GRANT_RETRY
  uint32_t retry_regular_grants;
#endif
  uint32_t auth_has_controls;
  uint32_t auth_prepared_slots;
#if TC_CB_EXEC_OVERLAP_AUTH_MATCH
  uint32_t auth_checked_prefix;
#endif
#endif
#if TC_CB_GRID_C2_PRICE
  merkle::chunk_grid::Work chunk_work;
#endif
#if TC_CB_INERT_KEPT
  uint32_t other_applied_kind;
#endif
  GrantOrder<S> grant_order;
  parallel::SessionIndex<S> session_index;
  parallel::GrantIndex<H> grant_index;
#if TC_CB_DEFER_GRANT_PROOF
  const auth::SessionTable* deferred_tables[parallel::GrantIndex<H>::PREPARED];
  static constexpr uint32_t DEFERRED_CHECKED = 1u << 31;
  static_assert(H < DEFERRED_CHECKED);
  uint32_t deferred_trade_count, deferred_trade[H];
#endif
  AuthorityMessage<R,S> authority;
#if TC_UNIFIED
  // The unified engine's root is its kept trees' (auth::commitment_kept_grid): no account leaves staged here; the
  // grid's book checks and steps work here.
  uni::RootWork root_work;
#elif TC_BOOK_ROOT_GRID && !TC_MAKER_SLOTS
  merkle::ForestChanged root_changed;
#else
  uint8_t account_leaves[merkle::ACCOUNT_GROUPS][32];
#endif
#if TC_CB_ROLLING_FRAME_PREHASH
  uint8_t rolling_frames[H][32];
  uint32_t rolling_frames_ready;
#endif
  parallel::FalconQueue<H> falcon_queue;
#if TC_CB_CHECKED_BOOK_CACHE
  uint32_t root_book_checked_ok;
#endif
};
template<typename A> struct ExecTypes {
#if TC_CB_100K_SCALE
  using State = typename A::StateType;
#else
  using State = decltype(A::stream_candidate);
#endif
  static constexpr uint32_t H = Dims<State>::H_;
  using Work = typename Dims<State>::Work;
  using Scratch = ExecScratch<H, Dims<State>::R_, Dims<State>::S_>;
};
template<typename A> TC_FN auto& actor_genesis(A& a) {
#if TC_CB_100K_SCALE
  return *a.genesis_ptr;
#else
  return a.genesis;
#endif
}
template<typename A> TC_FN const auto& actor_genesis(const A& a) {
#if TC_CB_100K_SCALE
  return *a.genesis_ptr;
#else
  return a.genesis;
#endif
}
__device__ void* tc_cb_replay;   // ExecTypes<Validator>::Work
__device__ void* tc_cb_scratch;  // ExecTypes<Validator>::Scratch
TC_FN void exec_attach(void* replay, void* scratch) {
  invalidate_checked_book();
  tc_cb_replay = replay;
  tc_cb_scratch = scratch;
}
#if TC_WORM_VIEW
// The worm view (tensor/worm/README.md): a sequence word, odd while the committed state a model reads
// (live_committed) is being replaced and even otherwise. The model runtime reads it before and after
// its read and keeps the read only when both are equal and even. Nothing here waits for a reader.
#if TC_CB_EXEC_LEGACY
#error "worm view: not wired into the legacy execution job (TC_CB_EXEC_LEGACY)"
#endif
__device__ unsigned long long tc_worm_seq;
__device__ unsigned long long* tc_worm_notice;  // host-mapped copy for the runtime's pacing (null: none)
#if TC_WORM_PROPOSED
// Step 5 (TC_WORM_PROPOSED): speculative results saved, the proposed state's pacing. The notice word then carries
// both: this count in its high 32 bits, tc_worm_seq's low 32 bits below (its low bit still "being replaced").
__device__ unsigned long long tc_worm_spec;
TC_FN unsigned long long worm_notice_word(unsigned long long seq) {
  return (*reinterpret_cast<volatile unsigned long long*>(&tc_worm_spec) << 32) | (seq & 0xFFFFFFFFull);
}
#else
TC_FN unsigned long long worm_notice_word(unsigned long long seq) { return seq; }
#endif
TC_FN void worm_seq_bump() {
  __threadfence();
  const unsigned long long seq = atomicAdd(&tc_worm_seq, 1ull) + 1;
  __threadfence();
  if (tc_worm_notice) *reinterpret_cast<volatile unsigned long long*>(tc_worm_notice) = worm_notice_word(seq);
}
#endif

#if TC_CB_TEST_STATE_BANK
// A ring of TC_CB_STATE_BANKS whole states (2 = the original pair). Bank 0 is the
// actor's stream_candidate, bank 1 the replay work's candidate, banks 2.. are the
// listener's own (live_state_extra, set before the first job). Each job copies the
// current bank into the next one, walks it there and then makes it current, so the
// states after the last K-1 jobs stay intact in their banks. A listener that runs
// ahead of agreement (tests/private_prefix_sink.cuh) returns to one of them when a
// checked COMMIT orders differently ("speculation: discard and continue",
// a known gap).
#ifndef TC_CB_STATE_BANKS
#define TC_CB_STATE_BANKS 2
#endif
constexpr uint32_t LIVE_STATE_BANKS = TC_CB_STATE_BANKS;
static_assert(LIVE_STATE_BANKS >= 2 && LIVE_STATE_BANKS <= 64, "state bank ring size");
__device__ uint32_t live_state_bank_mode, live_state_bank;
__device__ unsigned long long live_state_bank_publications;
__device__ void* live_state_extra[LIVE_STATE_BANKS > 2 ? LIVE_STATE_BANKS - 2 : 1];
TC_FN uint32_t live_bank_next(uint32_t bank) { return bank + 1 == LIVE_STATE_BANKS ? 0u : bank + 1; }
template<typename A> TC_FN auto& live_bank(A& actor, uint32_t bank) {
  using W = typename ExecTypes<A>::Work;
  using S = typename ExecTypes<A>::State;
  if (bank == 1) return static_cast<W*>(tc_cb_replay)->candidate;
  if (bank >= 2 && bank < LIVE_STATE_BANKS) return *static_cast<S*>(live_state_extra[bank - 2]);
#if TC_CB_100K_SCALE
  return *actor.stream_candidate_ptr;
#else
  return actor.stream_candidate;
#endif
}
#endif

template<typename A> TC_FN auto& live_committed(A& actor) {
#if TC_CB_TEST_STATE_BANK
  // The listener has one validator and a single canonical execution stream.
  // Only change the flag at the grid join, between state generations.
  // Other streams use private snapshots, never this state reference.
  return live_bank(actor, *reinterpret_cast<volatile uint32_t*>(&live_state_bank));
#elif TC_CB_100K_SCALE
  return *actor.stream_candidate_ptr;
#else
  return actor.stream_candidate;
#endif
}

template<typename A, typename W> TC_FN auto& live_candidate(A& actor, W* work) {
#if TC_CB_TEST_STATE_BANK
  (void)work;
  return live_bank(actor, live_bank_next(*reinterpret_cast<volatile uint32_t*>(&live_state_bank)));
#else
  (void)actor;
  return work->candidate;
#endif
}

#if TC_CB_TEST_STATE_BANK
#if TC_CB_CUT_BANK_AHEAD
// The pinned sink grants write permission to exactly one future bank for this
// job. The current bank and every addressable rollback mark remain protected.
struct CopyAheadLease {
  const void *owner, *permission_owner;
  uint64_t permission_generation, generation, publication;
  uint32_t allowed, ready, source, destination;
  uint8_t node[32];
};
__device__ CopyAheadLease copy_ahead;
__device__ unsigned long long copy_ahead_stats[4]; // offered, taken, blocked, rebuilt
struct CopyAheadWorkers {
  TC_FN uint32_t rank() const { return (blockIdx.x - 1) * blockDim.x + threadIdx.x; }
  TC_FN uint32_t size() const { return (gridDim.x - 1) * blockDim.x; }
};
#endif
// Banks and member offsets can be eight-aligned. Peel a shared half-vector
// at either end, and retain the word copy when the addresses differ mod 16.
TC_FN void copy_bank_span(const void* from, void* to, size_t bytes, unsigned rank, unsigned lanes) {
  auto* dst = static_cast<uint64_t*>(to);
  const auto* src = static_cast<const uint64_t*>(from);
  if ((reinterpret_cast<uintptr_t>(src) ^ reinterpret_cast<uintptr_t>(dst)) & 15) {
    for (size_t i = rank; i < bytes / 8; i += lanes) dst[i] = src[i];
    return;
  }
  if (bytes && (reinterpret_cast<uintptr_t>(src) & 8)) {
    if (!rank) *dst = *src;
    ++src;
    ++dst;
    bytes -= 8;
  }
  const auto* vectors = reinterpret_cast<const uint4*>(src);
  auto* out = reinterpret_cast<uint4*>(dst);
  for (size_t i = rank; i < bytes / 16; i += lanes) out[i] = vectors[i];
  if (!rank && (bytes & 8)) dst[bytes / 8 - 1] = src[bytes / 8 - 1];
}
// Both banks already hold device-owned state. A point table is a canonical,
// immutable function of the full key, so a target bank can keep its table
// when it already has that key. Everything admission mutates is copied.
template<uint32_t R, uint32_t S, uint32_t H, class BankGroup>
__device__ __noinline__ void copy_live_bank(const auth::State<R,S,H>& from, auth::State<R,S,H>& to,
                                            BankGroup g) {
  using State = auth::State<R,S,H>;
  constexpr uint32_t before = offsetof(State, sessions);
  constexpr uint32_t after = before + sizeof(from.sessions);
#if !TC_CB_LAZY_KEY_TABLES
  constexpr uint32_t header = offsetof(auth::Session, table);
  constexpr uint32_t session_bytes = sizeof(auth::Session);
  static_assert(header % 8 == 0);
#endif
  static_assert(before % 8 == 0 && after % 8 == 0 && sizeof(State) % 8 == 0 &&
                sizeof(auth::Session) % 8 == 0);
  const uint32_t count = from.session_count, rank = g.rank(), lanes = g.size();
  if (count > S || blockDim.x % 32) { auth::copy_state(from, to, g); return; }
  copy_bank_span(&from, &to, before, rank, lanes);
  copy_bank_span(reinterpret_cast<const uint8_t*>(&from) + after,
                 reinterpret_cast<uint8_t*>(&to) + after, sizeof(State) - after, rank, lanes);

#if TC_CB_LAZY_KEY_TABLES
  copy_bank_span(from.sessions, to.sessions, size_t(count) * sizeof(auth::Session), rank, lanes);
#else
  const uint32_t lane = rank % 32;
  for (uint32_t slot = rank / 32; slot < count; slot += lanes / 32) {
    const auto& opening = from.sessions[slot];
    auto& candidate = to.sessions[slot];
    bool reuse = false;
    if (!lane) {
      reuse = candidate.granted_at != 0 && auth::equal(opening.key, candidate.key, 32) &&
              crypto::ed25519::fast::matches(opening.key, 32, opening.table) &&
              crypto::ed25519::fast::matches(opening.key, 32, candidate.table);
    }
    const uint32_t bytes = __shfl_sync(0xffffffffu, reuse ? header : session_bytes, 0);
    copy_bank_span(&opening, &candidate, bytes, lane, 32);
  }
#endif
  // Slots outside session_count have no semantic contents. A later grant
  // zero-initializes its new slot before publishing its key and table.
}
#endif

#if TC_CB_GRID_PRICE_PACK
// Validated tails name their lists. Subtracting a slot's tail distance from its head's
// gives its FIFO rank, so each resting order can write its four canonical words independently.
static __device__ __noinline__ void exec_pack_price_levels(const MarketState& market, const parallel::book::Work& book,
                                                          merkle::PackedLevelMessage& packed, parallel::GridGroup g) {
  constexpr uint32_t groups = 2 * merkle::LEVEL_GROUPS;
  const BookJump* tail = book.jump[parallel::book::ROUNDS & 1];
  const uint32_t rank = g.rank(), size = g.size();
  for (uint32_t i = rank; i < groups; i += size) {
    uint32_t words = 2 + merkle::GROUP;
    for (uint32_t j = 0; j < merkle::GROUP; ++j) {
      const uint32_t head = parallel::book::head_of(&market, i * merkle::GROUP + j);
      if (head != NIL) words += 4 * (parallel::book::jump_distance(tail[head]) + 1);
    }
    packed.group_words[i] = words;
  }
  g.sync();
  if (!rank) {
    uint32_t words = 0;
#if TC_CB_GRID_PRICE_SHA
    auto& hot = packed.hot;
    hot.count = 0;
    uint32_t blocks = 0;
#endif
    for (uint32_t i = 0; i < groups; ++i) {
      const uint32_t count = packed.group_words[i];
      packed.group_words[i] = words;
      words += count;
#if TC_CB_GRID_PRICE_SHA
      hot.index[i] = NIL;
      if (count >= 2 + merkle::GROUP + 4 * merkle::HOT_PRICE_ORDERS) {
        const uint32_t at = hot.count++;
        hot.groups[at] = i;
        hot.index[i] = at;
        hot.blocks[at] = blocks;
        blocks += sha_domain_blocks(count);
      }
#endif
    }
    packed.group_words[groups] = words;
#if TC_CB_GRID_PRICE_SHA
    hot.blocks[hot.count] = blocks;
#endif
  }
  g.sync();
  for (uint32_t i = rank; i < groups; i += size) {
    uint32_t word = packed.group_words[i];
    packed.words[word++] = i / merkle::LEVEL_GROUPS;
    packed.words[word++] = i % merkle::LEVEL_GROUPS;
    for (uint32_t j = 0; j < merkle::GROUP; ++j) {
      const uint32_t price = i * merkle::GROUP + j;
      const uint32_t head = parallel::book::head_of(&market, price);
      const uint32_t count = head == NIL ? 0 : parallel::book::jump_distance(tail[head]) + 1;
      packed.words[word++] = count;
      packed.price_words[price] = word;
      word += 4 * count;
    }
  }
  g.sync();
  for (uint32_t slot = rank; slot < ORDERS; slot += size) {
    const uint32_t price = book.owner[parallel::book::jump_slot<true>(tail[slot])];
    if (price == 2 * TICKS) continue;
    const uint32_t head = parallel::book::head_of(&market, price);
    const uint32_t fifo = parallel::book::jump_distance(tail[head]) - parallel::book::jump_distance(tail[slot]);
    const Order& order = market.orders[slot];
    uint32_t* out = packed.words + packed.price_words[price] + 4 * fifo;
    out[0] = uint32_t(order.position);
    out[1] = uint32_t(order.position >> 32);
    out[2] = order.account;
    out[3] = order.remaining;
  }
  g.sync();
#if TC_CB_GRID_PRICE_SHA
  auto& hot = packed.hot;
  if (hot.count) {
    for (uint32_t block = rank; block < hot.blocks[hot.count]; block += size) {
      uint32_t at = 0;
      while (block >= hot.blocks[at + 1]) ++at;
      const uint32_t group = hot.groups[at], begin = packed.group_words[group];
      sha_domain_expand(merkle::LEVELS_LEAF_DOMAIN_V2, packed.words + begin,
                        packed.group_words[group + 1] - begin, block - hot.blocks[at], hot.blocks[at + 1] - hot.blocks[at], hot.expanded[block]);
    }
    g.sync();
  }
#endif
}
#endif

