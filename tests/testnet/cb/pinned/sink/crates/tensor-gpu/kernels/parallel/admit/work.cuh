// Part of admit.cuh, included only from there (inside namespace tc::parallel::wadmit; under #if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR).
// The parallel admission's codes and switches, its work area (Work), and the certified nonce prefix
// (TC_CB_NONCE_PREFIX: consecutive nonces, nonce bitmaps, wide nonces).

#if !(TC_FORMAT_B && TC_S5A_WINDOW)
#error "TC_ADMIT_PAR is the S5a window's admission (format B)"
#endif
constexpr uint32_t PASS = 0xffffffffu;     // code: decided by its chain
constexpr uint32_t NO_CHAIN = 0xffffffffu, BARRIER = 0xfffffffeu;
constexpr uint32_t MANY = 0xffffffffu;     // ring: more than one entry for the key
constexpr uint32_t FROM_RING = 0x80000000u;
// Fallback reasons (Work::fallback bits; counted per window and in `stats`).
constexpr uint32_t FB_ASSUMED = 1, FB_TWO = 2, FB_CLOSED = 4, FB_STATE = 8;
#ifndef TC_CB_SPARSE_ADMISSION
#define TC_CB_SPARSE_ADMISSION 0
#endif
#ifndef TC_CB_REFINE_RECEIPT_VISIBILITY
#define TC_CB_REFINE_RECEIPT_VISIBILITY 0
#endif
#ifndef TC_CB_SPARSE_UNRESOLVED_TRADE
#define TC_CB_SPARSE_UNRESOLVED_TRADE 0
#endif
#ifndef TC_CB_SPARSE_NONCE_CONFLICT
#define TC_CB_SPARSE_NONCE_CONFLICT 0
#endif
#ifndef TC_CB_PREVERIFY_NONCE_CONTENDERS
#define TC_CB_PREVERIFY_NONCE_CONTENDERS 0
#endif
#if TC_CB_ADAPTIVE_OPENING_VERIFY && !TC_CB_PREVERIFY_NONCE_CONTENDERS
#error Adaptive verification needs the ordinary fallback and nonce contender paths
#endif
#if TC_CB_PREVERIFY_NONCE_CONTENDERS && !TC_CB_REFUSAL_EQUIVALENCE
#error Nonce contender checks require exact refusal correction
#endif
#ifndef TC_CB_MIXED_SPARSE_NONCE
#define TC_CB_MIXED_SPARSE_NONCE 0
#endif
// TC_CB_REFUSED_CONTROLS (30 November, the 100k load test's grant replay; service-mode doc "Refused controls"):
// a root control (GRANT, REVOKE) that apply_with refuses whatever runs before it in its window changes nothing,
// so it is no barrier: its slot keyless (UNKNOWN_ACCOUNT), its signature bad (BAD_SIGNATURE), or its root
// nonce below the cursor the run (or window) opens with (the cursor only grows: RETRY, NONCE_CONFLICT or
// ALREADY_EXECUTED by the results ring). In a run it goes on its account's root chain, as a cash request
// does; in the mixed grant window it is a static refusal decided against the ring once its place is known.
// Before, each one split the window (serial apply_with, a linear session scan) or sent the mixed window
// back to that path: a replayed grant (anyone can resend one seen on the wire) stalled the market.
#ifndef TC_CB_REFUSED_CONTROLS
#define TC_CB_REFUSED_CONTROLS 0
#endif
// control_at[] bits: a control (control_boundary); its root signature checked; found bad; refused in the
// mixed grant window (decided there, never applied).
constexpr uint8_t CONTROL = 1, CONTROL_CHECKED = 2, CONTROL_BAD_SIGNATURE = 4, CONTROL_REFUSED = 8;
// match[] of a control refused in the mixed window: STALE_CONTROL (its nonce below the opening cursor: the
// opening ring decides), else the event + 1 of the control of this window that took the same root nonce.
constexpr uint32_t STALE_CONTROL = 0x40000000u;
#if TC_CB_MIXED_SPARSE_NONCE && !(TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP && !TC_MAKER_SLOTS)
#error "mixed sparse nonces require the sparse receipt lookup and the mixed grant window"
#endif
template<uint32_t R,uint32_t S,uint32_t H> struct Work {
  static constexpr uint32_t CHAINS = S + R;  // sessions, then the accounts' root cursors
#if TC_CB_LAZY_KEY_TABLES
  static constexpr uint32_t GRANT_TABLES = S < 2560 ? S : 2560;
#else
  static constexpr uint32_t GRANT_TABLES = S < 32 ? S : 32;
#endif
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
  // Beyond this many queries, build the existing receipt index.
  static constexpr uint32_t SPARSE_RECEIPT_QUERIES = 8;
  uint32_t ordered_chain[CHAINS];
#if TC_CB_FIRST_NONCE_SOURCE
  uint32_t first_nonce_event[H];
#endif
  uint32_t receipt_queries[SPARSE_RECEIPT_QUERIES], query_count, ordered_count;
#endif
  static_assert((H & (H - 1)) == 0 && H >= 32, "the ring index is a power of two");
  uint8_t id[H][32];
  TxVector trade[H];
  uint64_t nonce[H], session[H];
  // code: PASS or the admission (no change); key: the chain, NO_CHAIN or BARRIER; flags: bit 0 the
  // session is revoked, bit 1 root-signed; ring: the run's starting ring entry for the key (slot + 1),
  // 0 none, MANY; adm: the admission; match: a retry's source (event + 1, or FROM_RING | slot);
  // assume: 1 the ring entry assumed still there, 2 assumed overwritten; k: the applied before it.
  uint32_t code[H], key[H], kind[H], account[H], flags[H], ring[H], adm[H], match[H], assume[H], k[H];
  uint32_t table[2 * H];
  uint8_t control_at[H];
  uint32_t prepared_grant[H], grant_count;
#if TC_CB_LAZY_KEY_TABLES
  crypto::ed25519::ref10::ge_p3 grant_points[GRANT_TABLES];
  uint8_t grant_keys[GRANT_TABLES][32];
#else
  auth::SessionTable grant_tables[GRANT_TABLES];
#endif
  const auth::SessionTable* grant_source;
  uint32_t grant_destination, grant_changed;
  SessionIndex<S> sessions;
  // Projection finishes before compact_active_chains initializes the bounds
  // and nonce admission writes the closing cursors for the touched chains.
#if TC_CB_SLIM_LIVE_SINK && TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
  union {
    auth::PendingKey projected_buckets[auth::PENDING_BUCKETS][auth::PENDING_WAYS];
    struct {
      uint32_t chain_first[CHAINS], chain_end[CHAINS];
      uint64_t top[CHAINS], used[CHAINS];
    };
  };
#else
  uint32_t chain_first[CHAINS], chain_end[CHAINS];
  uint64_t top[CHAINS], used[CHAINS];
#endif
  uint32_t walked[(CHAINS + 3) / 4 * 4];
  uint32_t active_chains[H];
  uint32_t chain_stamp[CHAINS];
  uint32_t active_chain_count, chain_epoch;
#if TC_AUTH_MERKLE_AUTHORITY
  uint32_t admit_exact;
#endif
  uint32_t scalar_admission, barrier, fallback, static_refused, applied, deferred_failed;
#if TC_CB_NONCE_PREFIX
  struct NonceChunk { uint32_t seen, last; };
  union {
    uint64_t nonce_order[H];
    unsigned long long chunk_count;
    NonceChunk nonce_chunk[H];
  };
  unsigned long long nonce_max[S], nonce_new[S];
  uint32_t nonce_highest[S];
  uint32_t nonce_bad, nonce_phase1_bad, nonce_bitmap_bad;
#if !TC_MAKER_SLOTS
  static constexpr uint32_t MAX_MIXED_REVOKES = 64;
  uint32_t sorted_grants[H], mixed_grants, mixed_bad, mixed_precheck_bad, mixed_controls_bad;
  static constexpr uint32_t SMALL_GRANTS = 16;
  uint32_t small_grants[SMALL_GRANTS];
  uint32_t mixed_new_grants, mixed_revokes, mixed_falcon, mixed_pending;
  uint32_t pending_head[auth::PENDING_BUCKETS], virtual_count;
  uint32_t pending_touched[H < auth::PENDING_BUCKETS ? H : auth::PENDING_BUCKETS], pending_touched_count;
  bool virtual_memo_lookup;
  uint32_t control_slot[H];
  uint8_t control_is_revoke[H], final_cursor[H];
  // The session caps' check (mixed_grant_window): each control's account's live sessions, grants seen, a cap in reach.
  uint32_t cap_live[H], cap_grants, cap_bad;
  uint32_t revoke_event[MAX_MIXED_REVOKES], revoke_slot[MAX_MIXED_REVOKES];
  auth::Cursor grant_cursor[H];
  // TC_CB_REFUSED_CONTROLS in the mixed window: refused controls (and of them the stale ones, whose events
  // wait in nonce_order for the ring lookup), the controls kept, a refusal the window could not decide, and
  // each kept control's previous kept control of the same account (NO_CHAIN: none).
  uint32_t mixed_refused, mixed_stale, mixed_kept, mixed_undecided;
  uint32_t control_link[H];
#endif
#endif
  // Diagnostics (never read by a rule): per window.
  unsigned long long runs, par_runs, par_events, serial_events, barriers, fb_assumed, fb_two, fb_closed, fb_state, spans[7];
};
// Totals over the module's life (fixture and diagnostics; never read by a rule): runs, parallel
// runs, parallel events, serial events, barriers, and the four fallback counts.
__device__ unsigned long long stats[9];
#if TC_CB_NONCE_PREFIX
__device__ bool certified_nonce_prefix;
__device__ uint64_t nonce_checks, nonce_fast_events, nonce_fast_runs;
extern "C" __global__ void tc_live_sink_nonce_prefix_mode(uint32_t enabled) {
  if (!blockIdx.x && !threadIdx.x) certified_nonce_prefix=enabled != 0;
}
extern "C" __global__ void tc_live_sink_nonce_prefix_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) {
    out[0]=nonce_checks;
    out[1]=nonce_fast_events;
    out[2]=nonce_fast_runs;
  }
}

TC_FN uint32_t nonce_warp_sum(uint32_t value, uint32_t lane) {
  for (uint32_t step = 1; step < 32; step <<= 1) {
    const uint32_t prior = __shfl_up_sync(0xffffffffu, value, step);
    if (lane >= step) value += prior;
  }
  return value;
}

// A prepared opening bank can describe nonce rank with one count per session
// and 32-event tile. Verify every rank before publishing any admission.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool try_consecutive_nonces(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint32_t slots, GridGroup grid) {
  if (!slots || slots > 32 || slots > s->session_count || end - begin > H) return false;
  const uint32_t tiles = (end - begin + 31) / 32, rank = grid.rank(), lanes = grid.size();
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  // At most 32 rows of at most H/32 tiles. The sorted fallback owns this
  // array only after the consecutive proof has finished.
  for (uint32_t i = rank; i < slots * tiles; i += lanes) a->nonce_order[i] = 0;
  if (!rank) {
    a->nonce_bad = 0;
    ++nonce_checks;
  }
  grid.sync();

  for (uint32_t tile = rank / 32; tile < tiles; tile += lanes / 32) {
    const uint32_t i = begin + 32 * tile + lane;
    const uint32_t key = i < end ? a->key[i] : NO_CHAIN;
    const uint32_t peers = __match_any_sync(0xffffffffu, key);
    if (key < slots && lane == uint32_t(__ffs(peers) - 1))
      a->nonce_order[key * tiles + tile] = __popc(peers);
    const bool invalid = i < end && (key >= slots || (a->flags[i] & 1) || a->kind[i] != auth::TRADE);
    if (__any_sync(0xffffffffu, invalid) && !lane) atomicOr(&a->nonce_bad, 1u);
  }
  grid.sync();

  __shared__ uint32_t warp_totals[32];
  const uint32_t piece = (tiles + blockDim.x - 1) / blockDim.x;
  for (uint32_t key = blockIdx.x; key < slots; key += gridDim.x) {
    auto* offsets = a->nonce_order + key * tiles;
    const uint32_t lo = threadIdx.x * piece, hi = min(lo + piece, tiles);
    uint32_t local = 0;
    for (uint32_t i = lo; i < hi; ++i) local += uint32_t(offsets[i]);
    const uint32_t total = nonce_warp_sum(local, lane);
    if (lane == 31) warp_totals[warp] = total;
    __syncthreads();
    if (!warp) {
      const uint32_t count = lane < blockDim.x / 32 ? warp_totals[lane] : 0;
      const uint32_t prefix = nonce_warp_sum(count, lane);
      __syncwarp();
      warp_totals[lane] = prefix;
    }
    __syncthreads();
    uint32_t at = total - local + (warp ? warp_totals[warp - 1] : 0);
    for (uint32_t i = lo; i < hi; ++i) {
      const uint32_t count = uint32_t(offsets[i]);
      offsets[i] = at;
      at += count;
    }
    if (!threadIdx.x) a->nonce_highest[key] = warp_totals[blockDim.x / 32 - 1];
    __syncthreads();
  }
  grid.sync();

  for (uint32_t tile = rank / 32; tile < tiles; tile += lanes / 32) {
    const uint32_t i = begin + 32 * tile + lane;
    const uint32_t key = i < end ? a->key[i] : NO_CHAIN;
    const uint32_t peers = __match_any_sync(0xffffffffu, key);
    bool invalid = false;
    if (key < slots) {
      const uint64_t top = s->sessions[key].nonce.top;
      const uint64_t prior = a->nonce_order[key * tiles + tile] + __popc(peers & ((1u << lane) - 1));
      invalid = UINT64_MAX - top <= prior || a->nonce[i] != top + prior;
    }
    if (__any_sync(0xffffffffu, invalid) && !lane) atomicOr(&a->nonce_bad, 1u);
  }
  grid.sync();
  const bool invalid = a->nonce_bad != 0;
  grid.sync();
  if (invalid) return false;

  for (uint32_t key = rank; key < slots; key += lanes) {
    const uint32_t count = a->nonce_highest[key];
    if (!count) continue;
    const auto opening = s->sessions[key].nonce;
    const uint64_t recent = count > auth::NONCE_WINDOW ? UINT64_MAX : (uint64_t(1) << (count - 1)) - 1;
    const uint64_t held = opening.top && count < auth::NONCE_WINDOW ? opening.used << count : 0;
    const uint64_t high = opening.top && count <= auth::NONCE_WINDOW ? uint64_t(1) << (count - 1) : 0;
    a->top[key] = opening.top + count;
    a->used[key] = recent | held | high;
    a->walked[key] = 1;
  }
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    a->adm[i] = auth::APPLIED;
    a->k[i] = i - begin;
  }
  if (!rank) {
    a->applied = end - begin;
    nonce_fast_events += end - begin;
    ++nonce_fast_runs;
  }
  grid.sync();
  return true;
}

// Replay independent session windows on scratch. A free nonce cannot require
// a receipt lookup. Static refusals have no session effects and can be skipped.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN auth::NonceWindow opening_nonce(const auth::State<R,S,H>& s, uint32_t key) {
  return key < s.session_count ? s.sessions[key].nonce : auth::NonceWindow{};
}

// A long session can outgrow the final bitmap without expiring any input.
// Distinct nonces in the same or neighboring 32-value chunks differ by at
// most 63. Prove that no higher, non-neighboring chunk arrived earlier.
// The exact sort can resolve a wide bitmap's uncertainty. A nonce already
// unavailable at the opening, a duplicate or an unsupported chain rules out
// both all-applied proofs.
constexpr uint32_t NONCE_NOT_ALL_APPLIED = 1, NONCE_WIDE = 2;
TC_FN uint64_t lowest_nonce_chunk(uint64_t top) {
  return (top > auth::NONCE_WINDOW ? top - 1 - auth::NONCE_WINDOW : 0) >> 5;
}

template<bool SkipOrdered, uint32_t R, uint32_t S, uint32_t H>
TC_FN bool skip_bitmap_chain(const Work<R,S,H>* a, uint32_t key) {
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_S5C_RECEIPT_SKIP
  if constexpr (SkipOrdered)
    if (key < Work<R,S,H>::CHAINS && a->ordered_chain[key]) return true;
#endif
  return key == NO_CHAIN;
}

template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void init_bitmap_chain(const auth::State<R,S,H>& s, Work<R,S,H>& a, uint32_t key, uint32_t count) {
  if (key >= count) return;
  a.nonce_max[key] = opening_nonce(s, key).top;
  a.nonce_new[key] = 0;
  a.nonce_highest[key] = 0;
}
#endif

// Collect distinct touched chains in [begin, end) in O(end - begin) so all
// per-chain admission passes stay O(touched_chains) even at 100k+ accounts.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void compact_active_chains(const auth::State<R,S,H>* s, Work<R,S,H>* a,
    uint32_t begin, uint32_t end, GridGroup grid, uint32_t bitmap_sessions) {
  using A = Work<R,S,H>;
  const uint32_t rank = grid.rank(), lanes = grid.size();
  if (!rank) {
    a->active_chain_count = 0;
    ++a->chain_epoch;
#if TC_CB_NONCE_PREFIX
    a->nonce_phase1_bad = a->nonce_bitmap_bad = 0;
#endif
  }
  grid.sync();
  uint32_t epoch = a->chain_epoch;
  if (!epoch) {
    for (uint32_t c = rank; c < A::CHAINS; c += lanes) a->chain_stamp[c] = 0;
    grid.sync();
    if (!rank) a->chain_epoch = 1;
    grid.sync();
    epoch = 1;
  }
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t c = a->key[i];
    if (c < A::CHAINS && atomicExch(&a->chain_stamp[c], epoch) != epoch) {
      const uint32_t slot = atomicAdd(&a->active_chain_count, 1u);
      if (slot < H) a->active_chains[slot] = c;
    }
  }
  grid.sync();
  const uint32_t nactive = a->active_chain_count;
  for (uint32_t idx = rank; idx < nactive; idx += lanes) {
    const uint32_t c = a->active_chains[idx];
    a->walked[c] = 0;
#if TC_CB_NONCE_PREFIX
    init_bitmap_chain(*s, *a, c, bitmap_sessions);
#endif
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
    a->ordered_chain[c] = 0;
#endif
    a->chain_first[c] = end;
    a->chain_end[c] = begin;
  }
  grid.sync();
}

#if TC_CB_NONCE_PREFIX
template<bool SkipOrdered, uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool certify_wide_nonces(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint32_t sessions, GridGroup grid) {
  const uint32_t rank = grid.rank(), lanes = grid.size(), nactive = a->active_chain_count;
  if (!rank) { a->chunk_count = 0; a->nonce_bad = 0; }
  grid.sync();
  for (uint32_t idx = rank; idx < nactive; idx += lanes) {
    const uint32_t key = a->active_chains[idx];
    if (key >= sessions || !(a->nonce_highest[key] & NONCE_WIDE)) continue;
    const uint64_t first = lowest_nonce_chunk(opening_nonce(*s, key).top);
    const uint64_t width = ((a->nonce_max[key] - 1) >> 5) - first + 1;
    // At most H chunks fit in the retired sort storage. Saturate a sparse
    // session's reservation before adding it to the 64-bit grid total.
    const uint64_t reserve = width > H ? uint64_t(H) + 1 : width;
    const auto at = atomicAdd(&a->chunk_count, static_cast<unsigned long long>(reserve));
    a->chain_first[key] = at < H ? uint32_t(at) : H;
  }
  grid.sync();
  const auto chunks = a->chunk_count;
  grid.sync();  // every lane snapshots the counter before chunk zero replaces it
  if (chunks > H) return false;
  for (uint32_t j = rank; j < chunks; j += lanes) {
    a->nonce_chunk[j] = {};
    a->table[j] = end;  // earliest event; the receipt index is built only on fallback
  }
  grid.sync();
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (skip_bitmap_chain<SkipOrdered>(a, key) || !(a->nonce_highest[key] & NONCE_WIDE)) continue;
    const uint64_t n = a->nonce[i], first = lowest_nonce_chunk(opening_nonce(*s, key).top);
    const uint32_t j = a->chain_first[key] + uint32_t((n >> 5) - first);
    const uint32_t bit = 1u << (n & 31);
    if (atomicOr(&a->nonce_chunk[j].seen, bit) & bit) {
      atomicOr(&a->nonce_bad, 1u);
      if (TC_CB_SPARSE_ADMISSION) atomicOr(&a->nonce_bitmap_bad, NONCE_NOT_ALL_APPLIED);
    }
    atomicMin(&a->table[j], i);
    atomicMax(&a->nonce_chunk[j].last, i + 1);
  }
  grid.sync();
  for (uint32_t idx = rank; idx < nactive; idx += lanes) {
    const uint32_t key = a->active_chains[idx];
    if (key >= sessions || !(a->nonce_highest[key] & NONCE_WIDE)) continue;
    const uint32_t base = a->chain_first[key];
    const uint64_t first = lowest_nonce_chunk(opening_nonce(*s, key).top);
    const uint32_t width = uint32_t(((a->nonce_max[key] - 1) >> 5) - first + 1);
    uint32_t neighbor = end, distant = end;
    for (uint32_t j = base + width; j > base;) {
      --j;
      if (a->nonce_chunk[j].last > distant) { atomicOr(&a->nonce_bad, 1u); break; }
      distant = min(distant, neighbor);
      neighbor = a->table[j];
    }
  }
  grid.sync();
  const bool valid = !a->nonce_bad;
  grid.sync();  // the sorted fallback reuses both the verdict and chunk storage
  return valid;
}

template<bool SkipOrdered = false, uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool try_nonce_bitmap(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint32_t count, GridGroup grid, bool init_done = false) {
  const uint32_t rank = grid.rank(), lanes = grid.size(), nactive = a->active_chain_count;
  if (!init_done) {
    if (!rank) a->nonce_phase1_bad = a->nonce_bitmap_bad = 0;
    for (uint32_t idx = rank; idx < nactive; idx += lanes)
      init_bitmap_chain(*s, *a, a->active_chains[idx], count);
    grid.sync();
  }
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (skip_bitmap_chain<SkipOrdered>(a, key)) continue;
    if (key >= count || (a->flags[i] & 1)) {
      atomicOr(&a->nonce_phase1_bad, NONCE_NOT_ALL_APPLIED);
      continue;
    }
    const uint64_t n = a->nonce[i];
    if (auth::window_state(opening_nonce(*s, key), n) != auth::NONCE_FREE) {
      atomicOr(&a->nonce_phase1_bad, NONCE_NOT_ALL_APPLIED);
      continue;
    }
    atomicMax(&a->nonce_max[key], static_cast<unsigned long long>(n + 1));
  }
  grid.sync();
  if (a->nonce_phase1_bad) return false;

  // The highest visited nonce at every prefix is at most the final highest.
  // A nonce still inside the final window cannot have expired earlier. Mark
  // duplicates in final-window coordinates, with a separate bit for its top.
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (skip_bitmap_chain<SkipOrdered>(a, key)) continue;
    const uint64_t below = a->nonce_max[key] - 1 - a->nonce[i];
    if (below > auth::NONCE_WINDOW) {
      if (!(atomicOr(&a->nonce_highest[key], NONCE_WIDE) & NONCE_WIDE))
        atomicOr(&a->nonce_bitmap_bad, NONCE_WIDE);
    } else if (below == 0) {
      if (atomicOr(&a->nonce_highest[key], 1u) & 1u) atomicOr(&a->nonce_bitmap_bad, NONCE_NOT_ALL_APPLIED);
    } else {
      const unsigned long long bit = 1ull << (below - 1);
      if (atomicOr(&a->nonce_new[key], bit) & bit) atomicOr(&a->nonce_bitmap_bad, NONCE_NOT_ALL_APPLIED);
    }
  }
  grid.sync();
  const uint32_t status = a->nonce_bitmap_bad;
  if ((status & NONCE_NOT_ALL_APPLIED) ||
      ((status & NONCE_WIDE) && !certify_wide_nonces<SkipOrdered>(s, a, begin, end, count, grid)))
    return false;

  for (uint32_t idx = rank; idx < nactive; idx += lanes) {
    const uint32_t key = a->active_chains[idx];
    if (key >= count) continue;
    const uint64_t added = a->nonce_new[key];
    if (!added && !a->nonce_highest[key]) continue;
    const auto opening = opening_nonce(*s, key);
    const uint64_t top = a->nonce_max[key], advance = top - opening.top;
    uint64_t kept = 0;
    if (opening.top) {
      if (!advance) kept = opening.used;
      else if (advance <= auth::NONCE_WINDOW) {
        kept = 1ull << (advance - 1);
        if (advance < auth::NONCE_WINDOW) kept |= opening.used << advance;
      }
    }
    a->top[key] = top;
    a->used[key] = kept | added;
    a->walked[key] = 1;
  }
  for (uint32_t i = begin + rank; i < end; i += lanes)
    if (!skip_bitmap_chain<SkipOrdered>(a, a->key[i])) a->adm[i] = auth::APPLIED;
  if (!rank && !SkipOrdered) {
    ++nonce_checks;
    ++nonce_fast_runs;
  }
  grid.sync();
  return true;
}

template<bool SkipOrdered = false, uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool try_nonce_prefix(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint32_t session_limit, GridGroup grid) {
  const uint32_t count = end - begin, rank = grid.rank(), lanes = grid.size();
  uint32_t width = 1;
  while (width < count) width *= 2;
  if (!rank) {
    a->nonce_bad = 0;
    ++nonce_checks;
  }
  grid.sync();

  // Sorting by session and then original index preserves each chain's
  // arrival order. The high word of padding names no valid session.
  for (uint32_t i = rank; i < width; i += lanes) {
    const uint32_t event = begin + i;
    uint64_t entry = UINT64_MAX;
    if (i < count) {
      const uint32_t key = a->key[event];
      if (!skip_bitmap_chain<SkipOrdered>(a, key)) {
        if (key < session_limit && !(a->flags[event] & 1)) entry = (uint64_t(key) << 32) | event;
        else atomicOr(&a->nonce_bad, 1u);
      }
    }
    a->nonce_order[i] = entry;
  }
  grid.sync();
  const bool invalid = a->nonce_bad != 0;
  grid.sync();
  if (invalid) return false;

  for (uint32_t span = 2; span <= width; span *= 2) {
    for (uint32_t stride = span / 2; stride; stride /= 2) {
      for (uint32_t pair = rank; pair < width / 2; pair += lanes) {
        const uint32_t left = (pair / stride) * (2 * stride) + pair % stride, right = left + stride;
        const uint64_t x = a->nonce_order[left], y = a->nonce_order[right];
        if ((x > y) == ((left & span) == 0)) {
          a->nonce_order[left] = y;
          a->nonce_order[right] = x;
        }
      }
      grid.sync();
    }
  }

  for (uint32_t i = rank; i < count; i += lanes) {
    const uint32_t key = uint32_t(a->nonce_order[i] >> 32);
    if (key == NO_CHAIN) continue;
    if (i && uint32_t(a->nonce_order[i - 1] >> 32) == key) continue;
    auto window = opening_nonce(*s, key);
    for (uint32_t j = i; j < count; ++j) {
      const uint64_t entry = a->nonce_order[j];
      if (uint32_t(entry >> 32) != key) break;
      const uint64_t nonce = a->nonce[uint32_t(entry)];
      if (auth::window_state(window, nonce) != auth::NONCE_FREE) {
        atomicOr(&a->nonce_bad, 1u);
        break;
      }
      auth::window_use(window, nonce);
    }
    a->top[key] = window.top;
    a->used[key] = window.used;
  }
  grid.sync();
  if (a->nonce_bad) return false;

  for (uint32_t i = rank; i < count; i += lanes) {
    const uint64_t entry = a->nonce_order[i];
    const uint32_t key = uint32_t(entry >> 32);
    if (key == NO_CHAIN) continue;
    if (!i || uint32_t(a->nonce_order[i - 1] >> 32) != key) a->walked[key] = 1;
    a->adm[uint32_t(entry)] = auth::APPLIED;
  }
  if (!rank) ++nonce_fast_runs;
  grid.sync();
  return true;
}
#endif


