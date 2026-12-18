// Part of auth.cuh, included only from there (inside namespace tc::auth).
// The state's commitment: the authority's leaves, forest and prefix checkpoints, the seal, the settlement
// phase root, and the state root (commitment, commitment_kept).

constexpr uint32_t AUTHORITY_CURSOR_WORDS = 5;
constexpr uint32_t AUTHORITY_SESSION_WORDS = 18;
TC_CONST uint8_t AUTHORITY_DOMAIN[32] = "amoeba/tensor/authority/v3";

// A scratch checkpoint for complete SHA blocks through the root cursors.
// Each execution actor owns its checkpoint and validates the cached words
// against the current candidate before reusing it.
#if TC_AUTH_MERKLE_AUTHORITY
template<uint32_t R> struct AuthorityPrefixCheckpoint {
  static constexpr uint32_t BLOCKS = 0;
  static constexpr uint32_t MESSAGE_WORDS = 0;
  uint32_t previous[1], state[8], valid, mismatch;
};

TC_CONST uint8_t AUTH_ROOTS_LEAF_M1[32] = "amoeba/tensor/auth-roots/m1";
TC_CONST uint8_t AUTH_SESSIONS_LEAF_M1[32] = "amoeba/tensor/auth-sess/m1";
TC_CONST uint8_t AUTHORITY_DOMAIN_M1[32] = "amoeba/tensor/authority/m1";

template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void auth_roots_leaf(const State<R,S,H>& s, uint32_t g, uint8_t out[32]) {
  sha_fixed_words<1 + AUTH_GROUP * AUTHORITY_CURSOR_WORDS>(AUTH_ROOTS_LEAF_M1, [&](unsigned i) {
    if (!i) return sha_bswap32(g);
    const unsigned a = g * AUTH_GROUP + (i - 1) / AUTHORITY_CURSOR_WORDS;
    if (a >= R) return 0u;
    const auto& c = s.roots[a];
    switch ((i - 1) % AUTHORITY_CURSOR_WORDS) {
      case 0: return sha_bswap32(uint32_t(c.next));
      case 1: return sha_bswap32(uint32_t(c.next >> 32));
      case 2: return sha_bswap32(c.exhausted);
      case 3: return sha_bswap32(uint32_t(c.revoked));
      default: return sha_bswap32(uint32_t(c.revoked >> 32));
    }
  }, out);
}

template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void auth_sessions_leaf(const State<R,S,H>& s, uint32_t g, uint8_t out[32]) {
  static_assert(offsetof(Session, account) == 0 && offsetof(Session, active) == 4 &&
                offsetof(Session, id) == 8 && offsetof(Session, granted_at) == 16 &&
                offsetof(Session, key) == 24 && offsetof(Session, nonce) == 56 &&
                offsetof(NonceWindow, top) == 0 && offsetof(NonceWindow, used) == 8);
  const uint32_t count = s.session_count < S ? s.session_count : S;
  sha_fixed_words<1 + AUTH_GROUP * AUTHORITY_SESSION_WORDS>(AUTH_SESSIONS_LEAF_M1, [&](unsigned i) {
    if (!i) return sha_bswap32(g);
    const unsigned slot = g * AUTH_GROUP + (i - 1) / AUTHORITY_SESSION_WORDS;
    if (slot >= count) return 0u;
    const auto& v = s.sessions[slot];
    const unsigned field = (i - 1) % AUTHORITY_SESSION_WORDS;
    if (field == 1) return sha_bswap32(session_active_word(v));
    return sha_load_be_aligned(reinterpret_cast<const uint8_t*>(&v) + 4 * field);
  }, out);
}

template<uint32_t R>
TC_FN void auth_m1_root(uint32_t session_count, const uint8_t roots_root[32],
                        const uint8_t sessions_root[32], uint8_t out[32]) {
  Sha256 h; sha_init(&h); sha_update(&h, AUTHORITY_DOMAIN_M1, 32);
  hash_u32(h, R); hash_u32(h, session_count);
  sha_update(&h, roots_root, 32); sha_update(&h, sessions_root, 32);
  sha_final(&h, out);
}

template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void auth_fold_tile(State<R,S,H>& s, bool sessions, unsigned tile, bool incremental) {
  if (sessions) {
    if constexpr (AuthKept<R,S>::SESSION_LEAVES >= 64)
      merkle::fold_tile(s.auth_kept.sessions, tile, incremental,
                        [&](unsigned i, uint8_t* out) { auth_sessions_leaf(s, i, out); });
  } else {
    if constexpr (AuthKept<R,S>::ROOT_LEAVES >= 64)
      merkle::fold_tile(s.auth_kept.roots, tile, incremental,
                        [&](unsigned i, uint8_t* out) { auth_roots_leaf(s, i, out); });
  }
}

// Session commitment fields occupy the first 80 bytes, including the mark.
// Comparing the entire prefix can conservatively dirty an unchanged leaf.
TC_FN bool auth_session_changed(const Session& a, const Session& b) {
  static_assert(offsetof(Session, pad_align) == 72);
  if (!((reinterpret_cast<uintptr_t>(&a) | reinterpret_cast<uintptr_t>(&b)) & 15)) {
    const auto* x = reinterpret_cast<const uint4*>(&a);
    const auto* y = reinterpret_cast<const uint4*>(&b);
    unsigned diff = 0;
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
      const uint4 u = x[i], v = y[i];
      diff |= (u.x ^ v.x) | (u.y ^ v.y) | (u.z ^ v.z) | (u.w ^ v.w);
    }
    return diff != 0;
  }
  return a.account != b.account || a.active != b.active || a.pad_align != b.pad_align ||
         a.id != b.id || a.granted_at != b.granted_at || a.nonce.top != b.nonce.top ||
         a.nonce.used != b.nonce.used || !equal(a.key, b.key, 32);
}

TC_FN bool auth_cursor_changed(const Cursor& a, const Cursor& b) {
  static_assert(offsetof(Cursor, next) == 0 && offsetof(Cursor, exhausted) == 8);
  if (!((reinterpret_cast<uintptr_t>(&a) | reinterpret_cast<uintptr_t>(&b)) & 15)) {
    const uint4 x = *reinterpret_cast<const uint4*>(&a), y = *reinterpret_cast<const uint4*>(&b);
    return x.x != y.x || x.y != y.y || x.z != y.z || a.revoked != b.revoked;
  }
  return a.next != b.next || a.exhausted != b.exhausted || a.revoked != b.revoked;
}

template<uint32_t R, uint32_t S, uint32_t H, typename Group>
static __device__ __noinline__ void refresh_auth_forest(
    const State<R,S,H>& parent, State<R,S,H>& child,
    uint8_t digest[32], Group g, bool dirty_exact = false) {
  constexpr uint32_t RG = AuthKept<R,S>::ROOT_LEAVES;
  constexpr uint32_t SG = AuthKept<R,S>::SESSION_LEAVES;
  const uint32_t rank = g.rank(), size = g.size();
  const bool roots_built = parent.auth_kept.roots.built == 1;
  const bool sess_built = parent.auth_kept.sessions.built == 1;
  if (!dirty_exact) {
    if (roots_built && child.auth_kept.roots.built != 1) {
      for (uint32_t i = rank; i < 2 * RG; i += size)
        merkle::copy32(child.auth_kept.roots.nodes[i], parent.auth_kept.roots.nodes[i]);
    }
    if (sess_built && child.auth_kept.sessions.built != 1) {
      for (uint32_t i = rank; i < 2 * SG; i += size)
        merkle::copy32(child.auth_kept.sessions.nodes[i], parent.auth_kept.sessions.nodes[i]);
    }
    for (uint32_t i = rank; i < (RG + 63) / 64; i += size) child.auth_kept.roots.dirty[i] = 0;
    for (uint32_t i = rank; i < (SG + 63) / 64; i += size) child.auth_kept.sessions.dirty[i] = 0;
    g.sync();
    // With no exact write set, compare the committed fields of the two banks.
    if (roots_built) {
      for (uint32_t a = rank; a < R; a += size) {
        const auto& p = parent.roots[a];
        const auto& c = child.roots[a];
        if (auth_cursor_changed(p, c)) {
          const uint32_t leaf = a / AUTH_GROUP;
          atomicOr(reinterpret_cast<unsigned long long*>(&child.auth_kept.roots.dirty[leaf / 64]),
                   1ull << (leaf % 64));
        }
      }
    }
    if (sess_built) {
      const uint32_t sc = child.session_count < S ? child.session_count : S;
      const uint32_t psc = parent.session_count < S ? parent.session_count : S;
      const uint32_t hi = sc > psc ? sc : psc;
      for (uint32_t i = rank; i < hi; i += size) {
        if (i >= psc || i >= sc || auth_session_changed(parent.sessions[i], child.sessions[i])) {
          const uint32_t leaf = i / AUTH_GROUP;
          atomicOr(reinterpret_cast<unsigned long long*>(&child.auth_kept.sessions.dirty[leaf / 64]),
                   1ull << (leaf % 64));
        }
      }
    }
    g.sync();
  }
  if constexpr (RG >= 64 && SG >= 64) {
    if (blockDim.x >= 64) {
      for (unsigned t = blockIdx.x; t < RG / 64; t += gridDim.x) auth_fold_tile(child, false, t, roots_built);
      for (unsigned t = blockIdx.x; t < SG / 64; t += gridDim.x) auth_fold_tile(child, true, t, sess_built);
      g.sync();
      if (!blockIdx.x) merkle::fold_tile_roots(child.auth_kept.roots, roots_built);
      if (blockIdx.x == 1 % gridDim.x) merkle::fold_tile_roots(child.auth_kept.sessions, sess_built);
      g.sync();
      if (!rank) auth_m1_root<R>(child.session_count, child.auth_kept.roots.nodes[1],
                                 child.auth_kept.sessions.nodes[1], digest);
      g.sync();
      return;
    }
  }
  merkle::grid_tree_leaves(child.auth_kept.roots, roots_built,
                           [&](unsigned i, uint8_t* out) { auth_roots_leaf(child, i, out); }, g);
  merkle::grid_tree_leaves(child.auth_kept.sessions, sess_built,
                           [&](unsigned i, uint8_t* out) { auth_sessions_leaf(child, i, out); }, g);
  g.sync();
  for (unsigned rw = RG / 2, sw = SG / 2; rw || sw; rw >>= 1, sw >>= 1) {
    merkle::grid_tree_layer(child.auth_kept.roots, rw, roots_built, g);
    merkle::grid_tree_layer(child.auth_kept.sessions, sw, sess_built, g);
    g.sync();
  }
  for (unsigned t = rank; t < (RG + 63) / 64; t += size) child.auth_kept.roots.dirty[t] = 0;
  for (unsigned t = rank; t < (SG + 63) / 64; t += size) child.auth_kept.sessions.dirty[t] = 0;
  if (!rank) {
    child.auth_kept.roots.built = 1;
    child.auth_kept.sessions.built = 1;
    auth_m1_root<R>(child.session_count, child.auth_kept.roots.nodes[1],
                    child.auth_kept.sessions.nodes[1], digest);
  }
  g.sync();
}
#else
template<uint32_t R> struct AuthorityPrefixCheckpoint {
  static constexpr uint32_t BLOCKS = (8 + 1 + R * AUTHORITY_CURSOR_WORDS) / 16;
  static constexpr uint32_t MESSAGE_WORDS = BLOCKS ? BLOCKS * 16 - 8 : 0;
  uint32_t previous[MESSAGE_WORDS ? MESSAGE_WORDS : 1], state[8], valid, mismatch;
};
#endif

template<uint32_t R>
TC_FN bool authority_session_valid_at(const Session& v, uint64_t after, uint64_t executed) {
  return v.account < R && v.active <= 1 && v.granted_at > after && v.granted_at <= executed &&
         (v.nonce.top || !v.nonce.used);
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool authority_session_valid(const State<R,S,H>& s, const Session& v, uint64_t after) {
  return authority_session_valid_at<R>(v, after, s.market.executed);
}

// The authority (nonce cursors and sessions) and the outer hash, over a market
// root that is already computed. False, with `out` untouched, for a session
// table no state can have.
template<uint32_t R, uint32_t S, uint32_t H>
#if TC_MAKER_SLOTS
// `bank_hash`: the bank root already computed (commitment_kept), or null to hash the bank whole.
// `whole`: the backup contexts' root from their entries (backup_root_whole), as commitment's definition reads nothing
// kept; else State.backup_nodes' root.
static __device__ __noinline__ bool seal(const State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t market[32], uint8_t out[32],
                                         const uint8_t* bank_hash = nullptr, const uint32_t* grant_order = nullptr,
                                         const uint32_t (*authority_schedule)[64] = nullptr,
                                         const uint8_t* authority_digest = nullptr, bool whole = false) {
#else
TC_FN bool seal(const State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t market[32], uint8_t out[32],
                const uint32_t* grant_order = nullptr, const uint32_t (*authority_schedule)[64] = nullptr,
                const uint8_t* authority_digest = nullptr, bool whole = false) {
#endif
  uint8_t authority[32];
  // v3: a session's replay state is its nonce window (12 November).
  Sha256 h;
  if (authority_digest) {
    merkle::copy32(authority, authority_digest);
  }
#if TC_AUTH_MERKLE_AUTHORITY
  else {
    constexpr uint32_t RG = AuthKept<R,S>::ROOT_LEAVES;
    constexpr uint32_t SG = AuthKept<R,S>::SESSION_LEAVES;
    static_assert(RG < (1u << 16) && SG < (1u << 16), "the 16-peak folds below hold every authority leaf");
    uint8_t r_root[32], s_root[32];
    if (s.auth_kept.roots.built == 1 && s.auth_kept.sessions.built == 1) {
      merkle::copy32(r_root, s.auth_kept.roots.nodes[1]);
      merkle::copy32(s_root, s.auth_kept.sessions.nodes[1]);
    } else {
      merkle::Accumulator<16> ra, sa;
      merkle::transcript_init(ra); merkle::transcript_init(sa);
      uint8_t leaf[32];
      for (uint32_t g = 0; g < RG; ++g) { auth_roots_leaf(s, g, leaf); merkle::transcript_append(ra, leaf); }
      for (uint32_t g = 0; g < SG; ++g) { auth_sessions_leaf(s, g, leaf); merkle::transcript_append(sa, leaf); }
      merkle::transcript_tree(ra, r_root);
      merkle::transcript_tree(sa, s_root);
    }
    auth_m1_root<R>(s.session_count, r_root, s_root, authority);
  }
#else
  else if (authority_schedule) {
    const uint32_t words = 2 + AUTHORITY_CURSOR_WORDS * R + AUTHORITY_SESSION_WORDS * s.session_count;
    sha_expanded_finish(authority_schedule, sha_domain_blocks(words), authority);
  } else {
    sha_init(&h); sha_update(&h, AUTHORITY_DOMAIN, 32);
    hash_u32(h, R);
    for (uint32_t i = 0; i < R; ++i) { hash_u64(h, s.roots[i].next); hash_u32(h, s.roots[i].exhausted); hash_u64(h, s.roots[i].revoked); }
    hash_u32(h, s.session_count);
    // Canonical ordering by grant position, independent of the session's slot.
    uint64_t after = 0;
    for (uint32_t i = 0; i < s.session_count; ++i) {
      uint32_t next;
      if (grant_order) {
        next = grant_order[i];
        if (next >= s.session_count) return false;
      } else {
        next = S;
        for (uint32_t j = 0; j < s.session_count; ++j)
          if (s.sessions[j].granted_at > after && (next == S || s.sessions[j].granted_at < s.sessions[next].granted_at)) next = j;
        if (next == S) return false;
      }
      const auto& v = s.sessions[next];
      if (!authority_session_valid(s, v, after)) return false;
      hash_u32(h, v.account); hash_u32(h, session_active_word(v)); hash_u64(h, v.id); hash_u64(h, v.granted_at);
      sha_update(&h, v.key, 32); hash_u64(h, v.nonce.top); hash_u64(h, v.nonce.used);
      after = v.granted_at;
    }
    sha_final(&h, authority);
  }
#endif
  // The keys OPEN installed this term (State.opened_root): once there is one, the authority is
  // sha256("amoeba/tensor/auth-opened/v1" || authority || opened root) (commitment_v2_model.py authority_opened),
  // so a certified state root says who owns every slot opened on the chain. Zero (no OPEN yet): as before.
  {
    uint32_t any = 0;
    for (uint32_t i = 0; i < 32; ++i) any |= s.opened_root[i];
    if (any) {
      const uint8_t domain[32] = "amoeba/tensor/auth-opened/v1";
      sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, authority, 32); sha_update(&h, s.opened_root, 32);
      sha_final(&h, authority);
    }
  }
  // The open backup contexts (docs/keys-and-identity.md): while one is open, the authority is
  // sha256("amoeba/tensor/auth-backup/v1" || authority || the contexts' tree root). None open: as before.
  {
    uint8_t backup[32];
    uint32_t open = s.backup_count;
    if (whole) open = backup_root_whole(s, backup);
    else merkle::copy32(backup, s.backup_nodes[1]);
    if (open) {
      const uint8_t domain[32] = "amoeba/tensor/auth-backup/v1";
      sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, authority, 32); sha_update(&h, backup, 32);
      sha_final(&h, authority);
    }
  }
  // The deprecated schemes (docs/keys-and-identity.md): when there is one, the authority is
  // sha256("amoeba/tensor/auth-deprec/v1" || authority || the set, u32 LE). None: as before.
  if (s.deprecated) {
    const uint8_t domain[32] = "amoeba/tensor/auth-deprec/v1";
    sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, authority, 32); hash_u32(h, s.deprecated);
    sha_final(&h, authority);
  }
#if TC_WORM_VM && !TC_UNIFIED_WORM_VM
  // (A unified chain: the engine root binds the bank, commitment/unified.cuh engine_seal.)
  // Worm VM v2 (docs/worm.md, section 6): while a worm is active in this market, the authority is
  // sha256(pad32("amoeba/tensor/auth-worm/v2") || authority || the active subroot, spec section 8). None active (no
  // worm, or every one paused or tripped, the tick that pauses the last one included): no fold, as before. The whole
  // and the kept forms compute the same subroot from the bank (no kept tree of its own yet).
  if (tc_worm::coreb::active_count(s.worm_vm)) {
    uint8_t subroot[32];
    tc_worm::coreb::subroot(s.worm_vm, worm_vm_blobs(), subroot);
    const uint8_t domain[32] = "amoeba/tensor/auth-worm/v2";
    sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, authority, 32); sha_update(&h, subroot, 32);
    sha_final(&h, authority);
  }
#endif
#if TC_MAKER_SLOTS
  // auth-state/v3 (reference.state_root_v3): format 2's inputs and the bank root.
  uint8_t bank[32];
  if (bank_hash) merkle::copy32(bank, bank_hash);
  else slots::bank_root(s.bank, bank);
#if TC_FORMAT_B
  slots::state_root_b1s(genesis.id, market, authority, bank, out);
#else
  slots::state_root_v3(genesis.id, market, authority, s.history, bank, out);
#endif
  return true;
#endif
#if TC_FORMAT_B
  // Format B (plan I4, D7): no history in the state root; the node binds its
  // event root beside it.
#if TC_WORM_GUARD
  {
    // b2 with the worm table's running digest (worm.cuh slot_changed) as a fifth input.
    const uint8_t domain[32] = "amoeba/tensor/auth-state/w2";
    sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis.id, 32);
    sha_update(&h, market, 32); sha_update(&h, authority, 32); sha_update(&h, s.worm.digest, 32);
    sha_final(&h, out); return true;
  }
#endif
#if TC_UNIFIED
  // The unified engine (contract 14.8): H(label, genesis id, engine root, authority), the engine root (contract 13) in
  // the market root's place; u2 over the chunked level leaves.
#if TC_CHUNKED_LEVELS
  const uint8_t domain[32] = "amoeba/tensor/auth-state/u2";
#else
  const uint8_t domain[32] = "amoeba/tensor/auth-state/u1";
#endif
#elif TC_CHUNKED_LEVELS
  const uint8_t domain[32] = "amoeba/tensor/auth-state/b2";  // chunked levels (tests/chunked_levels_model.py state_root_b2)
#else
  const uint8_t domain[32] = "amoeba/tensor/auth-state/b1";
#endif
  sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis.id, 32);
  sha_update(&h, market, 32); sha_update(&h, authority, 32);
  sha_final(&h, out); return true;
#else
  const uint8_t domain[32] = "amoeba/tensor/auth-state/v2";
  sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis.id, 32);
  sha_update(&h, market, 32); sha_update(&h, authority, 32); sha_update(&h, s.history, 32);
  sha_final(&h, out); return true;
#endif
}
#if TC_SETTLEMENT && TC_FORMAT_B && !TC_UNIFIED
// Format B (plan I16): once Closed or Final the market's root binds the event
// root of the node this state belongs to (the node built on s.settle.base, the
// position set_version or base_stream recorded), in place of format 2's digest.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool settle_phase_root(const State<R,S,H>& s, const Genesis<R>& genesis, uint8_t* market) {
  if (s.settle.record.phase == settle::PHASE_OPEN) return true;
  uint8_t events[32];
#ifdef TC_BREAK_S4B_FINAL_EVENTS_UNBOUND
  for (int i = 0; i < 32; ++i) events[i] = 0;  // Broken build (s4b mutations): no event root bound.
  (void)genesis;
#else
  if (!node_events(s, genesis, s.settle.base, events)) return false;
#endif
  return settle::phase_market_root_b(s.market, s.settle.record, events, market);   // false: its fold refused a leaf
}
#endif
// The state root a certified node binds: the market's three trees, the
// authority and the transcript root. Recent results are not in it.
//
// This one is the definition: it hashes the whole market from the state's bytes
// and reads nothing that was kept. `commitment_kept` gives the same 32 bytes.
#if TC_UNIFIED
// The unified engine's state root (contract 14.8): the engine root (commitment/unified.cuh engine_root_full, the
// definition: every leaf from the state, nothing kept) sealed with the authority. A section's record is bound by its
// section root: no phase-dependent fold. (The engine's checks use its own scratch, not committed state.)
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool commitment(const State<R,S,H>& s, const Genesis<R>& genesis, uint8_t out[32]) {
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  if (!consistent(s) || s.receipt_count > H) return false;
  uint8_t engine[32];
  if (!uni::engine_root_full(const_cast<uni::Engine*>(&s.market), engine)) return false;
  return seal(s, genesis, engine, out, nullptr, nullptr, nullptr, true);
}
// The same root from the kept trees: the run's marks go into them first (unified_marks_close), and a new run starts
// after (unified_marks_open). `rebuilt`: 1 when the trees did not follow the state (hashed whole).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool commitment_kept(State<R,S,H>& s, const Genesis<R>& genesis, uint8_t out[32],
                                                   uint32_t* rebuilt = nullptr, void* packed = nullptr,
                                                   const uint32_t* grant_order = nullptr,
                                                   const uint32_t (*authority_schedule)[64] = nullptr,
                                                   const uint8_t (*account_leaves)[32] = nullptr,
                                                   const uint8_t* authority_digest = nullptr) {
  (void)packed; (void)account_leaves;
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  if (rebuilt) *rebuilt = 0;
  if (!consistent(s) || s.receipt_count > H) return false;
  unified_marks_close(s);
  if (rebuilt) *rebuilt = !uni::kept_follows(s.kept, &s.market, s.market.digest);
  uint8_t engine[32];
  const bool ok = uni::engine_root_kept(&s.market, s.kept, engine, nullptr, s.market.digest);
  unified_marks_open(s);
  if (!ok) return false;
  return seal(s, genesis, engine, out, grant_order, authority_schedule, authority_digest);
}
// commitment_kept in two parts, its engine root computed by the whole group (the per-range state root,
// protocol/core_b_exec/state_root.cuh; until 11 December rank zero hashed every marked leaf and ancestor and checked
// every book alone: card run 12110400). unified_root_grid: every thread of `g` calls it; the run's marks go into the
// kept trees (rank zero), then commitment/unified.cuh root_step, a barrier after each step. Rank zero's return: the
// engine root is in `engine`. unified_root_seal (rank zero, while the caller's other lanes may work on): the next run
// of marks opened and the seal with the authority. Together: commitment_kept's 32 bytes, kept set and marks.
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
static __device__ __noinline__ bool unified_root_grid(State<R,S,H>& s, uint8_t engine[32], uint32_t* rebuilt,
                                                     uni::RootWork& w, Group g) {
  const uint32_t rank = g.rank();
  // unified_marks_close, its rows' marks by every lane (2,048 words of rows at production's 131,072 accounts).
  if (!rank) {
    if (rebuilt) *rebuilt = 0;
    w.valid = consistent(s) && s.receipt_count <= H;
    w.marking = w.valid && unified_marks_due(s);
  }
  g.sync();
  if (!*reinterpret_cast<volatile uint32_t*>(&w.valid)) return false;
  if (*reinterpret_cast<volatile uint32_t*>(&w.marking)) uni::kept_mark_rows(s.kept, s.marks, g.task_rank(), g.size());
  g.sync();
  if (!rank) {
    if (w.marking) {
      uni::kept_mark_sections(s.kept, &s.market, s.marks);
      uni::kept_name(s.kept, &s.market, s.market.digest);
    }
    s.marks_open = 0;
    if (rebuilt) *rebuilt = !uni::kept_follows(s.kept, &s.market, s.market.digest);
  }
  g.sync();
  for (uint32_t step = 0; step < uni::ROOT_STEPS; ++step) {
    uni::root_step(&s.market, s.kept, w, step, g.task_rank(), g.size(), s.market.digest, engine);  // task rank 0: rank 0
    g.sync();
  }
  return !rank && w.state == 1 && w.ok;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool unified_root_seal(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t engine[32],
                                                     bool ok, const uni::RootWork& w, uint8_t out[32],
                                                     const uint32_t* grant_order = nullptr,
                                                     const uint32_t (*authority_schedule)[64] = nullptr,
                                                     const uint8_t* authority_digest = nullptr) {
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  if (!w.valid) return false;
  unified_marks_open(s);
  if (!ok) return false;
  return seal(s, genesis, engine, out, grant_order, authority_schedule, authority_digest);
}
#else
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool commitment(const State<R,S,H>& s, const Genesis<R>& genesis, uint8_t out[32]) {
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  if (!consistent(s) || s.receipt_count > H) return false;
  uint8_t market[32];
#if !TC_FORMAT_B
  // The kept subtree roots must still give the history this state claims.
  merkle::transcript_root(s.transcript, genesis.id, s.market.market, market);
  if (!equal(market, s.history, 32)) return false;
#endif
#if TC_MAKER_SLOTS
  if (!slots::slots_book_valid(slot_market(s)) || !slots::slots_market_root(s.market, market)) return false;
#else
  if (!merkle::market_root_stream(s.market, market)) return false;
#endif
#if TC_SETTLEMENT
#if TC_FORMAT_B
  if (!settle_phase_root(s, genesis, market)) return false;
#else
  if (!settle::phase_market_root(s.market, s.settle.record, market)) return false;
#endif
#endif
#if TC_MAKER_SLOTS
  return seal(s, genesis, market, out, nullptr, nullptr, nullptr, nullptr, true);
#else
  return seal(s, genesis, market, out, nullptr, nullptr, nullptr, true);
#endif
}
// The same state root from the state's kept trees: only what changed since
// they were last hashed is hashed again, and they are left describing this
// state. Trees that do not describe it (a state that has not been hashed yet,
// or was changed by something that did not tell them) are rebuilt from it
// whole. Use this where a state is produced. `rebuilt`, when given, says
// whether the market was hashed whole.
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
// Diagnostic: consistent()'s share of commitment_kept,
// globaltimer ns summed over every call ([0]), and the calls ([1]).
__device__ unsigned long long tc_lat_root[4];
#endif
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool commitment_kept(State<R,S,H>& s, const Genesis<R>& genesis, uint8_t out[32],
                                                   uint32_t* rebuilt = nullptr, merkle::PackedLevelMessage* packed = nullptr,
                                                   const uint32_t* grant_order = nullptr,
                                                   const uint32_t (*authority_schedule)[64] = nullptr,
                                                   const uint8_t (*account_leaves)[32] = nullptr,
                                                   const uint8_t* authority_digest = nullptr) {
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  if (rebuilt) *rebuilt = 0;
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  unsigned long long lt0; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(lt0)); ++tc_lat_root[1];
  const bool lat_ok = consistent(s);
  { unsigned long long lt1; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(lt1)); tc_lat_root[0] += lt1 - lt0; }
  if (!lat_ok || s.receipt_count > H) return false;
#else
  if (!consistent(s) || s.receipt_count > H) return false;
#endif
  uint8_t market[32];
#if !TC_FORMAT_B
  merkle::transcript_root(s.transcript, genesis.id, s.market.market, market);
  if (!equal(market, s.history, 32)) return false;
#endif
#if TC_MAKER_SLOTS
  // The kept trees (market and bank) follow the slot changes (slots_apply_kept,
  // apply_section, the slot requests). With slots on valid_book_structure skips
  // slot quotes in its FIFO test; slots_book_valid checks them against the bank.
  if (!slots::slots_book_valid(slot_market(s)) ||
      !merkle::market_root_kept(s.market, s.kept, market, rebuilt, nullptr, account_leaves)) return false;
  uint8_t bank[32];
  slots::bank_root_kept(s.bank, s.market, s.bank_kept, bank);
#else
  if (!merkle::market_root_kept(s.market, s.kept, market, rebuilt, packed, account_leaves)) return false;
#endif
#if TC_SETTLEMENT
#if TC_FORMAT_B
  if (!settle_phase_root(s, genesis, market)) return false;
#else
  if (!settle::phase_market_root(s.market, s.settle.record, market)) return false;
#endif
#endif
#if TC_MAKER_SLOTS
  return seal(s, genesis, market, out, bank, grant_order, authority_schedule, authority_digest);
#else
  return seal(s, genesis, market, out, grant_order, authority_schedule, authority_digest);
#endif
}
#endif  // TC_UNIFIED
