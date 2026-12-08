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
  Sha256 h; sha_init(&h); sha_update(&h, AUTH_ROOTS_LEAF_M1, 32);
  hash_u32(h, g);
  for (uint32_t a = g * AUTH_GROUP; a < (g + 1) * AUTH_GROUP; ++a) {
    if (a < R) {
      hash_u64(h, s.roots[a].next);
      hash_u32(h, s.roots[a].exhausted);
      hash_u64(h, s.roots[a].revoked);
    } else {
      hash_u64(h, 0); hash_u32(h, 0); hash_u64(h, 0);
    }
  }
  sha_final(&h, out);
}

template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void auth_sessions_leaf(const State<R,S,H>& s, uint32_t g, uint8_t out[32]) {
  Sha256 h; sha_init(&h); sha_update(&h, AUTH_SESSIONS_LEAF_M1, 32);
  hash_u32(h, g);
  const uint32_t count = s.session_count < S ? s.session_count : S;
  const uint8_t zeros[32] = {};
  for (uint32_t i = g * AUTH_GROUP; i < (g + 1) * AUTH_GROUP; ++i) {
    if (i < count) {
      const auto& v = s.sessions[i];
      hash_u32(h, v.account); hash_u32(h, session_active_word(v)); hash_u64(h, v.id); hash_u64(h, v.granted_at);
      sha_update(&h, v.key, 32); hash_u64(h, v.nonce.top); hash_u64(h, v.nonce.used);
    } else {
      hash_u32(h, 0); hash_u32(h, 0); hash_u64(h, 0); hash_u64(h, 0);
      sha_update(&h, zeros, 32); hash_u64(h, 0); hash_u64(h, 0);
    }
  }
  sha_final(&h, out);
}

template<uint32_t R>
TC_FN void auth_m1_root(uint32_t session_count, const uint8_t roots_root[32],
                        const uint8_t sessions_root[32], uint8_t out[32]) {
  Sha256 h; sha_init(&h); sha_update(&h, AUTHORITY_DOMAIN_M1, 32);
  hash_u32(h, R); hash_u32(h, session_count);
  sha_update(&h, roots_root, 32); sha_update(&h, sessions_root, 32);
  sha_final(&h, out);
}

template<uint32_t R, uint32_t S> struct AuthForestChanged {
  uint8_t roots[2 * AuthKept<R,S>::ROOT_LEAVES];
  uint8_t sessions[2 * AuthKept<R,S>::SESSION_LEAVES];
};

template<uint32_t R, uint32_t S, uint32_t H, typename Group>
static __device__ __noinline__ void refresh_auth_forest(
    const State<R,S,H>& parent, State<R,S,H>& child, AuthForestChanged<R,S>& changed,
    uint8_t digest[32], Group g) {
  constexpr uint32_t RG = AuthKept<R,S>::ROOT_LEAVES;
  constexpr uint32_t SG = AuthKept<R,S>::SESSION_LEAVES;
  const uint32_t rank = g.rank(), size = g.size();
  const bool roots_built = parent.auth_kept.roots.built == 1;
  const bool sess_built = parent.auth_kept.sessions.built == 1;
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
  // Mark dirty root leaves by comparing parent vs child (O(R) reads across grid, ~0.01 ms).
  if (roots_built) {
    for (uint32_t a = rank; a < R; a += size) {
      const auto& p = parent.roots[a];
      const auto& c = child.roots[a];
      if (p.next != c.next || p.exhausted != c.exhausted || p.revoked != c.revoked) {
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
      bool diff = i >= psc || i >= sc;
      if (!diff) {
        const auto& p = parent.sessions[i];
        const auto& c = child.sessions[i];
        diff = p.account != c.account || p.active != c.active || p.pad_align != c.pad_align || p.id != c.id ||
               p.granted_at != c.granted_at || p.nonce.top != c.nonce.top ||
               p.nonce.used != c.nonce.used || !equal(p.key, c.key, 32);
      }
      if (diff) {
        const uint32_t leaf = i / AUTH_GROUP;
        atomicOr(reinterpret_cast<unsigned long long*>(&child.auth_kept.sessions.dirty[leaf / 64]),
                 1ull << (leaf % 64));
      }
    }
  }
  g.sync();
  for (uint32_t i = rank; i < RG; i += size) {
    const bool dirty = !roots_built || ((child.auth_kept.roots.dirty[i / 64] >> (i % 64)) & 1);
    changed.roots[RG + i] = dirty;
    if (dirty) auth_roots_leaf(child, i, child.auth_kept.roots.nodes[RG + i]);
  }
  for (uint32_t i = rank; i < SG; i += size) {
    const bool dirty = !sess_built || ((child.auth_kept.sessions.dirty[i / 64] >> (i % 64)) & 1);
    changed.sessions[SG + i] = dirty;
    if (dirty) auth_sessions_leaf(child, i, child.auth_kept.sessions.nodes[SG + i]);
  }
  g.sync();
  for (uint32_t rw = RG / 2, sw = SG / 2; rw || sw; rw >>= 1, sw >>= 1) {
    for (uint32_t i = rank; i < rw; i += size) {
      const uint32_t parent_idx = rw + i, left = 2 * parent_idx;
      const bool dirty = changed.roots[left] || changed.roots[left + 1];
      changed.roots[parent_idx] = dirty;
      if (dirty) merkle::node_hash(child.auth_kept.roots.nodes[left],
                                   child.auth_kept.roots.nodes[left + 1],
                                   child.auth_kept.roots.nodes[parent_idx]);
    }
    for (uint32_t i = rank; i < sw; i += size) {
      const uint32_t parent_idx = sw + i, left = 2 * parent_idx;
      const bool dirty = changed.sessions[left] || changed.sessions[left + 1];
      changed.sessions[parent_idx] = dirty;
      if (dirty) merkle::node_hash(child.auth_kept.sessions.nodes[left],
                                   child.auth_kept.sessions.nodes[left + 1],
                                   child.auth_kept.sessions.nodes[parent_idx]);
    }
    g.sync();
  }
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
#if TC_CHUNKED_LEVELS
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
#if TC_SETTLEMENT && TC_FORMAT_B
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
