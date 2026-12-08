// Part of auth.cuh, included only from there (inside namespace tc::auth).
// The state's commitment: the authority and the seal, the settlement phase root, and the state root
// (commitment, commitment_kept).

// The authority (nonce cursors and sessions) and the outer hash, over a market
// root that is already computed. False, with `out` untouched, for a session
// table no state can have.
template<uint32_t R, uint32_t S, uint32_t H>
#if TC_MAKER_SLOTS
// `bank_hash`: the bank root already computed (commitment_kept), or null to hash the bank whole.
static __device__ __noinline__ bool seal(const State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t market[32], uint8_t out[32],
                                         const uint8_t* bank_hash = nullptr) {
#else
TC_FN bool seal(const State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t market[32], uint8_t out[32]) {
#endif
  uint8_t authority[32];
  // v3: a session's replay state is its nonce window (12 November).
  const uint8_t authority_domain[32] = "amoeba/tensor/authority/v3";
  Sha256 h; sha_init(&h); sha_update(&h, authority_domain, 32);
  hash_u32(h, R);
  for (uint32_t i = 0; i < R; ++i) { hash_u64(h, s.roots[i].next); hash_u32(h, s.roots[i].exhausted); hash_u64(h, s.roots[i].revoked); }
  hash_u32(h, s.session_count);
  // Canonical ordering by grant position, independent of the session's slot.
  uint64_t after = 0;
  for (uint32_t i = 0; i < s.session_count; ++i) {
    uint32_t next = S;
    for (uint32_t j = 0; j < s.session_count; ++j)
      if (s.sessions[j].granted_at > after && (next == S || s.sessions[j].granted_at < s.sessions[next].granted_at)) next = j;
    if (next == S) return false;
    const auto& v = s.sessions[next];
    if (v.account >= R || v.active > 1 || v.granted_at > s.market.executed ||
        (!v.nonce.top && v.nonce.used)) return false;
    hash_u32(h, v.account); hash_u32(h, session_active_word(v)); hash_u64(h, v.id); hash_u64(h, v.granted_at);
    sha_update(&h, v.key, 32); hash_u64(h, v.nonce.top); hash_u64(h, v.nonce.used);
    after = v.granted_at;
  }
  sha_final(&h, authority);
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
  return seal(s, genesis, market, out);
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
                                                   uint32_t* rebuilt = nullptr, merkle::PackedLevelMessage* packed = nullptr) {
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
  if (!slots::slots_book_valid(slot_market(s)) || !merkle::market_root_kept(s.market, s.kept, market, rebuilt)) return false;
  uint8_t bank[32];
  slots::bank_root_kept(s.bank, s.market, s.bank_kept, bank);
#else
  if (!merkle::market_root_kept(s.market, s.kept, market, rebuilt, packed)) return false;
#endif
#if TC_SETTLEMENT
#if TC_FORMAT_B
  if (!settle_phase_root(s, genesis, market)) return false;
#else
  if (!settle::phase_market_root(s.market, s.settle.record, market)) return false;
#endif
#endif
#if TC_MAKER_SLOTS
  return seal(s, genesis, market, out, bank);
#else
  return seal(s, genesis, market, out);
#endif
}
