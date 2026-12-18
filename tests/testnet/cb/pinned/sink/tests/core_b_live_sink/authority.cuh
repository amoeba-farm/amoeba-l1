// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: the settlement, credit and oracle words, carried bridge recipients, open_carried (a term's
// carried opening), tc_live_sink_open_sessions and authority_readback / tc_live_sink_authority.

// The market's settlement phase and record (settle/chain.cuh Chain::record, settle.cuh Record: what the closed and
// final roots bind beside the state, auth.cuh settle_phase_root) as u64 words: [phase, source, n, value, k, s]. An
// Open market's record is all zero. Exported after the opened root (authority_readback), carried after the sessions
// (open_carried, only for a Closed or Final market), hashed into the opening (term_end::opening_digest, idem), and
// laid out from a checkpoint (tc_live_sink_checkpoint_layout words 40-45).
constexpr uint64_t SETTLE_WORDS = 6;
// A carried Falcon session's key: 897 bytes in 113 words (open_carried, authority_readback).
constexpr uint64_t FALCON_KEY_WORDS = (crypto::falcon::PUBLIC_BYTES + 7) / 8;
// Immutable bridge recipients carried across terms for accounts that ran ROOT_CHANGE:
// sha256("amoeba/bridge/recipient/v2" || chain id || initial Falcon root key). All zero means the account's bridge
// recipient is still derived from this term's genesis key (if keyed at genesis) or opened_keys[a].key (if opened
// this term). Committed into term_end::opening_digest whenever any account has a carried or this-term ROOT_CHANGE
// recipient, so a host cannot omit or alter an account's bridge address across a term rollover.
__device__ uint8_t carried_bridge_recipients[runtime::ROOTS][32];
TC_FN void bridge_recipient_hash(const uint8_t chain[32], const uint8_t* key, uint8_t out[32]) {
  const uint8_t domain[] = TC_BRIDGE_RECIPIENT_DOMAIN;
  Sha256 h; sha_init(&h); sha_update(&h, domain, sizeof(domain) - 1); sha_update(&h, chain, 32);
  sha_update(&h, key, crypto::falcon::PUBLIC_BYTES); sha_final(&h, out);
}
template<typename St, typename Gen>
TC_FN bool bridge_recipient_of(const St& s, const Gen& g, const uint8_t chain[32], uint32_t a, uint8_t out[32]) {
  if (a >= runtime::ROOTS) return false;
  if (auth::any_byte(carried_bridge_recipients[a], 32)) {
    for (uint32_t i = 0; i < 32; ++i) out[i] = carried_bridge_recipients[a][i];
    return true;
  }
  if (s.roots[a].keyed) {
    bridge_recipient_hash(chain, g.keys[a], out);
    return true;
  }
  const auto* opened = auth::opened_key_const(a);
  if (auth::root_keyed(s, a) && opened && opened->tag) {
    bridge_recipient_hash(chain, opened->key, out);
    return true;
  }
  return false;
}
template<typename St> TC_FN void settle_words(const St& s, uint64_t* out) {
#if TC_SETTLEMENT && !TC_UNIFIED
  const auto& r = s.settle.record;
  out[0] = r.phase; out[1] = r.source; out[2] = r.n; out[3] = r.value; out[4] = r.k; out[5] = r.s;
#else
  (void)s;
  for (uint64_t i = 0; i < SETTLE_WORDS; ++i) out[i] = 0;
#endif
}
#if TC_CREDIT
// The market's credit line (tc.cuh MarketState; docs/markets.md) as u64 words:
// [credit_owner (CREDIT_NONE 0xFFFFFFFF: none), credit_limit, short_d, short_r]. Taken by the opening right after the
// faucet flag (tc_live_sink_init), hashed into the opening after the faucet byte (term_end::opening_digest),
// exported after the settlement record (authority_readback: the export's format v5, service_state.py) and laid out
// from a checkpoint (tc_live_sink_checkpoint_layout words 47-50, layout version 4).
constexpr uint64_t CREDIT_WORDS = 4;
template<typename St> TC_FN void credit_words(const St& s, uint64_t* out) {
  out[0] = s.market.credit_owner; out[1] = s.market.credit_limit; out[2] = s.market.short_d; out[3] = s.market.short_r;
}
// Whether an opening's credit words are ones a state holds (open_carried, once its phase is known): no owner, no
// line and no shortfall; a Final market lends nothing; a shortfall only in a Final market, with D <= R (R - D is the
// custody the withdrawals pay from) and R = 0 without one; the line within the market's total (its custody >= 0).
template<typename St> TC_FN bool credit_held(const St& s) {
  const auto& m = s.market;
  const bool final_ = s.settle.record.phase == settle::PHASE_FINAL;
  if (m.credit_owner == CREDIT_NONE && (m.credit_limit || m.short_d || m.short_r)) return false;
  if (final_ && m.credit_limit) return false;
  if (m.short_d ? !final_ || m.short_d > m.short_r : m.short_r != 0) return false;
  return m.credit_limit <= m.total_collateral;
}
#endif
#if TC_ORACLE_CASH
// The oracle's two totals (tc.cuh MarketState; docs/oracle.md) as u64 words [oracle_in,
// oracle_out]: taken by the opening right after the credit words, hashed into the opening after them, exported after
// them (the export's format v6, service_state.py) and laid out from a checkpoint (words 72-74, after their marker).
constexpr uint64_t ORACLE_WORDS = 2;
template<typename St> TC_FN void oracle_words(const St& s, uint64_t* out) {
  out[0] = s.market.oracle_in; out[1] = s.market.oracle_out;
}
// Whether an opening's oracle words are ones a state holds: never more paid out than ever came in.
template<typename St> TC_FN bool oracle_held(const St& s) { return s.market.oracle_out <= s.market.oracle_in; }
#endif

#if TC_RANGES
// Dense opening/readback: pool, sigma, spread, signed base and exact max,
// followed by each root's eight packed claims and one pad per FIFO order.
constexpr uint64_t RANGE_HEAD_WORDS = 5, NO_POOL = UINT64_MAX;
TC_FN uint64_t pool_word(const RangeTerms& t) { return t.pool < ACCOUNTS ? t.pool : NO_POOL; }
#endif

#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
constexpr uint64_t BRIDGE_RECIPIENTS_MARK = 0x3150434552445242ull;   // "BRDRECP1": never a settlement phase (0..2)
// The carried part of a service term's opening (docs/runtime.md,
// "Terms and rollover"), after the faucet flag in the opening economics, as u64 words:
//   T (the words after this one), chain id (4 words: its 32 bytes little-endian; all zero for a chain's
//   first term), E (the position the term continues from: the last term's executed), L, then L resting
//   orders [side*1024+tick, position, account, remaining] in book order (side 0 then 1, ticks ascending,
//   time priority within a tick: tc_live_sink_book's), then ROOTS root cursors [next, exhausted, revoked],
//   then C, then C sessions in slot order [account | active << 32 | mark << 40 | way << 48, id, granted_at, key (4
//   words, its 32 bytes little-endian), nonce top, nonce used] (tc_live_sink_authority's layout), a Falcon session's
//   (mark SCHEME_FALCON, way 0 or 1: docs/keys-and-identity.md) followed by its 897-byte
//   key in FALCON_KEY_WORDS words (little-endian, zero padded; it must hash to the session's key, and goes into this
//   validator's auth::falcon_keys at the session's slot and way), then, only for a market
//   that is Closed or Final, its settlement record (SETTLE_WORDS: [phase, source, n, value, k, s]); none: Open.
//   An Ed25519 session's words (mark 0) are what they were before the Falcon sessions.
//   A ranges opening ends with the dense range block described above.
// The term continues the chain's positions: an order keeps its position (its id and its priority), and a
// session its grant position, so the opening is the last term's committed state itself. The results ring
// holds none of the earlier results (they are not consensus state: a retry of an earlier term's request is
// refused by the carried nonces, ALREADY_EXECUTED); its slots up to E are kept empty and match no request
// (root 2, as a placement point's). The opening is refused whole (a nonzero reason) unless it is a state the
// chain can hold: the commitment over it succeeds. A carried session's key table (or, with lazy key tables,
// its point) is made by tc_live_sink_open_sessions, before the first range.
// The term-end statement and the opening check (docs/runtime.md; below,
// after tc_live_sink_authority): what the opening named as its chain (zeros: a chain's first term), this genesis
// configuration's network field (authority bytes 40..72, which commits to the previous genesis, the anchor and
// the opening's hash: service/genesis.py network) and the check's verdict (0 not yet, 1 accepted, 2 refused).
// From tc_live_sink_init until the check accepts the opening, local.error holds OPENING_UNCHECKED, so the sink
// executes nothing (ready()) on an opening it has not verified itself.
__device__ uint8_t opening_chain_field[32];
__device__ uint8_t config_network[32];
__device__ uint32_t opening_checked;
constexpr uint32_t OPENING_UNCHECKED = 150, OPENING_REFUSED = 151;
#if TC_RANGES
template<typename M> static __device__ __noinline__ bool open_ranges(M& m, const uint64_t* w) {
  constexpr uint64_t R = runtime::ROOTS;
  if ((w[0] != NO_POOL && w[0] >= R) || w[1] > UINT32_MAX || w[2] > UINT32_MAX) return false;
  m.rterms = {uint32_t(w[1]), uint32_t(w[2]), w[0] == NO_POOL ? NIL : uint32_t(w[0]), 0};
  const uint64_t* slots = w + RANGE_HEAD_WORDS;
  for (uint32_t a = 0; a < R; ++a)
    for (uint32_t j = 0; j < RG_MAX_CLAIMS; ++j) {
      const uint64_t word = slots[a * RG_MAX_CLAIMS + j];
      const uint32_t r = uint32_t(word);
      const int32_t lots = int32_t(word >> 32);
      if (word && (!r || !lots || !rg_has_pool(m.rterms) || a == m.rterms.pool ||
                   rg_gap(r) > RG_T || rg_lo(r) >= rg_hi(r))) return false;
      m.claims[a][j] = {r, lots};
    }
  const uint64_t* orders = slots + R * RG_MAX_CLAIMS;
  for (uint32_t i = 0; i < m.live; ++i) {
    const uint32_t r = uint32_t(orders[i]);
    if (orders[i] > UINT32_MAX || (r && (m.orders[i].account == m.rterms.pool ||
                                        rg_gap(r) > RG_T || rg_lo(r) >= rg_hi(r)))) return false;
    m.order_range[i] = r;
  }
  return rg_rebuild_exposure(&m) && (rg_has_pool(m.rterms) || !m.pool_wg_net) &&
         uint64_t(m.pool_pay_at_0) == w[3] && rg_pool_max_e(&m) == w[4];
}
#endif
template<typename St, typename Gen>
static __device__ __noinline__ uint32_t open_carried(St& s, const Gen& g, const uint64_t* t) {
  constexpr uint64_t R = runtime::ROOTS, S = Validator::SESSIONS_;
  constexpr uint32_t H = XT::H;
  const uint64_t words = t[0];
  if (words < 7) return 2;
  uint8_t chain[32];
  for (uint32_t i = 0; i < 32; ++i) chain[i] = uint8_t(t[1 + i / 8] >> (8 * (i % 8)));
  const uint64_t executed = t[5], live = t[6];
  if (live > ORDERS || words < 6 + 4 * live + 3 * R + 1) return 3;
  const uint64_t* book = t + 7;
  const uint64_t* cursors = book + 4 * live;
  const uint64_t count = cursors[3 * R];
  const uint64_t* sessions = cursors + 3 * R + 1;
  const uint64_t head = 6 + 4 * live + 3 * R + 1;   // the words before the sessions
  if (count > S || words < head) return 4;
  // The sessions' words: 9 a session, and a Falcon session's key words after its 9 (its mark: bits 40..47).
  uint64_t session_words = 0;
  for (uint64_t i = 0; i < count; ++i) {
    if (head + session_words + 9 > words) return 4;
    const bool falcon = ((sessions[session_words] >> 40) & 0xff) == auth::SCHEME_FALCON;
    session_words += 9 + (falcon ? FALCON_KEY_WORDS : 0);
  }
  const uint64_t carried = head + session_words;   // the words before the optional settlement record and bridge recipients
  if (words < carried) return 4;
#if TC_RANGES
  const uint64_t RANGE_WORDS = RANGE_HEAD_WORDS + R * RG_MAX_CLAIMS + live;
  if (words - carried < RANGE_WORDS) return 4;
#endif
#if !TC_FORMAT_B
  // Without format B the transcript covers every position from 1: only a chain's first term opens here.
  if (executed) return 5;
#endif
#if TC_UNIFIED
  // The unified engine (contract 14.2): the orders are the sections' (tc_live_sink_init loaded them), none here; the
  // engine's count is the position the term continues from.
  if (live) return 6;
  s.market.executed = executed;
#else
  auto& m = s.market;
  // The book: each order appended at its level's tail in the given order, which must be the book's.
  uint64_t before = 0;
  uint32_t level = 0;
  for (uint64_t i = 0; i < live; ++i) {
    const uint64_t* r = book + 4 * i;
    const uint64_t side = r[0] / 1024, tick = r[0] % 1024, position = r[1], account = r[2], remaining = r[3];
    if (side > 1 || tick >= TICKS || !position || position > executed || account >= R || !remaining ||
        remaining > UINT32_MAX) return 6;
    const uint32_t at = uint32_t(side * TICKS + tick);
    if (i && (at < level || (at == level && position <= before))) return 6;
    level = at; before = position;
    const uint32_t slot = uint32_t(i);
    auto& o = m.orders[slot];
    auto& lv = m.levels[side][tick];
    o.position = position; o.account = uint32_t(account); o.remaining = uint32_t(remaining);
    o.next = NIL; o.prev = lv.tail;
    if (lv.tail != NIL) m.orders[lv.tail].next = slot; else lv.head = slot;
    lv.tail = slot;
  }
  m.free_head = live < ORDERS ? uint32_t(live) : NIL;  // market_init chained every slot to the next
  m.live = uint32_t(live);
  m.best_bid = m.best_ask = NIL;
  for (uint32_t p = 0; p < TICKS; ++p) {
    if (m.levels[BID][p].head != NIL) m.best_bid = p;
    if (m.levels[1 - BID][TICKS - 1 - p].head != NIL) m.best_ask = TICKS - 1 - p;
  }
#if TC_RANGES
  // The ranges and the pool's terms and exposure, before co_rebuild (the reserved premium is a function of them).
  if (!open_ranges(m, t + 1 + words - RANGE_WORDS)) return 12;
#endif
#if TC_RANGES
  if (!co_rebuild(&m) || !co_invariants(&m)) return 6;
#elif TC_COLLATERAL
  co_rebuild(&m);
#endif
#if TC_SPOT
  // Every carried order's reservation inside its owner's row (both frees >= 0), the totals the rows' sums
  // (spot_state.check_opening's rule, on the card).
  if (!co_invariants(&m)) return 6;
#endif
  m.executed = executed;
#endif  // TC_UNIFIED
  const uint32_t kept = executed < H ? uint32_t(executed) : H;
  for (uint32_t i = 0; i < kept; ++i) { s.receipts[i] = {}; s.receipts[i].root = 2; }
  s.receipt_count = kept;
  // The authority: root cursors (grants, revokes and cash requests keep consuming root nonces), sessions.
  for (uint64_t a = 0; a < R; ++a) {
    const uint64_t* c = cursors + 3 * a;
    if (c[1] > 1) return 7;
    // A slot whose cursor moved has a key: in this genesis (a root, or a slot an earlier term opened).
    if (!s.roots[a].keyed && (c[0] || c[1])) return 10;
    s.roots[a].next = c[0]; s.roots[a].exhausted = uint32_t(c[1]); s.roots[a].revoked = c[2];
  }
  for (uint64_t i = 0, at = 0; i < count; ++i) {
    const uint64_t* w = sessions + at;
    auto& v = s.sessions[i];
    const uint64_t mark = (w[0] >> 40) & 0xff, way = (w[0] >> 48) & 0xff;
    v.account = uint32_t(w[0]); v.active = uint32_t((w[0] >> 32) & 0xff); v.id = w[1]; v.granted_at = w[2];
    v.pad_align = mark | (way << 8);
    for (uint32_t b = 0; b < 32; ++b) v.key[b] = uint8_t(w[3 + b / 8] >> (8 * (b % 8)));
    v.nonce.top = w[7]; v.nonce.used = w[8];
    if (v.account >= R || v.active > 1 || (w[0] >> 56) || (mark && mark != auth::SCHEME_FALCON) ||
        way >= auth::FALCON_WAYS || (way && !mark) || !v.granted_at || v.granted_at > executed ||
        (!v.nonce.top && v.nonce.used))
      return 8;
    at += 9;
    if (mark == auth::SCHEME_FALCON) {
      // Its key: the bytes must hash to the key hash the session (and so the opening's hash) names, then they go into
      // this validator's Falcon session keys (auth.cuh falcon_keys), where its requests' signatures are checked from.
      uint8_t key[crypto::falcon::PUBLIC_BYTES];
      for (uint32_t b = 0; b < crypto::falcon::PUBLIC_BYTES; ++b) key[b] = uint8_t(w[9 + b / 8] >> (8 * (b % 8)));
      if (w[9 + FALCON_KEY_WORDS - 1] >> (8 * (crypto::falcon::PUBLIC_BYTES % 8))) return 13;   // nonzero padding
      uint8_t hash[32];
      Sha256 h; sha_init(&h); sha_update(&h, key, crypto::falcon::PUBLIC_BYTES); sha_final(&h, hash);
      if (!auth::equal(hash, v.key, 32)) return 13;
      if (!auth::falcon_key_write(uint32_t(i), uint32_t(way), v.key, key)) return 14;   // its slot is outside the table
      ++s.pools.falcon;   // the term's Falcon keys (auth.cuh PoolCounts): the carried ones count toward its cap
      at += FALCON_KEY_WORDS;
    }
  }
  s.session_count = uint32_t(count);
  const uint64_t* tail = sessions + session_words;
  uint64_t rem = words - carried;
#if TC_RANGES
  rem -= RANGE_WORDS;
#endif
#if TC_WORM_VM
  // Worm VM v2's bank (Slice 3, recovery): a market whose bank was opened carries it, right after the sessions, as its
  // v2 section (worm_vm/coreb/carry.cuh: magic "WVMBANK1", its length in bytes at word 2), installed below once the
  // rest of the opening is in place. None: the bank stays as auth::init left it (no opening yet).
  const uint64_t* vm_section = nullptr;
  uint64_t vm_bytes = 0;
  if (rem >= 3 && tail[0] == tc_worm::coreb::SECTION_MAGIC) {
    vm_bytes = tail[2];
    if (vm_bytes % 8 || vm_bytes / 8 > rem) return 17;
    vm_section = tail;
    tail += vm_bytes / 8;
    rem -= vm_bytes / 8;
  }
#endif
#if TC_RELIST
  // Read at the boundary after the sessions/VM, never by guessing from trailing data.
  if (rem && tail[0] == relist::MARK) {
    if (rem < 6 || !relist::install(s, tail)) return 18;
    rem -= 6; tail += 6;
  } else if (s.settle.terms.k != uint64_t(CO_K)) return 18;
#endif
  if (rem && tail[0] != BRIDGE_RECIPIENTS_MARK) {
    if (rem < SETTLE_WORDS) return 4;
    // A Closed or Final market opens Closed or Final with its record (auth::init left it Open): a second close or
    // settle is then refused (settle.cuh import_reason) and a trade or cancel is MARKET_CLOSED. Only a record a
    // state holds: Closed (close_pass) sets n alone; Final (settle_scalar) sets every field, k the terms', and every
    // position is paid out (net 0); either has an empty book. The closed and final roots bind the event root of the
    // node built on this state (auth.cuh settle_phase_root): no event yet, so the node starts at the opening position.
#if TC_SETTLEMENT && TC_FORMAT_B && !TC_SPOT && !TC_UNIFIED
    const uint64_t* w = tail;
    const uint64_t phase = w[0], source = w[1];
    bool held = live == 0 && source <= settle::SOURCE_COUNCIL &&
                (phase == settle::PHASE_CLOSED || phase == settle::PHASE_FINAL);
    if (phase == settle::PHASE_CLOSED) held = held && !source && !w[3] && !w[4] && !w[5];
    if (phase == settle::PHASE_FINAL) {
      held = held && w[4] == s.settle.terms.k;
      for (uint64_t a = 0; a < R && held; ++a) held = m.accounts[a].net_lots == 0;
#if TC_RANGES
      for (uint64_t a = 0; a < R && held; ++a)
        for (uint32_t j = 0; j < RG_MAX_CLAIMS; ++j) held &= !m.claims[a][j].range;
      held = held && !m.pool_pay_at_0 && !rg_pool_max_e(&m);
#endif
    }
    if (!held) return 11;
    auto& r = s.settle.record;
    r = {};
    r.phase = uint8_t(phase); r.source = uint8_t(source); r.n = w[2]; r.value = w[3]; r.k = w[4]; r.s = w[5];
    s.settle.base = executed;
    tail += SETTLE_WORDS; rem -= SETTLE_WORDS;
#else
    return 11;  // no settlement in this build, or no format B (opening position 0): nothing could have closed; a
                // unified engine's records are its sections' (contract 14.2)
#endif
  }
  if (rem) {
    // Carried immutable bridge recipients for slots that ran ROOT_CHANGE in an earlier term:
    // [BRIDGE_RECIPIENTS_MARK, M, (account u64, recipient 4 u64s) * M] in ascending account order.
    if (rem < 2 || tail[0] != BRIDGE_RECIPIENTS_MARK) return 4;
    const uint64_t bcount = tail[1];
    if (!bcount || bcount > R || rem != 2 + 5 * bcount) return 4;
    uint64_t prev_a = 0;
    for (uint64_t i = 0; i < bcount; ++i) {
      const uint64_t a = tail[2 + 5 * i];
      if (a >= R || (i && a <= prev_a) || !s.roots[a].keyed) return 15;
      prev_a = a;
      uint8_t who[32];
      for (uint32_t b = 0; b < 32; ++b) who[b] = uint8_t(tail[2 + 5 * i + 1 + b / 8] >> (8 * (b % 8)));
      if (!auth::any_byte(who, 32)) return 15;
      for (uint32_t b = 0; b < 32; ++b) carried_bridge_recipients[a][b] = who[b];
    }
  }
#if TC_CREDIT
  if (!credit_held(s)) return 12;  // the credit words (tc_live_sink_init) are not a state's, given its phase
#endif
#if TC_ORACLE_CASH
  if (!oracle_held(s)) return 16;  // the oracle words (tc_live_sink_init) pay out more than ever came in
#endif
#if TC_UNIFIED_WORM_VM
  if (vm_section) {
    // The engine's bank (stage 2b): worm/worm_vm_unified.cuh worm_uni_install (carry.cuh install_section into the
    // engine's bank for the spot section the section names, and the unified bank's own checks), then it is open; the
    // opening digest binds its head (term_end.cuh). Refused: 100 + the reason, and nothing opens.
    bool named = false;
    for (uint32_t i = 0; i < 32; ++i) named = named || chain[i];
    tc_worm::coreb::Blobs blobs = auth::worm_vm_blobs();
    const uint32_t why = auth::worm_uni_install(s.market, blobs, reinterpret_cast<const uint8_t*>(vm_section), vm_bytes,
                                                named ? chain : g.id, auth::worm_vm_carry_scratch);
    if (why) return 100 + why;
    auth::worm_vm_blobs_keep(blobs);
  }
#elif TC_WORM_VM
  if (vm_section) {
    // Every check of carry.cuh install_section (the declared manifest head over the manifest, each field one a bank
    // holds, each blob verified by hash and code statically, appended to this module's arena once, every entry's code
    // and weights mapped, the installed bank's carried manifest equal to the declared one), then the bank takes the
    // chain this term signs (chain_name below: the carried chain id, or this genesis for a chain's first term). Refused:
    // 100 + carry.cuh's reason, and nothing opens. The opening digest (term_end::opening_digest) then binds its head.
    bool named = false;
    for (uint32_t i = 0; i < 32; ++i) named = named || chain[i];
    tc_worm::coreb::CarryWords vm{};
    uint8_t head[32];
    tc_worm::coreb::Blobs blobs = auth::worm_vm_blobs();
    const uint32_t why = tc_worm::coreb::install_section(s.worm_vm, blobs, reinterpret_cast<const uint8_t*>(vm_section),
                                                         vm_bytes, m.market, executed, named ? chain : g.id, vm, head,
                                                         auth::worm_vm_carry_scratch);
    if (why) return 100 + why;
#if TC_RANGES
    // As at a fresh VM opening and registration, sub-accounts are in the market and bound worms quote whole-grid.
    for (uint32_t i = 0; i < s.worm_vm.n_allocs; ++i)
      if (s.worm_vm.allocs[i].sub >= ACCOUNTS) return 17;
    for (uint32_t i = 0; i < s.worm_vm.n_worms; ++i) {
      const uint32_t sub = s.worm_vm.worms[i].sub_account;
      if (sub >= ACCOUNTS) return 17;
      // Registration preserves pre-existing claims. The VM itself posts only whole-grid orders.
      for (uint32_t j = 0; j < m.live; ++j) if (m.orders[j].account == sub && m.order_range[j]) return 17;
    }
#endif
    auth::worm_vm_blobs_keep(blobs);
    s.worm_vm_units = vm.units; s.worm_vm_mark_n = vm.mark_n; s.worm_vm_margin_bps = vm.margin_bps;
    s.worm_vm_open = 1;
  }
#endif
  uint8_t root[32];
  if (!auth::consistent(s) || !auth::commitment(s, g, root)) return 9;
  for (uint32_t i = 0; i < 32; ++i) opening_chain_field[i] = chain[i];
  auth::chain_name(chain);
  return 0;
}
#endif

// A carried session's derived key data (open_carried), one session a thread, before the first range: its
// prepared table, or with lazy key tables its decompressed point (installed in the shared pool). Uses the
// execution work's per-request scratch, idle until the first range (at most H threads: one scratch each).
// out[0] += sessions made, out[1] += failures (the caller zeroes them).
extern "C" __global__ void tc_live_sink_open_sessions(uint64_t* out) {
#if TC_CB_100K_SCALE
  auto& s = *validator.stream_candidate_ptr;
#else
  auto& s = validator.stream_candidate;
#endif
  const uint32_t all = gridDim.x * blockDim.x, lanes = all < XT::H ? all : XT::H, me = blockIdx.x * blockDim.x + threadIdx.x;
  if (local.rows || me >= XT::H) return;
  auto& work = workload.scratch[me];
  for (uint32_t i = me; i < s.session_count; i += lanes) {
    auto& v = s.sessions[i];
    bool ok;
    if (!auth::session_ed25519(v)) {
      // A Falcon session: no Ed25519 point or table; its key went into auth::falcon_keys when the term opened.
      auth::FalconKeyRead key;
      ok = auth::falcon_key_read(v, i, key);
      atomicAdd(reinterpret_cast<unsigned long long*>(&out[ok ? 0 : 1]), 1ull);
      continue;
    }
#if TC_CB_LAZY_KEY_TABLES
    ok = crypto::ed25519::public_key_point(v.key, work.prepare_work.row, work.ed);
    if (ok) auth::lazy_install_point(i, v.key, work.prepare_work.row);
#else
    ok = crypto::ed25519::public_key_point(v.key, work.prepare_work.row, work.ed) &&
         crypto::ed25519::fast::prepare_point<auth::SESSION_TABLE>(v.key, v.table, work.prepare_z, work.prepare_work);
#endif
    atomicAdd(reinterpret_cast<unsigned long long*>(&out[ok ? 0 : 1]), 1ull);
  }
}

// The committed authority (tc_live_sink_book's companion, read at a service term's end beside the book):
// out[0] = ROOTS, out[1] = the session count C, out[2] = K, the slots this term opened (keyless at its genesis,
// keyed now: an OPEN installed their keys); then, when `capacity` words hold them, ROOTS root cursors [next,
// exhausted, revoked], C sessions in slot order [account | active << 32, id, granted_at, key (4 words), nonce
// top, nonce used] (the layout open_carried takes), then K opened slots [account, its 897-byte Falcon key in 113
// words, little-endian, zero padded] (the next genesis holds those keys as roots), then the state's opened root (4
// words, its bytes little-endian: what the state root binds of them, auth.cuh opened_step), then, when `capacity`
// also holds them, the market's settlement record (SETTLE_WORDS, settle_words: all zero while Open; the export's
// format v4, service_state.py; a capacity without them gives format v3's words). An opened slot whose
// key this validator cannot name (auth.cuh root_key) exports K = 2^64 - 1 and nothing else: no export to agree on.
constexpr uint64_t OPENED_WORDS = 1 + (crypto::falcon::PUBLIC_BYTES + 7) / 8;
// The readback of one committed state `s` (the live one, or a background checkpoint's copy, below).
// Falcon sessions (docs/keys-and-identity.md): a session's first word carries its scheme
// mark in bits 40..47 (account | auth::session_active_word << 32; 0 for Ed25519, so an all-Ed25519 export is what it
// was), and a Falcon session's 9 words are followed by its 897-byte key in FALCON_KEY_WORDS words (open_carried's
// layout; its way in bits 48..55). F, the Falcon sessions, is out[3] of the header the caller reads first (out[0..3]: R,
// C, K, F) to size the whole; a Falcon session whose key this validator cannot name (auth::falcon_key_read at its slot
// and way) exports K = 2^64 - 1, as an opened slot's does.
// Root pairs and root changes (docs/keys-and-identity.md): the K slots are every slot whose root this term moved
// from its genesis one (an OPEN, an OPEN_PAIR, a ROOT_CHANGE: Cursor.opened is set), each [account | flags << 32, its
// Falcon key in 113 words], flags bit 0: its SLH-DSA half follows in 4 words; bit 1: a ROOT_CHANGE (the slot may have
// had a genesis root). An OPEN's entry (no flag) is what it was. P, the entries with an SLH half, is out[4] of the header.
// Deprecated schemes (docs/keys-and-identity.md): when the market has any, two words follow the opened
// root, DEPRECATED_MARK and the set (bit 1 << scheme id); out[5] of the header is the set (0: no words, the export as
// it was). Backup contexts are not exported: the next term opens with none.
constexpr uint64_t DEPRECATED_MARK = 0x3144455441434550ull;   // "PECATED1": never a settlement phase (0..2)
template<typename St> TC_FN void authority_readback(const St& s, uint64_t* out, uint64_t capacity) {
#if TC_MARKET_TRANSFER
  if (capacity<7) { if (capacity) out[0]=UINT64_MAX; return; }
#endif
  const auto& g = actor_genesis(validator);
  const uint64_t R = runtime::ROOTS, C = s.session_count;
  // I: the slots opened and changed this term, each exporting its first (opening) key in FALCON_KEY_WORDS more words
  // after its entry (ROOT_OPENED_INIT). Header word 3 is F + I, the 113-word keys in all (what the host sizes the
  // whole by); the opened slots start after the sessions' F keys alone.
  uint64_t K = 0, F = 0, P = 0, I = 0;
  // Opened accounts remain in their original pool across key changes. Only
  // changed genesis accounts need a second visit, through the currently named way.
  const uint32_t opens = auth::opened_key_count;
  for (uint32_t i = 0; i < opens + auth::changed_key_count; ++i) {
    uint32_t a;
    if (i < opens) {
      a = auth::opened_keys_pool[i].account;
      if (a >= R || s.roots[a].keyed || !s.roots[a].opened) continue;
    } else {
      const uint32_t logical = auth::changed_keys_pool[i - opens].account;
      a = logical / 2;
      if (a >= R || !s.roots[a].keyed || !auth::cursor_changed(s.roots[a]) ||
          auth::cursor_way(s.roots[a]) != logical % 2) continue;
    }
    if (!auth::root_key(s, g, uint32_t(a))) {
      out[0] = R; out[1] = C; out[2] = UINT64_MAX; out[3] = 0; out[4] = 0; out[5] = 0; return;
    }
    ++K;
    if (auth::root_slh(s, g, uint32_t(a))) ++P;
    if (!s.roots[a].keyed && auth::cursor_changed(s.roots[a])) {
      if (!auth::opened_keys_pool[i].tag) {
        out[0] = R; out[1] = C; out[2] = UINT64_MAX; out[3] = 0; out[4] = 0; out[5] = 0; return;
      }
      ++I;
    }
  }
  for (uint64_t i = 0; i < C; ++i) {
    if (auth::session_ed25519(s.sessions[i])) continue;
    auth::FalconKeyRead key;
    if (!auth::falcon_key_read(s.sessions[i], uint32_t(i), key)) {
      out[0] = R; out[1] = C; out[2] = UINT64_MAX; out[3] = 0; out[4] = 0; out[5] = 0; return;
    }
    ++F;
  }
  out[0] = R; out[1] = C; out[2] = K; out[3] = F + I; out[4] = P; out[5] = s.deprecated;
  const uint64_t authority = 3 + 3 * R + 9 * C + FALCON_KEY_WORDS * (F + I) + OPENED_WORDS * K + 4 * P + 4 +
#if TC_RELIST
                             (s.deprecated ? 2 : 0) + (s.settle.relist_week ? 6 : 0);
#else
                             (s.deprecated ? 2 : 0);
#endif
#if TC_MARKET_TRANSFER
  const auto* x=xfer::section(s.market);
  if (!xfer::valid_hash(s.market)) { out[0]=out[2]=UINT64_MAX; return; }
  const uint64_t start=authority+SETTLE_WORDS+4*TC_CREDIT+2*TC_ORACLE_CASH;
  const uint64_t need=start+xfer::size(x)/8;
  if (capacity<need) { out[6]=need; if (capacity!=7) out[0]=out[2]=UINT64_MAX; return; }
  __builtin_memcpy(out+start,x,xfer::size(x));
#endif
  if (capacity < authority) return;
#if TC_RELIST
  if (s.settle.relist_week) {
    auto contract = relist::current(s);
    out[authority - 6] = relist::MARK;
    __builtin_memcpy(out + authority - 5, &contract, sizeof(contract));
  }
#endif
  if (capacity >= authority + SETTLE_WORDS) settle_words(s, out + authority);
#if TC_CREDIT
  // The credit line after the record (credit_words: the export's format v5), when `capacity` also holds it.
  if (capacity >= authority + SETTLE_WORDS + CREDIT_WORDS) credit_words(s, out + authority + SETTLE_WORDS);
#endif
#if TC_ORACLE_CASH
  // The oracle's totals after the credit line (oracle_words: the export's format v6), when `capacity` also holds them.
  if (capacity >= authority + SETTLE_WORDS + CREDIT_WORDS + ORACLE_WORDS)
    oracle_words(s, out + authority + SETTLE_WORDS + CREDIT_WORDS);
#endif
  {
    uint64_t* o = out + 2 + 3 * R + 9 * C + FALCON_KEY_WORDS * F;
    o[0] = K; ++o;
    // The export includes every cursor in account order. Emit the sparse keys
    // in the same pass so the term-end bytes retain their canonical order.
    uint64_t emitted = 0;
    for (uint64_t a = 0; a < R; ++a) {
      uint64_t* cursor = out + 2 + 3 * a;
      cursor[0] = s.roots[a].next; cursor[1] = s.roots[a].exhausted; cursor[2] = s.roots[a].revoked;
      if (!s.roots[a].opened) continue;
      if (++emitted > K) { out[2] = UINT64_MAX; return; }
      const uint8_t* key = auth::root_key(s, g, uint32_t(a));
      if (!key) { out[2] = UINT64_MAX; return; }
      const uint8_t* slh = auth::root_slh(s, g, uint32_t(a));
      const bool changed = auth::cursor_changed(s.roots[a]);
      const bool opened_init = !s.roots[a].keyed && changed;
      const auto* initial = opened_init ? auth::opened_key_const(a) : nullptr;
      if (opened_init && (!initial || !initial->tag)) { out[2] = UINT64_MAX; return; }
      o[0] = a | (uint64_t(slh ? 1 : 0) << 32) | (uint64_t(changed ? 2 : 0) << 32) |
             (uint64_t(opened_init ? 4 : 0) << 32);
      for (uint32_t w = 0; w + 1 < OPENED_WORDS; ++w) {
        uint64_t v = 0;
        for (uint32_t b = 0; b < 8 && 8 * w + b < crypto::falcon::PUBLIC_BYTES; ++b) v |= uint64_t(key[8 * w + b]) << (8 * b);
        o[1 + w] = v;
      }
      o += OPENED_WORDS;
      if (slh) { for (uint32_t w = 0; w < 4; ++w) o[w] = auth::read64(slh + 8 * w); o += 4; }
      if (opened_init) {
        const uint8_t* init_key = initial->key;
        for (uint32_t w = 0; w < FALCON_KEY_WORDS; ++w) {
          uint64_t v = 0;
          for (uint32_t b = 0; b < 8 && 8 * w + b < crypto::falcon::PUBLIC_BYTES; ++b)
            v |= uint64_t(init_key[8 * w + b]) << (8 * b);
          o[w] = v;
        }
        o += FALCON_KEY_WORDS;
      }
    }
    for (uint32_t w = 0; w < 4; ++w) o[w] = auth::read64(s.opened_root + 8 * w);
    if (s.deprecated) { o[4] = DEPRECATED_MARK; o[5] = s.deprecated; }
  }
  uint64_t* w = out + 2 + 3 * R;
  for (uint64_t i = 0; i < C; ++i, w += 9) {
    const auto& v = s.sessions[i];
    w[0] = uint64_t(v.account) | (uint64_t(auth::session_active_word(v)) << 32); w[1] = v.id; w[2] = v.granted_at;
    for (uint32_t k = 0; k < 4; ++k) w[3 + k] = auth::read64(v.key + 8 * k);
    w[7] = v.nonce.top; w[8] = v.nonce.used;
    auth::FalconKeyRead read;
    if (auth::session_falcon(v) && auth::falcon_key_read(v, uint32_t(i), read)) {   // its key words (named above)
      const uint8_t* key = read.key;
      for (uint32_t k = 0; k < FALCON_KEY_WORDS; ++k) {
        uint64_t word = 0;
        for (uint32_t b = 0; b < 8 && 8 * k + b < crypto::falcon::PUBLIC_BYTES; ++b) word |= uint64_t(key[8 * k + b]) << (8 * b);
        w[9 + k] = word;
      }
      w += FALCON_KEY_WORDS;
    }
  }
}
extern "C" __global__ void tc_live_sink_authority(uint64_t* out, uint64_t capacity) {
  if (blockIdx.x || threadIdx.x) return;
  authority_readback(live_committed(validator), out, capacity);
}
