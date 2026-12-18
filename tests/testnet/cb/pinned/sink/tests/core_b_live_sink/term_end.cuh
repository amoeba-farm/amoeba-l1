// Part of core_b_live_sink.cu, included only from there, in order
// (at file scope, under TC_TRAFFIC_ROOTS && TC_SERVICE_OPENING).
// Holds: namespace term_end: the term-end statement, the opening digest and the next validator set.

namespace term_end {
constexpr uint32_t MESSAGE_BYTES = 232, FIELDS_BYTES = 192;
constexpr uint64_t SET_BYTES = uint64_t(N) * (crypto::falcon::PUBLIC_BYTES + 8);  // a committee: N x (key, weight u64)
// The next committee as a host hands it to tc_live_sink_end_fields: its rows, then u64 1 and the N identity keys when it
// has them (u64 0 and zeros otherwise; docs/keys-and-identity.md).
constexpr uint64_t IDENTITIES_BYTES = uint64_t(N) * IDENTITY_KEY_BYTES;
constexpr uint64_t NEXT_BYTES = SET_BYTES + 8 + IDENTITIES_BYTES;
// The opening proof's SLH trailer, after the hot-key signatures: "SLHSIGS1", the ending committee's N identity keys, a
// count u32 and that many [signer u32, SLH-DSA-SHA2-128s signature] in increasing signer order, each over the same
// term-end message under the context "amoeba-l1 validator" (pure SLH-DSA).
constexpr uint64_t SLH_ENTRY_BYTES = 4 + crypto::slh_dsa::SIGNATURE_BYTES;
constexpr uint64_t SLH_TRAILER_HEAD = 8 + IDENTITIES_BYTES + 4;
TC_CONST uint8_t IDENTITY_CONTEXT[19] = {'a','m','o','e','b','a','-','l','1',' ','v','a','l','i','d','a','t','o','r'};
// term, prev genesis, prev configuration, prev committee, anchor position and node, the three hashes
constexpr uint64_t PROOF_HEAD = 8 + 32 + 32 + SET_BYTES + 8 + 32 + 32 + 32 + 32;
__device__ Committee<N> previous;     // the previous term's committee: its keys and weights (the proof's), its grants
TC_FN void pad_domain(uint8_t out[32], const char* text) {
  uint32_t i = 0;
  for (; i < 32 && text[i]; ++i) out[i] = uint8_t(text[i]);
  for (; i < 32; ++i) out[i] = 0;
}
// H("amoeba/tensor/root-keys/v1", ROOTS as u64, sha256(key) of every slot in order): `leaves` from
// tc_live_sink_root_leaves.
TC_FN void roots_digest(const uint8_t* leaves, uint8_t out[32]) {
  uint8_t domain[32]; pad_domain(domain, "amoeba/tensor/root-keys/v1");
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u64(h, runtime::ROOTS);
  sha_update(&h, leaves, uint32_t(32ull * runtime::ROOTS));
  sha_final(&h, out);
}
// service/genesis.py opening_hash of the opening this state is (or would be, at a term's end): the roots, the
// resting orders in position order, the chain id field, the executed position, every root's row, each order, the
// faucet flag, every root's cursor, the sessions in slot order, then a Closed or Final market's settlement record;
// with capped ranges (TC_RANGES), after the record, the range block as genesis.py opening_hash ends an opening with
// `capped`: ranges/v1, five u64 header words, eight packed claim words per root, then u64 pads in book order.
// `pairs`: 2 x ORDERS words of scratch. False when the book's structure is not one a state holds.
// `deprecated`: the market's deprecated schemes in the opening this is (the state's own at an opening check; at a term's
// end, the state's with the deprecation its validator was asked to add: tc_live_sink_end_fields), hashed last, only when
// not zero, so every opening without one hashes as before and a next genesis must carry exactly the set signed
// (docs/keys-and-identity.md).
template<typename St, typename Gen>
TC_FN bool opening_digest(const St& s, const Gen& g, const uint8_t chain[32], uint64_t* pairs, uint8_t out[32],
                          uint32_t deprecated
#if TC_CAN_ACTIVATE_TRANSFER
                          ,const activation::Input* activate=nullptr
#endif
#if TC_RELIST
                          ,const relist::Record* next_contract=nullptr
#endif
                          ) {
#if TC_UNIFIED
  // The unified engine (contract 14.5): its engine part (rows, directory, the live sections), then the authority with
  // every block present; no roll at a term's end (rolls are in-term ROLL imports).
  Sha256 h; sha_init(&h);
  if (!uni_term::opening_engine(h, s.market, runtime::ROOTS, chain)) return false;
  for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
    hash_u64(h, s.roots[a].next); hash_u64(h, s.roots[a].exhausted); hash_u64(h, s.roots[a].revoked);
  }
  hash_u64(h, s.session_count);
  for (uint32_t i = 0; i < s.session_count; ++i) {
    const auto& v = s.sessions[i];
    hash_u64(h, uint64_t(v.account) | (uint64_t(auth::session_active_word(v)) << 32)); hash_u64(h, v.id);
    hash_u64(h, v.granted_at); sha_update(&h, v.key, 32); hash_u64(h, v.nonce.top); hash_u64(h, v.nonce.used);
  }
  uint64_t bridge_count = 0;
  for (uint32_t a = 0; a < runtime::ROOTS; ++a)
    if (auth::any_byte(carried_bridge_recipients[a], 32) || auth::cursor_changed(s.roots[a])) ++bridge_count;
  hash_u64(h, bridge_count);
  for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
    if (!auth::any_byte(carried_bridge_recipients[a], 32) && !auth::cursor_changed(s.roots[a])) continue;
    uint8_t who[32];
    if (!bridge_recipient_of(s, g, chain, a, who)) return false;
    hash_u64(h, a); sha_update(&h, who, 32);
  }
  hash_u32(h, deprecated);
#if TC_UNIFIED_WORM_VM
  // The engine's worm bank (stage 2b, docs/worm.md 6.8): once opened, the next term carries
  // it (its v2 section after the sessions, as a futures market's), so the opening binds it last, in the futures form:
  // pad32("amoeba/tensor/worm-vm-open/v2") || the carried manifest head with this opening's chain field || units u64 ||
  // 0 u64 (no oracle position: the mark is the section's) || 10,000 u32 (full margin). Never opened: nothing.
  auth::worm_uni_opening(h, s.market, chain);   // worm/worm_vm_unified.cuh
#endif
  (void)pairs;
  sha_final(&h, out);
  return true;
#else
  const auto& m = s.market;
#if TC_SPOT
  // The spot market (spot_state.py opening_digest; core_b_spot.cuh): its own domain, the grid the term's end rolls to,
  // the six-word rows, the orders that grid places (on their new ticks) and the faucet byte; at an opening the roll
  // input is zero, so the grid is the opening's own. The authority after it, as below.
  Sha256 h; sha_init(&h);
  if (!spot_term::opening_market(h, m, runtime::ROOTS, chain, g.test_faucet != 0, pairs)) return false;
#else
  uint32_t live = 0;
  for (uint32_t side = 0; side < 2; ++side) for (uint32_t tick = 0; tick < TICKS; ++tick)
    for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next) {
      if (at >= ORDERS || live >= ORDERS) return false;
      // Insertion by position (opening_of keeps the resting orders in position order).
      const uint64_t position = m.orders[at].position, key = (uint64_t(side * 1024 + tick) << 32) | at;
      uint32_t i = live++;
      while (i && pairs[2 * (i - 1)] > position) { pairs[2 * i] = pairs[2 * (i - 1)]; pairs[2 * i + 1] = pairs[2 * i - 1]; --i; }
      pairs[2 * i] = position; pairs[2 * i + 1] = key;
    }
  if (live != m.live) return false;
  uint8_t domain[32]; pad_domain(domain, "amoeba/dev-service/opening/v2");
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u64(h, runtime::ROOTS); hash_u64(h, live); sha_update(&h, chain, 32); hash_u64(h, m.executed);
  for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
    const auto& r = m.accounts[a];
    hash_u64(h, uint64_t(r.net_lots)); hash_u64(h, uint64_t(r.collateral)); hash_u64(h, r.sent); hash_u64(h, r.received);
  }
  for (uint32_t i = 0; i < live; ++i) {
    const auto& o = m.orders[uint32_t(pairs[2 * i + 1])];
    hash_u64(h, pairs[2 * i + 1] >> 32); hash_u64(h, pairs[2 * i]); hash_u64(h, o.account); hash_u64(h, o.remaining);
  }
  const uint8_t faucet = g.test_faucet ? 1 : 0;
  sha_update(&h, &faucet, 1);
#if TC_CREDIT
  // The credit line's four words after the faucet flag, u64 each (credit_words' order; the opening's economics').
  hash_u64(h, m.credit_owner); hash_u64(h, m.credit_limit); hash_u64(h, m.short_d); hash_u64(h, m.short_r);
#endif
#if TC_ORACLE_CASH
  hash_u64(h, m.oracle_in); hash_u64(h, m.oracle_out);  // the oracle's two totals after the credit line
#endif
#endif
#if TC_MARKET_TRANSFER
  if (!xfer::valid_hash(m)) return false;
  if (activate) {
    // A registry upgrade (tc_live_sink_upgrade_transfer): this section with the approved successor registry.
    if (!activation::upgrade(h,s,chain,*activate)) return false;
  } else {
    const auto* x=xfer::section(m); sha_update(&h,x,xfer::size(x));
  }
#elif TC_CAN_ACTIVATE_TRANSFER
  if (activate && !activation::append(h,s,chain,*activate)) return false;
#endif
  for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
    hash_u64(h, s.roots[a].next); hash_u64(h, s.roots[a].exhausted); hash_u64(h, s.roots[a].revoked);
  }
  hash_u64(h, s.session_count);
  for (uint32_t i = 0; i < s.session_count; ++i) {
    const auto& v = s.sessions[i];
    // The scheme mark in bits 40..47 (0 for Ed25519: as before). A Falcon session's key words are not hashed: the
    // opening binds its key hash, and open_carried checks the words against it.
    hash_u64(h, uint64_t(v.account) | (uint64_t(auth::session_active_word(v)) << 32)); hash_u64(h, v.id); hash_u64(h, v.granted_at);
    sha_update(&h, v.key, 32); hash_u64(h, v.nonce.top); hash_u64(h, v.nonce.used);
  }
#if TC_SETTLEMENT
  // A Closed or Final market's settlement record (open_carried's words after the sessions; settle_words' order). An
  // Open market's opening hashes as it did before the record was carried.
  const auto& r = s.settle.record;
#if TC_RELIST
  if (!next_contract)
#endif
  if (r.phase != settle::PHASE_OPEN) {
    hash_u64(h, r.phase); hash_u64(h, r.source); hash_u64(h, r.n); hash_u64(h, r.value); hash_u64(h, r.k);
    hash_u64(h, r.s);
  }
#endif
  // Immutable bridge recipients for accounts that ran ROOT_CHANGE (carried from an earlier term or changed this term).
  // Absent when none exist, so every opening without a ROOT_CHANGE hashes identically to before.
  uint64_t bridge_count = 0;
  for (uint32_t a = 0; a < runtime::ROOTS; ++a)
    if (auth::any_byte(carried_bridge_recipients[a], 32) || auth::cursor_changed(s.roots[a])) ++bridge_count;
  if (bridge_count) {
    // pad_domain keeps the name's first 32 bytes ('amoeba/dev-service/bridge-recipi'): service_state.py
    // BRIDGE_RECIPIENTS_DOMAIN hashes the same 32.
    uint8_t br_domain[32]; pad_domain(br_domain, "amoeba/dev-service/bridge-recipients/v1");
    sha_update(&h, br_domain, 32); hash_u64(h, bridge_count);
    for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
      if (!auth::any_byte(carried_bridge_recipients[a], 32) && !auth::cursor_changed(s.roots[a])) continue;
      uint8_t who[32];
      if (!bridge_recipient_of(s, g, chain, a, who)) return false;
      hash_u64(h, a); sha_update(&h, who, 32);
    }
  }
  if (deprecated) {
    uint8_t dep_domain[32]; pad_domain(dep_domain, "amoeba/tensor/deprecated/v1");
    sha_update(&h, dep_domain, 32); hash_u32(h, deprecated);
  }
#if TC_WORM_VM
  // Worm VM v2 (Slice 3, recovery): a market whose bank is opened carries it into the next term (its v2 section, after
  // the sessions in open_carried's words), so its opening binds it, last: pad32("amoeba/tensor/worm-vm-open/v2") ||
  // the carried manifest head (coreb carried_head: no staged part, no open tick group) with this opening's chain field
  // in the bank's own place (`chain`: zeros for a chain's first term, as the field above, so a new chain's genesis
  // never hashes itself) || max_tick_compute_units u64 || the mark's oracle position u64 || initial_margin_bps u32.
  // A bank never opened (the switch compiled in, no opening): nothing, the digest as with the switch off.
  if (s.worm_vm_open) {
    uint8_t vm_domain[32], head[32];
    pad_domain(vm_domain, "amoeba/tensor/worm-vm-open/v2");
    tc_worm::coreb::carried_head(s.worm_vm, chain, head);
    sha_update(&h, vm_domain, 32); sha_update(&h, head, 32);
    hash_u64(h, s.worm_vm_units); hash_u64(h, s.worm_vm_mark_n); hash_u32(h, s.worm_vm_margin_bps);
  }
#endif
#if TC_RELIST
  if (next_contract || s.settle.relist_week) {
    const auto contract = next_contract ? *next_contract : relist::current(s);
    uint8_t tag[32]; pad_domain(tag, "amoeba/tensor/relist-contract/v1");
    sha_update(&h, tag, 32);
    hash_u64(h, contract.week_number); hash_u64(h, contract.expiry_ts);
    hash_u64(h, contract.lo_value); hash_u64(h, contract.value_per_tick); hash_u64(h, contract.k);
  }
#endif
#if TC_RANGES
  // Re-encode the carried range block in the canonical opening order.
  pad_domain(domain, "amoeba/dev-service/ranges/v1");
  sha_update(&h, domain, 32);
  hash_u64(h, pool_word(m.rterms)); hash_u64(h, m.rterms.sigma); hash_u64(h, m.rterms.spread_bps);
  hash_u64(h, uint64_t(m.pool_pay_at_0)); hash_u64(h, rg_pool_max_e(&m));
  sha_update(&h, reinterpret_cast<const uint8_t*>(m.claims), runtime::ROOTS * sizeof(m.claims[0]));
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS; ++p)
      for (uint32_t i = m.levels[side][p].head; i != NIL; i = m.orders[i].next) hash_u64(h, m.order_range[i]);
#endif
  sha_final(&h, out);
  return true;
#endif  // TC_UNIFIED
}
#if TC_SPOT_TERMINAL
// The adoption digest A of this spot state (the unified contract 16.4): U, 14.5's opening
// digest of the unified opening that adopts it (core_b_spot_adopt.cuh's engine part, then the authority as the unified
// branch above hashes it with no session carried: every cursor, C = 0, the bridge recipients by today's rule, the
// deprecated set), wrapped with the record (core_b_adoption.cuh): this chain `chain`, its terminal term's genesis, the
// end position and `spot_hash` (the spot-form next opening this term end would otherwise sign), the identity slot map.
template<typename St, typename Gen>
TC_FN bool adoption_digest(const St& s, const Gen& g, const uint8_t chain[32], const uint8_t genesis[32],
                           uint64_t position, const uint8_t spot_hash[32], uint32_t deprecated, uint8_t out[32]) {
  Sha256 h; sha_init(&h);
  if (!tc::spot_adopt::opening_engine(h, s.market, runtime::ROOTS, chain, g.test_faucet != 0, s.market.market))
    return false;
  for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
    hash_u64(h, s.roots[a].next); hash_u64(h, s.roots[a].exhausted); hash_u64(h, s.roots[a].revoked);
  }
  hash_u64(h, 0);   // sessions: not carried (16.3)
  uint64_t bridge_count = 0;
  for (uint32_t a = 0; a < runtime::ROOTS; ++a)
    if (auth::any_byte(carried_bridge_recipients[a], 32) || auth::cursor_changed(s.roots[a])) ++bridge_count;
  hash_u64(h, bridge_count);
  for (uint32_t a = 0; a < runtime::ROOTS; ++a) {
    if (!auth::any_byte(carried_bridge_recipients[a], 32) && !auth::cursor_changed(s.roots[a])) continue;
    uint8_t who[32];
    if (!bridge_recipient_of(s, g, chain, a, who)) return false;
    hash_u64(h, a); sha_update(&h, who, 32);
  }
  hash_u32(h, deprecated);
  uint8_t u[32];
  sha_final(&h, u);
  tc::adoption::Record r{};
  r.count = 1; r.market = s.market.market; r.kind = tc::adoption::KIND_SPOT; r.roots = runtime::ROOTS;
  for (uint32_t i = 0; i < 32; ++i) { r.chain[i] = chain[i]; r.genesis[i] = genesis[i]; r.export_hash[i] = spot_hash[i]; }
  r.position = position; r.section = s.market.market; r.map = tc::adoption::MAP_IDENTITY;
  uint8_t record[tc::adoption::RECORD_BYTES];
  tc::adoption::write_record(record, r);
  tc::adoption::wrap(u, record, out);
  return true;
}
#endif
// sha256("amoeba/tensor/next-validators/v1", N u32, each validator's 897-byte Falcon key and weight u64[, the 32-byte
// domain "amoeba/tensor/validator-slh/v1" and the N identity keys when the committee has them]): the digest
// next-validators.json names (validator_keys.set_digest); `section` the committee as a host hands it (NEXT_BYTES: the
// rows, the identity flag and keys), null: this genesis's committee. A committee without identity keys hashes as
// before (docs/keys-and-identity.md).
TC_FN void validator_set(const uint8_t* section, uint8_t out[32]) {
  uint8_t domain[32]; pad_domain(domain, "amoeba/tensor/next-validators/v1");
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, N);
  if (section) sha_update(&h, section, uint32_t(SET_BYTES));
  else for (uint32_t i = 0; i < N; ++i) { sha_update(&h, committee.keys[i], crypto::falcon::PUBLIC_BYTES); hash_u64(h, committee.weights[i]); }
  const bool identities = section ? auth::read64(section + SET_BYTES) != 0 : committee.identity_keys != 0;
  if (identities) {
    uint8_t identity_domain[32]; pad_domain(identity_domain, "amoeba/tensor/validator-slh/v1");
    sha_update(&h, identity_domain, 32);
    if (section) sha_update(&h, section + SET_BYTES + 8, uint32_t(IDENTITIES_BYTES));
    else for (uint32_t i = 0; i < N; ++i) sha_update(&h, committee.slh_identity[i], IDENTITY_KEY_BYTES);
  }
  sha_final(&h, out);
}
// genesis.py network: H("amoeba/dev-service/term/v2", market u32, term u64, previous genesis, anchor position
// u64, anchor node, opening hash[, a chain's first term's chain nonce (32 bytes)]).
TC_FN void network_of(uint32_t market, uint64_t term, const uint8_t previous[32], uint64_t position,
                      const uint8_t node[32], const uint8_t opening[32], uint8_t out[32],
                      const uint8_t* nonce = nullptr) {
  uint8_t domain[32]; pad_domain(domain, "amoeba/dev-service/term/v2");
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, market); hash_u64(h, term);
  sha_update(&h, previous, 32); hash_u64(h, position); sha_update(&h, node, 32); sha_update(&h, opening, 32);
  if (nonce) sha_update(&h, nonce, 32);
  sha_final(&h, out);
}
TC_FN void message(uint8_t m[MESSAGE_BYTES], const uint8_t chain[32], const uint8_t genesis[32], uint64_t position,
                   const uint8_t node[32], const uint8_t opening[32], const uint8_t roots[32], const uint8_t next[32]) {
  pad_domain(m, "amoeba/tensor/term-end/v1");
  copy32(m + 32, chain); copy32(m + 64, genesis); auth::write64(m + 96, position);
  copy32(m + 104, node); copy32(m + 136, opening); copy32(m + 168, roots); copy32(m + 200, next);
}
} // namespace term_end
