// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// The state root and receipt root of the candidate (exec_state_root), the deferred grants' finish,
// and authentication alongside the root (TC_CB_EXEC_OVERLAP_AUTH_ROOT: exec_try_auth_root).

template<bool DeferredGrant = false, typename A, typename W, typename Sc>
__device__ __noinline__ void exec_state_root(A& a, W* w, Sc* s, parallel::GridGroup g, uint64_t& mark,
                                           bool verify_trades, uint32_t prepared_slots = 0) {
  const uint32_t R0 = g.rank();
  auto& c = live_candidate(a, w);
  auto& x = tc_cb_exec;
  const bool prepared = prepared_slots != 0;
#if TC_BOOK_ROOT_GRID
  if (!R0) invalidate_checked_book();
#if TC_CB_GRID_PRICE_PACK || TC_CB_GRID_C2_PRICE
  parallel::book::check<parallel::GridGroup, true>(&c.market, &parallel::tc_root_book_work,
                                                   &merkle::tc_book_checked_ok, g);
#else
  parallel::book::check(&c.market, &parallel::tc_root_book_work, &merkle::tc_book_checked_ok, g);
#endif
  if (!R0) {
#if TC_CB_CHECKED_BOOK_CACHE
    s->root_book_checked_ok = merkle::tc_book_checked_ok;
#endif
    merkle::tc_book_checked = &c.market;
#if TC_CB_TERM_ACK_LOOKAHEAD
    if (!verify_trades || s->precheck_all)
      ack_lookahead::observe(x.in.events.start + x.in.count);
#endif
  }
  g.sync(); CBX_T(S_BOOK);
#endif
#if TC_CB_GRID_PRICE_PACK
  if (merkle::tc_book_checked_ok) exec_pack_price_levels(c.market, parallel::tc_root_book_work, s->packed_level, g);
#endif
  bool forest_rebuilt = false;
  // A short seal can run on the commitment lane while the remaining lanes
  // verify signatures. Large seals still share their preparation on the grid.
  const bool overlap_seal = exec_short_seal<decltype(s->authority)>(prepared_slots, c.session_count, g.size());
#if TC_CB_DISJOINT_ROOT_FORESTS
  bool forest_finished = false;
#endif
#if TC_CB_GRID_C2_PRICE
  const bool grid_c2 = merkle::tc_book_checked_ok && blockDim.x >= 32 && merkle::chunk_grid::enabled();
  if (grid_c2) {
#if TC_CB_DISJOINT_ROOT_FORESTS
    forest_finished = !overlap_seal && gridDim.x >= 3 && blockDim.x >= 64;
    if (forest_finished) forest_rebuilt = !merkle::kept_follows(c.kept, c.market);
    merkle::chunk_grid::build(c.market, c.kept, parallel::tc_root_book_work, s->chunk_work, g,
                              forest_finished ? &c.kept : nullptr);
#else
    merkle::chunk_grid::build(c.market, c.kept, parallel::tc_root_book_work, s->chunk_work, g);
#endif
  }
#endif
#if TC_UNIFIED
  void* packed = nullptr;   // (the unified engine's root: auth::commitment_kept from its kept trees)
#else
  merkle::PackedLevelMessage* packed = nullptr;
#endif
#if TC_CB_GRID_C2_PRICE
  if (grid_c2) packed = &s->chunk_work.packed;
#elif TC_CB_GRID_PRICE_PACK
  if (merkle::tc_book_checked_ok) packed = &s->packed_level;
#endif
  const uint8_t (*account_leaves)[32] = nullptr;
#if TC_BOOK_ROOT_GRID && !TC_MAKER_SLOTS
  if (!overlap_seal && merkle::tc_book_checked_ok
#if TC_CB_DISJOINT_ROOT_FORESTS
      && !forest_finished
#endif
  ) {
    forest_rebuilt = !merkle::kept_follows(c.kept, c.market);
    merkle::refresh_market_forest(c.market, c.kept, packed, s->root_changed, g);
  }
#elif !TC_UNIFIED
  if (!overlap_seal) {
    for (uint32_t leaf = g.task_rank(); leaf < merkle::ACCOUNT_GROUPS; leaf += g.size())
      merkle::accounts_leaf(c.market, leaf, s->account_leaves[leaf]);
    g.sync();
    account_leaves = s->account_leaves;
  }
#endif
#if TC_CB_PACKED_PRICE_LEAF && TC_SHA_WORDS && !TC_CHUNKED_LEVELS && !TC_CB_GRID_PRICE_PACK
  packed = &s->packed_level;
#endif
  const uint32_t* grant_order = nullptr;
#if TC_AUTH_MERKLE_AUTHORITY
  if (!overlap_seal && !s->authority.sealed) {
    auth::refresh_auth_forest(live_committed(a), c, s->authority.digest, g, s->authority.dirty_exact);
    if (!R0) s->authority.sealed = 1;
    g.sync();
  }
#else
  if (!overlap_seal && !s->authority.sealed) {
    grant_order = order_grants(c, s->grant_order, g);
    prepare_authority_digest(c, grant_order, s->authority, a.exec_authority_prefix, c.market.executed, g);
  }
#endif
#if TC_UNIFIED
  // The unified engine's root by the whole grid (auth::unified_root_grid: the book checks, every marked leaf and its
  // ancestors, the sections and the directory: stage "book" in the diagnostics), then rank zero's seal with the
  // authority, as commitment_kept's, while the other warps verify.
  (void)packed; (void)account_leaves;
  uint8_t unified_engine[32];
  bool unified_ok;
  {
    uint32_t rebuilt = 0;
    unified_ok = auth::unified_root_grid(c, unified_engine, &rebuilt, s->root_work, g);
    if (!R0) CBX_N(6, forest_rebuilt || rebuilt);
  }
  CBX_T(S_BOOK);
  if (!R0) {
    if (!auth::unified_root_seal(c, actor_genesis(a), unified_engine, unified_ok, s->root_work, x.out.result.state_root,
                                 grant_order, nullptr, s->authority.sealed ? s->authority.digest : nullptr)) x.stop = 1;
#else
  if (!R0) {
    auto& r = x.out.result; uint32_t rebuilt = 0;
    if (!auth::commitment_kept(c, actor_genesis(a), r.state_root, &rebuilt, packed, grant_order, nullptr,
                               account_leaves, s->authority.sealed ? s->authority.digest : nullptr)) x.stop = 1;
    CBX_N(6, forest_rebuilt || rebuilt);
#endif
#if TC_CB_FOREGROUND_PROJECTION
    ack_lookahead::foreground_done(ack_lookahead::ROOT);
#endif
#if TC_BOOK_ROOT_GRID
    merkle::tc_book_checked = nullptr;
#endif
  }
#if TC_CB_EXEC_OVERLAP_AUTH_ROOT
  // Rank zero owns commitment_kept. Other warps verify independent requests
  // against the unmodified opening sessions and the exact signed bytes.
  const bool grouping=verify_trades && dense::mode && x.in.count<=dense::N;
#if TC_CB_TERM_ACK_LOOKAHEAD
  // The first warp seals this range's state root. Other warps can verify the
  // received successor using the same immutable authority as this range.
  const bool project_next = ack_lookahead::next && !ack_lookahead::projected &&
      (!verify_trades || s->precheck_all) && g.size() > 32;
#endif
    uint32_t first = 0;
#if TC_CB_EXEC_OVERLAP_AUTH_MATCH
    first = s->auth_checked_prefix;
#endif
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
  const uint64_t opened = x.parent_executed;
  const uint64_t closed = c.market.executed;
  const bool prefill = verify_trades && receipt_rolling_prefill(x, g, first) &&
                       closed >= opened && closed - opened <= x.in.count;
  const uint32_t rolling_short_lanes = verify_trades && closed >= opened && closed - opened <= x.in.count ?
      rolling_short_lane_count(x, g, first, prepared) : 0;
#endif
  if (verify_trades && R0 >= 32) {
    const auto& opening = live_committed(a);
    auto verify = [&](uint32_t i) {
      if (grouping) dense::active[i] = 0;
      const auto& fact = w->facts[i];
      if (fact.profile != 2) return;
#if TC_CB_ADAPTIVE_OPENING_VERIFY
      if (fact.verified_opening_trade && fact.session < opening.session_count &&
          parallel::wadmit::fact_matches(fact, false, opening.sessions[fact.session].key, x.in.events[i])) return;
#endif
      if (!exec_verify_session_fact(opening, fact, w->scratch[i], x.identity, x.in.events.start + i,
                                    grouping ? i : dense::N))
        atomicOr(&s->auth_fallback, 1u);
      const unsigned lanes = __activemask();
      const unsigned mask = __ballot_sync(lanes, grouping && dense::active[i]);
      if (!(R0 % 32)) {
        atomicAdd(&dense::counts[0], static_cast<unsigned long long>(__popc(mask)));
        atomicAdd(&dense::counts[1], static_cast<unsigned long long>(__popc(lanes) - __popc(mask)));
      }
    };
    for (uint32_t i = first + R0 - 32; i < x.in.count; i += g.size() - 32) {
#if TC_CB_DEFER_GRANT_PROOF
      const auto& fact = w->facts[i];
      if (DeferredGrant && fact.profile == 2 && fact.session >= opening.session_count) continue;
#endif
      verify(i);
    }
#if TC_CB_DEFER_GRANT_PROOF
    if constexpr (DeferredGrant) {
      for (uint32_t j = R0 - 32; j < s->deferred_trade_count; j += g.size() - 32) {
        const uint32_t i = s->deferred_trade[j];
        if (!(i & Sc::DEFERRED_CHECKED)) verify(i);
      }
    }
#endif
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
    // The short waves have already processed every assigned signature. The
    // receipt leaves are private to the provisional walk and already sealed.
    if (prefill && R0 - 32 >= PREFILL_SHORT_BEGIN) {
      const uint32_t applied = uint32_t(closed - opened);
      for (uint32_t i = R0 - 32 - PREFILL_SHORT_BEGIN; i < (applied >> 1);
           i += PREFILL_AUTH_LANES - PREFILL_SHORT_BEGIN)
        receipt_rolling_parent(s->leaves, s->nodes, applied, 1, i);
    }
    // These warps have no final signature wave. The provisional outcome is
    // immutable here. The tree stage uses these leaves only after sealing.
    if (rolling_short_lanes && R0 >= g.size() - rolling_short_lanes) {
      const uint64_t begin = x.in.node.position - x.in.count;
      const uint32_t prefix = rolling_short_prefix(x.in.count, rolling_short_lanes);
      for (uint32_t i = R0 - (g.size() - rolling_short_lanes); i < prefix; i += rolling_short_lanes)
        receipt_rolling_make_leaf(x, w, s, begin, i, true);
    }
#endif
  }
#if TC_CB_TERM_ACK_LOOKAHEAD
  if (project_next && R0 >= 32)
    ack_lookahead::project(live_committed(a), s->session_index, w->scratch, R0 - 32, g.size() - 32, ack_lookahead::ROOT);
#endif
  if(grouping){
    g.sync();
    // The matching lanes can also leave projective points. Join their exact
    // encoding checks with those produced after the matching stage.
    parallel::VerificationFact* verdicts = nullptr;
#if TC_CB_SPARSE_RETRY_FACTS
    if (retry_facts::enabled && !prepared) verdicts = w->facts;
#endif
    auto* failure = &s->auth_fallback;
#if TC_CB_REFUSAL_EQUIVALENCE
    // These two dispatches keep every opening session identity and key
    // immutable. The deferred dispatch has already proved append-only grants.
    if (verdicts && (DeferredGrant || !s->auth_has_controls)) failure = &s->normalized_failure;
#endif
#if TC_CB_SPARSE_NORMALIZATION
    if (!dense::finish_residual(R0, g.size(), x.in.count, failure, verdicts))
#endif
      dense::finish(R0,g.size(),0,x.in.count,failure,verdicts,prepared);
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
    if (prefill) {
      // Use the normalizers' ordering to give their idle warps the rolling
      // leaves. Both jobs end at the existing grid barrier.
      const uint32_t leaf_lane = prepared ? dense::product_wave_rank(R0) : R0;
      if (leaf_lane >= PREFILL_NORMALIZERS) {
        const uint64_t begin = x.in.node.position - x.in.count;
        for (uint32_t i = leaf_lane - PREFILL_NORMALIZERS; i < PREFILL_ROLLING_ROWS;
             i += PREFILL_GRID * PREFILL_BLOCK - PREFILL_NORMALIZERS)
          receipt_rolling_make_leaf(x, w, s, begin, i, true);
      }
    }
#endif
    if(!R0)atomicAdd(&dense::counts[2],1ULL);
  }
#endif
  g.sync();
#if TC_CB_TERM_ACK_LOOKAHEAD
  if (!R0 && project_next) ack_lookahead::projected = ack_lookahead::ROOT;
#endif
#if TC_CB_REFUSAL_EQUIVALENCE
  if (verify_trades && s->normalized_failure)
    correct_nonce_refusals(a, w, s, g);
#endif
  CBX_T(S_ROOT);
}

#if TC_CB_DEFER_GRANT_PROOF
template<class A, class W, class Sc>
__device__ __noinline__ bool finish_deferred_grants(
    A& actor, const auth::Request* requests, W* work, Sc* scratch,
    parallel::GridGroup grid) {
  auto& index = scratch->grant_index;
  const uint32_t grants = index.table_count, rank = grid.rank(), lanes = grid.size();
  auto& candidate = live_candidate(actor, work);
  const uint32_t opening = live_committed(actor).session_count;
  if (!grants || grants > index.PREPARED || candidate.session_count != opening + grants) return false;

  // The matching stage may have used another exact execution lane. Claim
  // only remaining proofs, then join all writers before reading any table.
  for (uint32_t j = rank / 32; j < 2 * grants; j += lanes / 32)
    exec_deferred_grant_proof(work, index, j);
  grid.sync();

  for (uint32_t j = rank; j < grants; j += lanes) {
    const uint32_t event = work->admit.sorted_grants[j];
    const auth::SessionTable* table = nullptr;
    using Index = decltype(scratch->grant_index);
    for (uint32_t i = 0; i < grants; ++i) {
      if (index.grant_event[i] == event) {
        if (typename Index::TableSignal(index.deferred_falcon[i]).load(cuda::memory_order_acquire) == Index::PROVED)
          table = index.deferred_table(requests, i, event);
        break;
      }
    }
    const auto& session = candidate.sessions[opening + j];
    if (!table || !crypto::ed25519::fast::matches(session.key, 32, *table))
      atomicOr(&scratch->auth_fallback, 1u);
    scratch->deferred_tables[j] = table;
  }
  grid.sync();
  if (scratch->auth_fallback) return false;

#if TC_CB_LAZY_KEY_TABLES
  for (uint32_t j = rank; j < grants; j += lanes) {
    const auto& session = candidate.sessions[opening + j];
    crypto::ed25519::ref10::ge_p3 pt;
    if (crypto::ed25519::public_key_point(session.key, pt, work->scratch[work->admit.sorted_grants[j]].ed))
      auth::lazy_install_point(opening + j, session.key, pt);
  }
  for (uint32_t j = rank; j < scratch->deferred_trade_count; j += lanes) {
    const uint32_t i = scratch->deferred_trade[j] & ~Sc::DEFERRED_CHECKED;
    auto& fact = work->facts[i];
    const uint32_t slot = work->admit.key[i];
    if (slot < opening || slot >= candidate.session_count ||
        !auth::equal(fact.key, candidate.sessions[slot].key, 32)) {
      atomicOr(&work->admit.deferred_failed, 1u);
      continue;
    }
    fact.grant_table = auth::lazy_table_if_hot(slot, candidate.sessions[slot].key);
  }
#else
  constexpr uint32_t words = sizeof(auth::SessionTable) / sizeof(uint32_t);
  static_assert(sizeof(auth::SessionTable) % sizeof(uint32_t) == 0);
  for (uint32_t i = rank; i < grants * words; i += lanes) {
    const uint32_t j = i / words;
    const auto* src = reinterpret_cast<const uint32_t*>(scratch->deferred_tables[j]);
    auto* dst = reinterpret_cast<uint32_t*>(&candidate.sessions[opening + j].table);
    dst[i % words] = src[i % words];
  }
  for (uint32_t j = rank; j < scratch->deferred_trade_count; j += lanes) {
    const uint32_t i = scratch->deferred_trade[j] & ~Sc::DEFERRED_CHECKED;
    auto& fact = work->facts[i];
    const uint32_t slot = work->admit.key[i];
    if (slot < opening || slot >= candidate.session_count ||
        !auth::equal(fact.key, candidate.sessions[slot].key, 32)) {
      // Keep the earlier table-stage predicate frozen for slower peers.
      // Admission published zero for this word before matching began.
      atomicOr(&work->admit.deferred_failed, 1u);
      continue;
    }
    fact.grant_table = &candidate.sessions[slot].table;
  }
#endif
  grid.sync();
  return !work->admit.deferred_failed;
}
#endif

#if TC_CB_EXEC_OVERLAP_AUTH_ROOT
// Only trades and bank-local session controls. Verify controls before
// applying them. The candidate and its receipts stay private until all
// session facts have also been checked.
template<bool DeferredGrant = false, bool Frozen = false, typename A, typename W, typename Sc>
__device__ __noinline__ bool exec_try_auth_root(A& a, const auth::Request* events, W* w, Sc* s,
                                               parallel::GridGroup g, uint64_t& mark, bool private_preview) {
  auto& x = tc_cb_exec;
  const auto& D = live_committed(a);
  (void)private_preview;
#if TC_CB_VERIFY_FIRST_ON_REPLAY
  const uint64_t before = !g.rank() && verify_first_on_replay == 2 ? exec_now() : 0;
#endif
#if TC_CB_EXEC_AHEAD_AUTH
  // This range can admit with real facts up front, including exact negative
  // answers. A missing key or stale hint is verified by the normal walk.
  if (ahead_auth::leased != ahead_auth::SLOTS) return false;
#endif
  // A market with a deprecated scheme (auth.cuh scheme_deprecated): the normal walk, which takes its refusals in
  // apply_with's order (docs/keys-and-identity.md).
  if (D.deprecated) return false;
#if TC_CB_TEST_AUTH_ROOT
  if (tc_auth_root_test_mode == 1) return false;
#endif
#if !TC_CB_EXEC_OVERLAP_AUTH_MATCH
  if (exec_speculative(x)) return false;
#endif
  if (!x.in.count || g.size() <= 32) return false;
  if (!g.rank()) {
    s->auth_fallback = 0;
#if TC_CB_SPARSE_NORMALIZATION
    dense::residual_groups = 0;
#endif
#if TC_CB_REFUSAL_EQUIVALENCE
    s->normalized_failure = s->corrected_refusals = 0;
#endif
    s->falcon_queue.clear();
    s->auth_has_controls = 0;
#if TC_CB_DEFER_GRANT_PROOF
    if constexpr (DeferredGrant) s->deferred_trade_count = 0;
#endif
#if TC_ED25519_JOINT_COMB
    s->auth_prepared_slots = prepared_opening_slots(D);
#else
    s->auth_prepared_slots = 0;
#endif
#if TC_CB_EXEC_OVERLAP_AUTH_MATCH
    s->auth_checked_prefix = 0;
#endif
  }
  g.sync();
  for (uint32_t i = g.task_rank(); i < x.in.count; i += g.size()) {
    auto& fact = w->facts[i];
    const auto& event = events[i];
    const uint32_t kind = event.length >= auth::HEADER_BYTES ? auth::read32(event.bytes + 64) : 0;
    if (kind != auth::TRADE && kind != auth::GRANT && kind != auth::REVOKE) {
      atomicOr(&s->auth_fallback, 1u);
      continue;
    }
    parallel::prepare_fact<Frozen>(D, actor_genesis(a), events, i, fact, &s->session_index, &s->grant_index,
                                   Frozen, false, DeferredGrant ? nullptr : &w->scratch[i].parsed);
    if (kind == auth::TRADE && fact.profile == 2) {
      fact.valid = 1;
#if TC_CB_INGRESS_AUTH
      if (ingress_auth::consume_enabled && fact.session < D.session_count &&
          parallel::wadmit::fact_matches(fact, false, D.sessions[fact.session].key, event)) {
        const uint32_t answer = ingress_auth::answer(x.in.events.start + i, fact);
        if (answer) {
          fact.valid = answer == 2;
          fact.verified_opening_trade = 1;
        }
      }
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
      if (!fact.verified_opening_trade && fact.session < D.session_count &&
          parallel::wadmit::fact_matches(fact, false, D.sessions[fact.session].key, event)) {
        const uint32_t projected = ack_lookahead::answer(x.in.events.start + i, fact);
        if (projected) {
          fact.valid = projected == 2;
          fact.verified_opening_trade = 1;
        }
      }
#endif
#if TC_CB_VERIFY_FIRST_ON_REPLAY && TC_CB_ADAPTIVE_OPENING_VERIFY
      // An exact answer for these bytes and this opening key can guide the
      // remaining signature work in this same job. It makes no admission decision.
      if (verify_first_on_replay == CURRENT_NEGATIVE_HINT && fact.verified_opening_trade && !fact.valid) {
        atomicAdd(&early_hint_facts, 1ull);
        if (atomicCAS(&s->precheck_all, 0u, 1u) == 0u) atomicAdd(&early_hint_jobs, 1ull);
      }
#endif
#if TC_CB_DEFER_GRANT_PROOF
      if (DeferredGrant && fact.session >= D.session_count) {
        // A divergent warp group reserves one contiguous queue slice. Each
        // pending ordinal has one writer; queue order has no bearing on fills.
        const unsigned active = __activemask();
        const unsigned leader = __ffs(active) - 1;
        const unsigned lane = threadIdx.x % 32;
        const unsigned before = (1u << lane) - 1;
        uint32_t first = lane == leader ? atomicAdd(&s->deferred_trade_count, __popc(active)) : 0;
        first = __shfl_sync(active, first, leader);
        s->deferred_trade[first + __popc(active & before)] = i;
      }
#endif
#if TC_CB_SPARSE_UNRESOLVED_TRADE
    } else if (kind == auth::TRADE && fact.profile == 0) {
      // There is no signature hypothesis to discharge. Normal admission still
      // parses this exact row and resolves its key at its ordered position.
      // Provisional grants can carry only a proved UNKNOWN_SESSION past here.
      continue;
#endif
    } else if ((kind == auth::GRANT || kind == auth::REVOKE) && fact.profile == 1) {
      if constexpr (!DeferredGrant) exec_queue_falcon(fact, w->scratch[i], i, s->falcon_queue, true);
      if (DeferredGrant && kind == auth::GRANT) fact.valid = 1; // private hypothesis until both proofs join
      atomicOr(&s->auth_has_controls, 1u);
    }
    else atomicOr(&s->auth_fallback, 1u);
  }
  g.sync();
  if (s->auth_fallback) return false;
  if constexpr (!DeferredGrant) {
    if (s->falcon_queue.count) {
      for (uint32_t j = g.rank()/32; j < s->falcon_queue.count; j += g.size()/32) {
        const uint32_t i = s->falcon_queue.rows[j];
        exec_finish_falcon(w->facts[i], w->scratch[i]);
      }
      g.sync();
    }
  }
#if TC_CB_DEFER_GRANT_PROOF
  else {
    if (!s->grant_index.arm_deferred(events, x.in.count, actor_genesis(a), w->facts, g)) return false;
  }
#endif
  const uint32_t prepared_slots = s->auth_has_controls ? 0 : s->auth_prepared_slots;
#if TC_CB_PREVERIFY_NONCE_CONTENDERS
  if (!prepared_slots && (DeferredGrant || !s->auth_has_controls)) {
#if TC_CB_ADAPTIVE_OPENING_VERIFY
    if (s->precheck_all) verify_opening_signatures(D, w, s, g);
    else
#endif
      verify_nonce_contenders(D, w, s, g);
  }
#endif
#if TC_CB_VERIFY_FIRST_ON_REPLAY
  if (!g.rank() && controlled_verification_order()) {
    auto& stats = verification_order_stats[private_preview];
    ++stats.optimistic_walks;
    stats.optimistic_rows += x.in.count;
  }
#endif
  const auto result = exec_walk<DeferredGrant>(a, events, x.in.count, w, s, g, mark, true, prepared_slots);
  bool accepted = result == auth::APPLIED;
#if TC_CB_DEFER_GRANT_PROOF && TC_CB_SPARSE_GRANT_RETRY
  // The pending admission shortcut can decline a nonce pattern before the
  // market walk. Retry with prepared grant tables and the ordinary overlap.
  if constexpr (DeferredGrant) {
    if (!g.rank() && result == auth::CAPACITY_UNAVAILABLE && w->admit.deferred_failed)
      s->retry_regular_grants = 1;
  }
#endif
#if TC_CB_DEFER_GRANT_PROOF
  if constexpr (DeferredGrant) {
    if (accepted) accepted = finish_deferred_grants(a, events, w, s, g);
  }
#endif
  if (accepted) exec_state_root<DeferredGrant>(a, w, s, g, mark, true, prepared_slots);
  if (!g.rank()) {
#if TC_CB_SPARSE_NORMALIZATION
    dense::residual_groups = 0;
#endif
    if (!accepted || x.stop) s->auth_fallback = 1;
  }
  g.sync();
  if (!s->auth_fallback) return true;
#if TC_CB_SPARSE_RETRY_FACTS
  // Only a completed root/normalization wave has final Ed25519 verdicts.
  // Early exits and scalar rows never export provisional fact.valid bits.
  if (retry_facts::enabled && accepted && !x.stop && !prepared_slots &&
      dense::mode && x.in.count <= dense::N) {
    for (uint32_t i = g.rank(); i < x.in.count; i += g.size()) {
      const auto& fact = w->facts[i];
      const bool bound = fact.profile == 2 && fact.session < D.session_count && dense::active[i] &&
          parallel::wadmit::fact_matches(fact, false, D.sessions[fact.session].key, events[i]);
#if TC_CB_REUSE_OPENING_VERDICTS
      if (bound) retry_facts::answers[i] = {fact.session, fact.valid != 0};
#else
      retry_facts::answers[i] = {bound ? fact.session : UINT32_MAX, bound && fact.valid != 0};
#endif
    }
    if (!g.rank()) { retry_facts::ready = true; ++retry_facts::ranges; }
  }
#endif
  // Any failed signature or provisional execution/root error restarts the
  // ordinary exact walk from D. No receipt, result, or rolling frontier has
  // been published. The new walk overwrites scratch for its applied prefix.
  if (!g.rank()) {
    x.stop = 0;
    x.out = {};
    x.out.refused_first = UINT32_MAX;
    ++x.reruns;
#if TC_CB_VERIFY_FIRST_ON_REPLAY
    if (before) s->failed_attempt_ns += exec_now() - before;
#endif
  }
  g.sync();
  return false;
}
#endif

