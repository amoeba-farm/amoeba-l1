// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// The job itself on the grid (run_exec_job) and its entry run_exec.

// Every rank calls it. The answer is in tc_cb_exec.out.
#if TC_CB_DEFER_GRANT_PROOF
__device__ uint64_t follower_deferred_attempts, follower_deferred_restarts;
#endif
template<typename A, bool Frozen = false> __device__ __noinline__ void run_exec_job(parallel::GridGroup g, bool allow_deferred_grants,
    bool count_leader_grants = false, bool private_preview = false) {
#if defined(TC_CB_EXEC_LEGACY) && TC_CB_EXEC_LEGACY
  run_exec_legacy<A>(g); return;
#endif
  using T = ExecTypes<A>;
  constexpr uint32_t H = T::H;
  auto& x = tc_cb_exec; A& a = *static_cast<A*>(x.owner);
  auto* w = static_cast<typename T::Work*>(tc_cb_replay);
  auto* s = static_cast<typename T::Scratch*>(tc_cb_scratch);
  auto& D = live_committed(a); auto& c = live_candidate(a, w);
  const uint32_t R0 = g.rank(), G = g.size(), n0 = x.in.count;
  const auth::Request* given = x.in.events;  // null once the ring has passed the span
  uint64_t mark = 0;
  if (!R0) {
#if TC_CB_SPARSE_RETRY_FACTS
    retry_facts::ready = false;
#endif
#if TC_CB_ADAPTIVE_OPENING_VERIFY
    s->had_bad_signature = 0;
    s->precheck_all = precheck_next_range;
#if TC_CB_VERIFY_FIRST_ON_REPLAY
    s->failed_attempt_ns = s->verified_wave_ns = 0;
    if (controlled_verification_order()) s->precheck_all = verify_first_on_replay == FORCE_VERIFY_FIRST;
    if ((verify_first_on_replay == 3 || verify_first_on_replay == CURRENT_NEGATIVE_HINT) && replay_evidence.end != x.in.events.start) s->precheck_all = 0;
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
    ack_lookahead::begin(x.in.events.start, n0);
#endif
#endif
    x.t0 = mark = exec_now(); x.out = {}; x.out.refused_first = UINT32_MAX; x.stop = 0; x.refused = x.reruns = x.applied = 0; x.live = n0;
#if TC_CB_CHECKED_BOOK_CACHE
    s->root_book_checked_ok = 0;
#endif
    s->authority.sealed = 0;
#if TC_AUTH_MERKLE_AUTHORITY
    s->authority.dirty_exact = 0;
#endif
#if TC_CB_ARCHIVE_BODY
    x.archive_length = 0;
#endif
    x.parent_executed = D.market.executed;
#if TC_VERIFY_ONCE
    // An empty memo cannot answer. An entry arriving after this snapshot can
    // only cause us to redo its exact signature check on this job.
    exec_memo_may_hit = atomicAdd(&parallel::tc_vonce_counts[0], 0ull) != 0;
#endif
#if TC_CB_EXEC_AHEAD_AUTH
    ahead_auth::acquire(x.in.events.start, n0);
#if TC_VERIFY_ONCE
    exec_memo_may_hit |= ahead_auth::leased != 0;
#endif
#endif
    if (!exec_claimed(x) || (n0 && (!given || x.in.events.count < n0)) || n0 > H || x.in.node.position < n0) {
      x.out.status = 1; x.stop = 1;
    }
  }
#if TC_CB_REUSE_OPENING_VERDICTS && !TC_CB_CHECK_BEFORE_MATCH
  if (retry_facts::enabled && n0 <= dense::N) {
    for (uint32_t i = R0; i < n0; i += G)
      retry_facts::answers[i] = {UINT32_MAX, false};
  }
#endif
  g.sync(); CBX_T(S_SETUP);
#if TC_CB_VERIFY_FIRST_ON_REPLAY
  // A previous local failure changes only the scheduling of this job. The
  // ordinary walk validates every key from its exact parent before admission.
#if TC_CB_CHECK_BEFORE_MATCH
  constexpr bool verify_first = true;
#else
  const bool verify_first = verify_first_on_replay && s->precheck_all;
#endif
  if (verify_first && !R0 && !x.stop && !exec_promoted(x)) {
    ++verify_first_jobs;
    verify_first_rows += n0;
  }
#else
  constexpr bool verify_first = false;
#endif
#if TC_CB_DEFER_GRANT_PROOF
  bool deferred_candidate = false;
#endif
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop) && !exec_promoted(x)) {
    s->session_index.build(D, g);
#if TC_CB_DEFER_GRANT_PROOF
    const bool may_defer = !verify_first && allow_deferred_grants && given && live_state_bank_mode == 1 &&
        parallel::wadmit::certified_nonce_prefix &&
        !exec_speculative(x) && n0 >= engine::INDEX_MIN && blockDim.x % 32 == 0 && gridDim.x >= 4
#if TC_CB_CHAIN_SPEC_EXEC
        && tc_cb_speculative.owner == nullptr
#endif
        ;
    const auto dispatch = may_defer ? s->grant_index.discover_deferred(given, n0, g)
                                    : parallel::GrantDispatch::ordinary;
    deferred_candidate = dispatch == parallel::GrantDispatch::provisional;
    if (!R0 && deferred_candidate && (x.identity || count_leader_grants)) ++follower_deferred_attempts;
    if (dispatch == parallel::GrantDispatch::ordinary) s->grant_index.build(given, n0, w->scratch, g);
#else
    (void)allow_deferred_grants;
    s->grant_index.build(given, n0, w->scratch, g);
#endif
  }
#if TC_CB_INTAKE_PREVERIFY
  if (!exec_speculative(x)) exec_publish_auth(a, g);
#endif
#if TC_CB_CHAIN_SPEC_EXEC
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop)) exec_compare_speculation(a, given, *s, g);
#endif
  bool sealed = false;
#if TC_CB_SPARSE_GRANT_RETRY && TC_CB_DEFER_GRANT_PROOF && TC_CB_EXEC_OVERLAP_AUTH_ROOT
  bool regular_grants_ready = false;
  if (!R0) s->retry_regular_grants = 0;
  g.sync();
#endif
#if TC_CB_EXEC_OVERLAP_AUTH_ROOT
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop) && !exec_promoted(x) && !verify_first) {
#if TC_CB_DEFER_GRANT_PROOF
    if (deferred_candidate) {
      sealed = exec_try_auth_root<true, Frozen>(a, given, w, s, g, mark, private_preview);
#if TC_CB_SPARSE_GRANT_RETRY
      if (!sealed && !x.stop && s->retry_regular_grants) {
        s->grant_index.build(given, n0, w->scratch, g);
        regular_grants_ready = true;
        if (!R0 && (x.identity || count_leader_grants)) ++follower_deferred_restarts;
        sealed = exec_try_auth_root<false, Frozen>(a, given, w, s, g, mark, private_preview);
      }
#endif
    } else
#endif
      sealed = exec_try_auth_root<false, Frozen>(a, given, w, s, g, mark, private_preview);
#if TC_CB_FROZEN_TRADE_FACTS
    if constexpr (Frozen || TC_CB_FRAME_FACTS) {
      // No later consumer can reuse facts from this bank. A failed speculative
      // check rebuilds all facts, including negative answers, from the parent.
      for (uint32_t i = R0; i < n0; i += G) w->facts[i].release_wire();
      g.sync();
    }
#endif
  }
#endif
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop) && !exec_promoted(x) && !sealed) {
#if TC_CB_DEFER_GRANT_PROOF
    if (deferred_candidate
#if TC_CB_SPARSE_GRANT_RETRY && TC_CB_EXEC_OVERLAP_AUTH_ROOT
        && !regular_grants_ready
#endif
    ) {
      if (!R0 && (x.identity || count_leader_grants)) ++follower_deferred_restarts;
      s->grant_index.build(given, n0, w->scratch, g);
    }
#endif
#if TC_CB_VERIFY_FIRST_ON_REPLAY
    if (!R0 && controlled_verification_order()) {
      auto& stats = verification_order_stats[private_preview];
      if (verify_first) { ++stats.first_jobs; stats.first_rows += n0; }
      else { ++stats.fallback_jobs; stats.fallback_rows += n0; }
    }
#endif
    const bool frozen_falcon = Frozen || (TC_CB_FRAME_FACTS && !exec_speculative(x));
    const auto r = exec_walk(a, given, n0, w, s, g, mark, false, 0, frozen_falcon);
#if TC_CB_FROZEN_TRADE_FACTS
    if constexpr (Frozen || TC_CB_FRAME_FACTS) {
      if (r != auth::APPLIED) g.sync();  // successful walks already joined their readers
      for (uint32_t i = R0; i < n0; i += G) w->facts[i].release_wire();
    }
#endif
    if (!R0 && r != auth::APPLIED) { x.out.status = 1; x.stop = 1; }
    g.sync();
  }
  bool rolling_levels_ready = false;
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
  uint64_t tree_stamp = 0;
  const bool track_trees = !exec_speculative(x) && !exec_promoted(x) && x.in.count >= 1024
                          && gridDim.x >= 4 && blockDim.x % 32 == 0;
#endif
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop) && !exec_promoted(x)) {
    const uint32_t m = uint32_t(c.market.executed - x.parent_executed);
    if (!sealed) exec_state_root(a, w, s, g, mark, false);
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
    if (track_trees && !R0) tree_stamp = exec_now();
    if (track_trees && tc_receipt_rolling_fusion && !x.stop) {
      uint32_t first = 0;
#if TC_CB_EXEC_OVERLAP_AUTH_MATCH
      first = s->auth_checked_prefix;
#endif
      bool reuse_prefill = sealed;
#if TC_CB_REFUSAL_EQUIVALENCE
      // Preliminary rolling leaves include the admission code. Rebuild them
      // from the corrected outputs, even when the receipt inputs did not move.
      if (sealed && s->corrected_refusals) reuse_prefill = false;
#endif
      const bool prefilled = reuse_prefill && receipt_rolling_prefill(x, g, first) && m <= x.in.count;
      uint32_t rolling_prefix = 0;
#if TC_CB_EXEC_OVERLAP_AUTH_ROOT
      if (reuse_prefill && c.market.executed >= x.parent_executed && c.market.executed - x.parent_executed <= x.in.count) {
        const bool prepared = s->auth_prepared_slots && !s->auth_has_controls;
        rolling_prefix = rolling_short_prefix(x.in.count, rolling_short_lane_count(x, g, first, prepared));
      }
#endif
      receipt_rolling_levels(x, w, s, m, g, prefilled, rolling_prefix);
      rolling_levels_ready = true;
      if (!R0) {
        ++tc_receipt_rolling_joined;
        tc_receipt_rolling_prefilled += prefilled || rolling_prefix;
      }
    } else
#endif
#if TC_PACKED_PENDING_REPLACE
    if (blockDim.x >= 64 && m >= 2) window_tree_tiled(s->leaves, s->nodes, m, g);
    else
#endif
    for (uint32_t level = 1; (m >> level) != 0; ++level) {
      window_level(s->leaves, s->nodes, m, level, R0, G);
      g.sync();
    }
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
    if (track_trees && !R0) {
      tc_receipt_rolling_ns += exec_now() - tree_stamp;
      ++tc_receipt_rolling_measured;
    }
#endif
    if (!R0) {
      auto& r = x.out.result;
      if (m) window_range(s->leaves, s->nodes, m, 0, m, r.receipt_root); else proposal::empty_root(r.receipt_root);
      if (x.stop) x.out.status = 1;
      else {
        r.position = x.in.node.position; r.executed = c.market.executed;
        r.applied = m; r.refused = n0 - m; r.valid = 1;
        if (!r.refused) x.out.refused_first = 0;
        copy32(r.node, x.in.node.id);
        uint8_t digest[32]; result_digest(actor_genesis(a).id, x.in.node.market, r, digest); copy32(r.digest, digest);
      }
      x.applied = m; x.refused = n0 - m;
    }
    g.sync(); CBX_T(S_TREE);
  }
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop) && !exec_speculative(x)) {
#if TC_CB_ARCHIVE_BODY
    exec_archive(x, given, *s, g);
#endif
#if TC_CB_CHAIN_RECEIPT_ROOTS
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
    if (track_trees && !R0) tree_stamp = exec_now();
#endif
#if TC_CB_CUT_BANK_AHEAD
    const bool copy_next = copy_ahead.allowed && copy_ahead.permission_generation == x.generation &&
        copy_ahead.permission_owner == &a && x.generation != UINT64_MAX && live_state_bank_publications != UINT64_MAX &&
        rolling_levels_ready && parallel_rolling_cuts && x.out.result.valid && x.in.count &&
        live_state_bank_mode == 1 && LIVE_STATE_BANKS >= 3 && gridDim.x >= 3 &&
        blockDim.x >= 64 && blockDim.x % 32 == 0;
    if (copy_next) {
      if (!R0) auth::set_version(c, x.in.node.id, 0);
      g.sync();
      const uint32_t source = live_bank_next(live_state_bank);
      const uint32_t destination = live_bank_next(source);
      if (!blockIdx.x) rolling_build(x, w, s, parallel::BlockGroup{}, true);
      else copy_live_bank(c, live_bank(a, destination), CopyAheadWorkers{});
      g.sync();
      if (!R0 && s->rolling.valid) {
        copy_ahead.owner = &a;
        copy_ahead.source = source;
        copy_ahead.destination = destination;
        copy_ahead.publication = live_state_bank_publications + 1;
        copy_ahead.generation = x.generation;
        copy32(copy_ahead.node, x.in.node.id);
        copy_ahead.ready = 1;
        ++copy_ahead_stats[0];
      }
    } else
#endif
      rolling_build(x, w, s, g, rolling_levels_ready);
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
    if (track_trees && !R0) tc_receipt_rolling_ns += exec_now() - tree_stamp;
#endif
#endif
#if TC_CB_TEST_STATE_BANK
    if (live_state_bank_mode) {
      if (!R0) {
#if TC_CB_CUT_BANK_AHEAD
        if (!copy_next)
#endif
          auth::set_version(c, x.in.node.id, 0);
        __threadfence();
#if TC_WORM_VIEW
        worm_seq_bump();  // odd: the committed bank changes
#endif
        live_state_bank = live_bank_next(live_state_bank);
        ++live_state_bank_publications;
#if TC_CB_CHECKED_BOOK_CACHE
        if (live_state_bank_mode == 1 && !exec_promoted(x) && s->root_book_checked_ok)
          checked_book_cache.publish(&a, c.market, live_state_bank, live_state_bank_publications);
        else invalidate_checked_book();
#endif
#if TC_WORM_VIEW
        worm_seq_bump();  // even
#endif
      }
    } else
#endif
    {
#if TC_WORM_VIEW
      if (!R0) worm_seq_bump();  // odd: D is overwritten in place
      g.sync();
#endif
      auth::copy_state(c, D, g);
      g.sync();
      if (!R0) auth::set_version(D, x.in.node.id, 0);
#if TC_WORM_VIEW
      if (!R0) worm_seq_bump();  // even
#endif
    }
  }
  g.sync(); CBX_T(S_COPY_OUT);
#if TC_CB_PROJECT_POINTS
  ack_lookahead::finish_points(g);
#endif
  if (!R0) {
#if TC_CB_VERIFY_FIRST_ON_REPLAY
    if (controlled_verification_order()) {
      auto& stats = verification_order_stats[private_preview];
      stats.retries += x.reruns;
      stats.promotions += exec_promoted(x);
    }
#endif
#if TC_CB_EXEC_AHEAD_AUTH
    ahead_auth::release();
#endif
#if TC_CB_ADAPTIVE_OPENING_VERIFY
    // A local scheduling hint. Restore normal overlap as soon as an exactly
    // executed range no longer contains a bad signature. A promoted job
    // owns no new verification facts and leaves the hint alone.
    if (!x.stop && !exec_promoted(x)) {
#if TC_CB_VERIFY_FIRST_ON_REPLAY
      if (verify_first_on_replay == 3 || verify_first_on_replay == CURRENT_NEGATIVE_HINT) {
        const bool incident = s->had_bad_signature && (x.reruns || s->precheck_all);
        precheck_next_range = replay_evidence.advance(x.in.events.start, x.in.events.start + x.in.count,
                                                     incident, precheck_next_range);
      } else if (verify_first_on_replay == 2) {
        // Buy future full-grid checks out of work actually discarded on the
        // card. A clean range spends its measured signature time. No traffic
        // parameters or predicted signer identities enter this decision.
        if (x.reruns && s->had_bad_signature && s->failed_attempt_ns)
          replay_cost_ns = s->failed_attempt_ns;
        if (s->had_bad_signature && (x.reruns || s->precheck_all))
          verification_credit_ns = replay_cost_ns;
        else if (s->precheck_all)
          verification_credit_ns -= min(verification_credit_ns, s->verified_wave_ns);
        precheck_next_range = verification_credit_ns != 0;
      } else
#endif
        precheck_next_range = s->had_bad_signature && (x.reruns || s->precheck_all);
    }
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
    ack_lookahead::publish();
    ack_lookahead::next_ordinal = UINT32_MAX;
#endif
    exec_grid_done(x);
#if defined(TC_CB_EXEC_DIAG) && TC_CB_EXEC_DIAG
    ++tc_cbx_ns[S_JOBS]; tc_cbx_ns[S_EVENTS] += n0;
#endif
  }
  g.sync();
}

template<typename A> __device__ __noinline__ void run_exec(parallel::GridGroup g) {
  run_exec_job<A>(g, false);
}

