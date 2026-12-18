// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// The node's facts (exec_facts), one result recorded (record_one), kept slots and row proofs, the node's walk
// from D into the candidate, the speculation check (TC_CB_CHAIN_SPEC_EXEC) and the body archive.

template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ void exec_facts(const auth::State<R,S,H>& parent, const auth::Genesis<R>& genesis, const auth::Request* ev,
                                        uint32_t n, parallel::VerificationFact* facts, auth::Scratch* scratch, uint32_t v,
                                        uint64_t start, const uint32_t* map, const parallel::SessionIndex<S>* directory,
                                        const parallel::GrantIndex<H>* grants, parallel::FalconQueue<H>& queue,
                                        parallel::GridGroup g, bool frozen_falcon) {
  const bool grouped = dense::mode && n && n <= dense::N;
#if TC_CB_GROUP_OBSERVED_SIGNERS
  const bool observed = observed_signers::enabled && n <= dense::N && blockDim.x % 32 == 0 && g.size() >= 64;
#else
  constexpr bool observed = false;
#endif
  bool schedule = observed;
#if TC_CB_PARALLEL_SIGNATURE_FAMILIES
  const auto budget = signature_families::root_warps;
  const bool tickets = budget == signature_families::BY_WORK && n <= dense::N;
  const bool split = budget && budget != signature_families::BY_WORK;
  const bool families = (tickets || split) && blockDim.x % 32 == 0 && g.size() >= 64;
  schedule |= families;
  if (!g.rank()) signature_families::next_ticket = 0;
#endif
  const uint32_t first = dense::product_wave_rank(g.rank());
  for (uint32_t i = first; i < n; i += g.size()) {
    if (grouped) dense::active[i] = 0;
    auto& f = facts[i];
    parallel::prepare_fact(parent, genesis, ev, i, f, directory, grants, frozen_falcon, true, &scratch[i].parsed);
    if (f.profile == 2) {
      const unsigned active = __activemask();
      if (threadIdx.x % 32 == unsigned(__ffs(active) - 1)) atomicAdd(&queue.session_count, uint32_t(__popc(active)));
      if (!schedule) verify_bound_session_row(parent, ev, n, f, scratch[i], v, start, map, i, grouped);
    } else {
#if TC_CB_GROUP_OBSERVED_SIGNERS || TC_CB_PARALLEL_SIGNATURE_FAMILIES
      if (schedule && f.profile == 1) {
        const unsigned roots = __activemask();
        if (threadIdx.x % 32 == unsigned(__ffs(roots) - 1)) atomicAdd(&queue.root_count, uint32_t(__popc(roots)));
      }
#endif
      exec_queue_falcon(f, scratch[i], i, queue, true);
    }
  }
  g.sync();
  const bool has_ed25519 = queue.session_count != 0;
  if (!has_ed25519 && !g.rank()) {
#if TC_CB_GROUP_OBSERVED_SIGNERS
    if (observed) observed_signers::record_wave(0, queue.root_count);
#endif
#if TC_CB_PARALLEL_SIGNATURE_FAMILIES
    if (families && !observed) {
      ++signature_families::waves;
      signature_families::root_checks += queue.root_count;
    }
#endif
  }
#if TC_CB_GROUP_OBSERVED_SIGNERS
  if (has_ed25519 && observed) {
    observed_signers::verify(parent, ev, n, facts, scratch, v, start, map, queue, g, grouped);
  } else
#endif
#if TC_CB_PARALLEL_SIGNATURE_FAMILIES
  if (has_ed25519 && families && tickets) {
    exec_signature_tickets(parent, ev, n, facts, scratch, v, start, map, queue, g, grouped);
  } else if (has_ed25519 && families) {
    exec_mixed_signature_facts(parent, ev, n, facts, scratch, v, start, map, queue, g,
                               min(budget, g.size() / 32 - 1), grouped);
  } else
#endif
  if (queue.count) {
    // Each warp finishes one root or session Falcon proof, striped across CTAs.
    for (uint32_t j = first / 32; j < queue.count; j += g.size() / 32) {
      const auto i = queue.rows[j];
      exec_finish_falcon(facts[i], scratch[i]);
    }
    g.sync();
  }
  if (has_ed25519 && grouped) {
    dense::finish(g.rank(), g.size(), 0, n, nullptr, facts);
    g.sync();
  }
}

#if TC_WORM_VM
// The walk's record pass marks a tick's placement positions in its map with their TICK row's index and this bit, for
// the side-by-side pass that makes their receipt leaves (exec_walk).
constexpr uint32_t WORM_VM_PLACED = 0x80000000u;
#endif
// One event's result final in the state (auth::record's format B body), without the state's running `history`
// (the last applied event's leaf, set once after): so every applied event is recorded side by side.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool record_one(auth::State<R,S,H>& s, auth::Result& result) {
  if (!result.position || result.position > s.market.executed) return false;
  auto& kept = s.receipts[(result.position - 1) % H];
#if TC_WORM_GUARD
  // A worm event's leaf was formed where it ran (auth::apply_worm), as a trade's.
  if (result.kind == worm::WORM_KIND || result.kind == worm::PLACE_KIND) {
    if (result.trade.position != result.position) return false;
  } else
#endif
#if TC_WORM_VM
  // A v2 event's leaf was formed where it ran (auth::record / worm_vm_auth.cuh), binding the manifest head after it.
#if TC_UNIFIED_WORM_VM
  // (A unified chain: the outcome's position is the bank section's, the result's the chain's: contract 14.1.)
  if (auth::worm_vm_kind(result.kind)) {
    if (!result.trade.position) return false;
  } else
#else
  if (auth::worm_vm_kind(result.kind) || result.kind == auth::WORM_FUND) {
    if (result.trade.position != result.position) return false;
  } else
#endif
#endif
#if TC_COLLATERAL
  // The ordered walk computes CASH leaves with the actual cash outcome, like trades.
  if (result.kind == auth::TRADE || result.kind == auth::CASH ||
      result.kind == 7u /* settle::IMPORT_KIND */ || result.kind == 8u /* PLACEMENT_KIND */ ||
#if TC_MARKET_TRANSFER
      result.kind == 13u ||
#endif
#if TC_SPOT || TC_UNIFIED
      result.kind == 23u /* a spot market's observed AMBA, as kind 12 */ ||
#endif
      result.kind == 12u /* bridge_chain::DEPOSIT_KIND */) {
#elif TC_SETTLEMENT
  if (result.kind == auth::TRADE || result.kind == 7u /* settle::IMPORT_KIND */ || result.kind == 8u /* PLACEMENT_KIND */) {
#else
  if (result.kind == auth::TRADE) {
#endif
#if !TC_UNIFIED
    // (The unified engine: the outcome's position is its section's, the result's the chain's: contract 14.1.)
    if (result.trade.position != result.position) return false;
#endif
  } else if (!auth::control_leaf(result, kept.request)) return false;
  for (unsigned i = 0; i < 32; ++i) result.history[i] = result.trade.digest[i];
  kept.result = result;
  return true;
}

#if TC_CB_PARALLEL_KEPT_SLOTS
__device__ uint64_t kept_slot_comparisons;
extern "C" __global__ void tc_live_kept_slot_stats(uint64_t* out) {
  if (!threadIdx.x && !blockIdx.x) *out = kept_slot_comparisons;
}
#endif

#if TC_CB_ROW_PROOFS
// Row proofs (tests/core_b_row_proofs.cuh): each trade's fill records, kept after its window's walk so the live
// sink can hand a client the preimage of its event leaf (the engine hashes the fills and keeps only the leaf).
// The window's fill array is copied whole; event e of the job has its fills at at[e], n[e] of them. A trade the
// scalar barrier path applied has none here (n[e] = 0 against a nonzero fill count): its row goes without proof.
namespace row_fills {
constexpr uint32_t EVENTS = TC_CB_TERM_LIVE_RECORDS, POOL = 2 * ORDERS + 2 * EVENTS, NONE = 0xffffffffu;
__device__ FillRecord pool[POOL];
__device__ uint32_t at[EVENTS], n[EVENTS], used, base;
__device__ unsigned long long overflow;
// At the walk's start (all ranks; a g.sync follows before any window).
TC_FN void reset(uint32_t count, parallel::GridGroup g) {
  for (uint32_t e = g.rank(); e < count && e < EVENTS; e += g.size()) { at[e] = NONE; n[e] = 0; }
  if (!g.rank()) used = 0;
}
// After a window's walk (all ranks; the window's outcomes are final): its fills into the pool.
template<typename W>
__device__ void capture(W* w, uint32_t trades, bool inert, parallel::GridGroup g) {
  if (!g.rank()) {
    const uint32_t total = inert ? 0u : w->walk.fill_count;
    base = used + total <= POOL ? used : NONE;
    if (base == NONE) ++overflow; else used += total;
  }
  g.sync();
  const uint32_t b = base, total = inert ? 0u : w->walk.fill_count;
  for (uint32_t t = g.rank(); t < trades; t += g.size()) {
    const uint32_t e = w->trade_to_event[t], fills = w->walk.outcomes[t].fills;
    if (e >= EVENTS) continue;
    n[e] = fills;
    at[e] = !fills ? 0u : (b == NONE || inert) ? NONE : b + w->walk.fill_start[t];
  }
  if (b != NONE) for (uint32_t j = g.rank(); j < total; j += g.size()) pool[b + j] = w->walk.fills[j];
}
} // namespace row_fills
#endif

// The node's walk from D into the candidate (parallel::settle_walk's runs, barriers and deferred trades), except:
// a refused event does not end it: admission refuses before it writes (auth::apply_with), so the walk goes on past
// it and the outcome is that of applying the events one at a time; its result is not recorded and takes no position.
// The applied events are recorded side by side and their receipt leaves made in the same pass (the event leaf and
// the arrival note of its ring position), at their position's index. Returns APPLIED, or what stops the job.
template<bool DeferredGrant = false, typename A, typename W, typename Sc>
__device__ __noinline__ auth::Admission exec_walk(A& a, const auth::Request* ev, uint32_t n, W* w, Sc* s, parallel::GridGroup g,
                                                  uint64_t& mark, bool facts_ready = false, uint32_t prepared_slots = 0,
                                                  bool frozen_falcon = false) {
  auto& x = tc_cb_exec; auto& D = live_committed(a); auto& c = live_candidate(a, w); auto& sr = w->srun; const auto& genesis = actor_genesis(a);
  const uint32_t rank = g.rank(), G = g.size();
#if TC_ADMIT_REPLAY
  bool kept_untouched = true;
#else
  bool kept_untouched = false;
#endif
  const uint32_t* active_accounts = nullptr;
  uint32_t active_count = 0;
#if TC_CB_INERT_KEPT
  bool whole_market_inert = false;
#endif
#if TC_CB_TEST_STATE_BANK && TC_ADMIT_REPLAY
  parallel::wadmit::ReceiptLease lease{};
  if (live_state_bank_mode==2 && n<=ExecTypes<A>::H &&
      parallel::wadmit::receipt_stats.epoch<UINT64_MAX) {
    lease.parent=D.receipts; lease.opening=D.market.executed;
    parallel::wadmit::copy_without_receipts(D,c,g);
    g.sync();
  } else
#endif
#if TC_CB_TEST_STATE_BANK
  if (live_state_bank_mode == 1) {
#if TC_CB_CUT_BANK_AHEAD
    const auto& previous = copy_ahead;
    // This first walk consumes the lease at the existing copy-in barrier.
    // An exact rerun in the same generation always reconstructs its candidate.
    const bool prepared = previous.ready && previous.owner == &a &&
        previous.generation != UINT64_MAX && previous.generation + 1 == x.generation &&
        previous.publication == live_state_bank_publications &&
        previous.source == live_state_bank && previous.destination == live_bank_next(live_state_bank) &&
        equal(previous.node, x.execution_parent, 32) && !exec_speculative(x);
    // The leased copy includes kept: it was made after set_version and
    // before publishing this exact parent bank (run_exec_job).
    if (!rank && previous.ready) ++copy_ahead_stats[prepared ? 1 : 3];
    if (!prepared)
#endif
      copy_live_bank(D, c, g);
  }
  else
#endif
    auth::copy_state(D, c, g);
  if (!rank) {
#if TC_CB_TEST_STATE_BANK && TC_ADMIT_REPLAY
    if (lease.parent) ++parallel::wadmit::receipt_stats.epoch;
#endif
#if TC_CB_INERT_KEPT
    s->other_applied_kind = 0;
#endif
    sr.begin = sr.end = sr.imports = sr.stop = 0; sr.executed = 0; sr.adm = auth::APPLIED; w->trade_count = 0;
    s->falcon_queue.clear();
    s->authority.sealed = 0;
#if TC_AUTH_MERKLE_AUTHORITY
    s->authority.dirty_exact = 0;
#endif
#if TC_CB_ROLLING_FRAME_PREHASH
    s->rolling_frames_ready = 0;
#endif
    sr.transcript = D.transcript; for (unsigned k = 0; k < 32; ++k) sr.history[k] = D.history[k];
  }
#if TC_CB_ROW_PROOFS
  row_fills::reset(n, g);
#endif
  g.sync(); CBX_T(S_COPY_IN);
#if TC_CB_CUT_BANK_AHEAD
  if (!rank) copy_ahead.ready = 0;
#endif
#if TC_CB_TEST_STATE_BANK && TC_ADMIT_REPLAY
  if (lease.parent) lease.epoch=parallel::wadmit::receipt_stats.epoch;
#endif
  if (!facts_ready) {
#if TC_CB_VERIFY_FIRST_ON_REPLAY
    const uint64_t before = !rank && s->precheck_all ? exec_now() : 0;
#endif
    exec_facts(c, genesis, ev, n, w->facts, w->scratch, x.identity, x.in.events.start, nullptr,
               &s->session_index, &s->grant_index, s->falcon_queue, g, frozen_falcon);
#if TC_CB_VERIFY_FIRST_ON_REPLAY
    if (before) s->verified_wave_ns = exec_now() - before;
#endif
  }
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
  if (!rank) parallel::wadmit::work_reset(w->admit);
#endif
  g.sync(); CBX_T(S_FACTS);
#if TC_CB_PARALLEL_KEPT_SLOTS && TC_CB_EXEC_OPENING_MAP && !TC_MAKER_SLOTS
  bool parent_book_checked = false;
#if TC_CB_CHECKED_BOOK_CACHE
  bool reused_root_book = false;
#endif
#endif
  for (;;) {
    if (!rank) { w->trade_count = 0; sr.end = n; }
    g.sync();
    for (uint32_t j = sr.begin + rank; j < n; j += G) if (parallel::settle_barrier(ev[j])) atomicMin(&sr.end, j);
    g.sync();
    const uint32_t from = *reinterpret_cast<volatile uint32_t*>(&sr.begin), to = *reinterpret_cast<volatile uint32_t*>(&sr.end);
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
    const parallel::wadmit::WalkOutputs outputs{w->results, w->admissions, &sr.stop};
#if TC_CB_DEFER_GRANT_PROOF
    if constexpr (DeferredGrant) {
      if (from || to != n || !facts_ready || !s->grant_index.deferred_count) return auth::CAPACITY_UNAVAILABLE;
      parallel::wadmit::window<false>(&c, &genesis, ev, from, to, outputs, w, w->facts, w->scratch, g,
                                     lease.parent ? &lease : nullptr, prepared_slots, &s->grant_index);
      if (w->admit.deferred_failed) return auth::CAPACITY_UNAVAILABLE;
    } else
#endif
    {
      parallel::wadmit::window<false>(&c, &genesis, ev, from, to, outputs, w, w->facts, w->scratch, g,
#if TC_CB_TEST_STATE_BANK
                                     lease.parent ? &lease : nullptr,
#else
                                     nullptr,
#endif
                                     prepared_slots, true);  // both ordinary fact producers cache Falcon parses
    }
#if TC_CB_TEST_STATE_BANK && TC_ADMIT_REPLAY
    if (lease.failed) return auth::CORRUPT_STATE;
#endif
    kept_untouched &= !w->admit.scalar_admission;
#if TC_AUTH_MERKLE_AUTHORITY
    if (!from && to == n && w->admit.admit_exact &&
        !exec_short_seal<decltype(s->authority)>(prepared_slots, c.session_count, G) &&
        c.auth_kept.roots.built == 1 && c.auth_kept.sessions.built == 1 &&
        D.auth_kept.roots.built == 1 && D.auth_kept.sessions.built == 1)
      mark_authority_chains(c, w->admit, s->authority, g);
#endif
#else
    if (!rank) for (uint32_t j = from; j < to; ++j) {
      parallel::FactVerification fact{w->facts[j]}; parallel::DeferredExecution<W> execution{*w, j};
      w->admissions[j] = auth::apply_with(c, genesis, ev[j].bytes, ev[j].length, w->results[j], w->scratch[0], fact, execution);
    }
    g.sync();
    for (uint32_t j = from + rank; j < to; j += G)
      if (w->admissions[j] == auth::CORRUPT_STATE || w->admissions[j] == auth::CAPACITY_UNAVAILABLE) atomicOr(&sr.stop, 1u);
#endif
    if (!rank) {
      sr.executed = c.market.executed;
      CBX_N(5, 1);
#if TC_CB_TERM_ACK_LOOKAHEAD
      if (!facts_ready && w->trade_count && G > blockDim.x &&
          ack_lookahead::placement == ack_lookahead::MARKET_FIRST)
        ack_lookahead::observe(x.in.events.start + n);
#endif
    }
    g.sync();
    CBX_T(S_ADMIT);
    // All lanes must return the same code before run_exec_job can use it
    // as a barrier predicate. sr.stop is final at the preceding join.
    if (*reinterpret_cast<volatile uint32_t*>(&sr.stop)) return auth::CORRUPT_STATE;
    const uint32_t trades = *reinterpret_cast<volatile uint32_t*>(&w->trade_count);
    if (trades) {
#if TC_CB_EXEC_OPENING_MAP
#if TC_CB_EXEC_OVERLAP_AUTH_MATCH
      MatchAuthentication<typename ExecTypes<A>::State, W, Sc, DeferredGrant> idle{
          D, from == 0 && to == n ? &c : nullptr, w, s, a.exec_authority_prefix,
          facts_ready ? n : 0u, sr.executed, prepared_slots != 0};
#else
      parallel::NoIdleWork idle;
#endif
#if TC_CB_INERT_FULL_MARKET && TC_COLLATERAL && !TC_MAKER_SLOTS && TC_ENGINE
      bool inert = false;
#if TC_SETTLEMENT
      if (c.settle.record.phase == settle::PHASE_OPEN)
#endif
        inert = parallel::walk_inert_full_window(c.market, w->trades, w->requests, w->positions, trades, w->walk, g, idle);
#if TC_CB_INERT_KEPT
      whole_market_inert = inert && from == 0 && to == n;
#endif
#else
      constexpr bool inert = false;
#endif
      const BookJump* list_end = nullptr;
      const uint32_t* owner = nullptr;
      // Packed matching needs the current verified opening identities even
      // with a sparse book. Recheck after any preceding control barriers.
      if (!inert && trades >= engine::INDEX_MIN &&
          ((TC_COLLATERAL && TC_ENGINE_RESIDENT == 0 && !TC_MAKER_SLOTS) || c.market.live >= ORDERS / 4)) {
        auto& book = s->opening_book;
#if TC_CB_PARALLEL_KEPT_SLOTS && !TC_MAKER_SLOTS
        // Deferred admission leaves the first opening book intact but advances
        // executed. A check against the earlier position proves both maps.
        parent_book_checked = false;
#if TC_CB_CHECKED_BOOK_CACHE
        if (checked_book_cache.opening(from, c.market.executed, live_state_bank_mode, exec_speculative(x),
                                       &a, D.market, live_state_bank, live_state_bank_publications)) {
          reused_root_book = parent_book_checked = true;
          list_end = parallel::tc_root_book_work.jump[parallel::book::ROUNDS & 1];
          owner = parallel::tc_root_book_work.owner;
        } else
#endif
        if (!from && c.market.executed >= D.market.executed) {
          parallel::book::check(&D.market, &book, &s->opening_book_ok, g);
          parent_book_checked = s->opening_book_ok;
        }
        if (!parent_book_checked)
#endif
          parallel::book::check(&c.market, &book, &s->opening_book_ok, g);
        if (!list_end && s->opening_book_ok) {
          list_end = book.jump[parallel::book::ROUNDS & 1];
          owner = book.owner;
        }
      }
      const bool ok = inert || parallel::walk_window<ExecTypes<A>::H>(
          c.market, w->trades, w->requests, w->positions, trades, w->walk, g, list_end, owner, idle, true);
#else
      constexpr bool inert = false;
#if TC_UNIFIED
      // The unified engine's walk (parallel/walk.cuh): its writes marked into the candidate's run of marks.
      const bool ok = parallel::walk_window<ExecTypes<A>::H>(c.market, w->trades, w->requests, w->positions, trades, w->walk, g,
                                                             auth::unified_marks(c));
#else
      const bool ok = parallel::walk_window<ExecTypes<A>::H>(c.market, w->trades, w->requests, w->positions, trades, w->walk, g);
#endif
#endif
#if TC_ENGINE && TC_CO_SERIAL_MARGIN_BOUND && TC_MARKET_ACCOUNTS > 1024
      const auto& engine = w->walk.engine;
      if (kept_untouched && !inert && to == n && engine.active_accounts_complete &&
          engine.active_count <= ExecTypes<A>::H + ORDERS) {
        active_accounts = engine.active_accounts;
        active_count = engine.active_count;
      }
#endif
#if TC_CB_ROW_PROOFS
      if (ok) row_fills::capture(w, trades, inert, g);
#endif
      for (uint32_t t = rank; t < trades; t += G) w->results[w->trade_to_event[t]].trade = w->walk.outcomes[t];
      if (!rank) { if (!ok) { sr.adm = auth::CORRUPT_STATE; sr.stop = 1; } c.market.executed = sr.executed; CBX_N(4, trades); }
    }
#if TC_CB_TERM_ACK_LOOKAHEAD
    // The engine's ordered and inert paths join all callback lanes before
    // returning. A later window or the root consumes this single completion.
    if (!rank && ack_lookahead::market_complete) ack_lookahead::projected = ack_lookahead::MARKET;
#endif
    g.sync(); CBX_T(S_ENGINE);
    if (*reinterpret_cast<volatile uint32_t*>(&sr.stop)) return sr.adm;
    const uint32_t at = *reinterpret_cast<volatile uint32_t*>(&sr.end);
    if (at >= n) break;
    kept_untouched = false;
#if TC_CB_TEST_STATE_BANK && TC_ADMIT_REPLAY
    if (!parallel::wadmit::materialize<ExecTypes<A>::H>(&lease,c.receipts,g,true)) return auth::CORRUPT_STATE;
#endif
#if TC_WORM_VM
    // A v2 tick's event takes 1 + n positions (worm/worm_vm_auth.cuh: its n placed orders rest inside it, 9 December),
    // n at most coreb placement_bound of the market's units. A node holds at most H positions (its receipts and
    // leaves), so a TICK row whose worst case would not fit beside the node's later rows (one position each at most)
    // is refused as a misplaced import is below: MALFORMED, no position, nothing changed, and the walk goes on. The
    // leader closes a range with a TICK only with that room (core_b_external_api_receive.cuh worm_vm_place_group), so
    // only a broken or hostile order meets this. Otherwise its VM phase runs on the whole grid before rank 0 applies its
    // row (worm/worm_vm_auth.cuh worm_vm_grid_tick).
    const bool vm_tick = auth::worm_vm_row_kind(ev[at].bytes, ev[at].length) == auth::WORM_TICK;
#if TC_UNIFIED_WORM_VM
    // (A unified chain: the units are the engine bank's opening's.)
    const bool vm_tick_fits = !vm_tick ||
        c.market.executed - x.parent_executed + (n - at) +
                tc_worm::coreb::placement_bound(c.market.worm_units, tc_worm::coreb::WORMS) <= uint64_t(ExecTypes<A>::H);
#else
    const bool vm_tick_fits = !vm_tick ||
        c.market.executed - x.parent_executed + (n - at) +
                tc_worm::coreb::placement_bound(c.worm_vm_units, tc_worm::coreb::WORMS) <= uint64_t(ExecTypes<A>::H);
#endif
    if (vm_tick && vm_tick_fits) auth::worm_vm_grid_tick(c, genesis, ev[at].bytes, ev[at].length, g);
#endif
    if (!rank) {
      if (at + 1 < n && settle::is_import(ev[at].bytes, ev[at].length)) {
        // An import is executed only as the last record of its range (its node). One that is not is a refused row,
        // MALFORMED as apply_with refuses before it writes (no position, no record, nothing changed), and the walk
        // goes on: the leader ends a range with an import, so only a broken or hostile order holds one, and that must
        // not stop every validator.
#if TC_SETTLEMENT && TC_FORMAT_B
        auth::settle_rebase(c);  // what apply_with does first, for any request
#endif
        w->results[at] = {};
        w->admissions[at] = auth::MALFORMED;
        sr.begin = at + 1;
#if TC_WORM_VM
      } else if (!vm_tick_fits) {
        // A TICK row without room for its worst case in this node (above): refused, as a misplaced import.
#if TC_SETTLEMENT && TC_FORMAT_B
        auth::settle_rebase(c);  // what apply_with does first, for any request
#endif
        w->results[at] = {};
        w->admissions[at] = auth::MALFORMED;
        sr.begin = at + 1;
#endif
      } else {
#if TC_UNIFIED
        parallel::FactVerification fact{w->facts[at]}; auth::ScalarExecution execution; execution.marks = auth::unified_marks(c);
#else
        parallel::FactVerification fact{w->facts[at]}; auth::ScalarExecution execution; execution.kept = &c.kept;
#endif
        w->admissions[at] = auth::apply_with(c, genesis, ev[at].bytes, ev[at].length, w->results[at], w->scratch[0], fact, execution);
        if (w->admissions[at] == auth::CORRUPT_STATE) { sr.adm = auth::CORRUPT_STATE; sr.stop = 1; }
        else if (w->admissions[at] == auth::APPLIED && settle::is_import(ev[at].bytes, ev[at].length)) sr.imports = 1;
        sr.begin = at + 1;
#if TC_WORM_GUARD
        // A worm section's group (its WORM and the WORM_PLACEs after it, contiguous as the leader places them) is one
        // barrier step, not one per quote (outside review, 11-30, item 3): the same as stepping each with an empty
        // run between them, which admits and executes nothing.
        if (worm::is_worm(ev[at].bytes, ev[at].length))
          for (uint32_t j = at + 1; !sr.stop && j < n && worm::is_worm(ev[j].bytes, ev[j].length); ++j) {
            parallel::FactVerification f{w->facts[j]};
            w->admissions[j] = auth::apply_with(c, genesis, ev[j].bytes, ev[j].length, w->results[j], w->scratch[0], f, execution);
            if (w->admissions[j] == auth::CORRUPT_STATE) { sr.adm = auth::CORRUPT_STATE; sr.stop = 1; }
            sr.begin = j + 1;
          }
#endif
      }
    }
#if TC_WORM_VM
    // An applied tick's manifest head on the whole grid, between rank 0's commit and the tick's leaf and record
    // (worm/worm_vm_auth.cuh WormVmHead, worm_vm_grid_head; nothing to do unless rank 0 left it armed).
    if (vm_tick && vm_tick_fits) {
      g.sync();
      const auth::Admission head = auth::worm_vm_grid_head(c, genesis, w->results[at], g);
      if (!rank && head == auth::CORRUPT_STATE) { w->admissions[at] = auth::CORRUPT_STATE; sr.adm = auth::CORRUPT_STATE; sr.stop = 1; }
    }
#endif
    g.sync(); CBX_T(S_BARRIER);
    if (*reinterpret_cast<volatile uint32_t*>(&sr.stop)) return sr.adm;
  }
#if TC_CB_TEST_STATE_BANK && TC_ADMIT_REPLAY
  if (!parallel::wadmit::materialize<ExecTypes<A>::H>(&lease,c.receipts,g,false)) return auth::CORRUPT_STATE;
#endif
  // Every applied event recorded with its real outcome, its receipt leaf beside it.
  const uint64_t first = x.parent_executed + 1;
  for (uint32_t i = rank; i < n; i += G) {
    if (w->admissions[i] != auth::APPLIED) {
#if TC_CB_ADAPTIVE_OPENING_VERIFY
      if (w->admissions[i] == auth::BAD_SIGNATURE) atomicOr(&s->had_bad_signature, 1u);
#endif
      atomicMin(&x.out.refused_first, i); CBX_N(3, 1); continue;
    }
    auto& r = w->results[i];
#if TC_CB_INERT_KEPT
    if (whole_market_inert && r.kind != auth::TRADE && r.kind != auth::GRANT)
      atomicOr(&s->other_applied_kind, 1u);
#endif
#if TC_WORM_VM
    // A tick's event has positions past its row's (its placements): the node's positions are bounded by H (its leaves).
    if (!record_one(c, r) || r.position < first || r.position - first >= ExecTypes<A>::H) { atomicOr(&sr.stop, 1u); continue; }
#else
    if (!record_one(c, r) || r.position < first || r.position - first >= n) { atomicOr(&sr.stop, 1u); continue; }
#endif
    const uint32_t t = uint32_t(r.position - first);
    uint64_t number; uint32_t slot;
#if TC_CB_CHAIN_SPEC_EXEC
    if (x.speculative) { number = s->speculative_arrival[i]; slot = s->speculative_slot[i]; }
    else
#endif
      arrival_get(x.identity, x.in.events.start + i, number, slot);
    merkle::b::receipt_leaf(r.history, number, slot, s->leaves[t]);
    s->map[t] = i;
#if TC_WORM_VM
    // An applied tick's placements (its code, rested, n): positions P + 1 .. P + n, whose receipts and leaves its record
    // kept (auth::record worm_vm_placed). Each receipt leaf takes the TICK row's arrival, made below by the whole grid:
    // here only their row, marked (WORM_VM_PLACED).
    if (r.kind == auth::WORM_TICK) {
      if (uint64_t(t) + r.trade.rested >= ExecTypes<A>::H || i >= WORM_VM_PLACED) { atomicOr(&sr.stop, 1u); continue; }
      for (uint32_t j = 1; j <= r.trade.rested; ++j) s->map[t + j] = i | WORM_VM_PLACED;
    }
#endif
  }
  g.sync();
#if TC_WORM_VM
  // The placements' receipt leaves, side by side: every position of the node marked above (each in the node's first
  // executed - parent positions, all of which the pass above wrote), with its TICK row's arrival.
  {
    const uint64_t span = c.market.executed - x.parent_executed;
    for (uint32_t t = rank; t < span && t < ExecTypes<A>::H; t += G) {
      if (!(s->map[t] & WORM_VM_PLACED)) continue;
      const uint32_t i = s->map[t] & ~WORM_VM_PLACED;
      const auto* kept = auth::receipt_at(c, first + t);
      if (i >= n || !kept || kept->result.kind != auth::WORM_TICK) { atomicOr(&sr.stop, 1u); continue; }
      s->map[t] = i;
      uint64_t number; uint32_t slot;
#if TC_CB_CHAIN_SPEC_EXEC
      if (x.speculative) { number = s->speculative_arrival[i]; slot = s->speculative_slot[i]; }
      else
#endif
        arrival_get(x.identity, x.in.events.start + i, number, slot);
      merkle::b::receipt_leaf(kept->result.history, number, slot, s->leaves[t]);
    }
  }
  g.sync();
#endif
  if (!rank) {
#if TC_CB_MIXED_SPARSE_NONCE
    const bool failed = atomicAdd(&sr.stop, 0u);
#else
    const bool failed = sr.stop;
#endif
    if (failed) sr.adm = auth::CORRUPT_STATE;
    else if (c.market.executed >= first) {
      const auto* last = auth::receipt_at(c, c.market.executed);
      if (!last) sr.adm = auth::CORRUPT_STATE; else for (unsigned k = 0; k < 32; ++k) c.history[k] = last->result.history[k];
    } else for (unsigned k = 0; k < 32; ++k) c.history[k] = sr.history[k];
  }
#if TC_CB_MIXED_SPARSE_NONCE
  if (x.out.refused_first < n) {
    for (uint32_t i = rank; i < n; i += G) {
      // The opening-ring answer was captured before any replacement. A retry
      // of a request in this range gets its now-final outcome from that row.
      auto& result = w->results[i];
      if (w->admissions[i] != auth::RETRY || result.position < first) continue;
      const auto* receipt = auth::receipt_at(c, result.position);
      if (receipt) result = receipt->result;
      else atomicOr(&sr.stop, 1u);
    }
  }
#endif
  if (x.out.refused_first < n) g.sync();
  CBX_T(S_RECORD);
#if TC_CB_MIXED_SPARSE_NONCE
  if (sr.stop) return auth::CORRUPT_STATE;
#endif
#if TC_UNIFIED
  // The unified engine: every write of the node (the walk, the barriers, the imports) went into the candidate's run
  // of marks (auth::unified_marks), which the state root marks into its kept trees: nothing to derive here.
  (void)kept_untouched; (void)active_accounts; (void)active_count;
  if (false) {
#else
  if (*reinterpret_cast<volatile uint32_t*>(&sr.imports)) {
    if (!rank) merkle::kept_reset(c.kept);
  } else {
#endif
    // The proof covered every market action. Grants and refusals leave book
    // and collateral leaves unchanged. Rebind the parent's verified forest
    // to the new execution position using the ordinary cache validity check.
#if TC_CB_INERT_KEPT
    const bool same_leaves = whole_market_inert && !s->other_applied_kind;
#else
    constexpr bool same_leaves = false;
#endif
    const BookJump* ends = nullptr;
    const uint32_t* owners = nullptr;
#if TC_CB_PARALLEL_KEPT_SLOTS && TC_CB_EXEC_OPENING_MAP && !TC_MAKER_SLOTS
#if TC_WIDE_BOOK
    // A wide book: the map from 1,024 resting orders (ORDERS / 4 of the 4,096-slot book), not a quarter of
    // ORDERS: without it kept_derive walks each level's list by one thread (same_levels).
    if (!same_leaves && D.market.live >= 1024) {
#else
    if (!same_leaves && D.market.live >= ORDERS / 4) {
#endif
      // Only the pre-match map of the first segment describes the parent.
      // Later segments can overwrite opening_book. The root workspace still
      // describes D until exec_state_root starts after this walk has returned.
      auto* book = &s->opening_book;
#if TC_CB_CHECKED_BOOK_CACHE
      if (reused_root_book) {
        book = &parallel::tc_root_book_work;
        parent_book_checked = true;
      }
#endif
      if (!parent_book_checked) {
        parallel::book::check(&D.market, book, &s->opening_book_ok, g);
        parent_book_checked = s->opening_book_ok;
      }
      if (parent_book_checked) {
        ends = book->jump[parallel::book::ROUNDS & 1];
        owners = book->owner;
        if (!rank) ++kept_slot_comparisons;
      }
    }
#endif
#if !TC_UNIFIED
    merkle::kept_derive(D.market, D.kept, c.market, c.kept, g, same_leaves, ends, owners,
                        kept_untouched, active_accounts, active_count);
#endif
  }
  g.sync(); CBX_T(S_KEPT);
  return *reinterpret_cast<volatile auth::Admission*>(&sr.adm);
}

#if TC_CB_CHAIN_SPEC_EXEC
template<typename A, typename Sc>
__device__ __noinline__ void exec_compare_speculation(A& a, const auth::Request* events, Sc& scratch, parallel::GridGroup g) {
  auto& x = tc_cb_exec;
  const auto& lane = lane_of(x.identity);
  const auto& cache = tc_cb_speculative;
  const auto& base = x.speculative ? x.speculative_parent : cache.parent;
  const auto* parent = result_newest(lane);
  if (!g.rank()) {
    const bool same_state = parent && lane.spec_revision == base.revision &&
        parent->position == base.ordered && parent->executed == base.applied && parent->executed == x.parent_executed &&
        equal(parent->digest, base.result, 32) && equal(live_committed(a).market.digest, base.version, 32);
    if (x.speculative) x.stop = !same_state;
    else {
      const auto& in = cache.input;
      x.promoted = cache.owner == &a && same_state && equal(in.node.id, x.in.node.id, 32) &&
          in.count == x.in.count && in.events.ring == x.in.events.ring &&
          in.events.start == x.in.events.start && in.events.at == x.in.events.at;
#if TC_WORM_PROPOSED
      // Step 5 runs speculation for the worm view only: a decided range is always executed again, so the
      // speculation v12 keeps off (TC_CB_CHECK_BEFORE_MATCH) never decides anything.
      x.promoted = 0;
#endif
    }
  }
  g.sync();
  const bool check_arrivals = x.speculative || x.promoted;
  g.sync();
  if (!check_arrivals) return;
  for (uint32_t i = g.rank(); i < x.in.count; i += g.size()) {
    uint64_t number; uint32_t slot;
    arrival_get(x.identity, x.in.events.start + i, number, slot);
    if (x.speculative) {
      // The order/cancel path reads only the stamped parent state. Controls
      // and imports always use canonical execution.
      if (events[i].length < auth::HEADER_BYTES || auth::read32(events[i].bytes + 64) != auth::TRADE)
        atomicOr(&x.stop, 1u);
      scratch.speculative_arrival[i] = number;
      scratch.speculative_slot[i] = slot;
    } else if (number != scratch.speculative_arrival[i] || slot != scratch.speculative_slot[i]) {
      atomicExch(&x.promoted, 0u);
    }
  }
  g.sync();
  if (!g.rank()) {
    if (x.stop) x.out.status = 1;
    if (x.promoted) {
      x.out = cache.output;
      x.applied = x.out.result.applied; x.refused = x.out.result.refused;
    }
  }
  g.sync();
}
#endif

#if TC_CB_ARCHIVE_BODY
template<typename S>
__device__ __noinline__ void exec_archive(ExecJob& x, const auth::Request* events, S& scratch, parallel::GridGroup g) {
  auto& archive = tc_body_archive[x.identity];
  if (!x.in.count || !archive.data || archive.used == archive.capacity) return;
  const uint32_t count = x.in.count;
  const uint32_t header = batch::BODY_HEAD + 8 * count;
  auto record_size = [&](uint32_t i) {
    const uint32_t length = events[i].length;
    return uint32_t(4 + (length <= sizeof(events[i].bytes) ? length : 0));
  };
  batch::block_sums(count, record_size, scratch.map, scratch.archive_sums, &x.archive_records);
  g.sync();
  if (!g.rank()) {
    const uint32_t length = header + x.archive_records;
    const uint64_t occupied = (uint64_t(length) + 15) & ~15ull;
    if (length <= batch::WIRE_BODY_CAPACITY && occupied <= archive.capacity - archive.used) {
      x.archive_body = archive.data + archive.used;
      archive.used += occupied;
      x.archive_length = length;
      ++archive.bodies;
      auth::write32(x.archive_body, batch::BODY_KEPT);
      auth::write32(x.archive_body + 4, count);
    } else {
      ++archive.full;
    }
  }
  g.sync();
  if (!x.archive_length) return;
  for (uint32_t i = g.rank(); i < count; i += g.size()) {
    const uint32_t length = record_size(i) - 4;
    const uint32_t offset = header + scratch.map[i];
    auth::write32(x.archive_body + batch::BODY_HEAD + 4 * i, offset);
    auth::write32(x.archive_body + batch::BODY_HEAD + 4 * count + 4 * i, i);
    auth::write32(x.archive_body + offset, length);
    for (uint32_t b = 0; b < length; ++b) x.archive_body[offset + 4 + b] = events[i].bytes[b];
  }
  g.sync();
}
#endif

