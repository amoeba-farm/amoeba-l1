// One turn: view synchronisation, drive_timeout, vote-first, the idle diagnostic, drive and actor_step.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
#if TC_VIEW_SYNC
// View synchronisation: the timeouts of this
// validator's view collected so far (accept_message, every one checked) come
// from MORE than a third of the weight, i.e. more than total - quorum, which
// the faulty weight never exceeds: at least one honest validator's view has
// failed, so this one times out too instead of waiting out its own back-off.
// A timeout only stops this validator voting in the view (record_vote); the
// timeout certificate that then forms at quorum weight moves everyone at once
// (advance) and the next leader proposes without a wait. Weight, not a count.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool view_join(const Actor<R,S,H,B,N,Bytes>& a) {
  const auto& safety=a.replica.stable.safety; uint64_t weight=0; uint32_t count=0;
  for (unsigned i=0;i<a.reports.count && i<N;++i) {
    const auto& p=a.reports.reports[i].report;
    if (p.statement.view!=safety.view || p.signature.signer>=N) continue;
    weight+=a.committee.weights[p.signature.signer]; ++count;
  }
#if defined(TC_BREAK_VS_JOIN_ANY)
  (void)weight; return count>=1;            // broken build: any one announcement
#elif defined(TC_BREAK_VS_COUNT)
  (void)weight; return 3*uint64_t(count)>N; // broken build: more than a third of the validators, not of the weight
#else
  (void)count; return a.committee.quorum && weight>a.committee.total-a.committee.quorum;
#endif
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Admission>
TC_FN void drive_timeout(Actor<R,S,H,B,N,Bytes>& a,uint64_t now,Admission admission) {
  auto& safety=a.replica.stable.safety;auto& command=a.scratch.command;
#if TC_VIEW_SYNC
  if (!safety.timeout_sent && view_join(a)) {
    zero_fill(command); command.kind = LOCAL_TIMEOUT;
    if (actor_stage(a, command, LOCAL, admission) == STAGED) ++a.view_joins;
    return;
  }
#endif
  // A view with nothing for its leader to do has not failed. The wait runs
  // only while this validator knows of work: a proposal in flight, a prepared
  // prefix not yet decided, or a pooled request that could run now.
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { bool wp; { TC_LANE_T(123, 0); wp = work_pending(a); } if (!wp) { a.view_started = now; return; } }  // words 123-125
#else
  if (!work_pending(a)) { a.view_started = now; return; }
#endif
  if (!safety.timeout_sent && elapsed(now, a.view_started, view_wait(a.base_wait, safety.failed_views))) {
    zero_fill(command); command.kind = LOCAL_TIMEOUT; actor_stage(a, command, LOCAL, admission);
  }
}
#if TC_VOTE_FIRST
// Whether drive would stage a vote (FOLLOW_PROPOSAL, PREPARE_CERTIFICATE, PRECOMMIT_CERTIFICATE) or a decision now: the
// same conditions as drive's own stagings below, read only.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool vote_first_due(const Actor<R,S,H,B,N,Bytes>& a) {
  const auto& r = a.replica; const auto& safety = r.stable.safety;
  if (a.error || r.recovering || r.journal.pending || r.output_ready || r.stable.halted || r.stable.stopped || a.catchup.active) return false;
#if TC_CORE_B_CHAIN
  if (a.learned_commit.count && a.decision_prepare.count &&
      a.decision_prepare.statement.view == a.learned_commit.statement.view + CBC_DEPTH &&
      a.learned_commit.statement.view > safety.decided.statement.view) return true;
  if (a.learned_prepare.count && a.learned_prepare.statement.view > tc_cbc_learned[a.link.identity & 7]) return true;
#else
  if (a.learned_commit.count && a.decision_prepare.count && a.learned_commit.statement.view == a.decision_prepare.statement.view &&
      equal(a.learned_commit.statement.node, a.decision_prepare.statement.node, 32) &&
      a.learned_commit.statement.view > safety.decided.statement.view) return true;
#endif
  if (!(safety.vote_mask & 1) && !safety.timeout_sent)
    for (unsigned i = 0; i < a.evidence_count; ++i) if (a.evidence[i].node.view == safety.view) return true;
  if ((safety.vote_mask & 1) && !(safety.vote_mask & 2) && a.learned_prepare.count &&
      a.learned_prepare.statement.view == safety.view && equal(a.learned_prepare.statement.node, safety.votes[0].node, 32)) return true;
  if ((safety.vote_mask & 2) && !(safety.vote_mask & 4) && a.learned_precommit.count &&
      a.learned_precommit.statement.view == safety.view && equal(a.learned_precommit.statement.node, safety.votes[0].node, 32)) return true;
  return false;
}
#endif
#if TC_IDLE_DIAG
// TC_IDLE_DIAG (diagnostic, off; record section 33): where a turn's time goes, by section, in clock64 cycles, per owner:
// [0..9] drive's sections (IDLE_MARK points), [10..19] the turn's finish (runtime.cu), [20] drive calls, [21] finish
// calls, [22] drive calls that staged nothing and left nothing pending (idle), [23] their cycles. One dispatch lane.
__device__ unsigned long long tc_idle_cyc[8][24];
__device__ long long tc_idle_last;
#define TC_IDLE_MARK(o,k) do { const long long n_ = clock64(); tc_idle_cyc[(o)&7][k] += n_ - tc_idle_last; tc_idle_last = n_; } while (0)
struct IdleScope {
  uint32_t o, k; long long t0;
  __device__ IdleScope(uint32_t owner, uint32_t calls_slot) : o(owner & 7), k(calls_slot) { t0 = tc_idle_last = clock64(); }
  __device__ ~IdleScope() { TC_IDLE_MARK(o, k == 20 ? 9 : 19); tc_idle_cyc[o][k] += 1; }
};
#else
#define TC_IDLE_MARK(o,k) do {} while (0)
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes, typename Admission = ScalarHistoryAdmission,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ void drive(Actor<R,S,H,B,N,Bytes>& a, uint64_t now, Admission admission = {},Execution execution={}) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(DRIVE);
#endif
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap_start();
#endif
#if TC_IDLE_DIAG
  IdleScope idle_scope_(a.link.identity, 20);
#endif
  auto& r = a.replica; auto& safety = r.stable.safety; auto& command = a.scratch.command;
  TC_CBC_GATE(a, 26);
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD
  coreb::lead_retire(a, safety.view);
#endif
#if TC_BODY_ASKS_HEADER
  // Asks for missing headers (accept_message): one a node a peer per WANT_HEADER_TICKS.
  for (uint32_t p = 0; a.want_pending && p < N; ++p) {
    if (!((a.want_pending >> p) & 1)) continue;
    a.want_pending &= ~(1u << p);
    if (equal(a.want_next[p], a.want_hash[p], 32) && now - a.want_at[p] < transport::WANT_HEADER_TICKS) continue;
    if (transport::want_header(a.link, p, a.want_next[p])) { copy32(a.want_hash[p], a.want_next[p]); a.want_at[p] = now; }
  }
#endif
  // The requests this turn took in, checked side by side and pooled in order
  // (intake_flush), before anything reads the pool; also when a record or an
  // output waits, as when each was pooled on arrival. False: the grid checks
  // them, and the turn calls drive again.
#if TC_VOTE_FIRST
  // TC_VOTE_FIRST (off): a vote or a decision drive would stage this call goes first;
  // the batch intake job (S1/S2, ~15 ms a batch on the grid) runs at the next call, not ahead of it. Only the order of
  // the two changes: the vote is staged exactly as below, and the batch is taken in right after.
  const bool vote_due = vote_first_due(a);
#else
  const bool vote_due = false;
#endif
#if TC_BATCH_PATH
  // The batch this turn was handed (and, S2, a commit's pool compaction), on the grid, before the
  // turn's frames are pooled: it arrived first (batch_intake.cuh). False: its job runs, drive again.
  if (!a.error && !r.recovering && !vote_due) {
    bool done;
#ifdef TC_DECISION_TIME
    { TC_DT_SPAN(INTAKE_BATCH); done = batch::step(a); }
#else
    done = batch::step(a);
#endif
    if (!done) { TC_CBC_GATE(a, 22); return; }
  }
#endif
#if TC_BATCH_WIRE
  // S3: a node whose reference runs the copy job just filled: its held message, taken again as it came.
  {
    uint32_t held_source = 0, held_length = 0; const uint8_t* held = nullptr;
    if (!a.error && !r.recovering && batch::wire_refeed(a, held_source, held, held_length)) {
      TC_CBC_GATE(a, 23);
      accept_message(a, held_source, held, held_length, admission, execution);
      return;
    }
  }
#endif
#if TC_CORE_B
  // Core B: a proposal held for its vote check, once its order root is made or this validator executed or decided more.
  {
    uint32_t held_source = 0, held_length = 0; const uint8_t* held = nullptr;
    if (!a.error && !r.recovering && coreb::refeed(a, held_source, held, held_length)) {
      TC_CBC_GATE(a, 21);
      accept_message(a, held_source, held, held_length, admission, execution);
      return;
    }
    if (!a.error && !r.recovering) {
      coreb::rvote_send(a);
#if TC_CB_CHAIN_RECEIPT_VOTES
      coreb::rolling_vote_drive(a);
#endif
      coreb::rcert_ask(a);
      coreb::timeline_tick(a);
    }
#if TC_CORE_B_AVAIL
    if (!a.error && !r.recovering) coreb::avail_drive(a);
#endif
  }
#endif
#if TC_JOBS_BESIDE
  // A job of this validator out beside the lease (batch_intake.cuh): its pool (INTAKE writes it, from the position the
  // lane's count ends at) and its decided state (CBEXEC writes it, the serial admission reads it) are the job's until
  // its answer is taken. The serial pool admission and a held window's rerun wait for it (the next drive after it).
  const bool job_out = batch::beside_mine(a);
  if constexpr (Execution::BATCHED_INTAKE)
    if (!a.error && !r.recovering && a.intake_count && !job_out && !intake_flush(a, execution)) { TC_CBC_GATE(a, 24); return; }
#else
  if constexpr (Execution::BATCHED_INTAKE)
    if (!a.error && !r.recovering && a.intake_count && !intake_flush(a, execution)) return;
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { TC_LANE_T(82, 0); actor_slot(a); }
#else
  actor_slot(a); // the held certificate's slot: never waits for, or on, the consensus journal
#endif
  TC_IDLE_MARK(a.link.identity, 1);
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD
  if (!a.error && !r.recovering && r.journal.pending && !r.output_ready) coreb_prepare_ahead(a);
#endif
  if (a.error || r.recovering || r.journal.pending || r.output_ready) { TC_CBC_GATE(a, 16); return; }
  // (c): a window this follower could not take whole, once what it waits on moved.
  // Not after a halt (nor a stop): accept_message refuses every fast-key
  // message then, and a held window is one (its head is the leader's Ed25519
  // signature). Held windows of the ended regime are let go at the first rerun
  // after the FALLBACK (another term: refused at their first leaf, not kept).
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
#if TC_JOBS_BESIDE
  { bool rr; { TC_LANE_T(85, 0); rr = r.stable.halted || r.stable.stopped || job_out || rerun_window(a,execution); } if (!rr) return; }
#else
  { bool rr; { TC_LANE_T(85, 0); rr = r.stable.halted || r.stable.stopped || rerun_window(a,execution); } if (!rr) return; }
#endif
#else
#if TC_JOBS_BESIDE
  if (!r.stable.halted && !r.stable.stopped && !job_out && !rerun_window(a,execution)) { TC_CBC_GATE(a, 17); return; }
#else
  if (!r.stable.halted && !r.stable.stopped && !rerun_window(a,execution)) return;
#endif
#endif
  TC_IDLE_MARK(a.link.identity, 2);
  if (actor_halt(a)) {
    // Halt evidence held: fast signing stops in every market of this
    // validator at once, before the HALT is durable (F7).
    if (a.halt_command.kind == HALT) halt_share_publish(a.share, a.halt_command);
    return;
  }
  // Halt evidence another market of this validator holds: journal the HALT
  // here too, with that evidence (its relation was decided in its market).
#if TC_IDLE_HALT
  if (a.share && word_set(&a.share->stop)) a.halt_zero = 0;  // halt_share_take may write halt_command
#endif
  if (a.share && word_set(&a.share->stop) && !r.stable.halted && !r.stable.stopped &&
      halt_share_take(a.share, a.halt_command)) {
    if (actor_stage(a, a.halt_command, LOCAL) == STAGED) return;
  }
  if (r.stable.stopped) return;
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(33);  // diagnostic laps in drive (batch path record 9.6)
#endif
  // Catch-up from a peer's journal: its records first, one a turn (halted:
  // Falcon-certified history only, catchup_certificate).
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { bool cd; { TC_LANE_T(88, 0); cd = catchup_drive(a, admission); } if (cd) return; }
#elif TC_CORE_B_CATCHUP
  TC_IDLE_MARK(a.link.identity, 3);
  if (coreb::cbc_drive(a, admission)) return;  // core B: its own catch-up in place of the journal path's
#else
  TC_IDLE_MARK(a.link.identity, 3);
  if (catchup_drive(a, admission)) { TC_CBC_GATE(a, 25); return; }
#endif
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(35);  // diagnostic laps in drive (batch path record 9.6)
#endif
  TC_IDLE_MARK(a.link.identity, 4);
  // The certificate held is made durable in the slot (actor_slot, any turn,
  // never in the consensus journal) or with the next DECISION; it is named only
  // once durable. Nothing checkpoint-timed is staged here (13 November): the
  // HELD record catch-up staged when halted or idle is not staged either.
  if (r.stable.halted) { pin_restore(a); actor_restart(a, now, admission); return; } // nothing on fast keys after a halt
  // A validator catching up signs nothing: it does not lead, vote or time out
  // until it has caught up (catchup_drive says when, by state).
  const bool catching_up = a.catchup.active;
#if TC_CORE_B
  (void)execution;
  TC_CBC_GATE(a, 19);
  if (!catching_up) coreb_base(a);  // core B: the leader executes nothing before it proposes
#elif defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { bool aw; { TC_LANE_T(91, 0); aw = catching_up || advance_window(a,execution); } if (!aw) return; }
#else
  if(!catching_up && !advance_window(a,execution))return; // Never gated on the previous prefix's voting phase.
#endif
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(37);  // diagnostic laps in drive (batch path record 9.6)
#endif
  TC_IDLE_MARK(a.link.identity, 5);
  if (a.error) return;
#if TC_CORE_B_CHAIN
  // Chained (note 2.2-2.3): a decision passed on by a peer (QC(g), QC(x)), then the newest certificate not yet learned,
  // each staged once (chain_learn in evaluate); x fetched first when not held. Both before any vote below.
  if (a.learned_commit.count && a.decision_prepare.count &&
      a.decision_prepare.statement.view == a.learned_commit.statement.view + CBC_DEPTH &&
      a.learned_commit.statement.view > safety.decided.statement.view) {
    if (find(r.history, a.decision_prepare.statement.node) == B) TC_FETCH_NOTE(a,8) fetch_history(a, a.decision_prepare.statement.node);
    else {
      zero_fill(command); command.kind = DECISION; cbc_copy(command.proof, a.learned_commit); cbc_copy(command.decision, a.decision_prepare);
      const bool carries = actor_attach_held(a, command, true);
      const uint64_t view = a.book.covered.view, regime = r.stable.regime;
      if (carries) ++a.held_attached;
      const auto st = actor_stage(a, command, NETWORK, admission);
      if (st == STAGED) {
        if (carries) { a.carried_view = view; a.carried_regime = regime; }
#if TC_CB_PREPARE_AHEAD
        coreb_prepare_ahead(a);
#endif
        return;
      }
      if (st == NO_CHANGE || st == REJECTED) a.learned_commit.count = 0;  // nothing it can move: let go
    }
  }
  if (a.learned_prepare.count && a.learned_prepare.statement.view > tc_cbc_learned[a.link.identity & 7]) {
    if (find(r.history, a.learned_prepare.statement.node) == B) TC_FETCH_NOTE(a,4) fetch_history(a, a.learned_prepare.statement.node);
    else {
      zero_fill(command); command.kind = PREPARE_CERTIFICATE; cbc_copy(command.proof, a.learned_prepare);
      const auto st = actor_stage(a, command, NETWORK, admission);
      if (st == STAGED || st == NO_CHANGE || st == REJECTED) tc_cbc_learned[a.link.identity & 7] = a.learned_prepare.statement.view;
      if (st == STAGED) {
#if TC_CB_PREPARE_AHEAD
        coreb_prepare_ahead(a);
#endif
        return;
      }
    }
  }
  if (false) {
#else
  if (a.learned_commit.count && a.decision_prepare.count &&
      a.learned_commit.statement.view == a.decision_prepare.statement.view &&
      equal(a.learned_commit.statement.node, a.decision_prepare.statement.node, 32)) {
#endif
    if (find(r.history, a.learned_commit.statement.node) == B) TC_FETCH_NOTE(a,8) fetch_history(a, a.learned_commit.statement.node);
    else {
      zero_fill(command); command.kind = DECISION; command.proof = a.decision_prepare; command.decision = a.learned_commit;
      const bool carries = actor_attach_held(a, command, true);
      const uint64_t view = a.book.covered.view, regime = r.stable.regime;
      if (carries) ++a.held_attached;
      if (actor_stage(a, command, NETWORK, admission) == STAGED) {
        if (carries) { a.carried_view = view; a.carried_regime = regime; }
        return;
      }
    }
  }
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(39);  // diagnostic laps in drive (batch path record 9.6)
#endif
  // A timeout certificate of this view or a later one moves this validator
  // on (spec 4.1, A1). No new-view round follows: the next proposal carries
  // the certificate itself.
  if (timeout_view(a.learned_timeout) + 1 >= safety.view) {
    zero_fill(command); command.kind = TIMEOUT_CERTIFICATE; command.reports = a.learned_timeout;
    auto staged = actor_stage(a, command, NETWORK, admission);
    if (staged == STAGED) return;
    // One that cannot move this validator (of the view before, entering
    // where it is) is let go of, not checked again at every step.
    if (staged == NO_CHANGE || staged == REJECTED) a.learned_timeout.count = 0;
  }
#if TC_NODISK
  // A rejoining validator (section 18): once its decided state is past the genesis and it is not catching up,
  // its KEY grant for the epoch after its decided one goes to every validator (again whenever that epoch
  // moves); once its key is in force it is an ordinary validator again.
  if (a.rejoining) {
    const uint32_t self = a.link.identity;
    if (key_in_force(a, safety.view)) {
      a.rejoining = 0; transport::erase(a.link, SLOT_NEW_VIEW);
#if defined(TC_TEST_KEY_REPLAY)
      // TEST ONLY: once in force, this validator grants a second key for the same epoch (a repeated epoch): its
      // root signs it, so only the epoch rule refuses it (replica.cuh key_epoch_on_chain).
      {
        uint8_t seed[32]; Sha256 h; sha_init(&h); sha_update(&h, a.hot.public_key, 32); sha_final(&h, seed);
        HotKey second; hot_fresh(a.private_key, a.committee.configuration, self, seed, second, a.receipt_scratch.hot);
        if (make_key_grant(a.committee, a.private_key, self, uint32_t(r.stable.key_epoch[self]), second.public_key,
                           HOT_RECEIPTS | HOT_VOTES, a.own_grant, a.scratch.crypto)) {
          auto w = start_message(a, KEY_MESSAGE); encode_key_grant(w, a.own_grant); emit(a, SLOT_NEW_VIEW, w);
        }
        crypto::ed25519::erase(&second, sizeof(second));
      }
#endif
    }
#if TC_ND_REJOIN_LIVE
    // TC_ND_REJOIN_LIVE: the grant goes out while catching up
    // too, as soon as a decision is known: a rejoiner that trails a loaded chain reached its head only when the load
    // ended, so its grant came after the last proposal and was never carried (four cards and the rig, 20 November).
    // The leader carries it in its next node with events (the carry above make_node).
    // Its epoch is its decided epoch + 1, sent again whenever that changes; a leader refuses one already used.
    else if (safety.decided.statement.view && self < N && !equal(a.hot.public_key, a.committee.hot[self], 32)) {
#else
    else if (!catching_up && safety.decided.statement.view && self < N && !equal(a.hot.public_key, a.committee.hot[self], 32)) {
#endif
      // (Once the own key is the decided one, only the view after its admitting node is left to wait out
      // (section 35): no grant for a further epoch.)
      const uint32_t epoch = uint32_t(r.stable.key_epoch[self]) + 1;
      if (a.own_grant_sent != epoch) {
        if (!make_key_grant(a.committee, a.private_key, self, epoch, a.hot.public_key, HOT_RECEIPTS | HOT_VOTES, a.own_grant, a.scratch.crypto)) {
          a.error = ACTOR_SIGNING; return;
        }
        auto w = start_message(a, KEY_MESSAGE); encode_key_grant(w, a.own_grant);
        if (!emit(a, SLOT_NEW_VIEW, w)) return;  // the slot a rejoining validator never announces a view in
        a.own_grant_sent = epoch;
      }
    }
  }
#endif
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(41);  // diagnostic laps in drive (batch path record 9.6)
#endif
  TC_IDLE_MARK(a.link.identity, 6);
  if (catching_up) return; // no vote, proposal or timeout while catching up
#if TC_HOLD_NEXT_PROPOSAL
  // The kept next-view proposal, once this validator is in its view: taken again as it came (accept_message,
  // every check). In a later view it is let go of.
  if (a.next_hold_len) {
    if (a.next_hold_view == safety.view) {
      const uint32_t length = a.next_hold_len; a.next_hold_len = 0; ++a.next_retried;
      accept_message(a, a.next_hold_source, a.next_hold, length, admission, execution);
      return;
    }
    if (a.next_hold_view < safety.view) { a.next_hold_len = 0; ++a.next_dropped; }
  }
#endif
#if TC_SETTLEMENT
  // A proposal held for its import row (accept_message): taken again, as it
  // came, once this validator's ring holds the row.
  if (a.import_hold_len && settle::ring_check(r.history.entries[0].execution.ring, a.import_hold_row.market, a.import_hold_row.op,
                                              a.import_hold_row.n, a.import_hold_row.value, a.import_hold_row.source,
                                              settle::row_account(a.import_hold_row)) != settle::RING_ABSENT) {
    const uint32_t length = a.import_hold_len; a.import_hold_len = 0; ++a.imports_retried;
    accept_message(a, a.import_hold_source, a.import_hold, length, admission, execution);
    return;
  }
#endif
#if TC_NODE_TIME
  // A proposal held as early (time_judge): taken again, as it came, once this
  // validator's clock has reached its time less the tolerance.
  if (a.time_hold_len) {
    uint64_t ns = 0, now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    if (clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, now) && now + a.time_p.tolerance_ms >= a.time_hold_t) {
#ifndef TC_BREAK_NT_HOLD_NEVER_RETRIED
      const uint32_t length = a.time_hold_len; a.time_hold_len = 0; ++a.time_retried;
      accept_message(a, a.time_hold_source, a.time_hold, length, admission, execution);
      return;
#endif
    }
  }
#endif
  if (!(safety.vote_mask & 1) && !safety.timeout_sent) {
    for (unsigned i = 0; i < a.evidence_count; ++i) if (a.evidence[i].node.view == safety.view) {
      zero_fill(command); command.kind = FOLLOW_PROPOSAL; command.proposal = a.evidence[i].proposal; command.proof = a.evidence[i].proof;
      command.reports = a.evidence[i].reports; command.decision = a.evidence[i].decision;
#if TC_CORE_B_CHAIN
      if (actor_stage(a, command, NETWORK, admission) == STAGED) { coreb::chain_vote_note(a, a.evidence[i].node); return; }
#else
      if (actor_stage(a, command, NETWORK, admission) == STAGED) return;
#endif
    }
  }
#if !TC_CORE_B_CHAIN
  if ((safety.vote_mask & 1) && !(safety.vote_mask & 2) && a.learned_prepare.count &&
      a.learned_prepare.statement.view == safety.view && equal(a.learned_prepare.statement.node, safety.votes[0].node, 32)) {
    zero_fill(command); command.kind = PREPARE_CERTIFICATE; command.proof = a.learned_prepare;
    if (actor_stage(a, command, NETWORK, admission) == STAGED) return;
  }
  if ((safety.vote_mask & 2) && !(safety.vote_mask & 4) && a.learned_precommit.count &&
      a.learned_precommit.statement.view == safety.view && equal(a.learned_precommit.statement.node, safety.votes[0].node, 32)) {
    zero_fill(command); command.kind = PRECOMMIT_CERTIFICATE; command.proof = a.learned_precommit;
    if (actor_stage(a, command, NETWORK, admission) == STAGED) return;
  }
#endif
  TC_IDLE_MARK(a.link.identity, 7);
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD && TC_CB_PREPARE_BEFORE_QC
  coreb_prepare_child(a);
#endif
#if TC_CORE_B
  // Core B (docs/consensus.md): one proposal a view, the leader's pooled requests in arrival order
  // (whole batches go as reference parts), its order root, and the newest result it executed. No execution first.
  TC_WHY(a.link.identity, 4, a.lead_view != safety.view ? 1u : r.stable.proposed.view == safety.view ? 2u :
         find(r.history, a.high.statement.node) >= B ? 3u : 0u);  // round trace only
  if (a.lead_view == safety.view && r.stable.proposed.view != safety.view && find(r.history, a.high.statement.node) < B) {
    TC_CBC_GATE(a, 11);
    auto parent = find(r.history, a.high.statement.node);
    zero_fill(command); command.kind = LEADER_PROPOSAL; command.proof = a.high;
    const bool first = regime_open(r.stable) && !a.high.count;
    if (a.high.statement.view + 1 != safety.view || first) command.reports = r.stable.latest_timeout;
#if !TC_CORE_B_CHAIN
    else if (a.high.count) command.decision = safety.decided;
#endif
    const uint32_t made = coreb::propose(a, command, safety.view, r.history.entries[parent].node);
    if (made == coreb::P_QUEUED_) return;
    if (made == coreb::P_READY_) {
      if (first) command.restart = a.fallback_command.restart;
      if (a.sunset_pending && !r.stable.regime && node_scheme(a.committee, r.history.entries[parent].node.id) != FALCON_ROOT) {
        command.node.sunset = 1; node_id(a.genesis.id, command.node, command.node.id); command.sunset = a.sunset_order;
      }
#if TC_NODISK
      for (unsigned v = 0; v < N; ++v) {
        if (!a.key_pending_valid[v]) continue;
        const auto& g = a.key_pending[v];
        if (g.epoch <= r.stable.key_epoch[v]) { a.key_pending_valid[v] = 0; continue; }
        if (g.epoch == key_epoch_on_chain(r.history, r.stable, r.history.entries[parent].node.id, v) + 1) {
          key_fields(command.node, g); node_id(a.genesis.id, command.node, command.node.id); command.key_grant = g; ++a.keys_carried;
          break;
        }
      }
#endif
      coreb::lead_note(a, command);       // its order root, under its final id (evaluate reads it)
      batch::wire_plan_node(a, command);  // S3: whole batches as reference parts
      auto result = actor_stage(a, command, LOCAL, admission);
      if (result == STAGED || result == WAITING_FOR_GPU) return;
    } else zero_fill(command);
  }
#else
  // One proposal a view, covering everything that was ready: it is made once
  // a pass over the pool has found nothing more that can run, or the window is
  // full. No timer and no minimum: a lone ready event is proposed after one pass.
  if (a.lead_view == safety.view && a.execution_ready && r.stable.proposed.view != safety.view &&
#if TC_NODE_TIME
      !a.stamp_stale &&  // no fresh clock at the stamp: no proposal (spec 1.4)
#endif
#if TC_NODE_TIME && TC_FORMAT_B && TC_MAKER_SLOTS
      (a.tentative_count + 1 >= H || a.window_ready || (a.tentative_count && stamp_aged(a))) &&  // an aged stamp cuts (section 8 item 1)
#elif TC_NODE_TIME
      (a.tentative_count == H || a.window_ready || (a.tentative_count && stamp_aged(a))) &&  // an aged stamp cuts (section 8 item 1)
#elif TC_FORMAT_B && TC_MAKER_SLOTS
      (a.tentative_count + 1 >= H || a.window_ready) &&
#else
      (a.tentative_count == H || a.window_ready) &&
#endif
#if TC_NODE_TIME && defined(TC_NT_TEST_HOOKS)
      (a.tentative_count || events_above(r.history, safety, a.high.statement.node) || a.nt_withheld) && !nt_lead_held(a)) {
#elif TC_ND_KEY_EMPTY
      // TC_ND_KEY_EMPTY (off, not adopted; record section 28): a pending KEY grant is carried even in a node with no
      // events (a chain that went idle still admits the key). Without it the grant rides the next node with events.
      (a.tentative_count || events_above(r.history, safety, a.high.statement.node) || nd_grant_pending(a))) {
#else
      (a.tentative_count || events_above(r.history, safety, a.high.statement.node))) {
#endif
    auto parent = find(r.history, a.high.statement.node);
    if (parent == B) { a.error = ACTOR_STATE; return; }
#if TC_BATCH_EXEC && defined(TC_DECISION_TIME)
    { TC_DT_SPAN(PROPOSE);  // S5's measurement: the whole proposal's building (events into the ring, leaves, node) as `propose`
#endif
    zero_fill(command); command.kind = LEADER_PROPOSAL; command.proof = a.high;
    // Justified directly (with the decision of the view before), or by the
    // timeout certificate that moved it here. A regime's first node (on the
    // base certificate, no timeout certificate yet in the regime) carries the
    // restart reports instead (below).
    const bool first = regime_open(r.stable) && !a.high.count;
    if (a.high.statement.view + 1 != safety.view || first) command.reports = r.stable.latest_timeout;
    else if (a.high.count) command.decision = safety.decided;
    command.count = a.tentative_count;
#if TC_STREAM_RING && TC_BATCH_WIRE
    // S3: the stream's events into the ring on the grid (batch::lead_copy: the first call queues the copy and
    // drive is called again after it). Full: the leader holds, as below.
    { const uint32_t lc = batch::lead_copy(a, command, safety.view);
      if (lc == batch::LC_QUEUED_) return;
      if (lc == batch::LC_REFUSED_) { zero_fill(command); ++a.ring_holds; return; } }
#elif TC_STREAM_RING
    // The stream's events into the ring, once. Full: the leader holds (no
    // proposal this turn; it proposes when the ring has room).
    if (!events_store(command.events, a.tentative_events, command.count)) { zero_fill(command); ++a.ring_holds; return; }
#if TC_BATCH_EXEC && TC_S5C_LEAF_RING
    // S5: the body leaves the window jobs made on the grid, into the ring's leaf cache, when they cover every event
    // of this stream (frag_plan then hashes none on the lane).
    {
      const uint32_t who = a.link.identity & (batch::IDS - 1);
      if (batch::tc_exec_serial[who] == a.tentative_serial && command.count <= batch::tc_exec_valid[who]) {
        for (unsigned i = 0; i < command.count; ++i) leaf_put(command.events, i, batch::tc_exec_leaves[who][i]);
        ++batch::tc_exec_counts[who][2]; batch::tc_exec_counts[who][3] += command.count;
      }
    }
#endif
#else
    for (unsigned i = 0; i < command.count; ++i) command.events[i] = a.tentative_events[i];
#endif
#if TC_S5A
    // S5a: the state root once a node, from the kept trees that followed every
    // event since they were last hashed (not the whole market, as make_node's
    // definition would hash it without a known root).
#if TC_LAZY_TENTATIVE
    lazy_settle(a);
#endif
    if (!a.tentative_root_known && auth::commitment_kept(a.tentative,a.genesis,a.tentative_root)) a.tentative_root_known = 1;
#endif
#if TC_MAKER_SLOTS
    if (!make_node(a.tentative, a.genesis, r.history.entries[parent].node, safety.view, command.node,
                   a.tentative_root_known ? a.tentative_root : nullptr, a.stream_section_hash)) { a.error = ACTOR_STATE; return; }
    command.section_len = a.stream_section_len;
    for (unsigned i = 0; i < a.stream_section_len; ++i) command.section[i] = a.stream_section[i];
    a.section_proposed = 1;
#else
    if (!make_node(a.tentative, a.genesis, r.history.entries[parent].node, safety.view, command.node,
                   a.tentative_root_known ? a.tentative_root : nullptr)) { a.error = ACTOR_STATE; return; }
#endif
#if TC_BATCH_RECEIPTS
    batch::receipts_queue(a, command.node.position, command.count, safety.view);  // S4: one receipt tree and signature a node
#endif
    // A regime's first node carries the reports this validator fell back with.
    if (first) command.restart = a.fallback_command.restart;
    // The sunset's order, entered at this node (spec 2.12, A7): bound in its
    // id; on a chain with no sunset node yet (one b_s a chain).
    if (a.sunset_pending && !r.stable.regime && node_scheme(a.committee, r.history.entries[parent].node.id) != FALCON_ROOT) {
      command.node.sunset = 1; node_id(a.genesis.id, command.node, command.node.id); command.sunset = a.sunset_order;
    }
#if TC_ND_CARRY_DIAG
    atomicAdd(&tc_nd_carry_diag[4], 1ull);
#endif
#if TC_NODISK
    // A pending KEY grant (section 18), carried when it is its validator's next epoch on this chain; one a node.
    // One already decided, or overtaken, is let go of.
    for (unsigned v = 0; v < N; ++v) {
      if (!a.key_pending_valid[v]) continue;
      const auto& g = a.key_pending[v];
#if defined(TC_TEST_KEY_REPLAY)
      // TEST ONLY (a Byzantine leader): once a grant this leader carried is decided, it carries it once more, in
      // its next node: an older grant replayed. Honest voters must refuse that node (key_epoch_on_chain).
      if (g.epoch <= r.stable.key_epoch[v] && a.key_pending_valid[v] == 1) {
        a.key_pending_valid[v] = 2; key_fields(command.node, g); node_id(a.genesis.id, command.node, command.node.id);
        command.key_grant = g; ++tc_nd_key_replayed[a.link.identity & 7]; break;
      }
#endif
      if (g.epoch <= r.stable.key_epoch[v]) { a.key_pending_valid[v] = 0; continue; }
#if TC_ND_CARRY_DIAG
      // Diagnostic (section 28): a pending grant at a proposal, the epoch on the parent's chain, the grant's epoch.
      { const uint32_t oc = key_epoch_on_chain(r.history, r.stable, r.history.entries[parent].node.id, v);
        atomicAdd(&tc_nd_carry_diag[0], 1ull); tc_nd_carry_diag[1] = oc; tc_nd_carry_diag[2] = g.epoch;
        if (g.epoch != oc + 1) atomicAdd(&tc_nd_carry_diag[3], 1ull); }
#endif
      if (g.epoch == key_epoch_on_chain(r.history, r.stable, r.history.entries[parent].node.id, v) + 1) {
        key_fields(command.node, g); node_id(a.genesis.id, command.node, command.node.id); command.key_grant = g; ++a.keys_carried;
        break;
      }
    }
#endif
#if TC_BATCH_EXEC && defined(TC_DECISION_TIME)
    }
#endif
#if TC_NODE_TIME
    const uint64_t stamp_t = command.node.time;  // read before staging (command is scratch)
#endif
#if TC_BATCH_WIRE
    batch::wire_plan_node(a, command);  // S3: the runs of this node that are whole batches (reference parts)
#endif
    auto result = actor_stage(a, command, LOCAL, admission);
#if TC_NODE_TIME
    if (result == STAGED || result == WAITING_FOR_GPU) {
      ++a.lead_proposals;
      // The stamp's age as this leader proposes it (section 8 item 1b).
      uint64_t ns = 0, ms = 0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
      if (clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms)) {
        const uint64_t age = ms > stamp_t ? ms - stamp_t : 0;
        if (age > a.lead_age_max) a.lead_age_max = age;
        ++a.lead_age_hist[age / 100 < 15 ? age / 100 : 15];
      }
    }
    if ((result == STAGED || result == WAITING_FOR_GPU) && !a.window_ready && a.tentative_count + 1 < H) ++a.time_age_cuts;
#endif
    if (result == STAGED || result == WAITING_FOR_GPU) return;
  }
#endif
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(43);  // diagnostic laps in drive (batch path record 9.6)
#endif
  TC_IDLE_MARK(a.link.identity, 8);
#if TC_BATCH_EXEC && defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { TC_LANE_T(120, 0); drive_timeout(a,now,admission); }  // diagnostic (batch path record 9.5): words 120-122, the test-count slots
#else
  drive_timeout(a,now,admission);
#endif
}
#if TC_NODE_TIME
// The receiver's clock for the frames it is about to receive (section 8 item 1b): a
// message's first-fragment receipt time is this (transport::receive), 0 without a
// fresh clock. Called by the owner before each receive.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void nt_receive_clock(Actor<R,S,H,B,N,Bytes>& a) {
  uint64_t ns = 0, ms = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  a.link.rx_clock_ms = clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms) ? ms : 0;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void actor_step(Actor<R,S,H,B,N,Bytes>& a, uint64_t now) {
  auto& r = a.replica;
  if (a.error || r.recovering) return;
  synchronize_view(a, now);
  if (!resume_output(a)) { transport::send(a.link,now); return; }
  if (r.output_ready) publish_output(a);
  // Incoming bytes may be dropped while a flush is pending, as on a busy
  // receiver; the sender's GPU retransmits them. There is no fake fsync here.
  if (!r.journal.pending && !r.output_ready && !a.error) {
    // Drain the ready ring instead of consuming one packet while several peers
    // each post one. A staged journal ends dispatch; retransmission covers any
    // receive loss while that actor waits for its opaque flush.
    for (unsigned drained = 0; drained < 4 && !r.journal.pending && !r.output_ready && !a.error; ++drained) {
      uint32_t source, size; const uint8_t* bytes; auto before = a.link.received_frames;
#if TC_NODE_TIME
      nt_receive_clock(a);
#endif
      const bool got = transport::receive(a.link, now, source, bytes, size);
      if (got) {
#if TC_NODE_TIME
        a.nt_rx_first_ms = a.link.ready_first_ms;
#endif
        if (accept_message(a, source, bytes, size)) ++a.accepted_messages;
        else { ++a.rejected_messages; ++a.source_rejections[source]; }
#if TC_CATCHUP_DIAG
        // Diagnostic: which kinds are refused (the header's kind word; 0: none).
        if (a.rejected_messages != tc_cu_diag[a.link.identity & 7][CU_LAST_REJECTED]) {
          tc_cu_diag[a.link.identity & 7][CU_LAST_REJECTED] = a.rejected_messages;
          wire::Reader hr{bytes, size, 0, true}; uint32_t k = 0;
          if (!read_header(hr, a.genesis.id, a.replica.stable.safety.market, k) || k > 15) k = 0;
          TC_CU(a, CU_REJECT_KIND + k);
        }
#endif
#if TC_NODE_TIME
        a.nt_rx_first_ms = 0;
#endif
        transport::consume(a.link);
      }
      if (!got && a.link.received_frames == before) break; // a bundle's part reads no frame
    }
    drive(a, now);
  }
  transport::send(a.link,now);
  if (a.link.failed) a.error = ACTOR_STATE;
}
