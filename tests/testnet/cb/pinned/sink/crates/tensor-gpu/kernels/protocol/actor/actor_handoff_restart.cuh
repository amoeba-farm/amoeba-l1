// The checkpoint hand-off (checkpoint_handoff), halt, restart, the slot journal (actor_slot*),
// actor_hold and sunset orders.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// The authority's side of the checkpoint hand-off (CheckpointSigner), in
// this validator's own turn: a finished signature is handed over at the first
// turn that finds it done, on `link`, which carries checkpoints alone (the
// runtime's checkpoint links). When that is depends on the worker's speed;
// what it can change is confined to checkpoints: the book, the checkpointed
// cursor, and on real divergence the halt evidence
// (checkpoints beside consensus). Then the newest committed node is
// requested, under the idle rule. `lease_signs`: no worker runs beside the
// lease (a host that launches only the step lease): a request is signed by
// the lease itself at once (HANDOFF_WAIT: the runtime signs, then runs the
// same turn again), so that checkpoints are made in every host.
// handoff-model: begin (tests/handoff_model.py compiles this text)
enum HandoffResult : uint32_t { HANDOFF_NONE, HANDOFF_WAIT };
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Link>
static __device__ __noinline__ HandoffResult checkpoint_handoff(Actor<R,S,H,B,N,Bytes>& a, Link& link, uint32_t slot,
                                                               bool lease_signs) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(CHECKPOINT);
#endif
  auto& w = a.signer; auto& r = a.replica;
  if (a.error || r.recovering) return HANDOFF_NONE;
  auto state = signer_state(w);
  if (state == SIGNER_SIGNED) {
    __threadfence(); // acquire: the result was written before SIGNED
    if (w.failed) { a.error = ACTOR_SIGNING; return HANDOFF_NONE; }
    if (!r.stable.stopped) hand_over(a, link, slot); // a stopped validator hands nothing over
    atomicExch(&w.state, SIGNER_IDLE); state = SIGNER_IDLE;
  }
  if (state == SIGNER_IDLE && !request_checkpoint(a)) return HANDOFF_NONE;
  return lease_signs ? HANDOFF_WAIT : HANDOFF_NONE; // requested, or being signed
}
// handoff-model: end
// Halt and stop (spec 2.11, steps 1 and 2). A stop first: Falcon equivocation
// proofs from roots of more than a third of the weight mean Falcon failed, and
// nothing more is signed until a person restarts the market. Otherwise halt
// evidence: checkpoints of more than a third of the weight on nodes not
// related to this validator's committed node. Each is journaled, and acts once
// durable. The halt implies the sunset (votes Falcon-only from then on) and is
// forwarded: the evidence goes to every peer and the client.
// Not built (spec step 3): the fallback to the newest checkpointed node, the
// restart new-view and the Falcon-only regime that follows. See the record.
#if TC_IDLE_HALT
__device__ unsigned long long tc_idle_halt_counts[4];  // fills skipped; TEST: skips checked zero, skips that were not
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool actor_halt(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica; auto& c = a.halt_command;
  if (r.recovering || r.journal.pending || r.output_ready || r.stable.stopped) return false;
  conflict_produce(a); // proofs from what it holds: only with halt evidence or halted (14 November)
#if TC_IDLE_HALT
  // halt_command is all zero already (see Actor::halt_zero): the fill is skipped, nothing else.
#if defined(TC_TEST_IDLE_HALT)
  // TEST ONLY: the skip is checked: every byte of the command it trusts to be zero, counted when one is not.
  if (a.halt_zero) { const uint8_t* q = reinterpret_cast<const uint8_t*>(&c); bool z = true;
    for (size_t i = 0; i < sizeof(c); ++i) z &= q[i] == 0;
    atomicAdd(&tc_idle_halt_counts[z ? 1 : 2], 1ull); }
#endif
  if (!a.halt_zero) zero_fill(c);
  atomicAdd(&tc_idle_halt_counts[0], a.halt_zero ? 1ull : 0ull);
  a.halt_zero = 1;
  uint64_t weight = 0; uint32_t counted = 0;
#else
  zero_fill(c); uint64_t weight = 0; uint32_t counted = 0;
#endif
  for (unsigned i = 0; i < N; ++i) if (a.conflict_valid[i]) {
    // The pair's header path when one is held (count 0 otherwise: the tree path's, unwalked).
    if (a.proof_valid[i]) c.paths.pairs[c.evidence_count / 2] = a.proofs[i].path;
    c.evidence[c.evidence_count++] = a.conflicts[i][0]; c.evidence[c.evidence_count++] = a.conflicts[i][1];
    weight += a.committee.weights[i]; counted |= 1u << i;
  }
  weight += stop_vote_pairs(r, a.committee, c, counted); // variant B: the Falcon vote pairs held (finding 12)
#if TC_IDLE_HALT
  if (c.evidence_count || c.vote_evidence_count) a.halt_zero = 0;
  if (halt_weight(a.committee, weight)) { a.halt_zero = 0; c.kind = STOP; return actor_stage(a, c, LOCAL) == STAGED; }
  if (r.stable.halted) return false;
  if (!a.halt_zero) zero_fill(c);
  a.halt_zero = 1; weight = 0;
#else
  if (halt_weight(a.committee, weight)) { c.kind = STOP; return actor_stage(a, c, LOCAL) == STAGED; }
  if (r.stable.halted) return false;
  zero_fill(c); weight = 0;
#endif
  for (unsigned i = 0; i < N; ++i)
    if (a.halt_latched[i]) { c.evidence[c.evidence_count++] = a.halt_evidence[i]; weight += a.committee.weights[i]; }
    else if (a.book.valid[i] && relation_to_committed(a.chain, r.history, a.book.held[i].node) == INCOMPARABLE) {
      c.evidence[c.evidence_count++] = a.book.held[i]; weight += a.committee.weights[i];
    }
#if TC_IDLE_HALT
  if (c.evidence_count) a.halt_zero = 0;
#endif
  if (!halt_weight(a.committee, weight)) return false;
  c.kind = HALT;
  // The evidence is forwarded once the HALT record is durable
  // (actor_acknowledge), as for STOP: not when it is only staged.
  return actor_stage(a, c, LOCAL) == STAGED;
}
#if TC_JOURNAL_GROUP
// Group commit (replica.cuh stage_append): at the end of the turn in
// which this validator staged a peer's proposal (STORE_PREFIX, its fence not handed to the
// storage helper yet), its PREPARE vote on it is appended to the same fence, so that one write
// and one fsync carry both. Only when drive, run right after that record's acknowledgement,
// would stage exactly this vote next: the same FOLLOW_PROPOSAL drive builds from the evidence,
// and none of what drive does first applies (halt evidence, a stop, catch-up, a decision to
// learn, a timeout certificate, a held proposal). Otherwise nothing happens here and the vote is
// staged after the acknowledgement, as without the switch. tc_group_counts: appended, declined.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void group_vote(Actor<R,S,H,B,N,Bytes>& a) {
  const uint32_t id = a.link.identity & 7;
  if (!tc_group_want[id]) return;
  tc_group_want[id] = 0;
  auto& r = a.replica; const auto& safety = r.stable.safety; const auto& e = a.pending_evidence;
#if TC_NODISK
  if (!key_in_force(a, safety.view)) return;  // as actor_stage: no vote without the key in force (section 18)
#endif
  bool ok = !a.error && !r.recovering && r.journal.pending && !r.output_ready && a.evidence_pending && e.kind == STORE_PREFIX &&
            !r.stable.halted && !r.stable.stopped && !a.catchup.active && !(a.share && word_set(&a.share->stop)) &&
            e.node.view == safety.view && !(safety.vote_mask & 1) && !safety.timeout_sent &&
            // drive stages a timeout certificate first only when it holds one that can move it
            // (an empty one is refused there, NO_CHANGE / REJECTED, and drive goes on)
            !(a.learned_timeout.count && timeout_view(a.learned_timeout) + 1 >= safety.view);
  // A decision drive would stage first (one newer than the decided one, or another node).
  if (ok && a.learned_commit.count && a.learned_commit.statement.view >= safety.decided.statement.view &&
      !(a.learned_commit.statement.view == safety.decided.statement.view &&
        equal(a.learned_commit.statement.node, safety.decided.statement.node, 32))) ok = false;
#if TC_CORE_B_CHAIN
  // Chained: a certificate drive would learn first.
  if (ok && a.learned_prepare.count && a.learned_prepare.statement.view > tc_cbc_learned[a.link.identity & 7]) ok = false;
#endif
  // Halt evidence of any kind (actor_halt's sources).
  for (unsigned i = 0; ok && i < N; ++i)
    if (a.conflict_valid[i] || a.halt_latched[i] || r.vote_pair_valid[i] ||
        (a.book.valid[i] && relation_to_committed(a.chain, r.history, a.book.held[i].node) == INCOMPARABLE)) ok = false;
#if TC_SETTLEMENT
  if (a.import_hold_len) ok = false;
#endif
#if TC_NODE_TIME
  if (a.time_hold_len) ok = false;
#endif
  // drive votes on the first stored proposal of the view: this one only if it is the only one.
  for (unsigned i = 0; ok && i < a.evidence_count; ++i) if (a.evidence[i].node.view == safety.view) ok = false;
  if (ok) {
    auto& command = a.scratch.command;
    zero_fill(command); command.kind = FOLLOW_PROPOSAL; command.proposal = e.proposal; command.proof = e.proof;
    command.reports = e.reports; command.decision = e.decision;
    ok = stage_append(r, a.genesis, a.committee, command, a.scratch);
#if TC_CORE_B_CHAIN
    if (ok) coreb::chain_vote_note(a, e.node);
#endif
  }
  ++tc_group_counts[id][ok ? 0 : 1];
}
#endif
// A halted validator restarts on Falcon only (spec 2.11 step 3; the fallback
// review's finding 5): it journals its restart report (RESTART, then the
// Falcon-signed report leaves) and collects the others'. It never falls back
// on a point it computed for itself: it falls back on a regime's first
// proposal (accept_message stages FALLBACK from one), or, holding a quorum,
// as the leader of the first view v (v = highest reported view + 1, led by
// leader(v)) before making that proposal. If v's leader is silent for a view
// wait, the leader of the view after it proposes there (still above every
// reported view), and so on. If the reports show Falcon failed, it stops
// for good (STOP).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Admission>
static __device__ __noinline__ void actor_restart(Actor<R,S,H,B,N,Bytes>& a, uint64_t now, Admission admission) {
  auto& r = a.replica; auto& st = r.stable; auto& command = a.scratch.command;
  if (!st.restarted) {
    zero_fill(command); command.kind = RESTART; command.restart.count = 1;
    make_restart(command.restart.reports[0], a.book, a.chain, r.history, st.safety.committed, a.own_valid ? &a.own : nullptr,
                 st.safety.market, a.link.identity, st.regime, regime_base(st), st.safety.view,
                 held_journaled(r) ? &r.held : nullptr, held_journaled(r));
    actor_stage(a, command, LOCAL, admission); return;
  }
  bool attempt = a.fallback_pending, leading = false;
  if (!attempt && a.restarts.count) {
    uint64_t weight = 0, highest = 0;
    for (unsigned i = 0; i < a.restarts.count; ++i) {
      weight += a.committee.weights[a.restarts.reports[i].signer];
      if (a.restarts.reports[i].view > highest) highest = a.restarts.reports[i].view;
    }
    if (weight >= a.committee.quorum && highest < UINT64_MAX - 1 - a.first_skips) {
      if (!a.restart_wait_since) a.restart_wait_since = now;
      if (elapsed(now, a.restart_wait_since, view_wait(a.base_wait, st.safety.failed_views + a.first_skips))) {
        a.restart_wait_since = now; ++a.first_skips;
      }
      const uint64_t v = highest + 1 + a.first_skips;
      if (leader<N>(v) == a.link.identity && v > st.safety.view &&
          (a.restarts.count != a.restarts_tried || a.regime_first != v ||
           (a.first_wanting && find(r.history, a.first_want) < B))) {
        attempt = true; a.regime_first = v; a.first_wanting = 0; leading = true;
        zero_fill(a.fallback_command); a.fallback_command.kind = FALLBACK; a.fallback_command.restart = a.restarts;
        a.fallback_command.first_view = v; a.fallback_command.root = fallback_root(a);
      }
    }
  }
  if (!attempt) return;
  a.restarts_tried = a.restarts.count;
  auto result = actor_stage(a, a.fallback_command, LOCAL, admission);
  if (result == STAGED) return;
  // F's history missing: fetch the highest node a reported certificate names
  // that this tree lacks (it comes back checked by certificate and
  // re-execution: certified_fetch).
  {
    // F itself when the FALLBACK named it (evaluate_fallback: the reports'
    // highest certified node), else the highest node a reported checkpoint
    // names. Until 13 November it was always the latter: a checkpoint on a
    // forked child of F (scenario 11: on X), which the parent walk never
    // brought back once F was in, so the first view's leader waited for it for
    // ever and the regime began a view wait later (measured: the first node in
    // view 5, the reports' highest view 3, validator 3's first_want never held
    // from lease 400 to 4,100).
    const uint8_t* want = nullptr;
    if (r.fallback_wanted_valid && find(r.history, r.fallback_wanted) == B) want = r.fallback_wanted;
    for (unsigned i = 0; i < a.fallback_command.restart.count && !want; ++i) {
      const Node* best = nullptr;
      for (unsigned j = 0; j < a.fallback_command.restart.count; ++j) {
        const auto& q = a.fallback_command.restart.reports[j].certificate;
        for (unsigned k = 0; k < q.count && k < N; ++k)
          if (find(r.history, q.checkpoints[k].node.id) == B && (!best || q.checkpoints[k].node.view > best->view)) best = &q.checkpoints[k].node;
      }
      if (best) want = best->id;
      break;
    }
    r.fallback_wanted_valid = 0;
    if (want) {
      uint8_t id[32]; copy32(id, want);
      TC_FETCH_NOTE(a,7) fetch_history(a, id, true);
      // As the first view's leader: try again once it is here (see first_wanting).
      if (leading) { a.first_wanting = 1; copy32(a.first_want, id); }
    }
  }
  // One report can make the whole set fail (a Byzantine view of UINT64_MAX, a
  // report that does not verify): try the set without each one in turn, so a
  // quorum of honest reports restarts whatever one other says (review of
  // 768b716a, finding 8). The proofs of a Falcon failure are kept from the
  // full set's attempt.
  if (!r.falcon_failed && !a.fallback_pending && a.restarts.count > 1) {
    const uint32_t failed = r.falcon_failed;
    const uint64_t v = a.fallback_command.first_view; const Node root = a.fallback_command.root;
    for (unsigned skip = 0; skip < a.restarts.count && result != STAGED; ++skip) {
      auto& c = a.fallback_command; zero_fill(c); c.kind = FALLBACK; c.first_view = v; c.root = root;
      restart_without(a.restarts, skip, c.restart);
      result = actor_stage(a, c, LOCAL, admission);
    }
    if (result == STAGED) return;
    r.falcon_failed = failed;
  }
  a.fallback_pending = 0;
  if (r.falcon_failed) {
    // Falcon failed: stop for good, with the proofs the reports carried (and,
    // under variant B, the Falcon vote pairs held: finding 12).
    auto& c = a.halt_command; zero_fill(c); c.kind = STOP; c.evidence_count = r.proofs.count;
#if TC_IDLE_HALT
    a.halt_zero = 0;
#endif
    uint32_t counted = 0;
    for (unsigned i = 0; i < r.proofs.count; ++i) { c.evidence[i] = r.proofs.evidence[i]; counted |= 1u << r.proofs.evidence[i].signer; }
    stop_vote_pairs(r, a.committee, c, counted);
    if (c.evidence_count || c.vote_evidence_count) actor_stage(a, c, LOCAL, admission);
  }
}
// The book's cover is a certificate of this regime newer than the journaled
// one: journal it (HELD) before any checkpoint names it (review finding 1).
// The certificate to journal, if the book's cover is newer than the one
// journaled: put in `command.restart.reports[0].certificate` (count 1).
// `record`: for a DECISION record of the consensus journal. "Newer" is then
// against the certificate that journal last carried (carried_view), not the
// one held: the slot (actor_slot) makes nearly every cover durable before the
// next decision, and a DECISION that carried only what the slot had not yet
// taken left the journal with almost no Falcon certificates, so a peer
// catching up from it below its Falcon floor found none inside its 16-entry
// executor and never committed (measured natively, 14 November: validator 2
// held at genesis, released, stayed at position 0 while the others finished).
// The record is one consensus already stages; only its payload grows.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool actor_attach_held(Actor<R,S,H,B,N,Bytes>& a, Command<N,H>& command, bool record = false) {
  auto& r = a.replica; const auto& st = r.stable; uint8_t id[32];
  command.restart.count = 0;
  held_id(a.book, regime_base(st), id);
  if (zero32(id)) return false;
  if (record) {
    if (a.carried_view && a.carried_regime == st.regime && a.carried_view >= a.book.covered.view) return false;
  } else {
    auto* journaled = held_journaled(r);
    if (journaled && (equal(journaled->id, id, 32) || journaled->view >= a.book.covered.view)) return false;
  }
  auto& report = command.restart.reports[0];
  make_restart(report, a.book, a.chain, r.history, st.safety.committed, nullptr, st.safety.market, a.link.identity,
               st.regime, regime_base(st), st.safety.view);
  if (!report.certificate.count) return false;
  command.restart.count = 1; return true;
}
// The slot (fallback.cuh, HeldSlot): when the book's cover is newer than the
// certificate held and no copy waits, stage one. Any turn, halted or not:
// nothing consensus reads changes until the host acknowledges it, and the
// consensus journal is not touched.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void actor_slot(Actor<R,S,H,B,N,Bytes>& a) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(JOURNAL);
#endif
  auto& s = a.slot; auto& r = a.replica; auto& command = a.scratch.command;
  if (s.copy.pending || r.recovering || r.stable.stopped || a.error) return;
  if (!actor_attach_held(a, command)) return;
  const auto& q = command.restart.reports[0].certificate;
  wire::Writer w{a.scratch.encoded, Bytes, 0, true}; wire::encode(w, q);
  s.copy.stable.sequence = s.counter; held_slot_domain(s.copy.stable.hash);
  if (!w.ok || !journal::stage(s.copy, HELD, a.scratch.encoded, w.used)) { a.error = ACTOR_ENCODING; return; }
  ++s.counter; s.staged = q; s.staged_node = a.book.covered; command.restart.count = 0;
}
// The host wrote the waiting copy at its offset and flushed it.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool actor_slot_ack(Actor<R,S,H,B,N,Bytes>& a, const journal::Ack& ack) {
  auto& s = a.slot;
  if (!journal::acknowledge(s.copy, ack)) return false;
  s.durable = ack.sequence; ++a.held_slotted;
  (void)held_offer(a.replica, s.staged, s.staged_node);
  return true;
}
// The byte offset of the copy waiting (the host writes it there).
template<uint32_t N,uint32_t Bytes> TC_FN uint64_t held_slot_offset(const HeldSlot<N,Bytes>& s) {
  return (s.copy.expected.sequence & 1) * uint64_t(held_copy_bytes<Bytes>());
}
// After the journal's replay: the slot's bytes as the host read them back
// (both copies; short or empty is allowed). Returns the copy taken (its
// counter) or 0. Never trusted: each copy is checked as a framed record and
// its certificate verified; held_offer takes it only if newer than what the
// replayed DECISION records hold.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint64_t actor_slot_load(Actor<R,S,H,B,N,Bytes>& a, const uint8_t* bytes, uint64_t length) {
  auto& s = a.slot; auto& r = a.replica; constexpr uint64_t C = held_copy_bytes<Bytes>();
  auto& q = a.scratch.command.restart.reports[0].certificate;
  uint64_t best = 0; Node m = {}, best_node = {};
  for (unsigned k = 0; k < 2; ++k) {
    if (length <= k * C) continue;
    const uint8_t* b = bytes + k * C; const uint64_t available = length - k * C < C ? length - k * C : C;
    if (available < journal::HEADER_BYTES) continue;
    const uint64_t sequence = auth::read64(b + 72);
    if (!sequence || (sequence & 1) != k) continue;
    journal::Cursor prior; prior.sequence = sequence - 1; held_slot_domain(prior.hash);
    journal::RecordView view;
    if (journal::read(b, available, Bytes, s.copy.identity, prior, view) != journal::RECORD || view.kind != HELD) continue;
    wire::Reader reader{view.payload, view.length, 0, true}; wire::decode(reader, q);
    if (!reader.end() || !q.count || q.count > N) continue;
    if (!verify_checkpoint_certificate(a.committee, r.stable.safety.market, q, m, a.scratch.crypto)) continue;
    if (sequence > s.counter) s.counter = sequence;   // the next copy goes to the other offset
    if (sequence > best) { best = sequence; s.staged = q; best_node = m; }
  }
  s.copy.pending = 0;
  if (!best) return 0;
  s.durable = best; s.staged_node = best_node;
  (void)held_offer(r, s.staged, s.staged_node);
  return best;
}
// A HELD record of its own: no longer staged (13 November; the slot replaces
// it, actor_slot). Kept for the broken build `idle-held-record`
// (tests/consensus_mutations.py), which stages it again when idle and must be
// caught by the six schedules' record-count comparison. The history: since 12
// November it was staged only when the validator was halted or had no
// consensus work (work_pending):
// a record staged when a checkpoint happened to arrive blocked the validator
// until its acknowledgement at a point the checkpoint hand-over schedule
// chose, and the 202-order runs certified different histories under
// different schedules (record). While there is work, the certificate rides in
// the validator's next DECISION record instead (actor_attach_held).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Admission>
static __device__ __noinline__ bool actor_hold(Actor<R,S,H,B,N,Bytes>& a, Admission admission) {
  auto& command = a.scratch.command; zero_fill(command); command.kind = HELD;
  if (!actor_attach_held(a, command)) return false;
  if (actor_stage(a, command, LOCAL, admission) != STAGED) return false;
  ++a.held_alone; return true;
}
// The sunset's order (spec 2.12, A7), handed to this validator: v1 votes of
// the Falcon roots from a quorum. As leader it enters the order in its next
// node; the switch follows that node's commit. Refused unless valid.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool actor_order_sunset(Actor<R,S,H,B,N,Bytes>& a, const SunsetOrder<N>& order) {
  if (!verify_sunset(a.committee, a.replica.stable.safety.market, order, a.scratch.crypto)) return false;
  a.sunset_order = order; a.sunset_pending = 1; return true;
}
