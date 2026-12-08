// accept_message: every incoming message kind, checked and staged.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes, typename Admission = ScalarHistoryAdmission,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ bool accept_message(Actor<R,S,H,B,N,Bytes>& a, uint32_t source,
                                                  const uint8_t* bytes, uint32_t length, Admission admission = {},Execution execution={}) {
  wire::Reader reader{bytes, length, 0, true}; uint32_t kind = 0;
  auto& r = a.replica; auto& safety = r.stable.safety; auto& crypto = a.scratch.crypto;
  if (source > N || !read_header(reader, a.genesis.id, safety.market, kind)) return false;
  // After a halt no fast-key message is collected or acted on; checkpoints
  // (Falcon), requests, history fetches, restart reports and a regime's first
  // proposal (which carries the restart reports) still are. Catch-up messages
  // too: a halted validator still serves its journal and catches up on
  // Falcon-certified history only (catchup_certificate).
  if ((r.stable.halted || r.stable.stopped) && kind != CHECKPOINT_MESSAGE && kind != CONFLICT_MESSAGE && kind != REQUEST && kind != FETCH_HISTORY &&
      kind != JOURNAL_REQUEST && kind != JOURNAL_RECORD && kind != NOT_KEPT &&
      !(r.stable.halted && !r.stable.stopped && (kind == RESTART_MESSAGE || kind == COMMAND_MESSAGE))) return false;
#if TC_NODISK
  if (kind == KEY_MESSAGE) {
    // A rejoining validator's KEY grant (section 18): checked (its root's signature, a key no one holds, the
    // epoch after its decided one here) and kept for the next node this validator leads. Its own: ignored.
    KeyGrant grant; decode_key_grant(reader, grant);
#if defined(TC_TEST_KEY_REPLAY)
    // TEST ONLY: a Byzantine leader keeps a grant of an epoch already decided, too (carried once: the drive below).
    const bool epoch_ok = grant.epoch <= r.stable.key_epoch[grant.validator] + 1;
#else
    const bool epoch_ok = grant.epoch == r.stable.key_epoch[grant.validator] + 1;
#endif
    if (!reader.end() || source >= N || grant.validator != source || grant.validator == a.link.identity ||
        !epoch_ok || !key_grant_valid(a.committee, grant, crypto)) { ++a.key_msgs_refused; return false; }
    a.key_pending[grant.validator] = grant; a.key_pending_valid[grant.validator] = 1; ++a.key_msgs_taken;
    return true;
  }
#endif
  if (kind == RESTART_MESSAGE) {
    auto& report = a.scratch.command.restart.reports[0]; wire::decode(reader, report);
    if (!reader.end() || source >= N || report.signer != source) return false;
    const auto& st = r.stable;
    if (!st.halted || report.market != safety.market || report.regime != st.regime ||
        !equal(report.base, regime_base(st), 32)) return true; // not this regime's restart: nothing to do
    for (unsigned i = 0; i < a.restarts.count; ++i) if (a.restarts.reports[i].signer == report.signer) return true;
    if (!restart_signature_valid(a.committee, report, crypto)) return false;
    ++a.restarts_received; restart_keep(a, report); return true;
  }
  if (r.stable.halted && kind == COMMAND_MESSAGE) {
    auto& command = a.scratch.command;
#if TC_PROPOSAL_FRAGMENTS
    {
      const auto fed = source < N ? feed(a.assembly[source], reader.data + reader.used, reader.size - reader.used, a.scratch.frag)
                                  : uint32_t(FEED_NONE);
      if (fed == FEED_HELD) return true;
      if (fed == FEED_REFUSED) { ++a.frag_refused; return false; }
      if (fed == FEED_COMPLETE) { copy_command(command, a.assembly[source].cmd); ++a.frag_complete; }
      else { decode_command(reader, command); if (!reader.end()) return false; }
      if (command.kind != STORE_PREFIX) return false;
    }
#else
    decode_command(reader, command);
    if (!reader.end() || command.kind != STORE_PREFIX) return false;
#endif
    // A regime's first proposal (rule 3: any valid one): this validator falls
    // back on it, to its own Pm, with its reports and view (drive stages
    // FALLBACK; the proposal itself is stored and voted for under the new
    // regime when it is retransmitted). F's history is fetched if missing.
    if (command.restart.count && !command.proof.count) {
      if (a.fallback_pending) return false;
      zero_fill(a.fallback_command); a.fallback_command.kind = FALLBACK; a.fallback_command.restart = command.restart;
      a.fallback_command.first_view = command.node.view; a.fallback_command.root = fallback_root(a);
      if (find(r.history, command.node.parent) == B) fetch_parent(a, command.node, command.count, false);
      a.fallback_pending = 1; return true;
    }
    // A history response: checked against a Falcon certificate and by
    // re-execution only (finding 9); every fast-key message stays refused.
    return certified_fetch(a, command, admission);
  }
  if (kind == REQUEST) {
#if TC_S5C_REQUEST_SEEN
    { const uint8_t* id = ready_message_id(a);
#ifndef TC_BREAK_S5C_REQUEST_SEEN
      if (id && seen_has(a, id)) { ++a.seen_drops; return true; } // held already: nothing to do
#else
      if (id && a.seen_count) { ++a.seen_drops; return true; } // broken build: any request dropped once one was held
#endif
    }
#endif
    wire::decode(reader, a.request); if (!reader.end()) return false;
    if constexpr (Execution::BATCHED_INTAKE) return intake_request(a, a.request, source);
    else return add_request(a, a.request);
  }
  if (kind == FETCH_HISTORY) {
    uint8_t id[32], base[32]; reader.bytes(id, 32);
    // A validator's fetch also names its committed node and position.
    bool has_base = false; uint64_t base_position = 0;
    if (reader.ok && reader.used < reader.size) { reader.bytes(base, 32); base_position = reader.u64(); has_base = true; }
    if (!reader.end()) return false;
    for (unsigned i = 0; i < a.evidence_count; ++i) if (equal(a.evidence[i].node.id, id, 32)) {
      // An unsigned availability request grants no authority. The response is
      // the original leader-signed proposal and complete authenticated events.
      // Each requester owns a response slot. A Byzantine request stream cannot
      // continually replace another peer's in-flight availability response.
      return emit_command(a, ACTOR_SLOTS+H+source, a.evidence[i], uint64_t(1)<<source);
    }
#if TC_STREAM_RING
    // A settled node whose events the stream ring has passed is not held (as one past the B newest).
    for (unsigned i = 0; i < a.settled_count; ++i) if (equal(a.settled[i].node.id, id, 32) && span_held(a.settled[i]))
      return emit_command(a, ACTOR_SLOTS+H+source, a.settled[i], uint64_t(1)<<source);
#else
    for (unsigned i = 0; i < a.settled_count; ++i) if (equal(a.settled[i].node.id, id, 32))
      return emit_command(a, ACTOR_SLOTS+H+source, a.settled[i], uint64_t(1)<<source);
#endif
    // Not held. If the requester's committed node is older than anything this
    // validator keeps (it holds no node that extends it, and its own committed
    // node is ahead), say so: the requester catches up from a journal.
    if (has_base && source < N && !serves_after(a, base) && committed_position(a) != UINT64_MAX &&
        committed_position(a) > base_position) {
      auto w = start_message(a, NOT_KEPT); w.bytes(id, 32); w.bytes(base, 32);
      return emit(a, ACTOR_SLOTS+H+source, w, uint64_t(1)<<source);
    }
    return true;
  }
  if (kind == JOURNAL_REQUEST) return serve_journal(a, source, reader);
  if (kind == NOT_KEPT) {
    uint8_t id[32], base[32]; reader.bytes(id, 32); reader.bytes(base, 32);
    if (!reader.end() || source >= N) return false;
    ++a.catchup.not_kept;
    // Only a refusal about this validator's committed node as it is now.
    if (!equal(base, safety.committed, 32)) return true;
#if TC_CATCHUP_DIAG
    if (!a.catchup.active) TC_CU(a, CU_START_NOT_KEPT);
#endif
    catchup_start(a); return true;
  }
#if TC_CATCHUP_BULK
  if (kind == JOURNAL_RECORD && source < N) {
    // A peer's bulk answer: each record taken as a one-record answer was, in order; the first not taken (busy
    // staging, a refused record) ends it (what is left is asked for again); then one request.
    uint8_t base[32]; reader.bytes(base, 32); const uint32_t count = reader.u32();
    if (!reader.ok || count > TC_CATCHUP_BULK_MAX) return false;
    bool all = true; uint32_t taken = 0;
    tc_catchup_batch = 1;
    for (uint32_t k = 0; k < count && all; ++k) {
      const uint64_t sequence = reader.u64(); const uint32_t record_kind = reader.u32(), length = reader.u32();
      if (!reader.ok || length > reader.size - reader.used) { all = false; break; }
      const uint8_t* payload = reader.data + reader.used; reader.used += length;
      all = catchup_record(a, source, sequence, record_kind, payload, length); if (all) ++taken;
    }
    tc_catchup_batch = 0;
    atomicAdd(&tc_catchup_bulk_counts[2], 1ull); atomicAdd(&tc_catchup_bulk_counts[3], (unsigned long long)taken);
    catchup_request(a);
    return all;
  }
#endif
  if (kind == JOURNAL_RECORD) {
    uint8_t base[32]; reader.bytes(base, 32); const uint64_t sequence = reader.u64();
    const uint32_t record_kind = reader.u32(), length = reader.u32();
    if (!reader.ok || length != reader.size - reader.used) return false;
    return catchup_record(a, source, sequence, record_kind, reader.data + reader.used, length);
  }
  if (source >= N) return false;
  // One receipt a message (kind 7) is the old form: refused (docs/receipts.md).
  if (kind == TENTATIVE_MESSAGE) return false;
  if (kind == TENTATIVE_WINDOW_MESSAGE) return accept_window(a,reader,execution);
#if TC_S5C_WINDOW_ACK
  if (kind == WINDOW_HELD) return accept_window_held(a, source, reader);
#endif
  if (kind == CHECKPOINT_MESSAGE) return accept_checkpoint(a, reader);
  if (kind == CONFLICT_MESSAGE) return accept_conflict(a, reader);
  if (kind == NEW_VIEW_MESSAGE) {
    // A timeout (spec 4.1, A1): the signed statement and the certificate it
    // names, then the sender's highest timeout certificate. A higher timeout
    // certificate is adopted whatever the timeout's own view: it is what moves
    // a validator that fell behind.
    wire::decode(reader, a.parsed_report); decode_reports(reader, a.parsed_timeout);
    if (!reader.end()) return false;
    bool useful = false;
    auto carried = timeout_view(a.parsed_timeout);
    if (carried + 1 >= safety.view && carried > timeout_view(a.learned_timeout)) {
      Statement high;
      if (a.parsed_timeout.reports[0].report.statement.market != safety.market ||
          !timeout_certificate(a.committee, r.history.genesis, a.parsed_timeout, high, crypto)) return false;
      a.learned_timeout = a.parsed_timeout; useful = true;
    }
    auto result = collect_report(a.committee, r.history.genesis, TIMEOUT, safety.view, a.reports, a.parsed_report, crypto);
    if (result == ADDED) {
      uint64_t weight = 0;
      for (unsigned i = 0; i < a.reports.count; ++i) weight += a.committee.weights[a.reports.reports[i].report.signature.signer];
      if (weight >= a.committee.quorum && timeout_view(a.learned_timeout) < safety.view) {
        // Every timeout in it was checked as it was collected.
        a.learned_timeout = a.reports;
        auto& command = a.scratch.command; zero_fill(command); command.kind = TIMEOUT_CERTIFICATE; command.reports = a.reports;
        emit_command(a, SLOT_TIMEOUT_QC, command);
      }
    }
    return useful || result == ADDED || result == DUPLICATE;
  }
  if (kind == VOTE_MESSAGE) {
    wire::decode(reader, a.parsed_vote); auto& vote = a.parsed_vote;
    if (!reader.end() || vote.statement.view != safety.view || vote.statement.market != safety.market ||
        vote.statement.phase < PREPARE || vote.statement.phase > COMMIT) return false;
#if TC_CORE_B_CHAIN
    if (vote.statement.phase != PREPARE) return false;  // chained: one vote kind
#endif
    auto& qc = a.votes[vote.statement.phase-1];
#if TC_VOTE_AUDIT
    if ((safety.vote_mask & 1) && !equal(vote.statement.node, safety.votes[0].node, 32))
      ++tc_audit_foreign_votes[a.link.identity & 7][vote.signature.signer & 7];
#endif
    // Falcon equivocation by votes (spec 2.11, finding 12): a signer's vote for
    // another node than the one it already gave here, both Falcon, is kept
    // with that one as a proof (in both variants; counted under B only).
    if ((safety.vote_mask & 1) && !equal(vote.statement.node, safety.votes[0].node, 32) && qc.count &&
        vote.signature.signer < N && !r.vote_pair_valid[vote.signature.signer]) {
      uint32_t kept = 0;
      if (collect(a.committee, qc, vote, crypto, &r.vote_pairs[vote.signature.signer], &kept) == CONFLICT && kept)
        r.vote_pair_valid[vote.signature.signer] = 1;
      return false;
    }
    // A single Byzantine vote cannot select the aggregation's history. Only
    // the locally accepted proposal/phase fixes what this actor aggregates.
    if (!(safety.vote_mask & 1) || !equal(vote.statement.node, safety.votes[0].node, 32)) return false;
    auto added = collect(a.committee, qc, vote, crypto);
    // (d): a checked vote on this node proves its signer holds what it voted
    // on: the proposal (prepare vote), the prepare certificate (pre-commit
    // vote), the pre-commit certificate (commit vote).
    if (added == ADDED || added == DUPLICATE) {
      const auto phase = vote.statement.phase;
      const uint32_t slot = phase == PREPARE ? SLOT_PROPOSAL : phase == PRECOMMIT ? SLOT_PREPARE_QC : SLOT_PRECOMMIT_QC;
      end_on_evidence(a, slot, phase - PREPARE, vote.statement.node, vote.signature.signer);
    }
    if (added != ADDED) return added == DUPLICATE;
    uint64_t weight = 0;
    for (unsigned i = 0; i < qc.count; ++i) weight += a.committee.weights[qc.signatures[i].signer];
    if (weight < a.committee.quorum) return true;
    // Every vote in it was checked by collect: the certificate is not checked again.
    cache_assembled(a.committee, qc, crypto);
    auto& command = a.scratch.command; zero_fill(command);
#if TC_QC_LEADER_ONLY
    // TC_QC_LEADER_ONLY (off): a certificate formed here from the votes is learned, but sent
    // on only by the view's leader. Every validator receives every vote, so each forms the certificate itself; one that
    // missed a vote gets it from the leader's copy (retransmitted from its slot). The other copies cost each receiver a
    // turn each and were never needed (four copies of each certificate a round, nine cards' worth of frames).
    const bool qc_send = a.lead_view == vote.statement.view;
#else
    const bool qc_send = true;
#endif
    if (vote.statement.phase == PREPARE) {
#if TC_CORE_B && TC_CB_BATCH_LATENCY
      coreb::latency_quorum(a.link.identity, qc.statement);
#endif
#if TC_CORE_B_CHAIN
      // (copied in place, only when above the one held: a conditional 3 KB assignment here spilled 11 KB)
      if (!a.learned_prepare.count || qc.statement.view >= a.learned_prepare.statement.view) cbc_copy(a.learned_prepare, qc);
      command.kind = PREPARE_CERTIFICATE; cbc_copy(command.proof, qc);
#else
      a.learned_prepare = qc; command.kind = PREPARE_CERTIFICATE; command.proof = qc;
#endif
      return qc_send ? emit_command(a, SLOT_PREPARE_QC, command) : true;
    }
#if TC_CORE_B_CHAIN
    // Chained: no other vote kind reaches here (refused above). Not compiled: the compiler cannot see that, and the
    // PRECOMMIT branch's certificate copy, unrolled, spilled 11 KB onto this frame (ptxas -v, -lineinfo: this line).
    return false;
#else
    if (vote.statement.phase == PRECOMMIT) {
      a.learned_precommit = qc; command.kind = PRECOMMIT_CERTIFICATE; command.proof = qc;
      return qc_send ? emit_command(a, SLOT_PRECOMMIT_QC, command) : true;
    }
    if (!a.learned_commit.count || qc.statement.view >= a.learned_commit.statement.view) {
      a.learned_commit = qc; a.decision_prepare = safety.prepared;
    }
    return true;
#endif
  }
  if (kind != COMMAND_MESSAGE) return false;
  auto& command = a.scratch.command;
#if TC_CORE_B_CATCHUP
  // Core B's catch-up: a peer asking for the decided headers after its base, and an answer to this validator's ask.
  if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::CBC_ASK_KIND_)
    return coreb::cbc_ask_take(a, source, reader.data + reader.used, reader.size - reader.used);
  if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::CBC_HEADS_KIND_)
    return coreb::cbc_heads_take(a, source, reader.data + reader.used, reader.size - reader.used);
#endif
#if TC_PROPOSAL_FRAGMENTS
  {
    // S5b B: a node's header or fragment goes into this peer's assembly; the
    // command is acted on only when the node is complete.
#if TC_CATCHUP_DECIDED
    // Part 5: a validator catching up takes no live node: it does not vote while it
    // catches up, and every node header fed takes a fresh span of the stream ring
    // before it is refused. Measured: those spans used up the ring while its committed
    // node held the floor, and then every catch-up record's header was refused for room
    // (d2000-2: ring refused 43, catch-up 34 refusals, all headers). Fragments of an
    // assembly not live take no span and are refused as before.
    if (a.catchup.active && source < N && reader.size - reader.used >= 4 &&
        auth::read32(reader.data + reader.used) == FRAG_HEAD_KIND) {
#if TC_CATCHUP_DIAG
      TC_CU(a, CU_CATCHUP_SPARE);
#endif
      return true;
    }
#endif
#if TC_BODY_ASKS_HEADER
    const uint32_t unknown_before = a.assembly[source].unknown;
#endif
#if TC_BATCH_WIRE && TC_BATCH_RECEIPTS
    // S3 + S4: the leader's signed receipt root of a node (batch_wire.cuh rroot_send).
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == batch::RROOT_KIND_)
      return batch::rroot_take(a, source, reader.data + reader.used, reader.size - reader.used);
#endif
#if TC_CORE_B
    // Core B: a validator's result vote (core_b_result.cuh).
#if TC_CB_DATA_PREVIEW
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == batch::DATA_PREVIEW_KIND_)
      return batch::preview_take(a, source, reader.data + reader.used, reader.size - reader.used);
#endif
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::RVOTE_KIND_)
      return coreb::rvote_take(a, source, reader.data + reader.used, reader.size - reader.used);
#if TC_CORE_B_AVAIL
    // Core B: a bundle of another validator's availability promises (core_b_result.cuh).
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::AVAIL_KIND_)
      return coreb::avail_take(a, source, reader.data + reader.used, reader.size - reader.used);
#if TC_CB_AVAIL_REPLAY
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::AVAIL_REPLAY_KIND_)
      return coreb::avail_replay_take(a, source, reader.data + reader.used, reader.size - reader.used);
#endif
#endif
    // Core B: certificates asked for again, and an answer (core_b_result.cuh rcert_*).
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::RCERT_ASK_KIND_)
      return coreb::rcert_ask_take(a, source, reader.data + reader.used, reader.size - reader.used);
    if (reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == coreb::RCERT_KIND_)
      return coreb::rcert_take(a, source, reader.data + reader.used, reader.size - reader.used);
#endif
#if TC_BATCH_WIRE
    // S3: a reference part (a whole batch named by its kept root) is checked and held by batch::feed_ref.
    const bool ref_part = reader.size - reader.used >= 4 && auth::read32(reader.data + reader.used) == batch::FRAG_REF_KIND;
    const auto fed = ref_part ? batch::feed_ref(a, source, reader.data + reader.used, reader.size - reader.used, bytes, length)
                              : feed(a.assembly[source], reader.data + reader.used, reader.size - reader.used, a.scratch.frag);
#else
    const auto fed = feed(a.assembly[source], reader.data + reader.used, reader.size - reader.used, a.scratch.frag);
#endif
#if TC_BODY_ASKS_HEADER
    // A body part of a node whose header is not here: ask its sender for the header (drive sends the ask).
    if (fed == FEED_REFUSED && source < N && a.assembly[source].unknown != unknown_before && reader.size - reader.used >= 4 + 48) {
      const uint8_t* q = reader.data + reader.used + 4 + 16;  // after u32 65 and the fragment tag: the header hash
      for (unsigned k = 0; k < 32; ++k) a.want_next[source][k] = q[k];
      a.want_pending |= 1u << source;
    }
#endif
#if TC_S5C_FRAG_ID_CACHE
    // A fragment taken in: its message's id, by its node's header hash and index.
    if ((fed == FEED_HELD || fed == FEED_COMPLETE) && reader.size - reader.used >= 4 + 52 &&
        auth::read32(reader.data + reader.used) == FRAG_PART_KIND && a.link.part_offset == 0 && a.link.ready_peer < N + 1) {
      const uint8_t* q = reader.data + reader.used + 4;
      fid_put(a, q + 16, auth::read32(q + 48), reader.size, a.link.incoming[a.link.ready_peer][a.link.ready_slot].assembly.id);
    }
#endif
    if (fed == FEED_HELD) return true;
    if (fed == FEED_REFUSED) { ++a.frag_refused; return false; }
#if TC_BATCH_WIRE
    // S3: whole, but its reference runs are not copied into its events yet: nothing is read or staged; the
    // message is kept and taken again once the copy job ran (drive, batch::wire_refeed).
    if (fed == FEED_COMPLETE && batch::wire_copies_pending(a, source)) { batch::wire_hold(a, source, bytes, length); return true; }
#endif
    if (fed == FEED_COMPLETE) { copy_command(command, a.assembly[source].cmd); ++a.frag_complete; }
    else { decode_command(reader, command); if (!reader.end()) return false; }
    if (command.kind > TIMEOUT_CERTIFICATE) return false;
  }
#else
  decode_command(reader, command);
  if (!reader.end() || command.kind > TIMEOUT_CERTIFICATE) return false;
#endif
  if (command.kind == STORE_PREFIX) {
    auto& node = command.node;
    bool requested = a.fetch_pending && equal(a.wanted,node.id,32);
    if (!requested) {
      // Unsolicited future/past proposals are not availability evidence. A
      // Byzantine leader cannot fill history storage with arbitrary future
      // views, or many alternatives before an honest actor gets to vote.
#if TC_CORE_B_CHAIN
      // Chained (note 2.1): a later view's proposal carries the certificate that moves this validator there: it is
      // kept to learn (drive stages it), after its check; the proposal itself is judged in its own view.
      if (node.view > safety.view) (void)cbc_accept(a, command, 0);
#endif
#if TC_HOLD_NEXT_PROPOSAL
      // The next view's proposal, arriving with (or before) what moves this validator into that view: kept
      // as it came, judged then. Only from its signer, a validator; nothing of it is read or staged now.
      if (node.view == safety.view + 1 && source < N && command.proposal.signature.signer == source &&
          command.proposal.statement.view == node.view && length <= sizeof(a.next_hold)) {
        for (uint32_t i = 0; i < length; ++i) a.next_hold[i] = bytes[i];
        a.next_hold_len = length; a.next_hold_source = source; a.next_hold_view = node.view; ++a.next_held;
        return true;
      }
#endif
      if (node.view != safety.view) return false;
#if TC_VOTE_AUDIT
      // TEST ONLY: a second proposal of this view (another node than the one voted on or stored).
      {
        bool other = (safety.vote_mask&1) && !equal(safety.votes[0].node,node.id,32);
        for (unsigned i=0;i<a.evidence_count;++i)
          if (a.evidence[i].node.view==safety.view && !equal(a.evidence[i].node.id,node.id,32)) other = true;
        if (other) ++tc_audit_second_proposals[a.link.identity & 7][command.proposal.signature.signer & 7];
      }
#endif
      if ((safety.vote_mask&1) && !equal(safety.votes[0].node,node.id,32)) return false;
      for (unsigned i=0;i<a.evidence_count;++i)
        if (a.evidence[i].node.view==safety.view && !equal(a.evidence[i].node.id,node.id,32)) return false;
    }
    // A proposal this actor has already stored, signed by the same bytes, was
    // verified and replayed then; a retransmission of it needs neither again.
    for (unsigned i=0;i<a.evidence_count;++i)
      if (a.evidence[i].kind==STORE_PREFIX && equal(a.evidence[i].node.id,node.id,32) &&
          identical(a.evidence[i].proposal.signature,command.proposal.signature) &&
          same(a.evidence[i].proposal.statement,command.proposal.statement)) {
        if (requested) { a.fetch_pending=0; transport::erase(a.link,SLOT_FETCH); }
        return true;
      }
    // In a regime whose first commit has not happened: another first
    // proposal's F, or the history up to it, is fetched and checked as
    // while halted (finding 9): the regime before's fast QCs are not read.
    if (regime_open(r.stable)) {
      if (command.restart.count && !command.proof.count && find(r.history, node.parent) == B) {
        a.fallback_command.restart = command.restart; fetch_parent(a, node, command.count, false); return true;
      }
      if (command.proof.count && certificate_naming(a, node.id)) return certified_fetch(a, command, admission);
    }
    if (find(r.history, node.parent) == B) {
      auto expected = statement(node.market,PROPOSE,node.view,node.id);
      certificate_id(a.genesis.id,command.proof.statement,expected.justify);
      uint8_t id[32]; node_id(a.genesis.id,node,id);
      if (node.market!=safety.market || node.view<=command.proof.statement.view || !equal(id,node.id,32) ||
          !equal(node.parent,command.proof.statement.node,32) || !same(expected,command.proposal.statement) ||
          command.proposal.signature.signer>=N ||
          !verify_prepare(a.committee,command.proof,r.history.genesis,crypto) ||
          !verify_vote(a.committee,command.proposal.statement,command.proposal.signature,crypto)) return false;
      // What is needed is the chain from the committed node forward: the walk
      // stops at it (walk_stops).
      return fetch_parent(a, node, command.count, requested);
    }
#if TC_NODE_TIME
    // Agreed time (time_judge): a live proposal of the current view is judged by this
    // validator's clock and ring before it is staged; history it fetched (named by a
    // certificate or a decision) is not: rule 1 only (check_history), so a validator
    // that refused or could not judge a node still follows the chain by certificates.
    // Held or no vote: nothing staged; refused: a bad message.
    if (node.view == safety.view && !requested) {
      const uint32_t judged = time_judge(a, command, source, bytes, length);
      if (judged == 1) return true;
      if (judged == 2) return false;
    }
#endif
#if TC_SETTLEMENT
    // A proposal whose import row this validator's ring does not hold yet is
    // held as it came (no vote, not a refusal) and taken again once the host
    // posts the row (drive). One is held; a newer one replaces it.
    if (command.count && length <= Bytes && import_row(command.events[command.count-1], a.import_build_row) &&
        settle::ring_check(r.history.entries[0].execution.ring, a.import_build_row.market,
                           a.import_build_row.op, a.import_build_row.n, a.import_build_row.value, a.import_build_row.source,
                           settle::row_account(a.import_build_row)) == settle::RING_ABSENT) {
      a.import_hold_row = a.import_build_row;
      for (uint32_t i = 0; i < length; ++i) a.import_hold[i] = bytes[i];
      a.import_hold_len = length; a.import_hold_source = source; ++a.imports_held;
      return true;
    }
#endif
#if TC_MAKER_SLOTS
    // Diagnostic: proposals this validator stored whose section has an entry
    // (read before staging: `command` is the replica scratch's).
    const bool section_entries = (command.kind == STORE_PREFIX || command.kind == LEADER_PROPOSAL) &&
                                 command.section_len >= 2 && (command.section[0] || command.section[1]);
#endif
#if TC_CORE_B
    // Core B's vote check (docs/consensus.md): its order root computed here, the result it carries
    // computed here; else held (taken again by drive) or refused.
    { const uint32_t gate = coreb::follow_gate(a, command, source, bytes, length);
      if (gate == coreb::G_HELD_) return true;
      if (gate != coreb::G_PASS_) return false; }
#endif
    auto result = actor_stage(a, command, NETWORK, admission);
#if TC_NODE_TIME
    if ((result == STAGED || result == WAITING_FOR_GPU) && node.view == safety.view && !requested) ++a.live_staged;  // a vote follows
#endif
#if TC_MAKER_SLOTS
    if (result == STAGED && section_entries) ++a.proposer.stored_sections_nonempty;
#endif
    fetched_result(a, node.id, requested, result);
    return result == STAGED || result == NO_CHANGE;
  }
  if (command.kind == DECISION) {
#if TC_CORE_B_CHAIN
    // Chained (note 2.3): proof = QC(g) on the decided node, decision = QC(x) that decided it (view g + CBC_DEPTH);
    // kept (learned_commit = QC(g), decision_prepare = QC(x)) for drive to stage, x fetched if not held.
    return cbc_accept(a, command, 2);
#endif
    if (command.proof.statement.market != safety.market || command.proof.statement.phase != PREPARE ||
        command.decision.statement.phase != COMMIT || command.decision.statement.market != safety.market ||
        command.proof.statement.view != command.decision.statement.view ||
        !equal(command.proof.statement.node, command.decision.statement.node, 32)) return false;
    // A decision this actor would set aside anyway, or already holds byte for
    // byte, is not verified (again): decisions are retransmitted for as long
    // as a peer might be behind. Whatever is kept is verified first.
    if (sunset_conflict(a, command.proof) || sunset_conflict(a, command.decision)) return false;
    if (command.decision.statement.view <= safety.decided.statement.view ||
        (a.learned_commit.count && command.decision.statement.view < a.learned_commit.statement.view)) return true;
    bool held = a.learned_commit.count && identical(a.learned_commit, command.decision) &&
                identical(a.decision_prepare, command.proof);
    if (!held && (!verify_certificate(a.committee, command.proof, crypto) ||
                  !verify_certificate(a.committee, command.decision, crypto))) return false;
    // Keep a valid late decision, even after a local timeout advanced the view.
    a.decision_prepare = command.proof; a.learned_commit = command.decision;
    catchup_target(a, command.decision.statement);
#if TC_CATCHUP_DECIDED
    // TC_CATCHUP_DECIDED: a verified decision
    // of a node this validator does not hold, two or more views past its committed
    // node, opens the journal catch-up at once. Before, only a fetched node whose
    // parent was missing (the walk's second step), a full tree or a NOT_KEPT did:
    // when the fetched node itself never arrived (its datagrams lost at a busy
    // receiver), nothing did, and the validator followed the views without
    // committing (measured: views 29 of 30, committed view 3).
    if (find(r.history, command.decision.statement.node) == B && !r.stable.halted && !regime_open(r.stable)) {
      const auto c = find(r.history, safety.committed);
      if (c < B && command.decision.statement.view > r.history.entries[c].node.view + 1) {
#if TC_CATCHUP_DIAG
        if (!a.catchup.active) TC_CU(a, CU_START_DECIDED);
#endif
        catchup_start(a); return true;
      }
    }
#endif
    if (find(r.history, command.decision.statement.node) == B) TC_FETCH_NOTE(a,3) fetch_history(a, command.decision.statement.node);
    return true;
  }
  if (command.kind != PREPARE_CERTIFICATE && command.kind != PRECOMMIT_CERTIFICATE && command.kind != TIMEOUT_CERTIFICATE) return false;
  if (command.kind == TIMEOUT_CERTIFICATE) {
    auto& tc = command.reports; auto view = timeout_view(tc);
    if (!view || tc.reports[0].report.statement.market != safety.market) return false;
    if (view + 1 < safety.view || view <= timeout_view(a.learned_timeout) || identical(a.learned_timeout, tc)) return true;
    Statement high;
    if (!timeout_certificate(a.committee, r.history.genesis, tc, high, crypto)) return false;
    a.learned_timeout = tc;
    return true;
  }
  auto& q = command.proof;
  if (q.statement.market != safety.market) return false;
  if (sunset_conflict(a, q)) return false;
  // As for decisions: a certificate that would be set aside, or is already
  // held byte for byte, is not verified (again). What is kept is verified.
#if TC_CORE_B_CHAIN
  // Chained (note 2.2): any certificate above the newest learned is kept to learn (drive stages it), whatever its view.
  if (command.kind != PREPARE_CERTIFICATE) return false;
  return cbc_accept(a, command, 1);
#endif
  if (q.statement.view != safety.view || q.statement.phase != (command.kind == PREPARE_CERTIFICATE ? PREPARE : PRECOMMIT)) return false;
  auto& held = command.kind == PREPARE_CERTIFICATE ? a.learned_prepare : a.learned_precommit;
  if (!(held.count && identical(held, q)) && !verify_certificate(a.committee, q, crypto)) return false;
  if (command.kind == PREPARE_CERTIFICATE) a.learned_prepare = q; else a.learned_precommit = q;
  if (find(r.history, q.statement.node) == B) TC_FETCH_NOTE(a,4) fetch_history(a, q.statement.node);
  return true;
}
