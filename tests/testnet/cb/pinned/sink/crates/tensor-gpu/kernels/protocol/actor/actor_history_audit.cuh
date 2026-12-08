// History while halted (spec 2.11), certified fetches, sunset conflicts, leaf fates and
// audit_from_history.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// ---- History while halted (spec 2.11 "Fetching F while halted", finding 9) -------
// The node a FALLBACK resets `committed` to: this validator's own
// acknowledged checkpointed node Pm, if its tree holds it (retention keeps it:
// actor_settle). After a restart the acknowledgement cursor starts again (it
// is not journaled): the oldest node of the committed chain the tree holds
// stands in; if that lies above F or off its chain, evaluate_fallback takes
// the deepest node of the committed chain that F extends instead.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN Node fallback_root(const Actor<R,S,H,B,N,Bytes>& a) {
  const auto& r = a.replica;
  if (a.ack.node_valid && find(r.history, a.ack.node.id) < B) return a.ack.node;
  auto at = find(r.history, r.stable.safety.committed);
  for (unsigned step = 0; at < B && step < B; ++step) {
    auto p = find(r.history, r.history.entries[at].node.parent);
    if (p == B || !r.history.entries[at].node.view) break;
    at = p;
  }
  return at < B ? r.history.entries[at].node : r.history.genesis;
}
// A Falcon checkpoint certificate this validator holds that names `id` (as
// its covered node, a checkpoint's node or a linking header): the one it
// journaled (HELD), a restart report's, or one in the first proposal it
// holds. History is linked to it and re-executed (CERTIFIED_HISTORY).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN const CheckpointCertificate<N,RESTART_HEADERS>* certificate_naming(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]) {
  auto names = [&](const CheckpointCertificate<N,RESTART_HEADERS>& q) {
    if (!q.count || q.count > N) return false;
    for (unsigned i = 0; i < q.header_count && i < RESTART_HEADERS; ++i) if (equal(q.headers[i].id, id, 32)) return true;
    for (unsigned i = 0; i < q.count; ++i) if (equal(q.checkpoints[i].node.id, id, 32)) return true;
    return false;
  };
  if (a.replica.held_valid && names(a.replica.held)) return &a.replica.held;
  for (unsigned i = 0; i < a.restarts.count && i < N; ++i) if (names(a.restarts.reports[i].certificate)) return &a.restarts.reports[i].certificate;
  const auto& f = a.fallback_command.restart;
  for (unsigned i = 0; i < f.count && i < N; ++i) if (names(f.reports[i].certificate)) return &f.reports[i].certificate;
  return nullptr;
}
// A history response (a STORE_PREFIX, its fast QC not read) staged as a
// CERTIFIED_HISTORY record; its parent fetched when missing.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Admission>
static __device__ __noinline__ bool certified_fetch(Actor<R,S,H,B,N,Bytes>& a, Command<N,H>& command, Admission admission) {
  auto* q = certificate_naming(a, command.node.id);
  if (!q) return false;
  const bool requested = a.fetch_pending && equal(a.wanted, command.node.id, 32);
  command.kind = CERTIFIED_HISTORY; command.restart.count = 1; command.restart.reports[0].certificate = *q;
  auto result = actor_stage(a, command, LOCAL, admission);
  // The one fetch rule (the integrated tree's helpers): a missing parent is
  // the walk's next step; what staging did ends the fetch or not.
  if (result == REJECTED && find(a.replica.history, command.node.parent) == B) return fetch_parent(a, command.node, command.count, requested);
  if (result == STAGED && requested) { a.fetch_pending = 0; transport::erase(a.link, SLOT_FETCH); }
  else fetched_result(a, command.node.id, requested, result);
  return result == STAGED || result == NO_CHANGE;
}
// A fast-key QC on a node at or below the sunset's node (spec 4.6, the scheme
// check that replaced B8's "one fast QC per view after S", finding 11): it
// fails the check anyway; counted here as evidence of fast-key forgery or
// equivocation, and refused unchecked.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool sunset_conflict(Actor<R,S,H,B,N,Bytes>& a, const Certificate<N>& q) {
  if (!q.count || q.count > N || q.signatures[0].length != 64 || a.committee.falcon_votes ||
      node_scheme(a.committee, q.statement.node) != FALCON_ROOT) return false;
  ++a.sunset_conflicts; return true;
}
// 13 November (docs/receipts.md): a leaf this follower did not
// take at a proposal it holds (it came after its stream or view moved on, or
// before the proposal that holds it, or ahead of the leader's proposal, as in
// light load where the leader executes between proposals) is held against
// the leader's arrival order from the follower's own stored nodes: the events
// from the window's base to the leaf, in the stored proposals that chain from
// the base to the node holding the leaf. Evidence only, as audit_late: nothing
// it finds changes what is accepted, executed or voted for. Returns 1 when the
// leaf is audited (now or before), 0 when the nodes it needs are not all held
// yet (the window waits), 2 when they are behind the committed node and no
// longer stored, 3 when the stored nodes do not chain from the base to it,
// 4 when its request is not the one stored at its position.
// What became of a receipt leaf at a validator (leaf_fate): audited at its
// stream (7), from stored nodes (20), executed from it with its request (23);
// led by this validator (30); named reasons it was not audited: behind the
// committed node and no longer stored (21), still waiting when read (22), its
// window not kept for want of room (25); anything else is unexplained: a
// refusal by its checks (the exit code), not on its base's chain (26), its
// request not the one stored at its position (24).
enum : uint32_t { LEAF_STREAM = 7, LEAF_HISTORY = 20, LEAF_GONE = 21, LEAF_WAITING = 22, LEAF_EXECUTED = 23,
                  LEAF_DIFFERS = 24, LEAF_NOT_KEPT = 25, LEAF_OTHER_CHAIN = 26, LEAF_LED = 30 };
#if TC_LYING_PROOF
enum : uint32_t { LEAF_AFTER_REFUSAL = 27 };
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void leaf_note(Actor<R,S,H,B,N,Bytes>& a, uint64_t position, uint32_t fate) {
#if TC_S5C_DIAG_FATE
  if (fate == LEAF_LED) fate_mark(a.link.identity, position, FATE_LED | FATE_LEAD_EXEC);
#endif
  auto& x = a.leaf_fate[position % a.LEAF_SLOTS];
  // An audit, or this validator's own lead, is final; nothing overwrites it.
  const uint32_t was = (x >> 8) == position ? uint32_t(x & 0xff) : 0;
  if (was == LEAF_STREAM || was == LEAF_HISTORY || was == LEAF_EXECUTED || was == LEAF_LED) return;
#if TC_S5C_AUDIT
  // S5c: positions led, counted once each (the runners' strict check: the ring
  // above holds only the last LEAF_SLOTS positions).
#if TC_S5C_AUDIT_CURSOR
  // Once each: a stream executed again (the same positions) is not led again.
  if (fate == LEAF_LED && position > a.led_high) { ++a.positions_led; a.led_high = position; }
#else
  if (fate == LEAF_LED) ++a.positions_led;
#endif
#endif
  x = position << 8 | fate;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN const Command<N,H>* stored_proposal(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]) {
  for (unsigned i = 0; i < a.evidence_count; ++i)
    if (a.evidence[i].kind == STORE_PREFIX && equal(a.evidence[i].node.id, id, 32)) return &a.evidence[i];
  for (unsigned i = 0; i < a.settled_count; ++i)
#if TC_STREAM_RING
    if (a.settled[i].kind == STORE_PREFIX && equal(a.settled[i].node.id, id, 32) && span_held(a.settled[i])) return &a.settled[i];
#else
    if (a.settled[i].kind == STORE_PREFIX && equal(a.settled[i].node.id, id, 32)) return &a.settled[i];
#endif
  return nullptr;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint32_t audit_from_history(Actor<R,S,H,B,N,Bytes>& a, const TentativeReceipt& receipt, const Certificate<N>& proof) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(AUDIT); // S5b: measured apart (the receipt span's part)
#endif
  auto& r = a.replica; auto& audit = a.audit;
  const auto p = receipt.result.position;
  // What is behind the committed node and no longer stored will not come:
  // give up there (2), wait otherwise (0).
  const auto ci = find(r.history, r.stable.safety.committed);
  const uint32_t missing = ci < B && p <= r.history.entries[ci].node.position ? 2 : 0;
  const auto bi = find(r.history, proof.statement.node);
  const auto* base_stored = bi == B ? stored_proposal(a, proof.statement.node) : nullptr;
  if (bi == B && !base_stored) return missing;
  const auto base_position = bi < B ? r.history.entries[bi].node.position : base_stored->node.position;
  if (p <= base_position || p - base_position > H) return 3;
  const bool same_run = audit.count && audit.term == receipt.term && audit.signer == receipt.signer && equal(audit.base, receipt.base, 32);
  if (same_run && p <= audit.steps[audit.count-1].position && p >= audit.steps[0].position) return 1; // once each
  // The stored proposal holding p, then its ancestors back to the base.
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG_RECEIPT
  TC_DT_SPAN(HIST_SCAN);
#endif
  const Command<N,H>* holder = nullptr;
  for (unsigned i = 0; i < a.evidence_count + a.settled_count && !holder; ++i) {
    const auto& c = i < a.evidence_count ? a.evidence[i] : a.settled[i - a.evidence_count];
#if TC_STREAM_RING
    if (c.kind == STORE_PREFIX && c.count && c.node.position >= p && c.node.position - c.count < p && span_held(c)) holder = &c;
#else
    if (c.kind == STORE_PREFIX && c.count && c.node.position >= p && c.node.position - c.count < p) holder = &c;
#endif
  }
  if (!holder) return missing;
#if TC_S5C_CHAIN_BOUND
  // S5c: the chain passes stored proposals only (evidence and settled, B
  // each), each once: 2B pointers, not H (an H-sized local array was 8 x H
  // bytes of every step lane's frame: 148,536 bytes at H = 16,384, so the
  // card's local-memory reservation, not the runtime's state, kept H =
  // 16,384 off a 24 GB card). A chain that repeats an entry returns 3 at the
  // bound, as it did at H.
  constexpr uint32_t CHAIN = 2 * B < H ? 2 * B : H;
  const Command<N,H>* chain[CHAIN]; uint32_t depth = 0; auto at = holder;
  while (true) {
    if (depth == CHAIN) return 3;
#else
  const Command<N,H>* chain[H]; uint32_t depth = 0; auto at = holder;
  while (true) {
    if (depth == H) return 3;
#endif
    chain[depth++] = at;
    if (equal(at->node.parent, proof.statement.node, 32)) break;
    at = stored_proposal(a, at->node.parent);
    if (!at) return missing;
  }
#if TC_ARRIVAL_INCREMENTAL && !TC_ARRIVAL_SIDE_BY_SIDE
  // S5b item 1: the same position checks without assembling the events; the
  // receipt's own event is read where it is stored. The events are assembled
  // (as below) only when the audit's index cannot answer (ARRIVAL_DEFER):
  // copying them was O(H) a receipt.
#if TC_FORMAT_B && TC_MAKER_SLOTS
  const uint64_t point = placement_offset();
  uint32_t n = 0; uint64_t position = base_position, start = base_position; const auth::Request* last = nullptr;
  for (uint32_t k = depth; k-- > 0;) {
    const auto* c = chain[k];
    if (c->node.position - c->count - point != position) return 3;
    position += point; start = position; n = 0;
    const uint32_t take = position < p ? (p - position < c->count ? uint32_t(p - position) : c->count) : 0;
    if (take) last = &c->events[take-1];
    position += take; n += take;
  }
  if (!n || position != p || n != p - start) return 3;
#else
  uint32_t n = 0; uint64_t position = base_position; const auth::Request* last = nullptr;
  for (uint32_t k = depth; k-- > 0;) {
    const auto* c = chain[k];
    if (c->node.position - c->count != position) return 3;
    const uint32_t take = position < p ? (p - position < c->count ? uint32_t(p - position) : c->count) : 0;
    if (take) last = &c->events[take-1];
    position += take; n += take;
  }
  if (position != p || n != p - base_position) return 3;
#endif
  uint8_t id[32];
  if (!last || !request_identity(*last, id) || !equal(id, receipt.request, 32)) return 4;
  const auto term_at = find(r.history, receipt.base);
#if TC_FORMAT_B && TC_MAKER_SLOTS
  const bool first = term_at < B && p == r.history.entries[term_at].node.position + point + 1;
  if (a.audited_once[p % a.LEAF_SLOTS] == p) return 1; // held already, in an earlier run
  a.audited_once[p % a.LEAF_SLOTS] = p;
#if TC_S5C_DIAG_FATE
  fate_mark(a.link.identity, p, FATE_AUDIT | FATE_DRAIN_HIST);
#endif
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  if (arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen, nullptr, n, start, first, last, true) == ARRIVAL_DEFER) {
    position = base_position; start = base_position; n = 0;
    for (uint32_t k = depth; k-- > 0;) {
      const auto* c = chain[k];
      position += point; start = position; n = 0;
      for (uint32_t e = 0; e < c->count && position < p; ++e, ++position) a.audit_events[n++] = c->events[e];
    }
    arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen, a.audit_events, n, start, first);
  }
#else
  const bool first = term_at < B && p == r.history.entries[term_at].node.position + 1;
#if TC_S5C_AUDIT_CURSOR
  {
    // S5c: in position order; ahead of the cursor it is kept (with this
    // window's base node) and audited when the cursor reaches it.
#if TC_S5C_AUDIT_OLD_TERM
    // An older term's leaf (accept_window exits 12, 13): on its own, the cursor stays.
    if (!(a.cursor_next && receipt.term < a.cursor_term)) {
#endif
    const auto c = audit_cursor_place(a, receipt.signer, receipt.term, receipt.base, p);
    // Behind the cursor: audited below unless it was (audited_before), on its own.
    if (c == 1) { audit_keep_at(a, receipt, proof.statement.node, 0); return 1; }
    if (c == 0) audit_cursor_pass(a, p);
#if TC_S5C_AUDIT_OLD_TERM
    }
#endif
  }
#endif
#if TC_S5C_AUDIT
  if (audited_before(a, p)) return 1; // held already, in an earlier run
#endif
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  if (arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen, nullptr, n, base_position, first, last, true) == ARRIVAL_DEFER) {
    position = base_position; n = 0;
    for (uint32_t k = depth; k-- > 0;) {
      const auto* c = chain[k];
      for (uint32_t e = 0; e < c->count && position < p; ++e, ++position) a.audit_events[n++] = c->events[e];
    }
    arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen, a.audit_events, n, base_position, first);
  }
#endif
#else
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // Format B with slots: every node's first position is its placement point,
  // so a node holds count + 1 positions. A run of receipts never crosses a
  // node (the point between breaks it, arrival_audit's `continues`), so the
  // audit is given the holder's requests only, based at its point.
  const uint64_t point = placement_offset();
  uint32_t n = 0; uint64_t position = base_position, start = base_position;
  for (uint32_t k = depth; k-- > 0;) {
    const auto* c = chain[k];
    if (c->node.position - c->count - point != position) return 3;
    position += point; start = position; n = 0;
    for (uint32_t e = 0; e < c->count && position < p; ++e, ++position) a.audit_events[n++] = c->events[e];
  }
  if (!n || position != p || n != p - start) return 3;
#else
  uint32_t n = 0; uint64_t position = base_position;
  for (uint32_t k = depth; k-- > 0;) {
    const auto* c = chain[k];
    if (c->node.position - c->count != position) return 3;
    for (uint32_t e = 0; e < c->count && position < p; ++e, ++position) a.audit_events[n++] = c->events[e];
  }
  if (position != p || n != p - base_position) return 3;
#endif
  uint8_t id[32];
  // The leaf names another request than the one stored at its position: the
  // leader signed one order and proposed another. Recorded (LEAF_DIFFERS), so
  // the runners' check fails on it, as a refused timely receipt does.
  if (!request_identity(a.audit_events[n-1], id) || !equal(id, receipt.request, 32)) return 4;
  const auto term_at = find(r.history, receipt.base);
#if TC_FORMAT_B && TC_MAKER_SLOTS
  const bool first = term_at < B && p == r.history.entries[term_at].node.position + point + 1;
  if (a.audited_once[p % a.LEAF_SLOTS] == p) return 1; // held already, in an earlier run
  a.audited_once[p % a.LEAF_SLOTS] = p;
#if TC_S5C_DIAG_FATE
  fate_mark(a.link.identity, p, FATE_AUDIT | FATE_DRAIN_HIST);
#endif
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen, a.audit_events, n, start, first);
#else
  const bool first = term_at < B && p == r.history.entries[term_at].node.position + 1;
#if TC_S5C_AUDIT_CURSOR
  {
    // S5c: in position order; ahead of the cursor it is kept (with this
    // window's base node) and audited when the cursor reaches it.
#if TC_S5C_AUDIT_OLD_TERM
    // An older term's leaf (accept_window exits 12, 13): on its own, the cursor stays.
    if (!(a.cursor_next && receipt.term < a.cursor_term)) {
#endif
    const auto c = audit_cursor_place(a, receipt.signer, receipt.term, receipt.base, p);
    // Behind the cursor: audited below unless it was (audited_before), on its own.
    if (c == 1) { audit_keep_at(a, receipt, proof.statement.node, 0); return 1; }
    if (c == 0) audit_cursor_pass(a, p);
#if TC_S5C_AUDIT_OLD_TERM
    }
#endif
  }
#endif
#if TC_S5C_AUDIT
  if (audited_before(a, p)) return 1; // held already, in an earlier run
#endif
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen, a.audit_events, n, base_position, first);
#endif
#endif
#if TC_S5C_AUDIT && !TC_S5C_AUDIT_HISTORY
  audit_drain(a);
#endif
  ++a.history_audits;
  return 1;
}
