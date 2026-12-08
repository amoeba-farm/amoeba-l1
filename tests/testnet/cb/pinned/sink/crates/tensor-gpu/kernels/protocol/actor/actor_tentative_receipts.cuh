// Tentative receipts: the receipt counters and audits, finish_tentative, audit_late,
// accept_tentative, take_receipt.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
#if defined(TC_RECEIPT_COUNTERS)
// TEST/DIAGNOSTIC ONLY: the receipt counters (receipts.cuh tc_receipt_counts).
template<typename A> TC_FN void receipt_count(const A& a, uint32_t k) {
  const uint32_t i = a.link.identity; if (i < 8 && k < RECEIPT_COUNTS) ++tc_receipt_counts[i][k];
}
template<typename A> TC_FN void receipt_finish(const A& a, uint32_t k) {
  const uint32_t i = a.link.identity; if (i < 8) tc_receipt_finish[i] = k;
}
// After one take_receipt call: its exit, and for exit 0 what finish_tentative did.
template<typename A> TC_FN void receipt_tally(const A& a, bool ok) {
  const uint32_t i = a.link.identity, exit = a.held_pad; if (i >= 8) return;
  receipt_count(a, 8 + (exit < 16 ? exit : 15));
  if (exit == 7) receipt_count(a, 1);
  else if (exit == 8) receipt_count(a, 2);
  else if (exit == 0) {
    const uint32_t f = tc_receipt_finish[i];
    if (f >= 3 && f <= 5) receipt_count(a, f);
    else if (!f && !ok) receipt_count(a, 6);
  }
}
#endif
#if TC_S5C_AUDIT_CURSOR && TC_S5C_DIAG_SKIPS
__device__ unsigned long long tc_skip_exits[8][17], tc_ahead_exits[8][16];
// Every window leaf handled, by position (a ring of 65,536 per validator), and
// the cursor's skips split: [0] its leaf was handled here at some time, [1] never.
__device__ uint32_t tc_leaf_seen[4][65536];
__device__ unsigned long long tc_skip_seen[8][2];
#endif
#if TC_S5C_DIAG_SKIPS
// S5c diagnostic: accept_window refusals before any leaf is handled, by site
// (0, 1 the shape; 2, 3 a leaf's own checks; 4 the piece's signature or path), and their leaves.
__device__ unsigned long long tc_window_refused[4][5][2];
#if TC_S5C_DIAG_FATE
// (and every leaf decoded before the refusal, fate_lo..fate_hi of accept_window: FATE_REFUSED)
#define TC_WINDOW_REFUSED(a, k, n) do { if ((a).link.identity < 4) { atomicAdd(&tc_window_refused[(a).link.identity][k][0], 1ull); \
    atomicAdd(&tc_window_refused[(a).link.identity][k][1], (unsigned long long)(n)); } \
    for (uint64_t q = fate_lo; q <= fate_hi; ++q) fate_mark((a).link.identity, q, FATE_REFUSED); } while (0)
#else
#define TC_WINDOW_REFUSED(a, k, n) do { if ((a).link.identity < 4) { atomicAdd(&tc_window_refused[(a).link.identity][k][0], 1ull); \
    atomicAdd(&tc_window_refused[(a).link.identity][k][1], (unsigned long long)(n)); } } while (0)
#endif
#else
#define TC_WINDOW_REFUSED(a, k, n) do {} while (0)
#endif
#if TC_S5C_LEAF_TERM_CHECK
__device__ unsigned long long tc_leaf_term_diff;
#endif
#if TC_S5C_AUDIT
// S5c (no slots): true when position p was held against the arrival order
// before (once each); marks it otherwise.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool audited_before(Actor<R,S,H,B,N,Bytes>& a, uint64_t p) {
  auto& x = a.audited_once[p % a.AUDIT_SLOTS];
  if (x == p) return true;
#if TC_S5C_DIAG_FATE
  if (a.link.identity < 4 && p && p < FATE_POSITIONS)
    fate_mark(a.link.identity, p, (tc_fate[a.link.identity][p] & FATE_AUDIT) ? FATE_AUDIT_TWICE : FATE_AUDIT);
#endif
  x = p; return false;
}
// A compared receipt past a gap in the audit's run: kept until the run reaches it.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void audit_keep(Actor<R,S,H,B,N,Bytes>& a, const TentativeReceipt& receipt) {
  const auto p = receipt.result.position;
  if (a.audited_once[p % a.AUDIT_SLOTS] == p) return;
  auto& e = a.audit_pending[p % a.AUDIT_SLOTS];
  e.position = p; e.term = receipt.term; e.signer = receipt.signer; copy32(e.base, receipt.base);
  e.seen.number = receipt.arrival.number; e.seen.slot = receipt.arrival.slot; e.seen.size = receipt.arrival.size;
  copy32(e.seen.root, receipt.arrival.root); copy32(e.seen.after, receipt.index ? receipt.arrival.root : receipt.arrival.after);
#if TC_S5C_AUDIT_HISTORY
  copy32(e.base_node, a.high.statement.node); copy32(e.request, receipt.request);
#endif
  ++a.audits_kept;
}
#if TC_S5C_AUDIT_CURSOR
// S5c: a receipt ahead of the cursor kept with the base node its window named
// (audit_from_history's proof, or the stream's), or named gone (passed when
// the cursor reaches it, never audited).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void audit_keep_at(Actor<R,S,H,B,N,Bytes>& a, const TentativeReceipt& receipt, const uint8_t base_node[32], uint32_t gone) {
  const auto p = receipt.result.position;
  if (a.audited_once[p % a.AUDIT_SLOTS] == p) return;
  auto& e = a.audit_pending[p % a.AUDIT_SLOTS];
#if TC_S5C_DIAG_FATE
  fate_mark(a.link.identity, p, FATE_KEPT);
  if (e.position && e.position != p && a.audited_once[e.position % a.AUDIT_SLOTS] != e.position)
    fate_mark(a.link.identity, e.position, FATE_PEND_LOST);
#endif
  e.position = p; e.term = receipt.term; e.signer = receipt.signer; copy32(e.base, receipt.base); e.pad = gone;
  e.seen.number = receipt.arrival.number; e.seen.slot = receipt.arrival.slot; e.seen.size = receipt.arrival.size;
  copy32(e.seen.root, receipt.arrival.root); copy32(e.seen.after, receipt.index ? receipt.arrival.root : receipt.arrival.after);
  copy32(e.base_node, base_node); copy32(e.request, receipt.request);
  ++a.audits_kept;
}
// Where position p of (signer, term, base) stands against the cursor: 0 at it
// (audit it now, then audit_cursor_pass), 1 ahead of it (keep), 2 behind it
// (audited or named gone already). A receipt of another (signer, term, base)
// moves the cursor to that term: its first position is the one after its base
// node (the node's position where this validator holds it, else p itself).
// Receipts are taken for the validator's current term only (take_receipt
// exits 11-13), so the cursor does not go back to an older term.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint32_t audit_cursor_place(Actor<R,S,H,B,N,Bytes>& a, uint32_t signer, uint64_t term, const uint8_t base[32], uint64_t p) {
  if (!a.cursor_next || a.cursor_term != term || a.cursor_signer != signer || !equal(a.cursor_base, base, 32)) {
    const auto& h = a.replica.history; const auto t = find(h, base);
#if TC_S5C_AUDIT_TERM_RESET
    const bool moved = a.cursor_next != 0;
#endif
    a.cursor_term = term; a.cursor_signer = signer; copy32(a.cursor_base, base);
    a.cursor_next = t < B && h.entries[t].node.position < p ? h.entries[t].node.position + 1 : p;
    ++a.cursor_starts;
#if TC_S5C_AUDIT_TERM_RESET
    // S5c (19 November, the soak record's finding 4): positions from the new
    // term's start were held against another term's receipts (a stream that
    // did not commit) and so were never held against this term's leader's
    // (audited_before is by position): their marks go (M, c-ctl-w1500-10k:
    // validators 2 and 3 never audited validator 1's 1,356-6,475).
    if (moved)
      for (uint32_t i = 0; i < a.AUDIT_SLOTS; ++i) {
#ifndef TC_BREAK_S5C_AUDIT_TERM_RESET
        if (a.audited_once[i] >= a.cursor_next) a.audited_once[i] = 0;
#else
        if (a.audited_once[i] && a.audited_once[i] < a.cursor_next) a.audited_once[i] = 0; // broken build: the wrong side
#endif
      }
#endif
  }
  return p < a.cursor_next ? 2u : p > a.cursor_next ? 1u : 0u;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void audit_cursor_pass(Actor<R,S,H,B,N,Bytes>& a, uint64_t p) { if (a.cursor_next == p) a.cursor_next = p + 1; }
// A receipt that will never be audited (audit_from_history 2, 3, 4): named,
// so the cursor passes it now or when it gets there.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void audit_cursor_gone(Actor<R,S,H,B,N,Bytes>& a, const TentativeReceipt& receipt, const uint8_t base_node[32]) {
  const auto p = receipt.result.position;
  const auto c = audit_cursor_place(a, receipt.signer, receipt.term, receipt.base, p);
  if (c == 1) audit_keep_at(a, receipt, base_node, 1);
  else if (c == 0) { audit_cursor_pass(a, p); ++a.audits_gone; }
}
#endif
#if TC_S5C_AUDIT_HISTORY
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint32_t audit_from_history(Actor<R,S,H,B,N,Bytes>& a, const TentativeReceipt& receipt, const Certificate<N>& proof);
#endif
#if TC_S5C_AUDIT_CURSOR
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void leaf_note(Actor<R,S,H,B,N,Bytes>& a, uint64_t position, uint32_t fate);
#endif
// After an audit: the kept receipts that continue the run, in order, while
// this follower holds their events at its stream (as audit_late requires).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void audit_drain(Actor<R,S,H,B,N,Bytes>& a) {
#if TC_S5C_AUDIT_CURSOR
  // The kept receipts at the cursor, in position order: from the stream while
  // it holds their events, else from stored nodes; a gone one is passed.
  auto& audit = a.audit;
  if (a.draining) return;
  a.draining = 1;
  // The cursor never waits on a committed position: one whose receipt this
  // follower does not hold is passed (cursor_skips); if its receipt comes
  // later it is audited on its own (audit_straggler), as before the cursor.
  const auto ci = find(a.replica.history, a.replica.stable.safety.committed);
  const uint64_t committed_at = ci < B ? a.replica.history.entries[ci].node.position : 0;
  while (a.cursor_next) {
    const uint64_t p = a.cursor_next;
    auto& e = a.audit_pending[p % a.AUDIT_SLOTS];
    if (e.position != p || e.signer != a.cursor_signer || e.term != a.cursor_term || !equal(e.base, a.cursor_base, 32)) {
#if TC_S5C_DIAG_SKIPS
      if (p <= committed_at && a.audited_once[p % a.AUDIT_SLOTS] != p && a.link.identity < 4)
        atomicAdd(&tc_skip_seen[a.link.identity][tc_leaf_seen[a.link.identity][p & 65535] == uint32_t(p) ? 0 : 1], 1ull);
#endif
#if TC_S5C_DIAG_FATE
      if (p <= committed_at && a.audited_once[p % a.AUDIT_SLOTS] != p) fate_mark(a.link.identity, p, FATE_SKIP);
#endif
      if (p <= committed_at && a.audited_once[p % a.AUDIT_SLOTS] != p) { a.cursor_next = p + 1; ++a.cursor_skips; continue; }
      if (p <= committed_at) { a.cursor_next = p + 1; continue; } // audited already (a straggler)
      break;
    }
#ifdef TC_BREAK_S5C_AUDIT_DRAIN
    break; // broken build: a kept receipt is never held against the order
#endif
#if TC_S5C_DIAG_FATE
    if (e.pad) fate_mark(a.link.identity, p, FATE_GONE);
#endif
    if (e.pad) { e.position = 0; audit_cursor_pass(a, p); ++a.audits_gone; leaf_note(a, p, 21u /*LEAF_GONE*/); continue; }
#ifdef TC_BREAK_S5C_AUDIT_CURSOR
    // broken build: the cursor skips a kept receipt (one in 97 by position)
    if (p % 97 == 0) { e.position = 0; audit_cursor_pass(a, p); continue; }
#endif
    if (p <= a.tail_base || p - a.tail_base > a.tentative_count) {
      auto& x = a.drain_receipt;
      x.result.position = p; x.term = e.term; x.signer = e.signer; x.index = 0;
      copy32(x.base, e.base); copy32(x.request, e.request);
      x.arrival.number = e.seen.number; x.arrival.slot = e.seen.slot; x.arrival.size = e.seen.size;
      copy32(x.arrival.root, e.seen.root); copy32(x.arrival.after, e.seen.after);
      copy32(a.drain_proof.statement.node, e.base_node);
      // 0: its nodes are not all held yet (kept; tried again at the next
      // audit); 1: audited (the cursor passed it); else gone.
      const auto h = audit_from_history(a, x, a.drain_proof);
#if TC_S5C_DIAG_FATE
      fate_mark(a.link.identity, p, h == 0 ? FATE_HWAIT : h == 1 ? FATE_DRAIN_HIST : h == 2 ? FATE_GONE : FATE_H34);
#endif
      if (h == 0) break;
      e.position = 0;
      // r85 at H = 16,384: positions audited here had no leaf fate (229 of
      // the last 4,096 at each follower): the drain's audits are noted too.
      if (h == 1) { audit_cursor_pass(a, p); ++a.audits_drained; ++a.drained_from_history; leaf_note(a, p, 20u /*LEAF_HISTORY*/); }
      else { audit_cursor_pass(a, p); ++a.audits_gone; leaf_note(a, p, 21u /*LEAF_GONE*/); }
      continue;
    }
    e.position = 0;
#if TC_S5C_DIAG_FATE
    fate_mark(a.link.identity, p, FATE_DRAIN_STREAM);
#endif
    if (!audited_before(a, p))
      arrival_audit(audit, e.signer, e.term, e.base, p, e.seen, a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
    audit_cursor_pass(a, p); ++a.audits_drained; leaf_note(a, p, 7u /*LEAF_STREAM*/);
  }
  a.draining = 0;
#elif TC_S5C_AUDIT_HISTORY
  auto& audit = a.audit;
  if (a.draining) return; // audit_from_history, called from here, drains again at its end
  a.draining = 1;
  while (audit.count) {
    const uint64_t p = audit.steps[audit.count-1].position + 1;
    auto& e = a.audit_pending[p % a.AUDIT_SLOTS];
    if (e.position != p || e.signer != audit.signer || e.term != audit.term || !equal(e.base, audit.base, 32)) break;
#ifdef TC_BREAK_S5C_AUDIT_DRAIN
    break; // broken build: a kept receipt is never held against the order
#endif
    if (p <= a.tail_base || p - a.tail_base > a.tentative_count) {
      // Its events are not at the stream: from the stored nodes, as a leaf of
      // a window is (audit_from_history). 0: those nodes are not all held yet
      // (kept; tried again at the next audit); 1: audited; else given up.
      auto& x = a.drain_receipt;
      x.result.position = p; x.term = e.term; x.signer = e.signer; x.index = 0;
      copy32(x.base, e.base); copy32(x.request, e.request);
      x.arrival.number = e.seen.number; x.arrival.slot = e.seen.slot; x.arrival.size = e.seen.size;
      copy32(x.arrival.root, e.seen.root); copy32(x.arrival.after, e.seen.after);
      copy32(a.drain_proof.statement.node, e.base_node);
      const auto h = audit_from_history(a, x, a.drain_proof);
      if (h == 0) break;
      e.position = 0;
      if (h != 1 || audit.steps[audit.count-1].position != p) break;
      ++a.audits_drained; ++a.drained_from_history;
      continue;
    }
    e.position = 0;
    if (audited_before(a, p)) break;
    arrival_audit(audit, e.signer, e.term, e.base, p, e.seen, a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
    ++a.audits_drained;
  }
  a.draining = 0;
#else
  auto& audit = a.audit;
  while (audit.count) {
    const uint64_t p = audit.steps[audit.count-1].position + 1;
    auto& e = a.audit_pending[p % a.AUDIT_SLOTS];
    if (e.position != p || e.signer != audit.signer || e.term != audit.term || !equal(e.base, audit.base, 32)) return;
    if (p <= a.tail_base || p - a.tail_base > a.tentative_count) return; // its events are not held here (yet)
#ifdef TC_BREAK_S5C_AUDIT_DRAIN
    return; // broken build: a kept receipt is never held against the order
#endif
    e.position = 0;
    if (audited_before(a, p)) return;
    arrival_audit(audit, e.signer, e.term, e.base, p, e.seen, a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
    ++a.audits_drained;
  }
#endif
}
#endif
// The leader's signed tentative receipts also carry the ordered request and
// base prepare proof. Followers can execute this continuing stream while an
// earlier prefix is still in HotStuff's voting phases. These updates never
// change committed history or grant a vote; the certification path separately
// replays authenticated events and checks their complete state commitment.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ bool finish_tentative(Actor<R,S,H,B,N,Bytes>& a,Execution execution={}) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(EXECUTION);
#endif
  auto& receipt=a.receipt;auto& request=a.request;auto& r=a.replica;auto& safety=r.stable.safety;uint8_t id[32];
  auto execution_result=execution(a,request,0,true);
#if defined(TC_RECEIPT_COUNTERS)
  if(execution_result.pending)receipt_finish(a,5);
#endif
  if(execution_result.pending)return false;
#if TC_FORMAT_B
  // Format 5: the follower's own leaf at the position is the leaf the leader
  // signed (receipts.cuh confirms_leaf); a receipt has no state root.
  (void)id;
#if TC_LAZY_TENTATIVE && TC_S5A
  {
    // S5a: the job's output in place (follow_take), copied once.
    const auto& candidate=follow_take(a);
#if defined(TC_RECEIPT_COUNTERS)
    receipt_count(a,7); receipt_finish(a,4);
#endif
    auto own=auth::receipt_at(candidate,candidate.market.executed);
    if (execution_result.admission!=auth::APPLIED || !own || !confirms_leaf(a.last_result,own->request,receipt,a.receipt_scratch)) {
      drop_carried(a); return false;
    }
#if defined(TC_RECEIPT_COUNTERS)
    receipt_finish(a,3);
#endif
    a.tail_carried=0;
    a.tentative=candidate;
  }
#else
  {
#if defined(TC_RECEIPT_COUNTERS)
    receipt_finish(a,4);
#endif
    auto own=auth::receipt_at(a.stream_candidate,a.stream_candidate.market.executed);
    if (execution_result.admission!=auth::APPLIED || !own || !confirms_leaf(a.last_result,own->request,receipt,a.receipt_scratch)) {
      drop_carried(a); return false;
    }
#if defined(TC_RECEIPT_COUNTERS)
    receipt_finish(a,3);
#endif
  }
  a.tail_carried=0;
  a.tentative=a.stream_candidate;
#endif
  if (a.stream_root_known) { copy32(a.tentative_root,a.stream_root); a.tentative_root_known=1; } else a.tentative_root_known=0;
#else
  if (execution_result.admission!=auth::APPLIED ||
      !same_result(a.last_result,receipt.result,a.receipt_scratch) ||
      !auth::receipt_at(a.stream_candidate,a.stream_candidate.market.executed) ||
      !equal(auth::receipt_at(a.stream_candidate,a.stream_candidate.market.executed)->request,receipt.request,32)) {
    drop_carried(a); return false;
  }
  // This actor's own execution must reach the state the leader signed.
  if (a.stream_root_known) copy32(id,a.stream_root);
  else if (!auth::commitment_kept(a.stream_candidate,a.genesis,id)) return false;
  if (!equal(id,receipt.state,32)) { drop_carried(a); return false; }
  // The leader signed this exact state: a stream kept from an earlier view is
  // now known to be the leader's.
  a.tail_carried=0;
  a.tentative=a.stream_candidate; copy32(a.tentative_root,id); a.tentative_root_known=1;
#endif
#if TC_BATCH_WIRE
  batch::wire_num(a, a.tentative_count, batch::NO_NUMBER_);
#endif
  a.tentative_events[a.tentative_count++]=request;
  // Hold the leader's arrival numbers against the order it executed in. A
  // finding is recorded; the receipt is accepted either way.
  // A window's head signs the root its leader signed before the window. The
  // window's later leaves follow the first under the same head, so for them
  // the receipt before is one with this same root (as format 2 stated it).
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // Format B with slots: the requests follow the placement point (placement_offset).
  if (a.tail_base+placement_offset()+a.tentative_count==receipt.result.position &&
      a.audited_once[receipt.result.position%a.LEAF_SLOTS]!=receipt.result.position) {
    a.audited_once[receipt.result.position%a.LEAF_SLOTS]=receipt.result.position;
#if TC_S5C_DIAG_FATE
    fate_mark(a.link.identity,receipt.result.position,FATE_AUDIT|FATE_DRAIN_STREAM);
#endif
    Arrival seen=receipt.arrival; if (receipt.index) copy32(seen.after,seen.root);
    arrival_audit(a.audit,receipt.signer,receipt.term,receipt.base,receipt.result.position,seen,
                  a.tentative_events,a.tentative_count,a.tail_base+placement_offset(),
                  receipt.result.position==a.term_start+placement_offset()+1);
  }
#elif TC_S5C_AUDIT_CURSOR
  // S5c: in position order (the cursor); ahead of it, kept with the stream's base.
  if (a.tail_base+a.tentative_count==receipt.result.position) {
    const auto p=receipt.result.position;
    const auto c=audit_cursor_place(a,receipt.signer,receipt.term,receipt.base,p);
    if (c==1) audit_keep_at(a,receipt,a.high.statement.node,0);
    else if (c==2) {
      // Behind the cursor and never audited (passed at its commit): audited now, on its own.
      if (!audited_before(a,p)) {
        Arrival seen=receipt.arrival; if (receipt.index) copy32(seen.after,seen.root);
        arrival_audit(a.audit,receipt.signer,receipt.term,receipt.base,p,seen,
                      a.tentative_events,a.tentative_count,a.tail_base,p==a.term_start+1);
      }
    }
    else if (c==0) {
      if (!audited_before(a,p)) {
        Arrival seen=receipt.arrival; if (receipt.index) copy32(seen.after,seen.root);
        arrival_audit(a.audit,receipt.signer,receipt.term,receipt.base,p,seen,
                      a.tentative_events,a.tentative_count,a.tail_base,p==a.term_start+1);
      }
      audit_cursor_pass(a,p);
    }
    audit_drain(a);
  }
#elif TC_S5C_AUDIT
  // S5c: once each by position; then the kept receipts this one reaches.
  if (a.tail_base+a.tentative_count==receipt.result.position && !audited_before(a,receipt.result.position)) {
    Arrival seen=receipt.arrival; if (receipt.index) copy32(seen.after,seen.root);
    arrival_audit(a.audit,receipt.signer,receipt.term,receipt.base,receipt.result.position,seen,
                  a.tentative_events,a.tentative_count,a.tail_base,receipt.result.position==a.term_start+1);
    audit_drain(a);
  }
#else
  if (a.tail_base+a.tentative_count==receipt.result.position) {
    Arrival seen=receipt.arrival; if (receipt.index) copy32(seen.after,seen.root);
    arrival_audit(a.audit,receipt.signer,receipt.term,receipt.base,receipt.result.position,seen,
                  a.tentative_events,a.tentative_count,a.tail_base,receipt.result.position==a.term_start+1);
  }
#endif
  if (safety.vote_mask&1) {
    auto proposed=find(r.history,safety.votes[0].node), committed=find(r.history,safety.committed);
    if (proposed<B && committed<B && a.tentative.market.executed>r.history.entries[proposed].node.position &&
        r.history.entries[committed].node.position<r.history.entries[proposed].node.position) ++a.executed_ahead;
  }
  return true;
}
// A receipt for a position this follower already holds, because it took the
// stream up at the proposal (follow_proposal) before the receipt came: the
// receipt's arrival numbers are held against the order all the same
// (arrival_audit), once each, in stream order, exactly as finish_tentative
// would have checked it. Since receipts leave after the proposal
// (docs/receipts.md) this is the usual case; before, such a
// receipt was compared and not checked. Evidence only: nothing it finds
// changes what is accepted, executed or voted for.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void audit_late(Actor<R,S,H,B,N,Bytes>& a, const TentativeReceipt& receipt) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(AUDIT); // S5b: measured apart (the receipt span's part)
#endif
#if TC_S5C_AUDIT_HISTORY
  audit_drain(a); // a kept receipt that waited on stored nodes
#endif
  const auto p = receipt.result.position; auto& audit = a.audit;
#if TC_S5C_AUDIT_CURSOR
  {
    // S5c: in position order. Ahead of the cursor, or its events no longer at
    // the stream: kept with the stream's base (take_receipt checked the proof
    // is a.high), audited by the drain (from stored nodes if need be).
    const auto c = audit_cursor_place(a, receipt.signer, receipt.term, receipt.base, p);
    const bool held = p > a.tail_base && p - a.tail_base <= a.tentative_count;
#if TC_S5C_DIAG_FATE
    if (c == 2) fate_mark(a.link.identity, p, FATE_BEHIND);
#endif
    if (c == 2) {
      // Behind the cursor and never audited (passed at its commit): audited now,
      // on its own: from the stream while it holds the events, else from stored
      // nodes (the proof take_receipt checked is a.high).
      if (held && !audited_before(a, p)) {
        Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
        arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen,
                      a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
      } else if (!held && a.audited_once[p % a.AUDIT_SLOTS] != p) audit_from_history(a, receipt, a.high);
      return;
    }
    if (c == 1 || !held) { audit_keep_at(a, receipt, a.high.statement.node, 0); audit_drain(a); return; }
    if (!audited_before(a, p)) {
      Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
      arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen,
                    a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
    }
    audit_cursor_pass(a, p);
    audit_drain(a);
    return;
  }
#endif
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // Format B with slots: request k is at tail_base + point + 1 + k (placement_offset).
  const uint64_t point = placement_offset();
  if (p <= a.tail_base + point || p - a.tail_base - point > a.tentative_count) return; // its events are not all held here
#else
  if (p <= a.tail_base || p - a.tail_base > a.tentative_count) return; // its events are not all held here
#endif
  const bool same_run = audit.count && audit.term == receipt.term && audit.signer == receipt.signer &&
                        equal(audit.base, receipt.base, 32);
  const auto last = same_run ? audit.steps[audit.count-1].position : 0;
  // Once each: one already checked in this run (a retransmission) is not
  // checked again. A run is taken up at the stream's first event since the
  // base, or continued at the position after its last; a later receipt that
  // arrives past a gap is not checked (as finish_tentative cannot either).
  if (same_run && p <= last && p >= audit.steps[0].position) return;
#if TC_FORMAT_B && TC_MAKER_SLOTS
  if (!(same_run && p == last + 1) && p != a.tail_base + point + 1) return;
  if (a.audited_once[p % a.LEAF_SLOTS] == p) return; // held already, in an earlier run
  a.audited_once[p % a.LEAF_SLOTS] = p;
#if TC_S5C_DIAG_FATE
  fate_mark(a.link.identity, p, FATE_AUDIT | FATE_BEHIND);
#endif
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen,
                a.tentative_events, uint32_t(p - a.tail_base - point), a.tail_base + point, p == a.term_start + point + 1);
#elif TC_S5C_AUDIT
  // S5c: past a gap it is kept and held when the run reaches it (audit_drain);
  // once each by position.
  if (!(same_run && p == last + 1) && p != a.tail_base + 1) { audit_keep(a, receipt); return; }
  if (audited_before(a, p)) return;
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen,
                a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
  audit_drain(a);
#else
  if (!(same_run && p == last + 1) && p != a.tail_base + 1) return;
  Arrival seen = receipt.arrival; if (receipt.index) copy32(seen.after, seen.root);
  arrival_audit(audit, receipt.signer, receipt.term, receipt.base, p, seen,
                a.tentative_events, uint32_t(p - a.tail_base), a.tail_base, p == a.term_start + 1);
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ bool accept_tentative(Actor<R,S,H,B,N,Bytes>& a, wire::Reader& reader,Execution execution={}) {
  auto& receipt=a.receipt; auto& proof=a.scratch.high; auto& request=a.request;
  decode_tentative(reader,receipt); wire::decode(reader,proof); wire::decode(reader,request);
  if (!reader.end() || !verify_tentative(a.committee,a.replica.stable.safety.market,receipt,a.receipt_scratch,a.scratch.crypto,a.receipt_head_checked))
    return false;
  return take_receipt(a,true,execution);
}
// One receipt, its signature already checked (a single receipt's path, or its
// whole window, accept_window): the follower's rules. `has_request`: a.request
// holds its request; without it a receipt is compared, audited or taken up at
// the proposal, and one that this follower would have to execute waits for
// the proposal instead (docs/receipts.md).
#if defined(TC_LANE_PROOF_ONCE) && TC_LANE_PROOF_ONCE
// A window's leaves all carry the same base proof (accept_window decodes
// it once into scratch.high, and nothing writes it again during the window; the committee changes
// only at an acknowledgement or a replay, never inside accept_window). Once take_receipt has
// verified it for a leaf of this window, the later leaves take that answer instead of verifying it
// again (certificate_key hashes the whole committee configuration each time: ~50 us). Scoped to one
// accept_window call (ProofOnce), keyed by the actor.
struct ProofOnceState { const void* owner; uint32_t ok, pad;
  // Section 16: the statement (view and node) of the proof that passed: a later leaf takes the answer
  // only for a proof naming the same statement (what take_receipt reads of it past this point).
  uint64_t view; uint8_t node[32];
};
__device__ ProofOnceState tc_proof_once;
__device__ unsigned long long tc_proof_once_counts[2];  // verified, taken (diagnostic)
template<typename Proof>
__device__ inline bool proof_once_holds(const void* a, const Proof& proof) {
#if defined(TC_BREAK_LANE_PROOF_ONCE_FAST) || defined(TC_BREAK_LANE_PROOF_ONCE)
  return tc_proof_once.owner == a && tc_proof_once.ok; // broken build: the statement not compared
#else
  return tc_proof_once.owner == a && tc_proof_once.ok && tc_proof_once.view == proof.statement.view &&
         equal(tc_proof_once.node, proof.statement.node, 32);
#endif
}
struct ProofOnce {
  __device__ explicit ProofOnce(const void* a) { tc_proof_once.owner = a; tc_proof_once.ok = 0; }
  __device__ ~ProofOnce() { tc_proof_once.owner = nullptr; tc_proof_once.ok = 0; }
};
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ bool take_receipt(Actor<R,S,H,B,N,Bytes>& a,bool has_request,Execution execution={}) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(RECEIPT);
#endif
  // held_pad: which exit this call took (read by accept_window, which holds
  // a leaf not taken for a reason of timing against stored nodes instead, and
  // logged by trace builds)
  // took (11 no leader for this view here, or another signer; 12 another
  // term; 13 another term base; 14 a base proof of this view or later; 1 the
  // proof or the request does not check; 2 the term's end;
  // 3 base fetched; 4 base not on the committed chain or position at/below it;
  // 5 another base proof; 6 nothing kept to compare; 7 compared and audited
  // late; 8 differs, carried stream dropped; 9 a gap; 10 waits for the
  // proposal; 0 executed or deferred).
  a.held_pad=0;
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG_RECEIPT
  TC_DT_SPAN(RCPT_CHECKS);
#endif
  auto& receipt=a.receipt; auto& proof=a.scratch.high; auto& request=a.request;
  auto& r=a.replica; auto& safety=r.stable.safety; uint8_t id[32];
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap_start();
#endif
  // Every receipt of a view carries the same base proof. Once this actor has
  // verified it for this view, an identical copy is not verified again.
#if defined(TC_LANE_PROOF_ONCE_FAST) && TC_LANE_PROOF_ONCE_FAST && defined(TC_LANE_PROOF_ONCE) && TC_LANE_PROOF_ONCE
  // The window's proof already verified in this accept_window call: `proven` is only read to skip
  // verify_prepare, so the byte compare with a.high is not needed then.
  bool proven=proof_once_holds(&a, proof) || (a.execution_ready && identical(a.high,proof));
#else
  bool proven=a.execution_ready && identical(a.high,proof);
#endif
#if defined(TC_LANE_PROOF_ONCE) && TC_LANE_PROOF_ONCE
  if (!proven && proof_once_holds(&a, proof)) { proven = true; ++tc_proof_once_counts[1]; }
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(43); if (!proven) ::tc::lane::lap(57);
#endif
  // Receipts are per term (format 4, spec 4.2): one of the term this
  // validator is in, from that term's leader, naming that term's base. One of
  // an older term is refused here whatever view it was signed in.
  Term term;
#if TC_S5C_LEAF_TERM_ONCE
  uint32_t leader;
  if (a.leaf_leader_set) { term=a.leaf_term; leader=a.leaf_leader; }
  else leader=expected_leader(a,term);
#if TC_S5C_LEAF_TERM_CHECK
  if (a.leaf_leader_set) { Term t2; const uint32_t l2=expected_leader(a,t2);
    if (l2!=leader || t2.term!=term.term || t2.start!=term.start || !equal(t2.base,term.base,32)) atomicAdd(&tc_leaf_term_diff,1ull); }
#endif
#ifdef TC_BREAK_S5C_LEAF_TERM_ONCE
  if (a.leaf_leader_set) ++term.term; // broken build: the cached term read one off
#endif
  if (receipt.signer>=N || leader!=receipt.signer) { a.held_pad=11; return false; }
#else
  if (receipt.signer>=N || expected_leader(a,term)!=receipt.signer) { a.held_pad=11; return false; }
#endif
  if (receipt.term!=term.term) { a.held_pad=12; return false; }
  if (!equal(receipt.base,term.base,32)) { a.held_pad=13; return false; }
  if (proof.statement.view>=safety.view) { a.held_pad=14; return false; }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(45);
#endif
  if ((!proven && !verify_prepare(a.committee,proof,r.history.genesis,a.scratch.crypto)) ||
      (has_request && (!request_identity(request,id) || !equal(id,receipt.request,32)))) { a.held_pad=1; return false; }
#if defined(TC_LANE_PROOF_ONCE) && TC_LANE_PROOF_ONCE
  // The statement of the proof this leaf passed with (verified, or identical to a.high).
  if (tc_proof_once.owner == &a && !proof_once_holds(&a, proof)) {
    tc_proof_once.ok = 1; tc_proof_once.view = proof.statement.view; copy32(tc_proof_once.node, proof.statement.node); ++tc_proof_once_counts[0]; }
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(47);
#endif
  // Past the outgoing leader's last node, positions are the next term's:
  // a receipt of this term for one of them is refused (spec 4.2).
  if (safety.vote_mask&1) {
    auto voted=find(r.history,safety.votes[0].node);
    if (voted<B && receipt.result.position>r.history.entries[voted].node.position &&
        last_of_term(r.history,safety,safety.votes[0].node)) { a.held_pad=2; return false; }
  }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(49);
#endif
  // The proof names the node the leader's stream is based on in this view.
#if TC_S5C_LEAF_BASE_ONCE
  // S5c (item 3): the base's place in the stored history and whether it
  // extends the committed node, once a window (accept_window), as the term.
  uint32_t parent; bool base_extends;
  if (a.leaf_base_set && equal(a.leaf_base_node,proof.statement.node,32)) { parent=a.leaf_base_at; base_extends=a.leaf_base_extends; }
  else {
    parent=find(r.history,proof.statement.node);
    base_extends=parent<B && extends(r.history,proof.statement.node,safety.committed);
    if (a.leaf_leader_set) { copy32(a.leaf_base_node,proof.statement.node); a.leaf_base_at=parent; a.leaf_base_extends=base_extends; a.leaf_base_set=1; }
  }
#if TC_S5C_LEAF_TERM_CHECK
  if (parent!=find(r.history,proof.statement.node) || (parent<B && base_extends!=extends(r.history,proof.statement.node,safety.committed))) atomicAdd(&tc_leaf_term_diff,1ull);
#endif
  if (parent==B) { a.held_pad=3; fetch_receipt_base(a,proof.statement,receipt.result.position); return true; }
  if (!base_extends || receipt.result.position<=r.history.entries[parent].node.position) { a.held_pad=4; return false; }
#else
  auto parent=find(r.history,proof.statement.node);
  if (parent==B) { a.held_pad=3; fetch_receipt_base(a,proof.statement,receipt.result.position); return true; }
  if (!extends(r.history,proof.statement.node,safety.committed) || receipt.result.position<=r.history.entries[parent].node.position) { a.held_pad=4; return false; }
#endif
#if TC_VS_TAIL_TERM
  // A tail kept from another term
  // (this validator's own stream of a view it led, or its follow of another
  // term) is another stream; compared with this term's receipts it can only be
  // refused. Not carried: the stream starts at the base (its events still pooled).
  // vt-h2 (base compared alone): still refused 1 at two validators: a failed
  // view's next term can have the same base node; the term number decides too.
#ifndef TC_BREAK_VS_TAIL_TERM
  if (!a.execution_ready && (a.tail_term!=term.term || !equal(a.term_base,term.base,32))) a.tail_kept=0;
#else
  if (!a.execution_ready && a.tail_term==term.term && equal(a.term_base,term.base,32)) a.tail_kept=0; // broken build: the condition inverted
#endif
  if (!a.execution_ready) a.tail_term=term.term;
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(51);
#endif
  if (!a.execution_ready) { base_stream(a,parent); a.high=proof; copy32(a.term_base,term.base); a.term_start=term.start; }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(53);
#endif
  if (!same(a.high.statement,proof.statement)) { a.held_pad=5; return false; }
  // A follower that holds this view's proposal past where its stream is (it
  // stored, replayed and voted for it) takes the stream up there, whole,
  // rather than executing the proposal's events again one receipt at a time
  // (docs/receipts.md). Until 12 November only a gap in the
  // receipts did this. The state is the same: the proposal's own replay.
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG_RECEIPT
  TC_DT_SPAN(RCPT_TAIL);
#endif
  if (receipt.result.position>a.tentative.market.executed) follow_proposal(a);
  if (receipt.result.position<=a.tentative.market.executed) {
    // A retransmission for a position already executed here. Older than the
    // results still kept: nothing to compare it with, and nothing to do.
    auto prior=auth::receipt_at(a.tentative,receipt.result.position);
    if (!prior) { a.held_pad=6; return true; }
#if defined(TC_RECEIPT_COUNTERS)
    // TEST ONLY mutants: bit 1 confirms without comparing; bit 2 compares the
    // leaf kept for the position before (a stale leaf).
    auto compared=prior;
    if ((tc_receipt_mutant&4) && receipt.result.position>1) { auto stale=auth::receipt_at(a.tentative,receipt.result.position-1); if (stale) compared=stale; }
    if ((tc_receipt_mutant&2) || (equal(prior->request,receipt.request,32) && same_result(compared->result,receipt.result,a.receipt_scratch))) {
      a.held_pad=7; audit_late(a,receipt); return true;
    }
#else
    if (equal(prior->request,receipt.request,32) && same_result(prior->result,receipt.result,a.receipt_scratch)) {
      a.held_pad=7; audit_late(a,receipt); return true;
    }
#endif
#if TC_LYING_PROOF
    proof_refused(a.link.identity, receipt, a.window_leaves); // kept for the lying-leader proof (lying_proof.cuh)
#endif
    a.held_pad=8; drop_carried(a); return false;
  }
  if (receipt.result.position-a.tentative.market.executed!=1) { a.held_pad=9; return true; } // Retransmission supplies the missing position.
#if TC_MAKER_SLOTS || TC_SETTLEMENT
  // slots on: the section and events come with the proposal; settlement on: so
  // does an import, which each follower admits against its own ring.
  if (true) { a.held_pad=10; a.window_waited = 1; return true; } // slots on: the section and events come with the proposal
#else
  if (!has_request) { a.held_pad=10; a.window_waited = 1; return true; } // its events come with the proposal
#endif
  if (a.tentative_count==H) { ++a.resource_deferrals; return false; }
  return finish_tentative(a,execution);
}
