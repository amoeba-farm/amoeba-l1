// The carried tentative tail and the stream: settlement, carry_tail, node time, base_stream,
// maker slots, drop_carried, follow_proposal.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// Whether the stream this actor holds passes through history node `parent`,
// and if so, the stream with its tail cut to what follows that node.
//
// Until now a change of view threw the tentative tail away: the next leader
// executed every undecided request again from the decided node, signed a new
// receipt for each, and every follower executed them again too. Nearly every
// order was executed and signed twice. A tail is a deterministic function of
// the events before it, so it is still exact when the new view's base lies on
// it: same transcript root at that position means the same events and
// outcomes since genesis, hence the same state there and after.
//
// This changes no rule of agreement. A proposal is still validated by every
// voter replaying its events from its parent. The tail is only where a leader
// continues from and what a follower has ready.
#if TC_SETTLEMENT
// The ring row an import names (its ring key), or false for a request that is
// not a well-formed import.
TC_FN bool import_row(const auth::Request& request, settle::RingRow& row) {
#if TC_LIST_STREAM
  // A list row's ring key (section 8.2, hold and retry): (LIST_STREAM, OP_LIST,
  // sequence), value = its byte count, source 0. ring_check is ABSENT on (market,
  // op, n) alone, so the held proposal is taken again once the row is posted; its
  // digest is then compared by apply_list (ring_check_list).
  if (settle::parse_list(request.bytes, request.length)) {
    const uint8_t* b = request.bytes + 104;
    row = {}; row.market = settle::LIST_STREAM; row.op = settle::OP_LIST;
    row.n = settle::le64(b + 32); row.value = settle::le64(b + 48);
    return true;
  }
#endif
  TxVector tx; uint32_t market = 0;
  if (!settle::parse_import(request.bytes, request.length, tx, market)) return false;
#if TC_CREDIT && TC_ORACLE_CASH
  // The house's revenue has no ring row (settle/chain.cuh OP_HOUSE_REVENUE): never held for one.
  if (tx.op == settle::OP_HOUSE_REVENUE) return false;
#endif
  row = {}; row.market = market; row.op = tx.op; row.n = tx.target;
  row.value = settle::row_value(tx); row.source = settle::row_source(tx);
  settle::set_row_account(row, tx.account);
  return true;
}
// The leader's import (section 9 item 1): at the end of a pass that ran nothing,
// when its own ring holds the row the market's phase takes next (Open: a close;
// Closed: a settle), the import request is built from that row and pooled, with
// an arrival entry like any request; the pass then executes it, and it ends the
// node (execution_step). Nothing is pooled while the stream already ends in an
// import, when the pool is full, or when the same request is pooled already.
#if TC_LIST_STREAM
// The list stream's leader (docs/oracle.md,
// "Ordering: batches and notes"): the newest row of its own ring for (LIST_STREAM, OP_LIST, its
// state's sequence + 1), as a list request with prev = its state's last digest.
// The same pooling as an import: one a node, nothing twice, an arrival entry with
// ARRIVAL_NO_SLOT. A ring row naming more than LIST_BATCH_BYTES is not pooled.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool pool_list(Actor<R,S,H,B,N,Bytes>& a) {
  const settle::Ring* ring = a.tentative.ring;
  if (!ring || a.import_ended || a.request_count == a.POOL) return false;
  const volatile settle::Ring* r = ring;
  const uint64_t published = r->published;
  __threadfence();
  const uint64_t first = published > settle::RING_ROWS ? published - settle::RING_ROWS : 0;
  const uint64_t next = a.tentative.settle.list_seq + 1;
  for (uint64_t i = published; i > first; --i) {  // newest first
    const volatile settle::RingRow& v = r->rows[(i - 1) % settle::RING_ROWS];
    if (v.market != settle::LIST_STREAM || v.op != settle::OP_LIST || v.n != next) continue;
    if (!v.value || v.value > settle::LIST_BATCH_BYTES) return false;
    // The row and the id in actor storage, not on the stack (the compiler hazard, slots/bank.cuh).
    auto& row = a.import_build_row;
    row = {}; row.market = v.market; row.op = v.op; row.n = v.n; row.value = v.value;
    for (unsigned k = 0; k < 32; ++k) row.reserved[k] = v.reserved[k];
    auto& request = a.requests[a.request_count];
    request.length = settle::list_request(request.bytes, a.genesis.id, row, a.tentative.settle.list_digest);
    for (unsigned k = 0; k < a.request_count; ++k)
      if (a.requests[k].length == request.length && equal(a.requests[k].bytes, request.bytes, request.length)) return false;
    if (!import_identity(request, a.import_build_id) ||
        !arrival_append(a.arrivals, a.request_count, ARRIVAL_NO_SLOT, a.import_build_id)) {
      a.error = ACTOR_STATE; return false;
    }
    ++a.request_count; ++a.imports_pooled;
    return true;
  }
  return false;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool pool_import(Actor<R,S,H,B,N,Bytes>& a) {
#if TC_LIST_STREAM
  if (a.tentative.market.market == settle::LIST_STREAM) return pool_list(a);
#endif
  const settle::Ring* ring = a.tentative.ring;
  if (!ring || a.import_ended || a.request_count == a.POOL) return false;
  const auto phase = a.tentative.settle.record.phase;
  uint8_t op = phase == settle::PHASE_OPEN ? settle::OP_CLOSE : phase == settle::PHASE_CLOSED ? settle::OP_SETTLE : 0;
  if (!op) return false;
  const volatile settle::Ring* r = ring;
  const uint64_t published = r->published;
  __threadfence();
  const uint64_t first = published > settle::RING_ROWS ? published - settle::RING_ROWS : 0;
#if TC_MAKER_SLOTS
  // The oracle price (spec 2 section 2.3), while Open and with no close row: the
  // newest OP_ORACLE_PRICE row for this market, unless the state's oracle
  // reference already is its tick (it was imported; or a newer row says the
  // same tick: importing it would change nothing). Read from the state, not
  // kept by this leader, so a new leader or a restarted one pools nothing twice.
  // The import ends its node, so the next node's placement point re-guards every
  // resting slot quote against the new reference before any outside request runs.
  bool oracle = false;
  if (op == settle::OP_CLOSE) {
    bool close = false;
    for (uint64_t i = published; i > first && !close; --i)
      close = r->rows[(i - 1) % settle::RING_ROWS].market == a.tentative.market.market &&
              r->rows[(i - 1) % settle::RING_ROWS].op == settle::OP_CLOSE;
    if (!close) { op = settle::OP_ORACLE_PRICE; oracle = true; }
  }
#endif
  for (uint64_t i = published; i > first; --i) {  // newest first
    const volatile settle::RingRow& v = r->rows[(i - 1) % settle::RING_ROWS];
    if (v.market != a.tentative.market.market || v.op != op) continue;
#if TC_NODE_TIME && defined(TC_NT_TEST_HOOKS)
    // TEST ONLY (runner --nt-withhold): this leader withholds a row it holds.
    if ((tc_nt_withhold_mask >> a.link.identity) & 1) { a.nt_withheld = 1; return false; }
#endif
#if TC_MAKER_SLOTS
    if (oracle) {
      const auto& held = a.tentative.bank.oracle;
      if (held.present && held.value == settle::oracle_tick(a.tentative.settle.terms, v.value)) return false;
    }
#endif
    // The row and the id in actor storage, not on the stack (the compiler hazard, slots/bank.cuh).
    auto& row = a.import_build_row;
    row = {}; row.market = v.market; row.op = v.op; row.source = v.source; row.n = v.n; row.value = v.value;
    auto& request = a.requests[a.request_count];
    request.length = settle::import_request(request.bytes, a.genesis.id, row);
    for (unsigned k = 0; k < a.request_count; ++k)
      if (a.requests[k].length == request.length && equal(a.requests[k].bytes, request.bytes, request.length)) return false;
    if (!import_identity(request, a.import_build_id) ||
        // Format B: ARRIVAL_NO_SLOT is UINT32_MAX (arrival.cuh), which format 5's receipt leaf
        // takes (one form since the merged tree's
        // ready_sequence slot dropped for node time's constant).
        !arrival_append(a.arrivals, a.request_count, ARRIVAL_NO_SLOT, a.import_build_id)) {
      a.error = ACTOR_STATE; return false;
    }
    ++a.request_count; ++a.imports_pooled;
    return true;
  }
  return false;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool carry_tail(Actor<R,S,H,B,N,Bytes>& a, uint32_t parent) {
#if TC_MAKER_SLOTS && !TC_FORMAT_B
  // With slots on a tail executed past a node's end is exact only if it ran
  // after the next node's section (spec 2 section 4.4: a tail keeps its
  // section). It carries when the leader cut its stream at exactly this node's
  // end (slot_stream_cut: the market digest there is the node's), or when
  // nothing ran past the node (the stream is the node's final state: the same
  // digest; the section is applied at the stream's start). Otherwise the stream
  // starts again from the node; what the tail ran stays pooled. The transcript
  // root alone does not bind a placement point after the last event.
  a.cut_carried = 0;
  {
    const auto& node_entry = a.replica.history.entries[parent];
    const auto at = node_entry.node.position;
    const bool cut = a.cut_position == at && equal(a.cut_digest, node_entry.execution.market.digest, 32);
    if (!cut && (at != a.tentative.market.executed || !equal(a.tentative.market.digest, node_entry.execution.market.digest, 32)))
      return false;
    a.cut_carried = cut;
  }
#endif
#if TC_FORMAT_B
  const auto& entry = a.replica.history.entries[parent];
  auto position = entry.node.position, head = a.tentative.market.executed;
#if TC_MAKER_SLOTS
  // Format B with slots: the stream holds its start's placement point and, past
  // a cut, the cut's: positions = requests + 1 (+ 1 past the cut).
  const uint64_t points = 1 + (a.cut_position != UINT64_MAX && a.cut_position < head ? 1 : 0);
  if (!a.tail_kept || position < a.tail_base || position > head || head - a.tail_base != a.tentative_count + points)
    return false;
#else
  if (!a.tail_kept || position < a.tail_base || position > head || head - a.tail_base != a.tentative_count) return false;
#endif
  if (position > a.tail_base) {
    // Format B (plan I12): the base is the node's parent and the stream's leaves
    // at the node's positions give its event root (history.cuh continues).
    const auto up = find(a.replica.history, entry.node.parent);
#if TC_MAKER_SLOTS
    // With slots on, past the node only across this leader's cut at its end (cut_digest
    // holds the cut's placement leaf under B; history.cuh continues_cut).
    if (up == B || !continues_cut(a.tentative, a.genesis, a.tail_history, a.tail_base, entry.node,
                                  a.replica.history.entries[up].node.position,
                                  a.cut_position == position ? a.cut_digest : nullptr)) return false;
#else
    if (up == B || !continues(a.tentative, a.genesis, a.tail_history, a.tail_base, entry.node,
                              a.replica.history.entries[up].node.position)) return false;
#endif
  } else if (!continues(a.tentative, a.genesis, a.tail_history, a.tail_base, entry.node, 0)) return false;
#if TC_MAKER_SLOTS
  a.cut_carried = position < head;
#endif
#else
  const auto& entry = a.replica.history.entries[parent];
  auto position = entry.node.position, head = a.tentative.market.executed;
  if (!a.tail_kept || position < a.tail_base || position > head || head - a.tail_base != a.tentative_count) return false;
  const uint8_t* mine = nullptr;
  if (position == a.tail_base) mine = a.tail_history;
  else if (position == head) mine = a.tentative.history;
  else if (auto kept = auth::receipt_at(a.tentative, position)) mine = kept->result.history;
  if (!mine || !equal(mine, entry.execution.history, 32)) return false;
#endif
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // The node's requests (its placement point is not one); x the base: none.
  auto dropped = position == a.tail_base ? 0u : uint32_t(position - a.tail_base - 1);
#else
  auto dropped = uint32_t(position - a.tail_base);
#endif
#if TC_BATCH_WIRE
  batch::wire_num_shift(a, dropped, a.tentative_count);
#endif
  for (unsigned i = dropped; i < a.tentative_count; ++i) a.tentative_events[i-dropped] = a.tentative_events[i];
  a.tentative_count -= dropped;
  return true;
}
#if TC_NODE_TIME
// The leader's stamp at its cut (section 1): its host clock, never below the
// parent's time. Not fresh: counted (clock_stale_cuts) and marked (stamp_stale):
// a leader without a fresh clock does not propose (drive); its view times out.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint64_t actor_stamp(Actor<R,S,H,B,N,Bytes>& a, uint64_t parent_time) {
  uint64_t ns = 0, ms = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  const bool fresh = clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms);
  if (!fresh) ++a.clock_stale_cuts;
  // No fresh clock: this stream's node is not proposed (drive); the view times out.
#ifndef TC_BREAK_NT_STALE_LEADS
  a.stamp_stale = !fresh;
#endif
  a.nt_withheld = 0;
  return leader_stamp(ms, parent_time);
}
// The stream's stamp is transit/2 old by a fresh clock (false without one).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool stamp_aged(Actor<R,S,H,B,N,Bytes>& a) {
  uint64_t ns = 0, ms = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  if (!clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms)) return false;
  return ms > a.tentative.node_time && ms - a.tentative.node_time >= a.time_p.transit_ms / 2;
}
// The stream's stamp is already past tolerance + transit by a fresh clock (record section
// 8 item 1c): a node with it is refused as late by every voter whose clock agrees
// (time_verdict); false without a fresh clock.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool stamp_stale_late(Actor<R,S,H,B,N,Bytes>& a) {
  uint64_t ns = 0, ms = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  if (!clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms)) return false;
  return ms > a.tentative.node_time && ms - a.tentative.node_time > a.time_p.tolerance_ms + a.time_p.transit_ms;
}
#ifdef TC_NT_TEST_HOOKS
// TEST ONLY: the runner's lead hold (tc_nt_hold_lead_until_ms) is on at this clock.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool nt_lead_held(Actor<R,S,H,B,N,Bytes>& a) {
  uint64_t ns = 0, ms = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms);
  return ms < tc_nt_hold_lead_until_ms;
}
#endif
// Re-stamp only an EMPTY stream (no event, no import applied): its node holds
// nothing but the placement point, which runs again at the new time.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool restamp_due(Actor<R,S,H,B,N,Bytes>& a) {
#ifndef TC_BREAK_NT_RESTAMP_FULL
  if (a.tentative_count) return false;
#if TC_SETTLEMENT
  if (a.import_ended) return false;
#endif
#endif
#if TC_NT_FRESH_LEAD
  // A stream stamped without a fresh clock is never
  // proposed (drive), so it runs nothing (execution_step) and stays empty; it is stamped
  // again as soon as this validator's clock is fresh, not after transit/2.
  if (a.stamp_stale) {
    uint64_t ns = 0, ms = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    if (!clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms)) return false;
    ++a.fresh_lead_restamps; return true;
  }
#endif
  return stamp_aged(a);
}
#endif
#if TC_NT_FRESH_LEAD && !TC_NODE_TIME
#error "TC_NT_FRESH_LEAD needs TC_NODE_TIME"
#endif
#if TC_NT_RESTAMP_WINDOW
#if !TC_NODE_TIME
#error "TC_NT_RESTAMP_WINDOW needs TC_NODE_TIME"
#endif
// A leader's window executed by the grid job (queued by
// execution_step, run by the turn, taken by the next execution_step) is part of one step.
// The re-stamp reads the clock, so it can fall due between the queue and the take (a
// carried cut whose stamp is transit/2 old, the clock fresh again after the lease); it
// would re-base the stream under the job's window, whose take then fails (the job's
// fault 2: ACTOR_STATE). While this validator's window is in the job, no re-stamp: the
// window is taken first, as on the scalar path, where it would have run in the same step.
// The execution job (parallel/tentative_job.cuh: phase, owner; JOB_EMPTY is 0) is read
// only; an execution with no job (ScalarTentativeExecution) never holds one.
template<typename E, typename A>
TC_FN auto restamp_window_held(const E& e, const A& a, int) -> decltype(e.job.phase, e.job.owner, bool()) {
#if defined(TC_BREAK_NT_RESTAMP_WINDOW)
  return e.job.phase == 1 && e.job.owner == a.link.identity;  // broken build: JOB_QUEUED only, never so at a step's start
#else
  return e.job.phase != 0 && e.job.owner == a.link.identity;
#endif
}
template<typename E, typename A> TC_FN bool restamp_window_held(const E&, const A&, long) { return false; }
#endif
// Base the stream on history node `parent` for the current view: continue the
// stream held from an earlier view if it passes through that node, otherwise
// start from the node's own state with no tail.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void base_stream(Actor<R,S,H,B,N,Bytes>& a, uint32_t parent) {
  const auto& entry = a.replica.history.entries[parent];
#if TC_FORMAT_B
  a.tail_carried = carry_tail(a, parent);
#if TC_NODE_TIME
  // Record section 8 item 1c: at this leader's own view start, a kept tail whose stamp is
  // already past tolerance + transit can only be refused (run t7: 12,126 ms); it is not
  // carried: the stream starts from the node under a fresh stamp and the tail's events,
  // still pooled (the view start clears the pool's mask), run again.
  if (a.tail_carried && a.lead_view == a.replica.stable.safety.view && stamp_stale_late(a)) {
    ++a.time_carry_stale;
#ifndef TC_BREAK_NT_CARRY_STALE
    a.tail_carried = false;
#endif
  }
  if (a.tail_carried && a.lead_view == a.replica.stable.safety.view && stamp_stale_late(a)) ++a.time_carry_stale_kept;
#endif
  if (!a.tail_carried) {
    a.tentative = entry.execution; copy32(a.tentative_root, entry.node.state); a.tentative_root_known = 1;
    a.tentative_count = 0;
#if TC_NODE_TIME
    a.tentative.node_time = actor_stamp(a, entry.node.time);  // the next node starts here
#endif
  }
  // Format B: the stream is now based on this node; a new version tag for its
  // kept trees (plan I13; the state root does not change).
  auth::set_version(a.tentative, entry.node.id, ++a.tentative_serial);
#if TC_SETTLEMENT
  a.tentative.settle.base = entry.node.position;  // the next node is built on this one (a carried tail too)
  copy32(a.tentative.settle.tag, a.tentative.market.digest);
#endif
  a.tail_base = entry.node.position; copy32(a.tail_history, entry.node.id);
#else
  a.tail_carried = carry_tail(a, parent);
  if (!a.tail_carried) {
    a.tentative = entry.execution; copy32(a.tentative_root, entry.node.state); a.tentative_root_known = 1;
    a.tentative_count = 0;
  }
  a.tail_base = entry.node.position; copy32(a.tail_history, entry.execution.history);
#endif
  a.tail_kept = 0; a.execution_ready = 1;
#if TC_MAKER_SLOTS
  a.cut_position = UINT64_MAX; // used (carried) or obsolete
  if (!a.tail_carried) a.cut_carried = 0;
#endif
#if TC_SETTLEMENT
  // A carried tail that ends in an import is a whole node already: nothing more runs in it.
  a.import_ended = a.tentative_count &&
                   settle::is_import(a.tentative_events[a.tentative_count-1].bytes, a.tentative_events[a.tentative_count-1].length);
#endif
}
#if TC_MAKER_SLOTS
// The most bytes a node's section may take so that its LEADER_PROPOSAL still
// fits one journal record and one message (Bytes) with a full window of the
// largest requests: Bytes - H x (MAX_REQUEST_BYTES + 4, the length prefix)
// - 8 KiB for the rest of the command (node, proof, decision or reports;
// INFERRED bound: the zero-filled rest measured 372 B in the fixture, the
// certificates and reports were not measured). 64 KiB, H 32: 28,960 B.
template<uint32_t H, uint32_t Bytes>
TC_FN uint32_t slot_section_cap() {
  constexpr uint64_t events = uint64_t(H) * (auth::MAX_REQUEST_BYTES + 4) + 8192;
  return Bytes > events ? uint32_t(Bytes - events) : 2u;
}
// The leader's node starts (spec 2 section 4.4): its section is built from the
// mailboxes against the parent's final state (the stream's state, just based,
// with no tail) and applied through the guard before the first request. The
// section is fixed from here; later outputs wait for the next node. A section
// the guard's structure check refuses (not expected from slot_section_build)
// is replaced by the empty one, which is always applied (re-guarding).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool slot_stream_start(Actor<R,S,H,B,N,Bytes>& a) {
  if (!a.section_proposed) slot_proposer_forget(a.proposer, a.stream_section, a.stream_section_len);
  a.section_proposed = 0;
  a.stream_section_len = slot_section_build(a.proposer, a.tentative, a.stream_section, a.mailbox_copy, slot_section_cap<H,Bytes>());
#if TC_NODE_TIME
  const uint64_t stamp = a.tentative.node_time;  // base_stream's stamp
#endif
  bool applied = a.stream_section_len >= 2 && auth::apply_section(a.tentative, a.stream_section, a.stream_section_len, a.scratch.auth);
  if (!applied) {
    a.tentative = a.replica.history.entries[find(a.replica.history, a.high.statement.node)].execution;
#if TC_NODE_TIME
    a.tentative.node_time = stamp;
#endif
    a.stream_section_len = 2; a.stream_section[0] = a.stream_section[1] = 0;
    applied = auth::apply_section(a.tentative, a.stream_section, 2, a.scratch.auth);
  }
  slots::section_hash(a.stream_section, a.stream_section_len, a.stream_section_hash);
  a.tentative_root_known = 0; ++a.sections_started;
  if (a.stream_section[0] || a.stream_section[1]) ++a.sections_nonempty;
  return applied;
}
// The leader's cut (carried tails with slots on): once this view's proposal is
// made and before the stream runs past it, the next node's section is built
// against the proposed node's final state and applied there, as
// slot_stream_start would at the next view's start. Only when the stream is
// exactly that state (position and market digest); otherwise no cut is made
// and a tail run past the node is dropped at the next view (as before).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool slot_stream_cut(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica; const auto view = r.stable.safety.view;
  if (a.lead_view != view || r.stable.proposed.view != view || a.cut_view == view) return true;
  a.cut_view = view;
  const auto proposed = find(r.history, r.stable.proposed.node);
  if (proposed == B) return true;
  const auto& entry = r.history.entries[proposed];
#if TC_FORMAT_B
  // Format B: the stream is the proposed node's final state when it ends at the
  // node's position with the node's last leaf (the leader's own stream).
  if (a.tentative.market.executed != entry.node.position || !equal(a.tentative.history, entry.execution.history, 32))
    return true;
#else
  if (a.tentative.market.executed != entry.node.position || !equal(a.tentative.market.digest, entry.execution.market.digest, 32))
    return true;
  copy32(a.cut_digest, entry.execution.market.digest);
#endif
  a.section_proposed = 0;
  a.stream_section_len = slot_section_build(a.proposer, a.tentative, a.stream_section, a.mailbox_copy, slot_section_cap<H,Bytes>());
#if TC_NODE_TIME
  const uint64_t stamp = actor_stamp(a, entry.node.time);  // the next node starts at this cut
  a.tentative.node_time = stamp;
#endif
  bool applied = a.stream_section_len >= 2 && auth::apply_section(a.tentative, a.stream_section, a.stream_section_len, a.scratch.auth);
  if (!applied) {
    a.tentative = entry.execution;
#if TC_NODE_TIME
    a.tentative.node_time = stamp;
#endif
    a.stream_section_len = 2; a.stream_section[0] = a.stream_section[1] = 0;
    applied = auth::apply_section(a.tentative, a.stream_section, 2, a.scratch.auth);
  }
  slots::section_hash(a.stream_section, a.stream_section_len, a.stream_section_hash);
#if TC_FORMAT_B
  copy32(a.cut_digest, a.tentative.history);  // the cut's placement leaf (carry_tail, continues_cut)
#endif
  a.tentative_root_known = 0; ++a.sections_started; ++a.sections_cut;
  if (a.stream_section[0] || a.stream_section[1]) ++a.sections_nonempty;
  a.cut_position = entry.node.position;
  return applied;
}
#endif
// A stream kept from an earlier view turned out not to be the one this view's
// leader is signing. Let go of it; the next receipt bases the stream afresh.
// A stream built under this leader's own receipts is never dropped this way:
// a disagreement there is the leader's, and its receipt is simply refused.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void drop_carried(Actor<R,S,H,B,N,Bytes>& a) {
  if (!a.tail_carried) return;
  a.execution_ready = a.tail_kept = a.tail_carried = a.tentative_count = 0;
}
// A follower behind the leader's stream by a gap no receipt will fill (the
// leader kept a tail from an earlier view and sends receipts only for what it
// has executed since) takes the stream up at this view's proposal instead. It
// has already replayed and stored that proposal: its state becomes the
// stream's state and its events the tail.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void follow_proposal(Actor<R,S,H,B,N,Bytes>& a) {
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG_RECEIPT
  TC_DT_SPAN(RCPT_FOLLOW);
#endif
  auto& r = a.replica; auto& safety = r.stable.safety;
  if (!(safety.vote_mask & 1)) return;
  auto at = find(r.history, safety.votes[0].node);
  if (at == B) return;
  const auto& entry = r.history.entries[at];
  if (entry.node.view != safety.view || !equal(entry.node.parent, a.high.statement.node, 32) ||
      entry.node.position <= a.tentative.market.executed) return;
  for (unsigned i = 0; i < a.evidence_count; ++i) {
    const auto& stored = a.evidence[i];
    if (stored.kind != STORE_PREFIX || !equal(stored.node.id, entry.node.id, 32)) continue;
#if TC_FORMAT_B && TC_MAKER_SLOTS
    // Format B with slots: the node's placement point holds its first position.
    if (stored.count + 1 > H || entry.node.position - a.tail_base != stored.count + 1) return;
#else
    if (stored.count > H || entry.node.position - a.tail_base != stored.count) return;
#endif
    a.tentative = entry.execution; copy32(a.tentative_root, entry.node.state); a.tentative_root_known = 1;
    a.tentative_count = stored.count;
#if TC_BATCH_WIRE
    batch::wire_num_clear(a, 0, stored.count);
#endif
    for (unsigned n = 0; n < stored.count; ++n) a.tentative_events[n] = stored.events[n];
    a.tail_carried = 0;
    { const auto ci = find(r.history, safety.committed);
      if (ci < B && r.history.entries[ci].node.position < entry.node.position) ++a.followed_ahead; }
    return;
  }
}
#if TC_FORMAT_B && TC_MAKER_SLOTS
// Format B with slots: a stream based at tail_base holds the node's placement
// point at tail_base + 1 and its requests from tail_base + 2 (follow_proposal:
// a node spans count + 1 positions). The arrival audit's events are requests
// only, so it is given the point's position as its base. (A follower's tail
// carried past a cut holds a second point: not covered, see the S4b record.)
TC_FN uint64_t placement_offset() {
#if defined(TC_RECEIPT_COUNTERS)
  if (tc_receipt_mutant & 8) return 0; // TEST ONLY: the point forgotten (gap 2's broken form)
#endif
  return 1;
}
#endif
