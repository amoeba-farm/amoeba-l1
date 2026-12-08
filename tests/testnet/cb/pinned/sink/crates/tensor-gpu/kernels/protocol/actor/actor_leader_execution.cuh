// The leader's proposal basis, expected_leader, emit_window, and the execution steps
// (execution_step, advance_execution, advance_window, work_pending).
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// What a proposal in this validator's view would be justified by (spec 4.1,
// A2): the prepare certificate of the view before (1), or the certificate the
// timeout certificate of the view before names (2); none (0). `justify` is
// that certificate's statement; basis_certificate copies the certificate.
// The timeout certificate itself is the journaled r.stable.latest_timeout.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint32_t proposal_basis(const Actor<R,S,H,B,N,Bytes>& a, Statement& justify) {
  auto& r = a.replica; auto& safety = r.stable.safety;
  if (!safety.view) return 0;
  const auto& tc = r.stable.latest_timeout;
  // A regime's first proposal (spec 2.11 step 3, rules 2 and 6): on the base
  // certificate of the F the reports this validator fell back with name,
  // while it holds no certificate of the regime, with no timeout certificate
  // or one entering this view whose highest certificate is the regime root.
  if (regime_open(r.stable) && a.fallback_command.restart.count &&
      same(safety.prepared.statement, root_statement(a.committee, safety.market)) &&
      (!timeout_view(tc) || (timeout_high_at(tc) == N && timeout_view(tc) + 1 == safety.view))) {
    justify = base_certificate<N>(r.stable.base).statement; return 3;
  }
  // Directly: the view before was decided on the node of its prepare
  // certificate (view 1: genesis).
#if TC_CORE_B_CHAIN
  // Chained (note 2.5): directly on QC(view-1), no decided test.
  if (safety.prepared.statement.view + 1 == safety.view) { justify = safety.prepared.statement; return 1; }
#endif
  if (safety.prepared.statement.view + 1 == safety.view &&
      (!safety.prepared.statement.view ||
       (safety.decided.statement.view == safety.prepared.statement.view &&
        equal(safety.decided.statement.node, safety.prepared.statement.node, 32)))) { justify = safety.prepared.statement; return 1; }
  if (!timeout_view(tc)) return 0;
  auto at = timeout_high_at(tc);
  justify = at < N ? tc.reports[at].high.statement : genesis_certificate<N>(r.history.genesis).statement;
  if (timeout_entry(timeout_view(tc), justify) != safety.view) return 0;
  return 2;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void basis_certificate(Actor<R,S,H,B,N,Bytes>& a, uint32_t kind) {
  auto& r = a.replica; const auto& tc = r.stable.latest_timeout;
  if (kind == 1) { a.high = r.stable.safety.prepared; return; }
  if (kind == 3) { a.high = base_certificate<N>(r.stable.base); return; }
  auto at = timeout_high_at(tc);
  a.high = at < N ? tc.reports[at].high : genesis_certificate<N>(r.history.genesis);
}
// Who leads this validator's view on its basis, and the view's term (spec
// 4.2); N when it has no basis or does not hold the basis node yet.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint32_t expected_leader(const Actor<R,S,H,B,N,Bytes>& a, Term& term, uint32_t* kind = nullptr) {
  auto& r = a.replica; Statement justify;
  term = {}; // written whatever the answer, so a caller never reads it unset
  auto k = proposal_basis(a, justify);
  if (kind) *kind = k;
  if (!k) return N;
  // A first proposal's term is anchored at F (first_term): view v is leader(v)'s.
  if (k == 3) {
    auto f = find(r.history, justify.node);
    if (f == B || !first_term<N>(r.history.entries[f].node, r.stable.safety.view, r.stable.safety.tenure, term)) return N;
  } else if (!view_term(r.history, r.stable.safety, justify.node, r.stable.safety.view, term)) return N;
  return term_leader<N>(term.term);
}
// Window messages kept across a change of view (synchronize_view) stay only
// while the same validator leads the same term on the stream it carried.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void settle_kept_receipts(Actor<R,S,H,B,N,Bytes>& a, bool hold) {
  if (!a.receipts_kept) return;
  a.receipts_kept = 0;
#if TC_S5C_DIAG_SKIPS
  tc_loss_site_now = 1;
#endif
#if defined(TC_SLOT_MASK_CHECK) && TC_SLOT_MASK_CHECK
  if (!hold) slot_mask_check(a, 1);
#endif
#if TC_SLOT_LOOPS_OCCUPIED
  if (!hold) for (unsigned at = TC_SLOTS_FROM(a.link, SLOT_TENTATIVE); at < SLOT_TENTATIVE + H; at = TC_SLOTS_FROM(a.link, at + 1)) {
    count_window_loss(a, at - SLOT_TENTATIVE, true); transport::erase(a.link,at);  // occupied slots only (section 16)
  }
#else
  if (!hold) for (unsigned i = 0; i < H; ++i) { count_window_loss(a, i, true); transport::erase(a.link,SLOT_TENTATIVE+i); }
#endif
}
// A signed window as one message, in
// the slot of its first event (or, when a window kept from the view before
// holds that slot, the highest free one). To every other validator and the client, not
// to the leader itself (nothing reads a leader's copy of its own receipt); in
// the transport's later class, so it leaves after the proposal and the votes
// made after it, taking turns with them (peer_transport.cuh). No request
// bodies travel: a follower takes the events from the proposal (owner
// approved, 13 November; the form with bodies was removed and is refused).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void emit_window(Actor<R,S,H,B,N,Bytes>& a) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(RECEIPT);
#endif
#if TC_S5C_DIAG_WINDOW
  // S5c diagnostic (item 3, the leader's receipt stage): per validator [calls,
  // cycles, slot_for cycles, slot_for calls, slots scanned, fallbacks (all
  // held), leaves, encode+emit cycles].
  const long long tw0 = clock64(); const uint32_t wid = a.link.identity < 4 ? a.link.identity : 3;
  struct WinDiag { uint32_t w; long long t; __device__ ~WinDiag() { atomicAdd(&tc_win_diag[w][0], 1ull); atomicAdd(&tc_win_diag[w][1], (unsigned long long)(clock64() - t)); } } win_diag{wid, tw0};
#endif
#if TC_LAZY_TENTATIVE
#if TC_S5C_DIAG_WINDOW
  { const long long l0 = clock64(); lazy_settle(a); atomicAdd(&tc_win_diag[wid][7], (unsigned long long)(clock64() - l0)); tc_win_diag[wid][5] = sizeof(a.tentative); }
#else
  lazy_settle(a);
#endif
#endif
  const auto leaves = uint32_t(a.receipt.leaves);
  if (!leaves || leaves > a.tentative_count) { ++a.windows_unsent; return; }
  const uint32_t first = a.tentative_count - leaves;
  for (uint32_t i = 0; i < leaves; ++i)
    if (a.window_sent[first+i].index != i || !equal(a.window_sent[first+i].tree, a.receipt.tree, 32)) { ++a.windows_unsent; return; }
  // Every slot held: the newest replaces a window whose client copy has
  // left (the slot of its first event when that one has, else the oldest such),
  // and only when none has, the one in the slot of its first event. What
  // that drops unsent is counted (window_losses), nothing else changes.
#if TC_S5C_DIAG_WINDOW
  auto slot_for_inner = [&](uint32_t want) {
#else
  auto slot_for = [&](uint32_t want) {
#endif
    if (!a.link.outgoing[SLOT_TENTATIVE+want].length) return want;
#if TC_S5C_DIAG_WINDOW
    atomicAdd(&tc_win_diag[wid][4], 1ull); // a scan began (counted once; its length below)
#endif
#if TC_S5C_WINDOW_FREE_MASK
    // S5c (item 3): the highest free window slot from the transport's occupied
    // mask (H / 64 words, contiguous) instead of reading H slots' lengths (each
    // a separate Bytes-sized record). The same slot as the loop below.
    {
      const uint32_t lo = SLOT_TENTATIVE, hi = SLOT_TENTATIVE + H; // [lo, hi)
      for (uint32_t w = (hi - 1) >> 6; ; --w) {
        uint64_t free_bits = ~a.link.occupied[w];
        if (w == ((hi - 1) >> 6) && (hi & 63)) free_bits &= (uint64_t(1) << (hi & 63)) - 1;
        if (w == (lo >> 6)) free_bits &= ~uint64_t(0) << (lo & 63);
#ifdef TC_BREAK_S5C_WINDOW_FREE_MASK
        return want; // broken build: the held slot is overwritten, its window dropped uncounted
#endif
        if (free_bits) return uint32_t((w << 6) + 63 - __clzll((long long)free_bits)) - lo;
        if (w == (lo >> 6)) break;
      }
    }
#else
    for (uint32_t i = H; i-- > 0;) if (!a.link.outgoing[SLOT_TENTATIVE+i].length) return i;
#endif
    auto client_left = [&](uint32_t i) { return !(transport::unsent_destinations(a.link, SLOT_TENTATIVE+i) >> N & 1); };
    uint32_t at = client_left(want) ? want : H;
    for (uint32_t i = 0; i < H && at == H; ++i)
      if (client_left(i) && (at == H || a.link.outgoing[SLOT_TENTATIVE+i].queued < a.link.outgoing[SLOT_TENTATIVE+at].queued)) at = i;
    if (at == H) at = want;
#if TC_S5C_DIAG_WINDOW
    (void)0; // (all-held count retired: r89 measured 0; word 5 now holds sizeof(a.tentative))
#endif
#if TC_S5C_DIAG_SKIPS
    tc_loss_site_now = 2;
#endif
    count_window_loss(a, at, false);
    return at;
  };
#if TC_S5C_DIAG_WINDOW
  auto slot_for = [&](uint32_t want) {
    const long long s0 = clock64(); const uint32_t at = slot_for_inner(want);
    atomicAdd(&tc_win_diag[wid][2], (unsigned long long)(clock64() - s0)); atomicAdd(&tc_win_diag[wid][3], 1ull);
    return at;
  };
  atomicAdd(&tc_win_diag[wid][6], (unsigned long long)leaves);
#endif
#if TC_RECEIPT_PIECES
  // S5b: the window in pieces of at most RECEIPT_PIECE leaves (verify_piece),
  // each in the slot of its first event: head, base proof, the piece's count,
  // no request bodies, its first leaf and its path above it (the top of that
  // leaf's own path), its leaves. The client's copy first, as below.
  const uint32_t pieces = (leaves + RECEIPT_PIECE - 1) / RECEIPT_PIECE;
  for (uint32_t j = 0; j < pieces; ++j) {
#ifdef TC_BREAK_PIECE_LAST_DROPPED
    if (pieces > 1 && j + 1 == pieces) break; // broken build: the last piece is never sent
#endif
    const uint32_t from = j * RECEIPT_PIECE, count = leaves - from < RECEIPT_PIECE ? leaves - from : RECEIPT_PIECE;
    const auto& lead = a.window_sent[first + from];
    const uint32_t below = piece_levels(count);
    if (lead.path_count < below) { ++a.windows_unsent; return; }
    auto w = start_message(a, TENTATIVE_WINDOW_MESSAGE); encode_window_head(w, a.window_sent[first]);
    wire::encode(w, a.high); w.u32(count); w.u32(0);
#ifdef TC_BREAK_PIECE_SIBLING
    const uint32_t altered = w.used + 8;
#endif
    encode_window_piece(w, from, lead.path_count - below, lead.path + below);
#ifdef TC_BREAK_PIECE_SIBLING
    if (w.ok && lead.path_count > below) w.data[altered] ^= 1; // broken build: a sibling hash altered
#endif
    for (uint32_t i = 0; i < count; ++i) encode_window_leaf(w, a.window_sent[first + from + i]);
#if TC_S5B
    if (w.used > a.window_bytes_max) a.window_bytes_max = w.used;
#endif
#if TC_S5C_DIAG_FATE || TC_S5C_WINDOW_ACK
    {
      const uint32_t at = slot_for(first + from);
      if (!emit(a, SLOT_TENTATIVE + at, w, receipt_destinations(a), 1, N)) return;
#if TC_S5C_WINDOW_ACK
      // S5c: what this slot's piece is (a follower's WINDOW_HELD names it so).
      a.window_slot_first[at] = lead.result.position; a.window_slot_term[at] = a.lead_term;
      a.window_slot_tree[at] = auth::read64(a.window_sent[first].tree);
#endif
#if TC_S5C_DIAG_FATE
      if (a.link.identity < 4 && at < FATE_SLOTS) {
        tc_fate_slot[a.link.identity][at] = lead.result.position << 16 | count;
        fate_lead_slot(a.link.identity, at, receipt_destinations(a), LFATE_EMIT);
      }
#endif
    }
#else
    if (!emit(a, SLOT_TENTATIVE + slot_for(first + from), w, receipt_destinations(a), 1, N)) return;
#endif
  }
#else
  // One form: head, base proof, the leaves, no request bodies (followers take
  // events from the proposal; approved 13 November).
  auto w = start_message(a, TENTATIVE_WINDOW_MESSAGE); encode_window_head(w, a.window_sent[first]);
  wire::encode(w, a.high); w.u32(leaves); w.u32(0);
  for (uint32_t i = 0; i < leaves; ++i) encode_window_leaf(w, a.window_sent[first+i]);
#if TC_S5B
  // S5b: the window message's size (the leaf count it fails at when it does
  // not fit: one message a window, Bytes at most).
  if (w.ok && w.used > a.window_bytes_max) a.window_bytes_max = w.used;
  if (!w.ok && !a.window_bytes_failed) a.window_bytes_failed = leaves;
#endif
  // The client's copy first (its first attempt before any follower's,
  // across the windows waiting: peer_transport.cuh, queue's `first`); the
  // followers' copies after it, every one still sent (they audit from it).
#if TC_S5C_DIAG_FATE
  {
    const uint32_t at = slot_for(first);
    emit(a, SLOT_TENTATIVE + at, w, receipt_destinations(a), 1, N);
    if (a.link.identity < 4 && at < FATE_SLOTS) {
      tc_fate_slot[a.link.identity][at] = a.window_sent[first].result.position << 16 | leaves;
      fate_lead_slot(a.link.identity, at, receipt_destinations(a), LFATE_EMIT);
    }
  }
#else
  emit(a, SLOT_TENTATIVE + slot_for(first), w, receipt_destinations(a), 1, N);
#endif
#endif
}
// One step of the leader's pass over its pool: at most one request tried.
// `again`: the step tried a request, or ended a pass that executed something,
// so the pass can go on in this same turn (advance_window); false when there
// is nothing more to do now (not leading, the window full, the pass over and
// the window ready, or a fault). The return value is advance_execution's.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution>
static __device__ __noinline__ bool execution_step(Actor<R,S,H,B,N,Bytes>& a,Execution& execution,bool& again) {
  auto& r = a.replica; auto& safety = r.stable.safety;
  again = false;
  Term term; uint32_t kind = 0;
  if (expected_leader(a, term, &kind) != a.link.identity) {
#if TC_LAZY_TENTATIVE
    lazy_settle(a);
#endif
    // A leader's kept windows go once another leads (or no basis is known).
    if (kind) settle_kept_receipts(a, false);
    // A basis node not yet held is fetched; whether this validator leads the
    // view is known once it is.
    Statement justify;
    if (kind && proposal_basis(a, justify) && find(r.history, justify.node) == B) TC_FETCH_NOTE(a,5) fetch_history(a, justify.node);
    return true;
  }
#if TC_NODISK
  // A leader whose own key is not in force at this view leads nothing (no stream, receipt or head; section 18).
  if (!key_in_force(a, safety.view)) { ++a.key_abstained; return true; }
#endif
  // The outgoing leader's last node is proposed (spec 4.2): it executes
  // nothing more. What it still holds stays pooled for the next leader. This
  // reads only durable state (its own journaled proposal), so it holds the
  // same after a replay and cannot change while a window's job is in flight
  // (no proposal is staged then): a job queued here is always consumed.
  if (r.stable.proposed.view == safety.view && last_of_term(r.history, safety, r.stable.proposed.node)) return true;
#if TC_NODE_TIME
  // The stamp's age (record section 8 item 1): this view's stream holds no event yet
  // and nothing of this view is proposed, but its stamp is transit/2 old: based again
  // on the same parent with a fresh stamp, so its placement point runs again at the
  // new time (nothing else was applied). Never below the old stamp.
#if TC_DIAG_FAIL_SITE && TC_NT_RESTAMP_WINDOW
  if (a.execution_ready && a.lead_view == safety.view && r.stable.proposed.view != safety.view && !a.tentative_count &&
      restamp_window_held(execution, a, 0))
    printf("TC_RESTAMP_HELD validator %u view %llu node_time %llu\n", (unsigned)a.link.identity,
           (unsigned long long)safety.view, (unsigned long long)a.tentative.node_time);
#endif
#if TC_NT_RESTAMP_WINDOW
  // Only an empty stream is ever re-stamped (restamp_due): with events, both branches as before.
  if (a.tentative_count || !restamp_window_held(execution, a, 0))
#endif
  if (a.execution_ready && a.lead_view == safety.view && r.stable.proposed.view != safety.view && restamp_due(a)) {
    const auto parent = find(r.history, a.high.statement.node);
    if (parent < B) {
#if TC_LAZY_TENTATIVE
      lazy_settle(a);
#endif
      const uint64_t old = a.tentative.node_time;
      a.time_restamp_dropped += a.tentative_count;
#if TC_DIAG_FAIL_SITE
      printf("TC_RESTAMP validator %u view %llu tcount %u\n", (unsigned)a.link.identity, (unsigned long long)safety.view, a.tentative_count);
#endif
#if TC_SETTLEMENT
      a.time_restamp_dropped += a.import_ended;
#endif
      a.tail_kept = 0; base_stream(a, parent);
      if (a.tentative.node_time < old) a.tentative.node_time = old;
#if TC_MAKER_SLOTS
      if (!slot_stream_start(a)) { a.error = ACTOR_STATE; return false; }
      a.cut_carried = 0;
#endif
#if TC_S5B
      // Merge: S5b's mask is POOL bits in words (pool_clear).
      a.request_scan = 0; a.pass_progress = a.window_ready = 0; pool_clear(a); ++a.time_restamps;
#else
      a.request_scan = 0; a.pass_progress = a.window_ready = 0; a.executed_mask = 0; ++a.time_restamps;
#endif
    }
  } else if (a.execution_ready && a.lead_view == safety.view && r.stable.proposed.view != safety.view &&
             a.tentative_count && stamp_aged(a)) {
    ++a.time_restamp_full_due;  // a stream with events at the re-stamp's age: kept (counted only)
  }
#endif
  if (!a.execution_ready || a.lead_view != safety.view) {
#if TC_LAZY_TENTATIVE
    lazy_settle(a);
#endif
    const bool same_term = a.receipts_kept && term.term == a.lead_term && equal(term.base, a.term_base, 32);
    basis_certificate(a, kind); a.lead_view = safety.view; a.lead_term = term.term;
#if TC_DIAG_FAIL_SITE
    printf("TC_LEAD validator %u view %llu term %llu ready %u tcount %u\n", (unsigned)a.link.identity, (unsigned long long)safety.view,
           (unsigned long long)term.term, (unsigned)a.execution_ready, a.tentative_count);
#endif
    copy32(a.term_base, term.base); a.term_start = term.start;
#if TC_VS_TAIL_TERM
    a.tail_term = term.term;
#endif
    auto parent = find(r.history, a.high.statement.node);
    if (parent == B) { TC_FETCH_NOTE(a,6) fetch_history(a, a.high.statement.node); return true; }
    if (!extends(r.history, a.high.statement.node, safety.committed)) return true;
#if TC_S5C_KEEP_BASE_WINDOWS
    // S5c: the stream before this base: its base node and its last position.
    uint8_t old_base[32]; copy32(old_base, a.tail_history);
    const uint64_t old_last = a.tail_base + a.tentative_count, old_tail_base = a.tail_base;
#endif
    base_stream(a, parent);
#if TC_DIAG_FAIL_SITE && TC_NODE_TIME
    { uint64_t ns = 0, ms = 0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
      const bool fresh = clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, ms);
      printf("TC_BASE validator %u view %llu tail_carried %u cut_carried %u tcount %u pos %llu node_time %llu clock %llu fresh %u\n",
             (unsigned)a.link.identity, (unsigned long long)safety.view, (unsigned)a.tail_carried, (unsigned)a.cut_carried,
             a.tentative_count, (unsigned long long)a.tentative.market.executed, (unsigned long long)a.tentative.node_time,
             (unsigned long long)ms, (unsigned)fresh); }
#endif
#if TC_MAKER_SLOTS
    // A tail carried from this leader's cut already has its section (slot_stream_cut).
    if (!(a.tail_carried && a.cut_carried) && !slot_stream_start(a)) { a.error = ACTOR_STATE; return false; }
    a.cut_carried = 0;
#endif
#if TC_S5C_KEEP_BASE_WINDOWS
    // S5c: nothing carried because the new base already holds the whole stream
    // (it extends the stream's base and reaches its last position): in one term
    // only this leader proposes, so those nodes are its stream, and its windows
    // about them still hold. r79: every follower copy lost at a base (536 at
    // 8k-a8k-20k) was erased here, with nothing carried.
    // r82 (the whole-stream condition alone): still 684 lost, so the new base
    // often holds only a prefix of the stream: each kept window (slot i: the
    // stream's event i, position old_tail_base + 1 + i) is kept when its first
    // position is in the new base's chain, at or below its position.
    if (a.receipts_kept && !(same_term && a.tail_carried)) {
      // r83: requiring the stream's old base in the tree failed (it is pruned
      // once committed past): in one term only this leader proposes, so a new
      // base of the same term is on its own chain.
      const bool chained = same_term; (void)old_base;
#if TC_S5C_KEEP_PROPOSED_WINDOWS
      // r92 (60,000 orders): windows past the new base were erased, yet their
      // positions committed: the base was an older node than this leader's own
      // latest proposal (a descendant of the base, so of this term), which
      // committed later with them. Kept up to that proposal's position too.
      uint64_t base_at = r.history.entries[parent].node.position;
      {
        const auto pi = find(r.history, r.stable.proposed.node);
        if (chained && pi < B && r.history.entries[pi].node.position > base_at &&
            extends(r.history, r.stable.proposed.node, r.history.entries[parent].node.id))
#ifndef TC_BREAK_S5C_KEEP_PROPOSED_WINDOWS
          base_at = r.history.entries[pi].node.position;
#else
          ; // broken build: as before (the base's position only)
#endif
      }
#else
      const uint64_t base_at = r.history.entries[parent].node.position;
#endif
      a.receipts_kept = 0;
#if TC_S5C_DIAG_SKIPS
      tc_loss_site_now = 1;
#endif
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
      LatSite lat_site(1);
#endif
#if defined(TC_SLOT_MASK_CHECK) && TC_SLOT_MASK_CHECK
      slot_mask_check(a, 2);
#endif
#if TC_SLOT_LOOPS_OCCUPIED
      // Only occupied tentative slots: on an empty one count_window_loss counts nothing and erase
      // leaves it as it is, so skipping it is the same (section 16).
      for (unsigned at = TC_SLOTS_FROM(a.link, SLOT_TENTATIVE); at < SLOT_TENTATIVE + H; at = TC_SLOTS_FROM(a.link, at + 1)) {
        const unsigned i = at - SLOT_TENTATIVE;
#else
      for (unsigned i = 0; i < H; ++i) {
#endif
#if TC_S5C_WINDOW_ACK && !defined(TC_BREAK_S5C_KEEP_BASE_WINDOWS)
        // S5c (r98a, a-drop2-2k): with acknowledgements a window outlives the
        // stream it was made in, and its slot then no longer says its position
        // (old_tail_base + 1 + i is the latest stream's): the piece's own first
        // position (window_slot_first) decides.
        if (chained && a.link.outgoing[SLOT_TENTATIVE+i].length && a.window_slot_first[i] &&
            a.window_slot_first[i] <= base_at) continue;
#elif !defined(TC_BREAK_S5C_KEEP_BASE_WINDOWS)
        if (chained && old_tail_base + 1 + i <= base_at) continue;
#endif
        count_window_loss(a, i, true); transport::erase(a.link,SLOT_TENTATIVE+i);
      }
      (void)old_last;
    } else settle_kept_receipts(a, same_term && a.tail_carried);
#else
    settle_kept_receipts(a, same_term && a.tail_carried);
#endif
#if TC_S5B
    a.request_scan = 0; a.pass_progress = a.window_ready = 0; pool_clear(a);
#else
    a.request_scan = 0; a.pass_progress = a.window_ready = 0; a.executed_mask = 0;
#endif
#if TC_S5C_DIAG_FATE
    if (a.tail_carried) for (uint32_t i = 0; i < a.tentative_count; ++i) fate_mark(a.link.identity, a.tail_base + 1 + i, FATE_LEAD_CARRIED);
#endif
    if (a.tail_carried) {
      // What the kept tail already ran will not run again in this stream.
      // Mark it, as a pass would after trying each one.
      auth::Parsed parsed;
#if TC_S5B
      for (unsigned i = 0; i < a.request_count; ++i)
        if (auth::parse(a.requests[i].bytes, a.requests[i].length, parsed) && auth::spent(a.tentative, parsed))
          pool_mark(a, i);
#else
      for (unsigned i = 0; i < a.request_count && i < 64; ++i)
        if (auth::parse(a.requests[i].bytes, a.requests[i].length, parsed) && auth::spent(a.tentative, parsed))
          a.executed_mask |= uint64_t(1) << i;
#endif
      a.tail_carried = 0; // the leader's stream is its own from here
    }
#if TC_NT_RESTAMP_WINDOW
    // A stream based here with no event whose stamp is
    // already transit/2 old (an empty tail carried with an earlier leader's stamp) is
    // stamped again before anything runs in it: the next step's re-stamp branch takes it,
    // before a window can be queued on it (which the guard above would then keep aged).
    if (!a.tentative_count && stamp_aged(a)) { again = true; return true; }
#endif
  }
#if TC_NT_FRESH_LEAD
  // A stream stamped without a fresh clock cannot be
  // proposed (drive) and, holding events, could never be stamped again (restamp_due):
  // its view would be lost. It runs nothing until restamp_due stamps it again.
  if (a.stamp_stale) { ++a.fresh_lead_held; return true; }
#endif
  // The window is as large as its storage. A full one is proposed and decided
  // before more is executed; nothing fails and no request is refused.
#if TC_SETTLEMENT
  // An applied import ends its node: the window is ready and nothing more runs.
  if (a.import_ended) { a.window_ready = 1; return true; }
#endif
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // Format B with slots: the node's placement point takes one of its H positions.
  if (a.tentative_count + 1 >= H) return true;
#else
  if (a.tentative_count == H) return true;
#endif
#if TC_S5B
  static_assert(Actor<R,S,H,B,N,Bytes>::POOL <= Actor<R,S,H,B,N,Bytes>::MASK_WORDS * 64, "one bit per pooled request");
  auto request_index = a.request_scan;
  while (request_index < a.request_count && pool_executed(a, request_index)) ++request_index;
#else
  static_assert(Actor<R,S,H,B,N,Bytes>::POOL <= 64, "one bit per pooled request");
  auto request_index = a.request_scan;
  while (request_index < a.request_count && ((a.executed_mask >> request_index) & 1)) ++request_index;
#endif
  if (request_index >= a.request_count) {
    // End of a pass. If it executed something, go round again; otherwise
    // everything that could run has run, and the window is ready to propose.
    // A request that arrives later extends the pass from here.
    if (a.pass_progress) { a.pass_progress = 0; a.request_scan = 0; again = true; }
#if TC_SETTLEMENT
    // A row the market's phase takes next, from this leader's ring: pooled, and the pass goes on to it.
    else if (pool_import(a)) { again = !a.error; }
#endif
    else { a.window_ready = 1; a.request_scan = a.request_count; }
    return true;
  }
  a.window_ready = 0;
#if TC_MAKER_SLOTS
  if (!slot_stream_cut(a)) { a.error = ACTOR_STATE; return true; }
#endif
  auto& request = a.requests[request_index];
#if TC_BATCH_EXEC
  // S5: a window the grid ran whole, every event applied, is taken
  // whole: its events were written into the stream by the job, the lane marks the pool and moves the counts.
  if constexpr (Execution::WINDOW_TAKE) { if (execution.take(a, request_index)) return true; }
#endif
  auto execution_result=execution(a,request,request_index,false);
#if TC_DIAG_FAIL_SITE
  printf("TC_EXEC validator %u view %llu lead_view %llu index %u tcount %u pending %u admission %u\n", (unsigned)a.link.identity,
         (unsigned long long)safety.view, (unsigned long long)a.lead_view, request_index, a.tentative_count,
         (unsigned)execution_result.pending, (unsigned)execution_result.admission);
#endif
  if(execution_result.pending)return false;
  a.request_scan = request_index+1;
  auto result=execution_result.admission;
  if (result == auth::APPLIED) {
#if TC_S5B
    pool_mark(a, request_index); a.pass_progress = 1;
#else
    a.executed_mask |= uint64_t(1) << request_index; a.pass_progress = 1;
#endif
#if TC_BATCH_WIRE
    batch::wire_num(a, a.tentative_count, a.arrivals.held[request_index].number);  // S3: which batch run it is in
#endif
#if TC_BATCH_EXEC
    if (batch::tc_exec_valid[a.link.identity & (batch::IDS - 1)] > a.tentative_count) batch::tc_exec_valid[a.link.identity & (batch::IDS - 1)] = a.tentative_count;
#endif
    a.tentative_events[a.tentative_count++] = request;
#if TC_SETTLEMENT
    if (settle::is_import(request.bytes, request.length)) { a.import_ended = 1; ++a.imports_applied; }
#endif
    auto committed = find(r.history, safety.committed);
    if (committed == B) { a.error = ACTOR_STATE; return true; }
    auto proposed = find(r.history, r.stable.proposed.node);
    if (r.stable.proposed.view == safety.view && proposed < B &&
#if TC_LAZY_TENTATIVE
        lazy_executed(a) > r.history.entries[proposed].node.position &&
#else
        a.tentative.market.executed > r.history.entries[proposed].node.position &&
#endif
        r.history.entries[committed].node.position < r.history.entries[proposed].node.position) ++a.executed_ahead;
    // An execution that changed the state in place left its root unknown. Name
    // the state once, here, from its trees; the receipt and the proposal then
    // carry that root. Without one, each of them hashes the whole state itself.
#if TC_S5A
    // S5a: not per event. Format-5 receipts carry no root; the proposal hashes
    // the state once (make_node), from the trees that followed every event.
#elif TC_LAZY_TENTATIVE
    if (!a.tentative_root_known) { lazy_settle(a); if (auth::commitment_kept(a.tentative,a.genesis,a.tentative_root)) a.tentative_root_known = 1; }
#else
    if (!a.tentative_root_known && auth::commitment_kept(a.tentative,a.genesis,a.tentative_root)) a.tentative_root_known = 1;
#endif
#if TC_BATCH_RECEIPTS
    // S4: no receipt an event, no window. The execution job wrote
    // this event's receipt leaf at its stream position (batch::tc_rcpt_leaves); the proposal signs one tree
    // over the node's leaves (batch::receipts_queue).
    a.receipt_signed = 0;
    if (false) {
#else
    // The window that executed this event may already have signed its receipt,
    // beside the others of the window; otherwise it is signed here.
    if (!a.receipt_signed) {
#endif
#if TC_S5B && TC_S5A_WINDOW
      if (a.link.identity < 8) ++s5b_heads[11];
#endif
#if TC_LAZY_TENTATIVE
      lazy_settle(a);
#endif
      if (fast_held(a)) return true; // no receipt on the fast key after halt evidence
      Arrival arrival; arrival_statement(a, request_index, arrival);
      if (!sign_tentative(a.genesis,a.committee,a.tentative,a.lead_term,a.term_base,a.link.identity,
#if TC_FORMAT_B
                          a.hot,arrival,a.receipt,a.receipt_scratch,a.scratch.crypto,nullptr,a.lead_view)) { a.error = ACTOR_SIGNING; return true; }
#else
                          a.hot,arrival,a.receipt,a.receipt_scratch,a.scratch.crypto,
                          a.tentative_root_known ? a.tentative_root : nullptr)) { a.error = ACTOR_SIGNING; return true; }
#endif
    }
#if TC_BATCH_RECEIPTS
    if (false) {
#endif
    a.receipt_signed = 0; copy32(a.arrival_signed, a.receipt.arrival.root);
    leaf_note(a, a.receipt.result.position, LEAF_LED);
    // (c): kept until its window's last leaf; then the window goes out as one
    // message (emit_window).
    a.window_sent[a.tentative_count-1] = a.receipt;
#if TC_S5C_DIAG_FATE
    if (a.receipt.index + 1 == a.receipt.leaves) fate_mark(a.link.identity, a.receipt.result.position, FATE_LEAD_LAST);
#endif
    if (a.receipt.index + 1 == a.receipt.leaves) emit_window(a);
#if TC_BATCH_RECEIPTS
    }
#endif
  } else {
    // A retry of something that already ran here will never run in this
    // stream: mark it, so later passes do not authenticate it again.
    if (result == auth::RETRY || result == auth::ALREADY_EXECUTED || result == auth::NONCE_CONFLICT)
#if TC_S5B
      pool_mark(a, request_index);
#else
      a.executed_mask |= uint64_t(1) << request_index;
#endif
    // CAPACITY_UNAVAILABLE: a grant with every session slot in use. It waits
    // in the pool like any request that cannot run yet; the market goes on.
    // A pooled request that cannot run when the pass reaches it is the pass
    // choosing an order (docs/keys-and-identity.md): counted.
    // A root request waiting for an earlier root nonce is case a', an open
    // question, counted apart; anything else stops a test build
    // (-DTC_POOL_FIFO_STRICT).
    // A trade whose session does not exist, or is revoked, when its turn
    // comes can never run: its grant, pooled ahead of it, has run (to a
    // rejection, or been revoked since). It is done, as a retry is, and the
    // pass goes on without waiting (spec §9).
#if TC_S5B
    if (result == auth::UNKNOWN_SESSION || result == auth::REVOKED_SESSION) pool_mark(a, request_index);
#else
    if (result == auth::UNKNOWN_SESSION || result == auth::REVOKED_SESSION) a.executed_mask |= uint64_t(1) << request_index;
#endif
    if (result == auth::NONCE_GAP) ++a.root_waits;
    else if (result == auth::CAPACITY_UNAVAILABLE) {
      ++a.pass_skips; a.pass_skip_reason = result;
#ifdef TC_POOL_FIFO_STRICT
      a.error = ACTOR_STATE;
#endif
    }
    if (result == auth::CORRUPT_STATE || result == auth::POSITION_EXHAUSTED) a.error = ACTOR_STATE;
  }
  // RETRY, a missing preceding request, or an invalid signature does not append
  // history. Nonce gaps may become executable when an earlier request arrives.
  again = !a.error;
  return true;
}
// One step, as the leader took one a turn until 11 November. Kept for callers
// that drive the pass a request at a time (the arrival fixtures).
#if defined(TC_ROUND_TIMING) && TC_CORE_B_CHAIN
// Round trace (PROPOSE, chained note section 15): the leader's way to coreb::propose, once a view per outcome.
__device__ uint64_t tc_cbc_gate_last[8];
__device__ inline void cbc_gate_log(uint32_t v, uint32_t code, uint64_t view) {
  const uint64_t k = (view << 8) | code;
  if (tc_cbc_gate_last[v & 7] != k) { tc_cbc_gate_last[v & 7] = k; ::tc::trace::log(::tc::trace::PROPOSE, v, code, 0, view); }
}
#define TC_CBC_GATE(a, code) cbc_gate_log((a).link.identity, (code), (a).replica.stable.safety.view)
#else
#define TC_CBC_GATE(a, code) do {} while (0)
#endif
#if TC_CORE_B
// Core B (docs/consensus.md): the leader of this view takes its basis (a.high) and leads; it executes nothing
// (the proposal is built from its pool in drive, coreb::propose). A basis node not held is fetched.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void coreb_base(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica; auto& safety = r.stable.safety;
  Term term; uint32_t kind = 0;
  if (expected_leader(a, term, &kind) != a.link.identity) {
    TC_CBC_GATE(a, 20);
    Statement justify;
    if (kind && proposal_basis(a, justify) && find(r.history, justify.node) == B) TC_FETCH_NOTE(a,5) fetch_history(a, justify.node);
    return;
  }
#if TC_NODISK
  if (!key_in_force(a, safety.view)) { ++a.key_abstained; TC_CBC_GATE(a, 15); return; }
#endif
  if (a.lead_view == safety.view) return;
  basis_certificate(a, kind);
  if (find(r.history, a.high.statement.node) == B) { TC_CBC_GATE(a, 13); TC_FETCH_NOTE(a,6) fetch_history(a, a.high.statement.node); return; }
  if (!extends(r.history, a.high.statement.node, safety.committed)) { TC_CBC_GATE(a, 14); return; }
  TC_CBC_GATE(a, 12);
  a.lead_view = safety.view; a.lead_term = term.term; copy32(a.term_base, term.base); a.term_start = term.start;
}
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD
template<typename A> static __device__ __noinline__ void coreb_prepare_ahead(A& a) {
  const auto& r = a.replica;
  const auto& next = r.candidate.safety;
  const auto& proof = next.prepared;
  // Only prepare from the candidate of a locally staged certificate on the
  // direct path. The normal leader path still checks stable authority and
  // stages the proposal after the candidate has been published.
  if (r.candidate.halted || r.candidate.stopped || a.catchup.active || !proof.count ||
      next.view <= r.stable.safety.view || proof.statement.view + 1 != next.view) return;
  const auto parent = find(r.history, proof.statement.node);
  if (parent == A::BRANCHES_ || !extends(r.history, proof.statement.node, next.committed)) return;
  Term term{};
  if (view_term(r.history, next, proof.statement.node, next.view, term) && term_leader<A::N_>(term.term) == a.link.identity)
    coreb::propose(a, a.scratch.command, next.view, r.history.entries[parent].node, true);
}
#if TC_CB_PREPARE_BEFORE_QC
template<typename A> static __device__ __noinline__ void coreb_prepare_child(A& a) {
  const auto& r = a.replica;
  const auto& safety = r.stable.safety;
  const auto& proposed = r.stable.proposed;
  if (a.lead_view != safety.view || proposed.view != safety.view || safety.view == UINT64_MAX ||
      safety.timeout_sent || a.catchup.active || r.stable.halted || r.stable.stopped) return;
  const auto parent = find(r.history, proposed.node);
  if (parent == A::BRANCHES_ || !extends(r.history, proposed.node, safety.committed)) return;
  const auto& node = r.history.entries[parent].node;
  if (node.sunset) return;
#if TC_NODISK
  if (node.key_epoch) return;
#endif
  const auto view = safety.view + 1;
  Term term{};
  if (view_term(r.history, safety, node.id, view, term) && term.term == a.lead_term)
    coreb::prepare_during_vote(a, a.scratch.command, view, node);
}
#endif
#endif
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ bool advance_execution(Actor<R,S,H,B,N,Bytes>& a,Execution execution={}) {
  bool again; return execution_step(a,execution,again);
}
// The leader's turn: everything in its
// pool that can run, up to the window, in one turn. The same pass as before,
// step by step: through the pool in arrival order, passing over a request
// only when it cannot run at that moment, and round again while a pass ran
// something. What runs, in what order, with what receipts, is what the steps
// gave one a turn; only the number of turns changes. With the runtime's
// execution job the first step queues the window's grid job for every pooled
// request not yet run (parallel/tentative_job.cuh) and returns false; the
// turn runs the job and calls drive again, and the steps that follow take the
// window's results one after another without another job. Bounded: each step
// either moves the scan on by one request or ends a pass that executed one
// (each a new bit of executed_mask), and the window holds H.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution=ScalarTentativeExecution>
static __device__ __noinline__ bool advance_window(Actor<R,S,H,B,N,Bytes>& a,Execution execution={}) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(EXECUTION);
#endif
#if TC_LAZY_TENTATIVE
  for (bool again = true; again;) if (!execution_step(a,execution,again)) { lazy_settle(a); return false; }
  lazy_settle(a); return true;
}
#else
  for (bool again = true; again;) if (!execution_step(a,execution,again)) return false;
  return true;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool work_pending(Actor<R,S,H,B,N,Bytes>& a) {
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG
  TC_DT_SPAN(POOL_SCAN);
#endif
  auto& r = a.replica; auto& safety = r.stable.safety;
  if (safety.vote_mask || events_above(r.history, safety, safety.prepared.statement.node)) return true;
#if TC_LIST_STREAM
  // A list-stream proposal held for its row (accept_message) is a proposal in
  // flight: if this validator's service never gets the batch's bytes (a leader
  // that withholds them), the view must time out so that the next leader forms
  // its own batch (docs/oracle.md).
  // Without this a follower holding it knew of no work and never timed out.
  if (a.import_hold_len && safety.market == settle::LIST_STREAM) return true;
#endif
#if TC_HELD_IMPORT_WORK
  // The same for a held MARKET import (docs/oracle.md):
  // a leader proposing a row a quorum's rings lack must be
  // replaced by the view change, not waited on for as long as the rows stay away.
  if (a.import_hold_len) return true;
#endif
  auto at = find(r.history, safety.committed);
  if (at == B) return true;
#if TC_CORE_B && TC_CB_EXEC_WORKER
  // The pacemaker can observe outstanding work while execution or a pool
  // update is publishing its state.
  if (batch::beside_mine(a)) return true;
#endif
  const auto& state = TC_CB_STATE(a, r.history.entries[at].execution); auth::Parsed parsed;
  for (unsigned i = 0; i < a.request_count; ++i)
    if (auth::parse(a.requests[i].bytes, a.requests[i].length, parsed) && auth::ready(state, parsed)) return true;
#if TC_NODE_TIME && TC_SETTLEMENT
  // An import row in this validator's ring that would still apply to the committed
  // state is work too (spec section 3.2): a leader that withholds it, its nodes
  // refused by the carry rule, is replaced by the view change only while the wait
  // runs. carry_verdict with no allowance at the end of time: any pending row.
  {
    TimeParams any = a.time_p; any.carry_allowance_ms = 0;
#if TC_MAKER_SLOTS
    const auto parent = carry_parent(state.settle, state.bank.oracle.present, state.bank.oracle.value);
#else
    const auto parent = carry_parent(state.settle, false, 0);
#endif
    if (carry_verdict(r.history.entries[0].execution.ring, safety.market, parent, UINT64_MAX, false, any) == CARRY_OVERDUE)
      return true;
  }
#endif
  return false;
}
