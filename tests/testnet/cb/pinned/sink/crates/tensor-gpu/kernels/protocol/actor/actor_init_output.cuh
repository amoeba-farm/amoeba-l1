// actor_init, view synchronisation (synchronize_view), and publishing and resuming the output
// (restart_keep, publish_output, resume_output).
// Part of actor.cuh (an exact slice of the former single file); included only from there.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool actor_init(Actor<R,S,H,B,N,Bytes>& a, const auth::Genesis<R>& genesis,
                                              const Committee<N>& committee, const uint8_t key[1281],
                                              uint32_t identity, uint32_t market, uint64_t base_wait,
                                              uint32_t queue_capacity = 4, uint64_t tenure = UINT64_MAX) {
  static_assert(N < 63, "prototype endpoint mask storage");
  using Self = Actor<R,S,H,B,N,Bytes>;
  constexpr size_t key_storage = sizeof(a.expanded_key) + sizeof(a.expanded_key_padding);
  static_assert(key_storage == 57600 && key_storage % alignof(Self) == 0 &&
                offsetof(Self, replica) == key_storage && sizeof(Self) % 16 == 0,
                "expanded key prefix preserves actor vector-copy offsets and stride");
  // What the arrival fields add to an actor is a multiple of 16 bytes for any
  // pool size, so nothing after them moved by 8 (see Arrival::layout).
  static_assert((sizeof(ArrivalLog<POOL_WINDOWS * H>) + sizeof(a.arrival_signed) + sizeof(ArrivalAudit<H>)) % 16 == 0, "arrival storage");
  static_assert((3 * sizeof(NewViews<N>) + sizeof(uint64_t) - sizeof(NewViews<N>) - sizeof(Certificate<N>)) % 16 == 0, "timeout storage");
  a.genesis = genesis; a.committee = committee;
  bind_chain(a.committee, a.replica.history); // each node's scheme from this validator's own tree (spec 2.12)
  // Nothing checked before this start is trusted: the caches begin empty.
  cache_clear(a.scratch.crypto.cache); cache_clear(a.signer.crypto.cache);
#if TC_CORE_B
  a.exec_authority_prefix.valid = 0;
#endif
  vote_cache_enable(a.scratch.crypto); // filled only by check jobs (parallel/check_job.cuh)
  for (unsigned i = 0; i < 1281; ++i) a.private_key[i] = key[i];
  for (auto& byte : a.expanded_key_padding) byte = 0;
  if (!crypto::falcon::expand_private(a.private_key, sizeof(a.private_key), a.expanded_key, a.scratch.crypto.sign)) return false;
  // A validator without a granted hot key, or whose Falcon key does not give
  // the granted one, cannot sign receipts and does not start.
#if TC_NODISK
  // The fresh key made at this process's start, or taken back from the ring after a process
  // restart on the same boot: never derived from the Falcon key. None, or not the granted one: no start.
  // A process run without no disk (no --nodisk: nothing made a fresh key, no rejoin) keeps the live journal
  // and today's derived key, checked against the grant as before: a TC_NODISK build runs both ways
  // (ADOPT_N).
  if (identity < 8 && !tc_nd_key_ready[identity] && !tc_nd_rejoin[identity]) {
    if (!hot_private(a.committee, a.private_key, identity, a.hot, a.receipt_scratch.hot)) {
      crypto::falcon::clear_expanded(a.expanded_key); return false;
    }
  } else {
    const bool granted = identity < 8 && equal(tc_nd_key[identity].public_key, a.committee.hot[identity], 32);
    const bool ok = identity < 8 && tc_nd_key_ready[identity] && hot_public(a.committee, identity) && (granted || tc_nd_rejoin[identity]);
    if (ok) a.hot = tc_nd_key[identity];
    a.rejoining = ok && !granted ? 1u : 0u;  // section 18: a fresh key for a KEY grant, signing nothing until it is in force
    if (identity < 8) tc_nd_rejoin[identity] = 0;
    if (identity < 8) { crypto::ed25519::erase(&tc_nd_key[identity], sizeof(HotKey)); tc_nd_key_ready[identity] = 0; }
    if (!ok) { crypto::falcon::clear_expanded(a.expanded_key); return false; }
  }
#else
  if (!hot_private(a.committee, a.private_key, identity, a.hot, a.receipt_scratch.hot)) {
    crypto::falcon::clear_expanded(a.expanded_key); return false;
  }
#endif
  a.evidence_count = a.evidence_pending = a.request_count = a.request_scan = 0;
#if TC_S5B_POOL_EPOCH
  ++a.pool_epoch;
#endif
#if TC_S5B
  a.settled_count = a.settled_next = a.pass_progress = a.window_ready = 0; pool_clear(a);
#else
  a.settled_count = a.settled_next = a.pass_progress = a.window_ready = 0; a.executed_mask = 0;
#endif
  a.pruned_nodes = a.pruned_requests = 0;
  a.local_view = a.view_started = a.executed_ahead = a.rejected_messages = a.accepted_messages = a.resource_deferrals = 0;
  a.lead_view = a.lead_term = a.term_start = a.term_pad = 0;
#if TC_INDEXED_ADMISSION
  admit_index::cleared(a);
#endif
  // Allocations are not zeroed (the native runtime's are not): nothing about
  // timeouts is held at start. synchronize_view keeps a learned timeout
  // certificate of the current view or later, so it must start empty.
  a.reports.count = a.learned_timeout.count = a.parsed_timeout.count = 0; a.timeout_layout = 0;
  for (unsigned i = 0; i < 32; ++i) a.term_base[i] = 0;
#if TC_VS_TAIL_TERM
  a.tail_term = 0;
#endif
  a.base_wait = base_wait; a.error = ACTOR_OK; a.resume_cursor = 0; a.fetch_pending = 0;
  for (unsigned i=0;i<N+1;++i) a.source_rejections[i]=0;
  a.tentative_count = a.execution_ready = a.reports_ready = 0;
  a.tentative_root_known = a.stream_root_known = a.receipt_signed = a.pad = 0;
#if TC_FORMAT_B
  a.tail_base = 0; a.tail_kept = a.tail_carried = 0; a.tentative_serial = 0;
#else
  a.tail_base = 0; a.tail_kept = a.tail_carried = 0;
#endif
#if TC_MAKER_SLOTS
  slot_proposer_init(a.proposer);
  a.stream_section_len = 2; a.stream_section[0] = a.stream_section[1] = 0;
  slots::section_hash(a.stream_section, 2, a.stream_section_hash);
  a.sections_started = a.sections_nonempty = 0;
  a.cut_view = a.cut_carried = a.sections_cut = 0; a.cut_position = UINT64_MAX;
  a.section_proposed = a.catchup_sections_nonempty = 0;
  for (unsigned i = 0; i < 32; ++i) a.cut_digest[i] = 0;
#endif
#if TC_NODE_TIME
  a.clock = nullptr; a.clock_view = {}; a.clock_fresh_ns = 100'000'000; a.clock_stale_cuts = 0;
  a.stamp_stale = a.time_first_ms = a.time_hold_t = a.time_held = a.time_retried = a.time_late = a.time_below = a.time_no_vote = 0;
  a.carry_refused = a.live_staged = a.lead_proposals = a.time_max_ahead = a.time_max_behind = a.nt_withheld = 0;
  a.time_hold_len = a.time_hold_source = a.time_hold_pad[0] = a.time_hold_pad[1] = 0;
  a.time_p = time_params(); a.time_p_pad = 0;
  for (unsigned i = 0; i < 32; ++i) a.time_first_id[i] = 0;
  a.time_restamps = a.time_age_cuts = a.time_restamp_dropped = 0;
  for (unsigned i = 0; i < 16; ++i) a.time_behind_hist[i] = 0;
  a.nt_rx_first_ms = a.lead_age_max = a.transit_max = a.wait_max = a.time_restamp_full_due = 0;
  for (unsigned i = 0; i < 16; ++i) a.lead_age_hist[i] = a.transit_hist[i] = a.wait_hist[i] = 0;
  a.time_carry_stale = a.time_carry_stale_kept = 0;
#endif
#if TC_VIEW_SYNC
  a.view_joins = a.view_joins_pad = 0;
#endif
#if TC_NODISK
  for (unsigned i = 0; i < N; ++i) { a.key_pending[i] = {}; a.key_pending_valid[i] = 0; }
  a.own_grant = {}; a.own_grant_sent = a.key_pad[0] = a.key_pad[1] = 0;  // `rejoining`: set with the key above
  a.keys_carried = a.key_msgs_taken = a.key_msgs_refused = a.key_abstained = 0;
#endif
#if TC_HOLD_NEXT_PROPOSAL
  a.next_hold_len = a.next_hold_source = 0; a.next_hold_view = a.next_held = a.next_retried = a.next_dropped = a.next_hold_pad = 0;
#endif
#if TC_BODY_ASKS_HEADER
  for (unsigned i = 0; i < N; ++i) { a.want_at[i] = 0; for (unsigned k = 0; k < 32; ++k) a.want_next[i][k] = a.want_hash[i][k] = 0; }
  a.want_pending = 0;
#endif
#if TC_NT_FRESH_LEAD
  a.fresh_lead_held = a.fresh_lead_restamps = 0;
#endif
#if TC_SETTLEMENT
  a.import_ended = a.imports_pooled = a.imports_applied = a.imports_held = 0;
  a.imports_retried = a.import_hold_source = a.import_hold_len = a.catchup_import_waits = 0; a.import_hold_row = {};
#endif
  for (unsigned i = 0; i < 32; ++i) a.tail_history[i] = a.arrival_signed[i] = 0;
  arrival_init(a.arrivals); audit_init(a.audit);
#if TC_PROPOSAL_FRAGMENTS
  for (unsigned i = 0; i < N; ++i) a.assembly[i].live = a.assembly[i].done = a.catchup_asm[i].live = a.catchup_asm[i].done = 0;
  a.frag_complete = a.frag_refused = a.frag_queued = 0;
  a.scratch.replay_asm.live = a.scratch.replay_asm.done = 0;
#endif
#if TC_STREAM_RING
  actor_ring_init(a, identity);
#endif
#if TC_S5C_REQUEST_SEEN
  seen_clear(a); a.seen_drops = a.seen_clears = 0;
#endif
#if TC_S5C_FRAG_ID_CACHE && TC_PROPOSAL_FRAGMENTS
  for (uint32_t n = 0; n < a.FID_NODES; ++n) { for (auto& x : a.fid_hash[n]) x = 0; for (auto& x : a.fid_has[n]) x = 0; }
  a.fid_next = 0; a.fid_hits = a.fid_misses = 0;
#endif
  // What checkpoints and the halt add to an actor is a multiple of 16 bytes.
  static_assert((sizeof(HotKey) + sizeof(CheckpointSigner) + 2 * sizeof(Checkpoint) + sizeof(CheckpointBook<N>) +
                 sizeof(HeaderChain<B>) + 32 + sizeof(a.conflicts) + sizeof(a.conflict_valid) + sizeof(Command<N,H>) +
                 sizeof(a.proposal_view) * 4 + 16) % 16 == 0 && sizeof(Command<N,H>) % 16 == 0 &&
                sizeof(CheckpointSigner) % 16 == 0 && sizeof(CheckpointBook<N>) % 16 == 0, "checkpoint storage");
  a.signer.state = SIGNER_IDLE; a.signer.signed_count = a.signer.sign_ns = 0;
  a.signer.signer = identity; a.signer.failed = 0; a.signer.last_ns = 0; a.signer.key = &a.expanded_key;
  copy32(a.signer.genesis, committee.genesis);
  for (unsigned i = 0; i < 897 && identity < N; ++i) a.signer.public_key[i] = committee.keys[identity][i];
  a.signer.lag_sum_ns = a.signer.lag_max_ns = a.signer.lag_count = 0;
  a.own_valid = 0; a.checkpoints_received = a.checkpoints_refused = 0;
  for (auto& v : a.conflict_valid) v = 0;
  for (auto& v : a.halt_latched) v = 0;
#if TC_IDLE_HALT
  a.halt_zero = 0;
#endif
  a.memory_kind = a.memory_result = a.memory_origin = a.memory_history = a.memory_ahead = a.memory_off = 0;
  static_assert(2 * N <= 8, "evidence slots");
  a.proposals_logged = a.decisions_logged = 0; a.intake_count = 0;
  for (unsigned i = 0; i < 32; ++i) a.receipt_head_checked[i] = 0;
  for (auto& n : a.ended_node) for (auto& b : n) b = 0;
  a.ended_position = a.ended_pad = 0; a.windows_unsent = a.receipts_kept = 0;
#if TC_S5C_WINDOW_ACK
  for (unsigned i = 0; i < H; ++i) a.window_slot_first[i] = a.window_slot_term[i] = a.window_slot_tree[i] = 0;
  a.ack_count = a.acks_sent = a.acks_in = a.acks_matched = 0; a.ack_pad = 0;
#endif
#if TC_S5C_LEAF_TERM_ONCE
  a.leaf_leader_set = 0; a.leaf_leader = 0; a.leaf_term = {};
#endif
#if TC_S5C_LEAF_BASE_ONCE
  a.leaf_base_set = 0;
#endif
  for (auto& x : a.window_losses) x = 0;
#if defined(TC_LANE_HELD_VERIFIED) && TC_LANE_HELD_VERIFIED
  for (auto& x : a.held_ok) x = 0; for (auto& x : a.held_sum) x = 0;
#endif
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
  for (auto& x : a.held_key) x = 0; for (auto& x : a.held_pos) x = 0; a.held_last_pos = a.held_last_pad = 0;
#endif
  a.held_count = a.held_source = a.window_waited = a.held_pad = 0; for (auto& l : a.held_lengths) l = 0; for (auto& o : a.held_offsets) o = 0; a.held_dropped = a.held_dropped_pad = 0; a.history_audits = a.followed_ahead = 0; for (auto& x : a.leaf_fate) x = 0; a.held_mark = a.held_runs = 0;
#if TC_S5B
  a.window_bytes_max = a.window_bytes_failed = 0;
#endif
#if TC_RECEIPT_PIECES
  a.pieces_refused = a.pieces_pad = 0;
#endif
#if TC_FORMAT_B && TC_MAKER_SLOTS
  for (auto& x : a.audited_once) x = 0;
#endif
#if TC_S5C_AUDIT
  for (auto& x : a.audit_pending) x.position = 0;
  for (auto& x : a.audited_once) x = 0;
  a.audits_kept = a.audits_drained = a.positions_led = a.positions_led_pad = 0;
#if TC_S5C_AUDIT_HISTORY
  a.draining = a.drain_pad = 0; a.drained_from_history = a.drain_pad2 = 0;
#endif
#if TC_S5C_AUDIT_CURSOR
  a.cursor_next = a.cursor_term = 0; for (auto& x : a.cursor_base) x = 0;
  a.cursor_signer = a.cursor_pad = 0; a.audits_gone = a.cursor_starts = 0;
  a.cursor_skips = a.led_high = 0;
#endif
#endif
  a.admission_refusals = a.pass_skips = a.pass_skip_reason = a.root_waits = 0;
  // No journal store until the host provisions one (it serves nothing); no catch-up.
  static_assert(sizeof(JournalStore) % 16 == 0 && sizeof(CatchUp<N,H,B>) % 16 == 0 &&
                sizeof(typename CatchUp<N,H,B>::Entry) % 16 == 0, "catch-up storage grows by 16s");
  a.store = {};
  { auto& c = a.catchup; c.count = c.active = c.ignored = c.stretch = 0; c.path_length = c.path_at = 0;
    c.target_view = c.target_pad = 0; for (auto& n : c.next) n = 0; for (auto& b : c.target_id) b = 0;
    c.activations = c.exits = c.requests = c.records = c.nodes = c.decisions = c.covers = c.staged_nodes = 0;
    c.fast_commits = c.falcon_commits = c.evictions = c.refused = c.not_kept = c.below_floor = c.stale = c.pad = 0;
    c.fast_nodes = c.falcon_nodes = 0;
#if TC_CATCHUP_AHEAD
    c.pending_valid = 0; c.ahead_nodes = c.ahead_decisions = c.ahead_busy = c.ahead_pad2 = 0;
#endif
  }
  for (unsigned i = 0; i < 32; ++i) a.proposal_view[i] = a.proposal_ns[i] = a.decision_view[i] = a.decision_ns[i] = 0;
  transport::init(a.link, identity, queue_capacity);
#if TC_BATCH_PATH
  batch::cleared(a);  // after the link names its identity
#endif
  a.link.bundle_slot = ACTOR_SLOTS + H + N + 1;
  if (a.link.failed || !base_wait || !init_replica(a.replica, genesis, committee, identity, market, tenure)) {
    crypto::falcon::clear_expanded(a.expanded_key); return false;
  }
  chain_init(a.chain, a.replica.history.genesis); book_init(a.book, a.replica.history.genesis);
  ack_init(a.ack, a.replica.history.genesis);
  static_assert((sizeof(Acknowledgement<N>) + sizeof(RestartSet<N>) + sizeof(SunsetOrder<N>) + sizeof(HaltShare<N,H>*) + 8 + 4 * 8 + 8 + 16) % 16 == 0 && sizeof(HaltShare<N,H>*) == 8 &&
                sizeof(Acknowledgement<N>) % 16 == 0 && sizeof(RestartSet<N>) % 16 == 0, "fallback storage");
  a.restarts.count = 0; zero_fill(a.fallback_command); a.sunset_order = {}; a.share = nullptr;
  a.restarts_received = a.sunset_conflicts = a.history_peak = a.restart_wait_since = a.regime_first = 0;
  a.held_alone = a.held_attached = a.history_full = a.held_slotted = 0;
  a.carried_view = a.carried_regime = 0;
  for (auto& v : a.proof_valid) v = 0;
  a.proof_mark = a.conflicts_received = a.conflicts_refused = a.conflicts_made = a.conflicts_unwalked = a.conflicts_forwarded = 0;
  static_assert(2 * B + RESTART_HEADERS + 4 * N <= CONFLICT_HEADERS, "a path made from this validator's headers fits a proof");
  static_assert(16 + 32 + 4 + 4 + 2 * (268 + crypto::falcon::SIGNATURE_MAX_BYTES) + 4 + CONFLICT_HEADERS * 152 <= Bytes,
                "one message carries a whole proof");
  a.pin =a.replica.history.entries[0]; a.pin_valid = 1; a.pin_moves = a.pin_reexecuted = a.pin_stale = 0; // genesis: below every Pm
  a.led_count = a.led_next = 0;
  held_slot_init(a.slot, a.replica.journal.identity);
  a.sunset_pending = a.fallback_pending = a.restarts_tried = a.first_skips = a.first_wanting = 0;
  return true;
}
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
// Diagnostic: places whose cost may follow a capacity,
// globaltimer ns summed [i][0] and calls [i][1]: 0 synchronize_view on a view change, 1 the
// leader's base-change window loop (execution_step), 2 a validator's send_all (runtime.cu),
// 3 client_finish (runtime.cu), 4 drive (runtime.cu).
__device__ unsigned long long tc_lat_sites[8][2];
TC_FN unsigned long long lat_site_now(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
struct LatSite { uint32_t i; unsigned long long t0; __device__ explicit LatSite(uint32_t k):i(k),t0(lat_site_now()){} __device__ ~LatSite(){tc_lat_sites[i][0]+=lat_site_now()-t0;++tc_lat_sites[i][1];} };
#endif
#if defined(TC_SLOT_MASK_CHECK) && TC_SLOT_MASK_CHECK
// Diagnostic assertion for TC_SLOT_LOOPS_OCCUPIED: at each of
// the three tentative-slot loops (k: 0 synchronize_view, 1 settle_kept_receipts, 2 execution_step),
// every tentative slot's length against the occupied mask. [k][0] calls, [k][1] slots with a length
// the mask calls empty (the loop would skip a message: must stay 0), [k][2] the mask set on an empty slot.
#if !TC_S5B_SLOT_MASK
#error "TC_SLOT_MASK_CHECK needs the occupied mask (TC_S5B_SLOT_MASK)"
#endif
__device__ unsigned long long tc_mask_check[3][3];
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void slot_mask_check(const Actor<R,S,H,B,N,Bytes>& a, unsigned k) {
  atomicAdd(&tc_mask_check[k][0], 1ull);
  for (unsigned i = 0; i < H; ++i) {
    const unsigned at = SLOT_TENTATIVE + i;
    const bool held = a.link.outgoing[at].length != 0, marked = (a.link.occupied[at >> 6] >> (at & 63)) & 1;
    if (held && !marked) atomicAdd(&tc_mask_check[k][1], 1ull);
    if (!held && marked) atomicAdd(&tc_mask_check[k][2], 1ull);
  }
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void synchronize_view(Actor<R,S,H,B,N,Bytes>& a, uint64_t now) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(OUTPUT);
#endif
  auto view = a.replica.stable.safety.view;
  if (a.local_view == view) return;
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  LatSite lat_site(0);
#endif
  // The view it leaves, and whether it led it with a stream it keeps.
  const auto left = a.local_view; const bool led = a.execution_ready && left && a.lead_view == left;
  a.local_view = view; a.view_started = now; a.reports = {};
  for (unsigned i = 0; i < 4; ++i) a.votes[i] = {};
#if TC_CORE_B_CHAIN
  // Chained: certificates and decisions learned are not bound to a view (note 2.2): kept across it.
  a.learned_precommit = {};
#else
  a.learned_prepare = {}; a.learned_precommit = {}; a.learned_commit = {}; a.decision_prepare = {};
#endif
  if (timeout_view(a.learned_timeout) + 1 < view) a.learned_timeout.count = 0;
  a.fetch_pending = 0; transport::erase(a.link,SLOT_FETCH);
  // The stream this actor executed, its own or the leader's it followed, is
  // kept: the new view continues it when it passes through the node the new
  // view builds on (carry_tail), and starts over from that node when not.
  if (a.execution_ready) a.tail_kept = 1;
  if (!a.tail_kept) a.tentative_count = 0;
  a.execution_ready = a.reports_ready = a.request_scan = 0;
#if TC_S5B
  a.pass_progress = a.window_ready = 0; pool_clear(a);
#else
  a.pass_progress = a.window_ready = 0; a.executed_mask = 0;
#endif
  // Decision/timeout/history evidence continues to be retransmitted for peers
  // behind this view. Only a valid decision proof makes a tentative result final.
  for (unsigned i = SLOT_NEW_VIEW; i <= SLOT_PRECOMMIT_QC; ++i) transport::erase(a.link, i);
  // Receipts are per term (format 4, spec 4.2), not per view. A leader that
  // led the view it leaves keeps the window messages it has not yet sent once
  // to every destination: they are its signed statements about a stream it
  // keeps, and with this erase they were never sent at all (measured 13
  // November: 15 of 2,008 positions, 17 to 31, queued in view 1 behind the
  // protocol's traffic). Whether they still hold is settled at its next base:
  // the same term and the stream carried, or they are erased then
  // (settle_kept_receipts). Messages sent once go as before (erased), so a
  // term's later views do not retransmit its old windows.
#if TC_S5C_DIAG_SKIPS
  tc_loss_site_now = 0;
#endif
#if TC_S5C_KEEP_UNSENT_WINDOWS
  // S5c: a window sent once to some destination (its client copy goes first)
  // but not yet to every follower is kept too: erasing it lost those
  // followers' only copy (r75: every skipped audit position's leaf was never
  // received; the leader's window_losses[3], follower copies unsent at a view
  // change, 297-312 at 4,000 orders a decision). Only one every follower got
  // once is erased.
  for (unsigned i = 0; i < H; ++i) {
#ifdef TC_BREAK_S5C_KEEP_UNSENT_WINDOWS
    const bool followers_unsent = false; // broken build: as before the change, and a led view's windows too
    if (true) {
#else
    const bool followers_unsent = transport::unsent_destinations(a.link, SLOT_TENTATIVE+i) & ((uint64_t(1) << N) - 1);
    if (!led || (a.link.outgoing[SLOT_TENTATIVE+i].retry_round && !followers_unsent)) {
#endif
      (void)followers_unsent; count_window_loss(a, i, true); transport::erase(a.link,SLOT_TENTATIVE+i);
    }
  }
#elif TC_S5C_WINDOW_ACK
  // S5c (19 November): a led term's window sent once to every destination
  // keeps its followers' copies that no WINDOW_HELD has ended: an attempt lost
  // on the way (a partial message evicted from the receiver's reassembly, M:
  // the strict arrival check's missing pieces) was never sent again once the
  // view changed. The client's copy goes as before (ended). Retransmitted
  // until the follower says it holds the piece (accept_window_held), or until
  // the next base or term settles it, as any kept window.
#if defined(TC_SLOT_MASK_CHECK) && TC_SLOT_MASK_CHECK
  slot_mask_check(a, 0);
#endif
#if TC_SLOT_LOOPS_OCCUPIED
  // Only the tentative slots that hold a message (the transport's occupied mask, TC_S5B_SLOT_MASK):
  // an empty one was skipped below anyway. Bounded by what is present, not by H (each slot is a
  // message buffer apart: H uncached reads).
  for (unsigned at = TC_SLOTS_FROM(a.link, SLOT_TENTATIVE); at < SLOT_TENTATIVE + H; at = TC_SLOTS_FROM(a.link, at + 1)) {
    const unsigned i = at - SLOT_TENTATIVE;
#else
  for (unsigned i = 0; i < H; ++i) {
#endif
    const auto& o = a.link.outgoing[SLOT_TENTATIVE+i];
    if (!o.length) continue;
#ifndef TC_BREAK_S5C_WINDOW_ACK
    if (!led) { count_window_loss(a, i, true); transport::erase(a.link,SLOT_TENTATIVE+i); }
    else if (o.retry_round) {
#if TC_S5C_DIAG_FATE
      fate_lead_slot(a.link.identity, i, uint64_t(1) << N, LFATE_CLIENT_ENDED);
#endif
      transport::end_destination(a.link, SLOT_TENTATIVE+i, N);
    }
#else
    // broken build: as before the change (every copy of a window sent once is ended)
    if (!led || o.retry_round) { count_window_loss(a, i, true); transport::erase(a.link,SLOT_TENTATIVE+i); }
#endif
  }
#else
  for (unsigned i = 0; i < H; ++i)
    if (!led || a.link.outgoing[SLOT_TENTATIVE+i].retry_round) { count_window_loss(a, i, true); transport::erase(a.link,SLOT_TENTATIVE+i); }
#endif
  a.receipts_kept = led;
}
// Keep a restart report of this regime, one a validator, ascending signers.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool restart_keep(Actor<R,S,H,B,N,Bytes>& a, const RestartReport<N>& report) {
  auto& set = a.restarts; unsigned at = 0;
  while (at < set.count && set.reports[at].signer < report.signer) ++at;
  if (at < set.count && set.reports[at].signer == report.signer) return false;
  if (set.count >= N) return false;
  for (unsigned i = set.count; i > at; --i) set.reports[i] = set.reports[i-1];
  set.reports[at] = report; ++set.count; return true;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool publish_output(Actor<R,S,H,B,N,Bytes>& a) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(OUTPUT);
#endif
  auto& r = a.replica; auto& output = r.output;
  if (!r.output_ready) return false;
  if (!publish(r, a.committee, vote_key(a), a.parsed_vote, a.scratch.crypto, a.share ? &a.share->stop : nullptr)) {
    // Not failed: fast signing stopped by halt evidence in some market of this
    // validator. The output is dropped, never signed (review of 768b716a,
    // finding 6: kept, it blocked the turn, so the market never journaled its HALT).
    if (withhold_output(r, a.committee, a.share ? &a.share->stop : nullptr)) return false;
    // A halt or stop made it unpublishable (review finding 1): let it go.
    if (r.stable.halted || r.stable.stopped) { clear_output(r); return false; }
    a.error = ACTOR_SIGNING; return false;
  }
  if (output.kind == SEND_RESTART) {
    // The Falcon-signed report, to every validator, retransmitted from its slot.
    const auto& report = output.command.restart.reports[0];
    restart_keep(a, report);
    auto w = start_message(a, RESTART_MESSAGE); wire::encode(w, report); emit(a, SLOT_RESTART, w);
  } else if (output.kind == SEND_VOTE) {
    auto w = start_message(a, VOTE_MESSAGE); wire::encode(w, a.parsed_vote);
    emit(a, SLOT_PREPARE_VOTE+a.parsed_vote.statement.phase-PREPARE, w);
#if TC_CORE_B_CATCHUP
    coreb::cbc_vote_sent(a);
#endif
  } else if (output.kind == SEND_NEW_VIEW) {
    // A timeout: the signed statement, the certificate it names and the
    // signer's highest timeout certificate (spec 4.1, A1), to every validator.
    a.parsed_report.report = a.parsed_vote; a.parsed_report.high = output.command.proof;
    auto w = start_message(a, NEW_VIEW_MESSAGE); wire::encode(w, a.parsed_report);
    encode_reports(w, r.stable.latest_timeout); emit(a, SLOT_TIMEOUT_VOTE, w);
  } else if (output.kind == SEND_PROPOSAL) {
    auto& command = a.scratch.command;
    command = output.command; command.kind = STORE_PREFIX; command.proposal = a.parsed_vote;
    remember(a, command); emit_command(a, SLOT_PROPOSAL, command);
    auto& at = a.proposals_logged; a.proposal_view[at % 32] = command.node.view; a.proposal_ns[at % 32] = device_ns(); ++at;
  } else if (output.kind == FINAL_ACK) {
    // Decision carries the full prepare and commit proofs. Learning a decision
    // is journaled locally before this acknowledgement can be transmitted.
    emit_command(a, SLOT_DECISION, output.command, (uint64_t(1)<<(N+1))-1);
  } else a.error = ACTOR_STATE;
  if (!a.error) clear_output(r);
  return !a.error;
}
// Reconstitute retransmission from GPU-replayed DURABLE intents/proofs. No new
// vote is chosen, and nothing here can run before finish_recovery's flush ack.
// One signature per actor step avoids tying this work to a long CUDA launch.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool resume_output(Actor<R,S,H,B,N,Bytes>& a) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(OUTPUT);
#endif
  auto& r = a.replica; auto& safety = r.stable.safety;
  if (r.recovering || r.journal.pending) return false;
  if (r.stable.halted || r.stable.stopped) return true; // nothing is signed again on a fast key
  if (a.share && word_set(&a.share->stop) && !a.committee.falcon_votes) return true;
  for (unsigned i = 0; i < a.evidence_count; ++i) if (a.evidence[i].kind == LEADER_PROPOSAL) {
    if (!restore_evidence(a)) a.error = ACTOR_SIGNING;
    return false;
  }
  if (a.resume_cursor >= 10) return true;
  auto step = a.resume_cursor++;
  if (step < 3) {
    if (!(safety.vote_mask & (1u<<step))) return false;
    a.parsed_vote.statement = safety.votes[step];
    if (fast_held(a, a.parsed_vote.statement.node)) return true;
    if (!sign_vote(a.committee,a.parsed_vote.statement,a.link.identity,vote_key(a),a.parsed_vote.signature,a.scratch.crypto)) {
      a.error = ACTOR_SIGNING; return false;
    }
    auto w = start_message(a,VOTE_MESSAGE); wire::encode(w,a.parsed_vote); emit(a,SLOT_PREPARE_VOTE+step,w);
  } else if (step == 3 && safety.timeout_sent) {
    // The timeout again: the same statement (it names the same highest
    // certificate, since no vote follows a timeout in its view), signed again.
    a.parsed_report.report.statement = report_statement(a.committee, safety, TIMEOUT); a.parsed_report.high = safety.prepared;
    if (fast_held(a, a.parsed_report.report.statement.node)) return true;
    if (!sign_vote(a.committee,a.parsed_report.report.statement,a.link.identity,vote_key(a),
                   a.parsed_report.report.signature,a.scratch.crypto)) { a.error = ACTOR_SIGNING; return false; }
    auto w = start_message(a,NEW_VIEW_MESSAGE); wire::encode(w,a.parsed_report);
    encode_reports(w, r.stable.latest_timeout); emit(a,SLOT_TIMEOUT_VOTE,w);
  } else if (step == 5 && safety.prepared.count) {
    auto& command = a.scratch.command; zero_fill(command); command.kind = PREPARE_CERTIFICATE; command.proof = safety.prepared;
    emit_command(a,SLOT_PREPARE_QC,command);
#if TC_CORE_B_CHAIN
  } else if (step == 6 && false) {  // chained: the lock is a statement (no certificate to resend)
#else
  } else if (step == 6 && safety.locked.count) {
#endif
    auto& command = a.scratch.command; zero_fill(command); command.kind = PRECOMMIT_CERTIFICATE; command.proof = safety.locked;
    emit_command(a,SLOT_PRECOMMIT_QC,command);
  } else if (step == 7 && safety.decided.count) {
    auto& command = a.scratch.command; zero_fill(command); command.kind = DECISION;
#if TC_CORE_B_CHAIN
    command.proof = safety.decided; command.decision = r.stable.decided_prepare;  // QC(g), QC(x) (note 2.3)
#else
    command.proof = r.stable.decided_prepare; command.decision = safety.decided;
#endif
    emit_command(a,SLOT_DECISION,command,(uint64_t(1)<<(N+1))-1);
  } else if (step == 8) {
    for (unsigned i = 0; i < a.evidence_count; ++i)
      if (a.evidence[i].node.view == safety.view && a.evidence[i].proposal.signature.signer == a.link.identity) {
        emit_command(a,SLOT_PROPOSAL,a.evidence[i]); break;
      }
  } else if (step == 9 && r.stable.latest_timeout.count) {
    auto& command = a.scratch.command; zero_fill(command); command.kind = TIMEOUT_CERTIFICATE;
    command.reports = r.stable.latest_timeout; emit_command(a,SLOT_TIMEOUT_QC,command);
  }
  return false;
}
