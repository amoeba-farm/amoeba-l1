// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// Notes on ring positions, the job descriptor, the dedicated execution worker, and the lane side: preparing,
// queueing, finishing and releasing a decided node's job; the stage timers (TC_CB_EXEC_DIAG); the first
// version of the job (TC_CB_EXEC_LEGACY, a test comparison only).

// ---- notes on ring positions (optional; see the head): arrival fields, and the key intake verified with ----------
// tag: absolute ring position + 1. verified: this validator's intake verified the request now at that position with the
// session key `key` (32 bytes; a Falcon-signed root request is never noted): the job then takes the signature as
// verified when its own key for the request is that key (the bytes at the position are the bytes intake read).
struct alignas(16) Arrival { uint64_t tag, number; uint32_t slot, verified, pad[2]; uint8_t key[32]; };
static_assert(sizeof(Arrival) == 64, "a note");
__device__ Arrival* tc_cb_arrival[batch::WIRE_IDS];
__device__ uint64_t tc_cb_arrival_size[batch::WIRE_IDS];
TC_FN Arrival* note_slot(uint32_t v, uint64_t at) {
  if (v >= batch::WIRE_IDS || !tc_cb_arrival[v] || !tc_cb_arrival_size[v]) return nullptr;
  auto& x = tc_cb_arrival[v][at % tc_cb_arrival_size[v]];
  if (x.tag != at + 1) { x.tag = at + 1; x.number = 0; x.slot = 0; x.verified = 0; }
  return &x;
}
TC_FN const Arrival* note_at(uint32_t v, uint64_t at) {
  if (v >= batch::WIRE_IDS || !tc_cb_arrival[v] || !tc_cb_arrival_size[v]) return nullptr;
  const auto& x = tc_cb_arrival[v][at % tc_cb_arrival_size[v]];
  return x.tag == at + 1 ? &x : nullptr;
}
TC_FN void arrival_put(uint32_t v, uint64_t at, uint64_t number, uint32_t slot) {
  if (auto* x = note_slot(v, at)) { x->number = number; x->slot = slot; }
}
TC_FN void verified_put(uint32_t v, uint64_t at, const uint8_t key[32]) {
  if (auto* x = note_slot(v, at)) { copy32(x->key, key); x->verified = 1; }
}
TC_FN void arrival_get(uint32_t v, uint64_t at, uint64_t& number, uint32_t& slot) {
  number = 0; slot = 0;
  if (const auto* x = note_at(v, at)) { number = x->number; slot = x->slot; }
}

// ---- the job descriptor --------------------------------------------------------------------------------------
enum ExecState : uint32_t { X_FREE = 0, X_QUEUED = 1, X_DONE = 2, X_RUNNING = 3 };
#if TC_CB_CHAIN_SPEC_EXEC
struct SpeculativeParent {
  uint64_t revision, ordered, applied;
  uint8_t result[32], version[32];
};
struct SpeculativeResult {
  const void* owner;
  SpeculativeParent parent;
  ExecIn input;
  ExecOut output;
};
__device__ SpeculativeResult tc_cb_speculative;
#endif
struct alignas(16) ExecJob {
  void* owner;
  uint32_t identity, state, live, stop;       // live: events walked now; stop: the job ends (status set)
  uint32_t refused, reruns, applied, pad;
#if TC_CB_ARCHIVE_BODY
  uint8_t* archive_body;
  uint32_t archive_length, archive_records;
#endif
#if TC_CB_EXEC_WORKER
  uint32_t dedicated;
#endif
  uint64_t t0, t1, parent_executed, generation;  // globaltimer ns at the job's start and end
#if TC_CB_CHAIN_RECEIPT_ROOTS
  uint8_t execution_parent[32];
#endif
#if TC_CB_CHAIN_SPEC_EXEC
  SpeculativeParent speculative_parent;
  uint32_t speculative, promoted;
#endif
  ExecIn in;
  ExecOut out;
};
__device__ ExecJob tc_cb_exec;
TC_FN uint64_t exec_now() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
TC_FN bool exec_speculative(const ExecJob& x) {
#if TC_CB_CHAIN_SPEC_EXEC
  return x.speculative != 0;
#else
  (void)x; return false;
#endif
}
TC_FN bool exec_promoted(const ExecJob& x) {
#if TC_CB_CHAIN_SPEC_EXEC
  return x.promoted != 0;
#else
  (void)x; return false;
#endif
}

#if TC_CB_EXEC_WORKER
__device__ uint32_t tc_cb_exec_worker_live;
TC_FN bool exec_worker_live() { return batch::acquire_word(tc_cb_exec_worker_live) != 0; }
template<typename A> __device__ bool exec_worker_out(const A& a) {
  const auto& x = tc_cb_exec;
  return x.dedicated && !exec_speculative(x) && x.owner == &a && batch::acquire_word(x.state) != X_FREE;
}
template<typename A> __device__ bool exec_worker_answer(const A& a) {
  const auto& x = tc_cb_exec;
  return x.dedicated && x.owner == &a && batch::acquire_word(x.state) == X_DONE;
}
#endif
#if TC_CB_INTAKE_PREVERIFY
template<typename A> struct ExecAuthSnapshot {
  uint64_t generation;
  uint32_t ready, count;
  auth::Session sessions[A::SESSIONS_];
};
template<typename A> __device__ ExecAuthSnapshot<A> tc_cb_exec_auth[batch::WIRE_IDS];

template<typename A> __device__ bool exec_auth_ready(const A& a) {
  const auto& auth = tc_cb_exec_auth<A>[a.link.identity];
  return batch::acquire_word(auth.ready) && auth.generation == tc_cb_exec.generation && auth.count != 0;
}
template<typename A> __device__ const auth::Session* exec_auth_sessions(const A& a, uint32_t& count) {
  const auto& auth = tc_cb_exec_auth<A>[a.link.identity];
  count = auth.count;
  return auth.sessions;
}
template<typename A> __device__ __noinline__ void exec_publish_auth(const A& a, parallel::GridGroup g) {
  if (!tc_cb_exec.dedicated) return;
  auto& snapshot = tc_cb_exec_auth<A>[a.link.identity];
  const auto& state = live_committed(a);
  const uint32_t count = min(uint32_t(state.session_count), uint32_t(A::SESSIONS_));
  static_assert(sizeof(auth::Session) % sizeof(uint32_t) == 0, "word copy for the auth snapshot");
  constexpr uint32_t words = sizeof(auth::Session) / sizeof(uint32_t);
  const auto* src = reinterpret_cast<const uint32_t*>(state.sessions);
  auto* dst = reinterpret_cast<uint32_t*>(snapshot.sessions);
  for (uint32_t i = g.rank(); i < count * words; i += g.size()) dst[i] = src[i];
  g.sync();
  if (!g.rank()) {
    snapshot.count = count; snapshot.generation = tc_cb_exec.generation;
    batch::release_word(snapshot.ready, 1);
  }
  // The intake slot retains this validator's snapshot until preverification
  // finishes. Another validator's execution uses its own snapshot.
}
#endif

// ---- lane side -----------------------------------------------------------------------------------------------
// The next decided node's job. Only the lane writes a fresh descriptor.
template<typename A> TC_FN bool exec_prepare(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return false;
  auto& L = tc_cb[v]; auto& x = tc_cb_exec;
  if (L.exec_busy || L.q_head == L.q_tail || !L.seeded) return false;
#if TC_CB_EXEC_WORKER
  if (batch::acquire_word(x.state) != X_FREE) return false;
#else
  if (x.state != X_FREE) return false;
#endif
  if (!tc_cb_replay || !tc_cb_scratch) { ++tc_cb_stats[v].exec_errors; a.error = ACTOR_STATE; return false; }
  x.owner = &a; x.identity = v; x.in = L.queue[L.q_head % EXEC_QUEUE]; x.out = {}; ++x.generation;
#if TC_CB_CHAIN_SPEC_EXEC
  x.speculative = x.promoted = 0;
#endif
#if TC_CB_CHAIN_RECEIPT_ROOTS
  if (!L.executed_position) {
    merkle::transcript_init(tc_rolling_frontier[v].tree);
    // The frontier's applied count is the market's position: a term that opens on a carried state continues
    // the chain's positions from its opening (core_b_live_sink.cu open_carried), not from 0.
    tc_rolling_frontier[v].applied = live_committed(a).market.executed;
    tc_rolling_ready[v].next = 0;
  }
  if (const auto* previous = result_newest(L)) copy32(x.execution_parent, previous->node);
  else for (auto& byte : x.execution_parent) byte = 0;
#endif
  L.exec_busy = 1;
  return true;
}
template<typename A> __device__ bool exec_queue(A& a) {
  auto& x = tc_cb_exec; auto& j = batch::tc_batch;
#if TC_CB_EXEC_WORKER
  if (exec_worker_live()) return false;  // batch::step posts to the execution worker independently of the wire slot
#endif
  if (j.phase != batch::EMPTY || !exec_prepare(a)) return false;
#if TC_CB_EXEC_WORKER
  x.dedicated = 0;
#endif
  x.state = X_QUEUED;
#if TC_JOBS_SLOTS
  j.kind = batch::Kind(EXEC_KIND); j.owner = &a; j.identity = x.identity; j.beside = batch::beside_now(EXEC_KIND); batch::post(j);
#else
  j.kind = batch::Kind(EXEC_KIND); j.owner = &a; j.identity = x.identity; j.phase = batch::QUEUED;
#endif
  return true;
}
#if TC_CB_EXEC_WORKER
#if TC_CB_CHAIN_SPEC_EXEC
template<typename A> TC_FN bool exec_prepare_speculation(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS || a.error || a.replica.recovering || a.catchup.active ||
      a.replica.stable.halted || a.replica.stable.stopped) return false;
  auto& lane = lane_of(v);
  auto& x = tc_cb_exec;
  if (!lane.seeded || lane.exec_busy || lane.q_head != lane.q_tail || !lane.spec_registered ||
      batch::acquire_word(x.state) != X_FREE || !tc_cb_replay || !tc_cb_scratch) return false;
  const auto& r = a.replica;
  const auto& tree = r.history;
  const auto& safety = r.stable.safety;
  const uint32_t committed = find(tree, safety.committed);
  uint32_t at = find(tree, safety.prepared.statement.node);
  const Result* current = result_newest(lane);
  if (!current || committed >= A::BRANCHES_ || at >= A::BRANCHES_ || committed == at ||
      tree.entries[committed].node.position != lane.executed_position ||
      current->position != lane.executed_position || current->executed != live_committed(a).market.executed) return false;

  // Among the locally verified ancestors of the high QC, take the oldest
  // nonempty descendant whose state depends only on today's executed prefix.
  // Require the certified child as well so the prediction is one QC from
  // decision in the uninterrupted chained rule.
  uint32_t first = A::BRANCHES_, child = A::BRANCHES_, descendant = A::BRANCHES_;
  for (uint32_t n = 0; n < A::BRANCHES_ && at < A::BRANCHES_ && at != committed; ++n) {
    const auto& entry = tree.entries[at];
    if (entry.event_count) { first = at; child = descendant; }
    descendant = at;
    at = find(tree, entry.node.parent);
  }
  if (at != committed || first >= A::BRANCHES_ || child >= A::BRANCHES_) return false;
  const auto& entry = tree.entries[first];
  const auto& witness = tree.entries[child].node;
  if (witness.view != entry.node.view + 1 ||
      entry.node.position <= current->position || entry.node.position - current->position != entry.event_count ||
      entry.events.ring != &a.ring || entry.events.count != entry.event_count || !entry.events.live()) return false;
  const uint8_t* root = order_find(lane, entry.node.id);
  if (!root || !equal(root, entry.node.history, 32) ||
      (lane.spec_attempt_revision == lane.spec_revision && equal(lane.spec_attempt, entry.node.id, 32))) return false;

  tc_cb_speculative.owner = nullptr;
  x.owner = &a; x.identity = v; x.in = {}; x.out = {}; ++x.generation;
  x.in.node = entry.node; x.in.events = entry.events; x.in.count = entry.event_count;
  x.speculative = 1; x.promoted = 0;
  auto& parent = x.speculative_parent;
  parent.revision = lane.spec_revision; parent.ordered = current->position; parent.applied = current->executed;
  copy32(parent.result, current->digest);
  copy32(parent.version, live_committed(a).market.digest);
  lane.spec_span = entry.events; lane.spec_pinned = lane.exec_busy = 1;
  lane.spec_attempt_revision = lane.spec_revision;
  copy32(lane.spec_attempt, entry.node.id);
  ++lane.spec_started;
  return true;
}
#endif
template<typename A> __device__ void exec_queue_worker(A& a) {
  if (!exec_worker_live()) return;
  if (!exec_prepare(a)) {
#if TC_CB_CHAIN_SPEC_EXEC
    if (!exec_prepare_speculation(a)) return;
#else
    return;
#endif
  }
  auto& x = tc_cb_exec;
  x.dedicated = 1;
#if TC_CB_INTAKE_PREVERIFY
  batch::release_word(tc_cb_exec_auth<A>[x.identity].ready, 0);
#endif
#ifdef TC_ROUND_TIMING
  ::tc::trace::log(::tc::trace::JOB_POSTED, x.identity, EXEC_KIND, exec_speculative(x) ? 3 : 2, x.in.node.view);
#endif
  batch::release_word(x.state, X_QUEUED);
}
#endif
#if TC_JOBS_SLOTS
// A decided node waits for execution here (exec_queue would queue it once the slot frees): no intake starts meanwhile.
template<typename A> __device__ bool exec_wanted(const A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return false;
  const auto& L = tc_cb[v];
  return L.seeded && !L.exec_busy && L.q_head != L.q_tail;
}
#endif
// The job's answer, once it is done (cheap otherwise: callable at every drive). D is already advanced (the grid
// copied the result into it). The result goes into the results ring, the node leaves the queue (its span is no
// longer held), the pool's compaction note is taken from D. The result vote (P3: rvote_queue) is the caller's.
enum class ExecFinish : uint32_t { idle, release, capture_note };

template<typename A> __device__ ExecFinish exec_finish_record(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return ExecFinish::idle;
  auto& x = tc_cb_exec; auto& L = tc_cb[v]; auto& st = tc_cb_stats[v]; auto& j = batch::tc_batch;
#if TC_JOBS_BESIDE
  if (batch::acquire_word(x.state) != X_DONE || x.owner != &a) return ExecFinish::idle;
#else
  if (x.state != X_DONE || x.owner != &a) return ExecFinish::idle;
#endif
#if TC_CB_EXEC_WORKER
  if (!x.dedicated)
#endif
    if (j.owner == &a && j.kind == EXEC_KIND && j.phase == batch::READY) j.phase = batch::EMPTY;
#if defined(TC_ROUND_TIMING) && TC_JOBS_SLOTS
#if TC_CB_EXEC_WORKER
  ::tc::trace::log(::tc::trace::JOB_TAKEN, v, EXEC_KIND, x.dedicated ? (exec_speculative(x) ? 3u : 2u) : 0u, x.in.node.view);
#else
  ::tc::trace::log(::tc::trace::JOB_TAKEN, v, EXEC_KIND, 0);
#endif
#endif
  const auto& o = x.out;
#if TC_CB_CHAIN_SPEC_EXEC
  if (x.speculative) {
    if (!o.status && o.result.valid && L.seeded && x.speculative_parent.revision == L.spec_revision) {
      tc_cb_speculative.parent = x.speculative_parent;
      tc_cb_speculative.input = x.in;
      tc_cb_speculative.output = o;
      tc_cb_speculative.owner = &a;
      ++L.spec_saved;
#if TC_WORM_PROPOSED
      __threadfence();
      ++tc_worm_spec;
      __threadfence();
      if (tc_worm_notice)
        *reinterpret_cast<volatile unsigned long long*>(tc_worm_notice) = worm_notice_word(tc_worm_seq);
#endif
    }
    L.spec_pinned = L.exec_busy = 0;
    x.owner = nullptr;
#if TC_CB_EXEC_WORKER
    batch::release_word(x.state, X_FREE);
#else
    x.state = X_FREE;
#endif
    return ExecFinish::idle;  // the speculative result already released its job
  }
  if (x.promoted && !o.status) ++L.spec_promoted;
  tc_cb_speculative.owner = nullptr;
#endif
  ++st.exec_jobs; st.exec_ns += x.t1 - x.t0; st.exec_reruns += x.reruns;
  if (o.status) {
    ++st.exec_errors; a.error = ACTOR_STATE;
  } else {
#if TC_CB_ARCHIVE_BODY
    if (x.archive_length) cbc_keep_body(v, x.in.node, x.archive_body, x.archive_length);
#endif
#if TC_CB_CHAIN_RECEIPT_ROOTS
    rolling_commit(x, *static_cast<const typename ExecTypes<A>::Scratch*>(tc_cb_scratch));
#endif
    st.exec_orders += o.result.applied; st.exec_refused += o.result.refused;
    L.results[L.results_next % RESULTS] = o.result; ++L.results_next;
    L.executed_position = o.result.position;
#if TC_CB_CHAIN_SPEC_EXEC
    ++L.spec_revision;
#endif
    copy32(a.stream_root, o.result.state_root); a.stream_root_known = 1;
#if TC_BATCH_POOL
#if TC_JOBS_CHAIN
    if (!x.pad) return ExecFinish::capture_note;  // a pad job already compacted its note
#else
    return ExecFinish::capture_note;
#endif
#endif
  }
  return ExecFinish::release;
}

template<typename A> TC_FN void exec_finish_release(A& a) {
  auto& L = tc_cb[a.link.identity];
  auto& x = tc_cb_exec;
#if TC_BATCH_POOL && TC_JOBS_CHAIN
  if (!x.out.status) x.pad = 0;
#endif
  auto& q = L.queue[L.q_head % EXEC_QUEUE];
  q.events.count = 0; q.events.at = nullptr; q.count = 0;  // the span is no longer held
  ++L.q_head; if (L.q_live) --L.q_live;
  L.exec_busy = 0; x.owner = nullptr;
#if TC_CB_EXEC_WORKER
  batch::release_word(x.state, X_FREE);
#else
  x.state = X_FREE;
#endif
}

template<typename A> __device__ void exec_finish(A& a) {
  const ExecFinish step = exec_finish_record(a);
#if TC_BATCH_POOL && !TC_CB_100K_SCALE
  if (step == ExecFinish::capture_note)
    batch::settle_note(a, live_committed(a), a.replica.history);
#endif
  if (step != ExecFinish::idle) exec_finish_release(a);
}

#if TC_BATCH_POOL && !TC_CB_100K_SCALE
// Only the synchronous execution sink owns this grid and the completed bank.
// Capture the same note the scalar finish would leave for normal compaction.
template<typename A> __device__ __noinline__ void exec_finish_grid(
    A& a, parallel::GridGroup g, ExecFinish& ready) {
  const auto& state = live_committed(a);
  const uint32_t sessions = state.session_count;
  // Keep the scalar finish when there is too little independent work
  // to amortize the joins, or the snapshot does not fit the session map.
  if (sessions > A::SESSIONS_ || A::ROOTS_ + 2 * uint64_t(sessions) <= g.size() / 8) {
    if (!g.rank()) exec_finish(a);
    return;
  }
  const uint32_t rank = g.rank();
  if (!rank) ready = exec_finish_record(a);
  g.sync();
  const ExecFinish step = ready;
  if (step == ExecFinish::capture_note) {
    auto& n = batch::note_of(a);
    auto& stats = batch::stats_of(a.link.identity);
    if (!rank) {
      if (n.pending) {
        batch::settle_lane(a);
        ++stats.settle_fallbacks;
      }
      n.count = a.request_count;
      n.session_count = sessions;
      n.known_count = sessions;
    }
    g.sync();  // every prior note reader has retired
    for (uint32_t i = rank; i < A::ROOTS_; i += g.size())
      n.next[i] = state.roots[i].next;
    for (uint32_t i = rank; i < sessions; i += g.size()) {
      const auto& session = state.sessions[i];
      n.sessions[i].account = session.account;
      n.sessions[i].active = session.active;
      n.sessions[i].id = session.id;
      n.sessions[i].nonce = session.nonce;
      n.known[i].account = session.account;
      n.known[i].id = session.id;
    }
    g.sync();
    if (!rank) { n.pending = 1; ++stats.settles; }
  }
  if (!rank && step != ExecFinish::idle) exec_finish_release(a);
}
#elif TC_BATCH_POOL && TC_CB_100K_SCALE
template<typename A> __device__ __noinline__ void exec_finish_grid(
    A& a, parallel::GridGroup g, ExecFinish&) {
  if (!g.rank()) exec_finish(a);
}
#endif

// Stage times (TEST diagnostic, -DTC_CB_EXEC_DIAG=1): globaltimer ns at rank 0 between the job's grid barriers, summed
// over jobs. Each stage ends at a barrier, so it is the grid's time for it (the slowest rank's), not one thread's.
enum Stage : uint32_t {
  S_SETUP, S_COPY_IN, S_FACTS, S_ADMIT, S_ENGINE, S_BARRIER, S_RECORD, S_KEPT, S_BOOK, S_ROOT, S_TREE, S_COPY_OUT,
  S_REWALK, S_END, S_JOBS, S_EVENTS, STAGES
};
// counts: [0] signatures taken from intake's notes, [1] Ed25519 verified here, [2] Falcon verified here,
// [3] refused events, [4] trades walked, [5] runs (admission rounds), [6] the market's root rebuilt whole
__device__ unsigned long long tc_cbx_ns[STAGES], tc_cbx_counts[8];
#if TC_VERIFY_ONCE
__device__ bool exec_memo_may_hit;
#else
constexpr bool exec_memo_may_hit = false;
#endif
#if defined(TC_CB_EXEC_DIAG) && TC_CB_EXEC_DIAG
#define CBX_T(k) do { if (!g.rank()) { const uint64_t t_ = exec_now(); tc_cbx_ns[k] += t_ - mark; mark = t_; } } while (0)
#define CBX_N(k, v) atomicAdd(&tc_cbx_counts[k], (unsigned long long)(v))
#else
#define CBX_T(k) do { (void)mark; } while (0)
#define CBX_N(k, v) do {} while (0)
#endif

TC_FN bool exec_claimed(const ExecJob& x) {
#if TC_CB_EXEC_WORKER
  if (x.dedicated) return x.state == X_RUNNING;
#endif
  return x.state == X_QUEUED;
}
TC_FN void exec_grid_done(ExecJob& x) {
  x.t1 = exec_now();
#if TC_CB_EXEC_WORKER
  if (x.dedicated) return;  // the dedicated worker publishes DONE after the grid's last barrier
#endif
#if TC_JOBS_BESIDE
  if (batch::tc_batch.beside) return;
#endif
  x.state = X_DONE; batch::tc_batch.phase = batch::READY;
}
// The first version (settle_walk; a refused event: the node walked again from D without it). TEST comparison only
// (-DTC_CB_EXEC_LEGACY=1); its stages are not split.
#if TC_CB_EXEC_LEGACY
#if TC_WORM_VM
// Its receipt leaves map one position to one row; a v2 tick takes positions past its row (its placements).
#error "TC_CB_EXEC_LEGACY counts one position a row: not with Worm VM v2 ticks (TC_WORM_VM)"
#endif
template<typename A> __device__ __noinline__ void run_exec_legacy(parallel::GridGroup g) {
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
    x.t0 = mark = exec_now(); x.out = {}; x.stop = 0; x.refused = x.reruns = x.applied = 0; x.live = n0;
    x.parent_executed = D.market.executed;
    if (!exec_claimed(x) || (n0 && (!given || x.in.events.count < n0)) || n0 > H) { x.out.status = 1; x.stop = 1; }
  }
  for (uint32_t i = R0; i < n0 && i < H; i += G) s->map[i] = i;
  g.sync();
#if TC_CB_INTAKE_PREVERIFY
  exec_publish_auth(a, g);
#endif
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop)) {
    const auth::Request* ev = given;
#if TC_NODE_TIME
    const uint64_t nt = x.in.node.time;
#else
    const uint64_t nt = 0;
#endif
    for (;;) {
      const uint32_t n = *reinterpret_cast<volatile uint32_t*>(&x.live);
      for (uint32_t i = R0; i < n; i += G) w->admissions[i] = auth::APPLIED;  // so the first refused one is found below
      g.sync();
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
      if (!R0) parallel::tc_lat_t = parallel::tc_lat_now();
#endif
      const auto r = parallel::settle_walk(&D, &actor_genesis(a), ev, n, w, g, nullptr, nt);
      CBX_T(S_ADMIT);
      if (r == auth::APPLIED) break;
      if (!R0) {
        // The first event not APPLIED (events after it in its run may have been admitted: the first in order is it).
        uint32_t k = n;
        for (uint32_t i = 0; i < n; ++i) if (w->admissions[i] != auth::APPLIED) { k = i; break; }
        if (r == auth::CORRUPT_STATE || k == n) { x.out.status = 1; x.stop = 1; }  // not an event's refusal: the validator stops
        else {
          if (!x.refused) x.out.refused_first = s->map[k];
          ++x.refused; ++x.reruns;
          for (uint32_t i = k; i + 1 < n; ++i) s->map[i] = s->map[i + 1];
          x.live = n - 1;
        }
      }
      g.sync();
      if (*reinterpret_cast<volatile uint32_t*>(&x.stop)) break;
      // The node again from D without it: its events (all but the refused) gathered into the scratch, in order.
      const uint32_t m = *reinterpret_cast<volatile uint32_t*>(&x.live);
      for (uint32_t i = R0; i < m; i += G) s->events[i] = given[s->map[i]];
      ev = s->events;
      g.sync(); CBX_T(S_REWALK);
    }
  }
  if (!*reinterpret_cast<volatile uint32_t*>(&x.stop)) {
#if TC_BOOK_ROOT_GRID
    // The candidate's book structure by the whole grid (validate's step), bound to this state for its root.
    if (!R0) invalidate_checked_book();
    parallel::book::check(&c.market, &parallel::tc_root_book_work, &merkle::tc_book_checked_ok, g);
    if (!R0) merkle::tc_book_checked = &c.market;
    g.sync(); CBX_T(S_BOOK);
#endif
    // The receipt leaves of the applied events (positions parent + 1 ..), as run_rcheck makes them.
    const uint32_t m = *reinterpret_cast<volatile uint32_t*>(&x.live);
    const uint64_t first = x.parent_executed + 1, start = x.in.events.start;
    for (uint32_t t = R0; t < m; t += G) {
      const auto* kept = auth::receipt_at(c, first + t);
      if (!kept) { atomicOr(&x.stop, 1u); continue; }
      uint64_t number; uint32_t slot;
      arrival_get(x.identity, start + s->map[t], number, slot);
      merkle::b::receipt_leaf(kept->result.history, number, slot, s->leaves[t]);
    }
    if (!R0) {
      auto& r = x.out.result;
      if (!auth::commitment_kept(c, actor_genesis(a), r.state_root) || c.market.executed != x.parent_executed + m) x.stop = 1;
#if TC_BOOK_ROOT_GRID
      merkle::tc_book_checked = nullptr;
#endif
    }
    g.sync(); CBX_T(S_ROOT);
    // S4's tree (receipts_run): the levels side by side, the root from them.
    for (uint32_t level = 1; (m >> level) != 0; ++level) { window_level(s->leaves, s->nodes, m, level, R0, G); g.sync(); }
    if (!R0) {
      auto& r = x.out.result;
      if (m) window_range(s->leaves, s->nodes, m, 0, m, r.receipt_root); else proposal::empty_root(r.receipt_root);
      if (x.stop) { x.out.status = 1; }
      else {
        r.position = x.in.node.position; r.executed = c.market.executed;
        r.applied = m; r.refused = n0 - m; r.valid = 1;
        copy32(r.node, x.in.node.id);
        uint8_t digest[32]; result_digest(actor_genesis(a).id, x.in.node.market, r, digest); copy32(r.digest, digest);
      }
      x.applied = m;
    }
    g.sync(); CBX_T(S_TREE);
    if (!*reinterpret_cast<volatile uint32_t*>(&x.stop)) {
      auth::copy_state(c, D, g);  // D advanced past the node
      g.sync();
      if (!R0) auth::set_version(D, x.in.node.id, 0);  // D is now based on this node (a stored entry's tag)
    }
    g.sync(); CBX_T(S_COPY_OUT);
  }
  if (!R0) exec_grid_done(x);
  g.sync();
}

#endif  // TC_CB_EXEC_LEGACY

