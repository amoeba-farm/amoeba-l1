// Catch-up from a peer's journal (spec 4a.3): catchup_find .. catchup_drive.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// ---- Catch-up from a peer's journal (spec 4a.3) ----------------------------------
// A validator further behind than the
// proposals its peers keep reads their journals (JournalStore), which every
// validator keeps in its own device memory and serves itself. Its executor
// (CatchUp) admits headers and events hash-linked to its committed node; a
// stretch to a node a certificate covers is then journaled by this validator
// as CATCH_UP_NODE records (re-executed by the replica) and the commit record
// (DECISION, fast-key, above the Falcon floor; CATCH_UP_COMMIT, Falcon).
// Nothing a peer sends is applied as this validator's own vote or lock, and
// it signs nothing while catching up (drive).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint32_t catchup_find(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]) {
  const auto& c = a.catchup;
  for (unsigned i = 0; i < c.count && i < B; ++i) if (equal(c.entries[i].node.id, id, 32)) return i;
  return B;
}
// A commit certificate verified (live or in a peer's journal): the newest
// decided node this validator knows of.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_target(Actor<R,S,H,B,N,Bytes>& a, const Statement& decided) {
  auto& c = a.catchup;
  if (decided.view > c.target_view) { c.target_view = decided.view; copy32(c.target_id, decided.node); }
}
// The executor starts over at this validator's committed node; every cursor too.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_reset(Actor<R,S,H,B,N,Bytes>& a) {
  auto& c = a.catchup; const auto& r = a.replica;
  c.count = 0; c.stretch = 0; c.path_length = c.path_at = 0;
  for (auto& n : c.next) n = 0;
  auto at = find(r.history, r.stable.safety.committed);
  if (at == B) return;
  c.entries[0].node = r.history.entries[at].node; c.entries[0].count = 0; c.entries[0].source = N; c.count = 1;
#if TC_CATCHUP_RING && TC_STREAM_RING
  // The root is header only: it holds no events in the ring (an old span left in
  // the entry was held again when `count` came back: part 4, ring_clobbered 2).
  c.entries[0].events = {};
#endif
}
#if TC_CATCHUP_BULK
// TC_CATCHUP_BULK (off by default). A journal request was answered
// with ONE record, and the requester asked again only after taking it: one record a round trip (four cards, a rejoin
// under a demo load: 1,937 records in 69 s, slower than the chain). With the switch a peer answers a validator with
// as many whole records as one message holds (TC_CATCHUP_BULK_MAX at most), and the requester takes them all in one
// turn and asks once after them. tc_catchup_batch: a bulk answer is being taken (no request a record).
#ifndef TC_CATCHUP_BULK_MAX
#define TC_CATCHUP_BULK_MAX 64
#endif
#ifdef TC_CATCHUP_LIAR
#error "TC_CATCHUP_LIAR rewrites one served record in place: not with TC_CATCHUP_BULK"
#endif
__device__ uint32_t tc_catchup_batch;
__device__ unsigned long long tc_catchup_bulk_counts[4];  // answers sent, records in them, answers taken, records taken
#endif
// The journal request, to every peer: the base and one cursor a peer.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_request(Actor<R,S,H,B,N,Bytes>& a) {
#if TC_CATCHUP_BULK
  if (tc_catchup_batch) return;  // once, after the whole answer (accept_message)
#endif
  auto& c = a.catchup; if (!c.active || !c.count) return;
  auto w = start_message(a, JOURNAL_REQUEST);
  w.bytes(c.entries[0].node.id, 32); w.u64(c.entries[0].node.position);
  for (unsigned i = 0; i < N; ++i) w.u64(c.next[i]);
  ++c.requests; emit(a, SLOT_JOURNAL, w, validator_destinations(a) & ~(uint64_t(1) << a.link.identity));
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_start(Actor<R,S,H,B,N,Bytes>& a) {
#if TC_CORE_B_CATCHUP
  coreb::cbc_start(a); return;  // core B: the journal path cannot read a B chain; its catch-up instead (core_b_catchup.cuh)
#endif
  auto& c = a.catchup; if (c.active) return;
  c.active = 1; ++c.activations; c.ignored = 0;
#if TC_CATCHUP_AHEAD
  c.pending_valid = 0;
#endif
  a.fetch_pending = 0; transport::erase(a.link, SLOT_FETCH); // the journal serves it now (fetch_history)
  if (a.learned_commit.count) catchup_target(a, a.learned_commit.statement);
  catchup_reset(a); catchup_request(a);
}
// A peer whose record was wrong (it failed a check), or that filled the
// executor: nothing more is read from it until this validator's next commit.
#if TC_CATCHUP_DEEP
// TC_CATCHUP_DEEP: once every peer is ignored no
// record is read and no commit comes, so nothing would clear `ignored` again:
// then every peer is read again (each record is still checked as before).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_ignore(Actor<R,S,H,B,N,Bytes>& a, uint32_t source) {
  if (source >= N) return;
  auto& c = a.catchup; c.ignored |= 1u << source; ++c.refused;
  const uint32_t peers = ((1u << N) - 1) & ~(1u << a.link.identity);
  if ((c.ignored & peers) == peers) { c.ignored = 0; TC_CU(a, CU_ALL_IGNORED); }
}
#else
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_ignore(Actor<R,S,H,B,N,Bytes>& a, uint32_t source) {
  if (source < N) { a.catchup.ignored |= 1u << source; ++a.catchup.refused; }
}
#endif
// The executor is full and nothing in it is certified: its largest
// contributor is ignored until the next commit, and the executor and every
// cursor start over (an honest peer sends it all again).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_evict(Actor<R,S,H,B,N,Bytes>& a) {
  auto& c = a.catchup; uint32_t counts[N] = {}, worst = N;
  for (unsigned i = 1; i < c.count && i < B; ++i) if (c.entries[i].source < N) ++counts[c.entries[i].source];
  for (unsigned i = 0; i < N; ++i) if (counts[i] && (worst == N || counts[i] > counts[worst])) worst = i;
  catchup_ignore(a, worst); ++c.evictions; catchup_reset(a);
}
// The committed node moved: the executor is rooted there, keeping what
// descends from it; peers ignored until now are read again.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void catchup_rebase(Actor<R,S,H,B,N,Bytes>& a) {
  auto& c = a.catchup; if (!c.active) return;
  c.stretch = 0; c.path_length = c.path_at = 0; c.ignored = 0;
  const uint8_t* committed = a.replica.stable.safety.committed;
  auto root = catchup_find(a, committed);
  if (root == B) {
    // Committed by another route past what the executor holds: start there,
    // reading on from where each peer was.
    uint64_t keep[N]; for (unsigned i = 0; i < N; ++i) keep[i] = c.next[i];
    catchup_reset(a); for (unsigned i = 0; i < N; ++i) c.next[i] = keep[i];
    return;
  }
  uint32_t kept = 0; uint64_t mask = uint64_t(1) << root;
  // Entries are in admission order, parents first: one pass marks descendants.
  for (unsigned i = 0; i < c.count && i < B; ++i) {
    if ((mask >> i) & 1) continue;
    auto p = catchup_find(a, c.entries[i].node.parent);
    if (p < B && ((mask >> p) & 1)) mask |= uint64_t(1) << i;
  }
  if (root) c.entries[0] = c.entries[root];
#if TC_CATCHUP_RING && TC_STREAM_RING
  c.entries[0].events = {}; c.entries[0].count = 0;  // the root: header only, no span held
#endif
  kept = 1;
  for (unsigned i = 1; i < c.count && i < B; ++i)
    if (i != root && ((mask >> i) & 1)) { if (kept != i) c.entries[kept] = c.entries[i]; ++kept; }
  c.count = kept;
}
// The Falcon floor: the highest view v such that the checkpoints this
// validator holds (newest a signer, each Falcon-verified) naming nodes of view
// v or higher weigh a quorum. History at or below it is checked against a
// Falcon certificate; above it, fast-key certificates (spec 4a.3).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint64_t falcon_floor(const Actor<R,S,H,B,N,Bytes>& a) {
  uint64_t best = 0;
  for (unsigned i = 0; i < N; ++i) {
    if (!a.book.valid[i]) continue;
    const auto v = a.book.held[i].node.view; uint64_t weight = 0;
    for (unsigned j = 0; j < N; ++j)
      if (a.book.valid[j] && a.book.held[j].node.view >= v) weight = weight > UINT64_MAX - a.committee.weights[j] ? UINT64_MAX : weight + a.committee.weights[j];
    if (weight >= a.committee.quorum && v > best) best = v;
  }
  return best;
}
// The stretch to executor entry t: its path from the root, root excluded.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool catchup_path(Actor<R,S,H,B,N,Bytes>& a, uint32_t t) {
  auto& c = a.catchup; uint32_t reversed[B], n = 0;
  while (t && t < B && n < B) { reversed[n++] = t; t = catchup_find(a, c.entries[t].node.parent); }
  if (t) return false;
  c.path_length = n; c.path_at = 0;
  for (unsigned i = 0; i < n; ++i) c.path[i] = reversed[n - 1 - i];
  return n > 0;
}
// A node record: admitted to the executor only if its id is the hash of its
// header, it is of this market, and it extends a node the executor holds by
// the rules of check_history (view above, position plus its events). An
// unknown parent (an older node, another branch's) is passed over. False: the
// record is wrong, and its sender is ignored.
#if TC_CATCHUP_DEEP
// TC_CATCHUP_DEEP: the position a node record
// must have is its parent's plus catchup_span (check_history's rule: with
// format B and maker slots the placement point takes one position too). m2's
// check (count alone) refused every honest node with slots on.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool catchup_node(Actor<R,S,H,B,N,Bytes>& a, uint32_t source, const Command<N,H>& cmd) {
  auto& c = a.catchup; const auto& n = cmd.node; uint8_t id[32];
  node_id(a.genesis.id, n, id);
  if (!equal(id, n.id, 32) || n.market != a.replica.stable.safety.market || !n.view || cmd.count > H) { TC_CU(a, CU_NODE_ID); return false; }
  if (catchup_find(a, n.id) < B) return true;
  auto p = catchup_find(a, n.parent);
  if (p == B) return true;
  const auto& parent = c.entries[p].node; const uint64_t span = catchup_span(cmd.count);
  if (n.view <= parent.view) { TC_CU(a, CU_NODE_VIEW); return false; }
  if (parent.position > UINT64_MAX - span || n.position != parent.position + span) {
#if TC_CATCHUP_DIAG
    if (!TC_CU_GET(a, CU_NODE_SPAN)) { TC_CU_SET(a, CU_SPAN_POSITION, n.position); TC_CU_SET(a, CU_SPAN_PARENT, parent.position); TC_CU_SET(a, CU_SPAN_COUNT, cmd.count); }
#endif
    TC_CU(a, CU_NODE_SPAN); return false;
  }
  if (c.count >= B) { TC_CU(a, CU_EVICT); catchup_evict(a); return true; }
  auto& e = c.entries[c.count++];
  e.node = n; e.count = cmd.count; e.source = source;
#if TC_STREAM_RING
  if (!events_store(e.events, cmd.events, cmd.count)) { --c.count; return true; } // the ring is full: passed over (refused)
#else
  for (unsigned i = 0; i < cmd.count; ++i) e.events[i] = cmd.events[i];
#endif
#if TC_MAKER_SLOTS
  if (!catchup_keep_section(e, cmd)) { --c.count; TC_CU(a, CU_SECTION); return false; }
#endif
  ++c.nodes; return true;
}
#else
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool catchup_node(Actor<R,S,H,B,N,Bytes>& a, uint32_t source, const Command<N,H>& cmd) {
  auto& c = a.catchup; const auto& n = cmd.node; uint8_t id[32];
  node_id(a.genesis.id, n, id);
  if (!equal(id, n.id, 32) || n.market != a.replica.stable.safety.market || !n.view || cmd.count > H) return false;
  if (catchup_find(a, n.id) < B) return true;
  auto p = catchup_find(a, n.parent);
  if (p == B) return true;
  const auto& parent = c.entries[p].node;
  if (n.view <= parent.view || parent.position > UINT64_MAX - cmd.count || n.position != parent.position + cmd.count) return false;
  if (c.count >= B) { catchup_evict(a); return true; }
  auto& e = c.entries[c.count++];
  e.node = n; e.count = cmd.count; e.source = source;
#if TC_STREAM_RING
  if (!events_store(e.events, cmd.events, cmd.count)) { --c.count; return true; } // the ring is full: passed over (refused)
#else
  for (unsigned i = 0; i < cmd.count; ++i) e.events[i] = cmd.events[i];
#endif
#if TC_MAKER_SLOTS
  if (!catchup_keep_section(e, cmd)) { --c.count; return false; }
#endif
  ++c.nodes; return true;
}
#endif
// A decision or a held certificate: a certified stretch, when the node it
// covers is in the executor. Fast-key only above the Falcon floor and never
// while halted. False: a certificate that fails its check.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool catchup_certificate(Actor<R,S,H,B,N,Bytes>& a, const Command<N,H>& cmd) {
  auto& c = a.catchup; auto& r = a.replica; const auto market = r.stable.safety.market; auto& crypto = a.scratch.crypto;
  if (cmd.kind == DECISION) {
    ++c.decisions;
    const auto& p = cmd.proof; const auto& q = cmd.decision;
    if (p.statement.phase != PREPARE || q.statement.phase != COMMIT || p.statement.view != q.statement.view ||
        p.statement.market != market || q.statement.market != market || !equal(p.statement.node, q.statement.node, 32)) return false;
    auto t = catchup_find(a, q.statement.node);
    if (t < B && t && !r.stable.halted) {
      if (!verify_certificate(a.committee, p, crypto) || !verify_certificate(a.committee, q, crypto)) return false;
      catchup_target(a, q.statement);
      if (q.statement.view > falcon_floor(a)) {
        if (!catchup_path(a, t)) return true;
        c.proof.prepare = p; c.proof.commit = q; c.stretch = 1; return true;
      }
      ++c.below_floor;
    }
  }
  // The certificate a DECISION or HELD record carries (restart.reports[0]).
  if (!cmd.restart.count) return true;
  const auto& held = cmd.restart.reports[0].certificate;
  ++c.covers; Node m;
  if (!verify_checkpoint_certificate(a.committee, market, held, m, crypto)) return false;
  auto t = catchup_find(a, m.id);
  if (t == B || !t || !catchup_path(a, t)) return true;
  zero_fill(c.staged); c.staged.kind = CATCH_UP_COMMIT; c.staged.restart.count = 1;
  c.staged.restart.reports[0].certificate = held; c.stretch = 2;
  return true;
}
#if TC_CATCHUP_AHEAD
#if !TC_CATCHUP_DEEP
#error "TC_CATCHUP_AHEAD is written on TC_CATCHUP_DEEP's catchup_record"
#endif
// A DECISION record met while a stretch is staged (section 34): checked as catchup_certificate checks it and, when it
// would start a fast-key stretch, kept (the newest) to start one when this stretch ends. 1: taken (kept, or nothing to
// do: its node unknown here); 0: a bad certificate; 2: it is not one this can keep (below the Falcon floor, or a
// halted validator): left for later, as before.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint32_t catchup_ahead_decision(Actor<R,S,H,B,N,Bytes>& a, const Command<N,H>& cmd) {
  auto& c = a.catchup; auto& r = a.replica; const auto market = r.stable.safety.market; auto& crypto = a.scratch.crypto;
  ++c.decisions;
  const auto& p = cmd.proof; const auto& q = cmd.decision;
  if (p.statement.phase != PREPARE || q.statement.phase != COMMIT || p.statement.view != q.statement.view ||
      p.statement.market != market || q.statement.market != market || !equal(p.statement.node, q.statement.node, 32)) return 0;
  const auto t = catchup_find(a, q.statement.node);
  if (t == B || !t) return cmd.restart.count ? 2 : 1;   // as catchup_certificate: its held certificate, if any, later
  if (r.stable.halted) return 2;
  if (!verify_certificate(a.committee, p, crypto) || !verify_certificate(a.committee, q, crypto)) return 0;
  catchup_target(a, q.statement);
  if (q.statement.view <= falcon_floor(a)) return 2;
  if (!c.pending_valid || q.statement.view > c.pending.commit.statement.view) { c.pending.prepare = p; c.pending.commit = q; c.pending_valid = 1; }
  return 1;
}
#endif
// A record from peer `source`'s journal, sequence `sequence`, as served.
#if TC_CATCHUP_DEEP
// TC_CATCHUP_DEEP: as below, every refusal counted by its check (TC_CATCHUP_DIAG).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool catchup_record(Actor<R,S,H,B,N,Bytes>& a, uint32_t source, uint64_t sequence,
                                                   uint32_t kind, const uint8_t* payload, uint32_t length) {
  auto& c = a.catchup;
  if (!c.active || source >= N || source == a.link.identity) { TC_CU(a, CU_NOT_ACTIVE); return false; }
  if ((c.ignored >> source) & 1) { TC_CU(a, CU_FROM_IGNORED); return false; }
  if (sequence < c.next[source]) { ++c.stale; return true; }
#if TC_CATCHUP_AHEAD
  // While a stretch is staged, nodes are still taken into the executor (never past its room: no eviction under a
  // stretch) and a fast-key decision is kept for the next stretch (catchup_ahead_decision); anything else waits.
  const bool busy = c.stretch != 0;
  if (busy && !(node_record(kind) || kind == FRAG_HEAD_KIND || kind == FRAG_PART_KIND || kind == DECISION)) { ++c.ahead_busy; TC_CU(a, CU_BUSY); return false; }
  if (busy && kind != DECISION && kind != FRAG_PART_KIND && c.count >= B) { ++c.ahead_busy; TC_CU(a, CU_BUSY); return false; }
#else
  if (c.stretch) { TC_CU(a, CU_BUSY); return false; } // busy staging: the request is retransmitted, the peer answers again
#endif
#if TC_PROPOSAL_FRAGMENTS
  if (kind == FRAG_HEAD_KIND || kind == FRAG_PART_KIND) {
    const auto fed = length >= 4 && auth::read32(payload) == kind ? feed(a.catchup_asm[source], payload, length, a.scratch.frag) : uint32_t(FEED_REFUSED);
#if TC_CATCHUP_DIAG
    if (fed == FEED_REFUSED || fed == FEED_NONE) {
      TC_CU(a, kind == FRAG_HEAD_KIND ? CU_FEED_REFUSED_HEAD : CU_FEED_REFUSED_PART);
      TC_CU_SET(a, CU_FEED_UNKNOWN, a.catchup_asm[source].unknown);
      TC_CU_SET(a, CU_RING_REFUSED, a.ring.refused);
      // Which held set holds the oldest span (the ring's floor), and its index there.
      uint64_t oldest = a.ring.head; uint32_t which = 99, at = 0;
      for (uint32_t k = 0; k < a.ring.set_count; ++k) {
        const auto& set = a.ring.sets[k];
        const uint32_t n = set.n_live ? (*set.n_live < set.n_max ? *set.n_live : set.n_max) : set.n_max;
        for (uint32_t i = 0; i < n; ++i) {
          const auto& span = *reinterpret_cast<const EventSpan*>(set.base + size_t(i) * set.stride);
          if (span.ring == &a.ring && span.count && span.live() && span.start < oldest) { oldest = span.start; which = k; at = i; }
        }
      }
      TC_CU_SET(a, CU_FLOOR_SET, which * 1000 + at); TC_CU_SET(a, CU_FLOOR_AGE, a.ring.head - oldest);
      TC_CU_SET(a, CU_RING_SIZE, a.ring.size);
    }
#endif
    if (fed == FEED_REFUSED || fed == FEED_NONE) { ++a.frag_refused; TC_CU(a, CU_DECODE); catchup_ignore(a, source); return false; }
    if (fed == FEED_HELD) { c.next[source] = sequence + 1; ++c.records; catchup_request(a); return true; }
    copy_command(c.parsed, a.catchup_asm[source].cmd); ++a.frag_complete; kind = c.parsed.kind;
    if (!node_record(kind)) { TC_CU(a, CU_DECODE); catchup_ignore(a, source); return false; }
  } else {
    wire::Reader reader{payload, length, 0, true}; decode_command(reader, c.parsed);
    if (!reader.end() || c.parsed.kind != kind || !served_record(kind)) { TC_CU(a, CU_DECODE); catchup_ignore(a, source); return false; }
  }
#else
  wire::Reader reader{payload, length, 0, true}; decode_command(reader, c.parsed);
  if (!reader.end() || c.parsed.kind != kind || !served_record(kind)) { TC_CU(a, CU_DECODE); catchup_ignore(a, source); return false; }
#endif
#if TC_CATCHUP_AHEAD
  if (busy) {
    const bool node_now = node_record(kind);
    if (node_now && c.count >= B) { ++c.ahead_busy; TC_CU(a, CU_BUSY); return false; }  // a whole node, no room: later
    if (!node_now) {
      const uint32_t r = catchup_ahead_decision(a, c.parsed);
      if (r == 2) { ++c.ahead_busy; TC_CU(a, CU_BUSY); return false; }               // needs its held certificate: later
      if (r == 0) { TC_CU(a, CU_DECISION_BAD); catchup_ignore(a, source); return false; }
      c.next[source] = sequence + 1; ++c.records; ++c.ahead_decisions; catchup_request(a); return true;
    }
    ++c.ahead_nodes;
  }
#endif
  c.next[source] = sequence + 1; ++c.records;
  const bool node = node_record(kind);
  const bool ok = node ? catchup_node(a, source, c.parsed) : catchup_certificate(a, c.parsed);
  if (!ok) {
    if (!node) TC_CU(a, kind == DECISION ? CU_DECISION_BAD : CU_HELD_BAD);
    catchup_ignore(a, source); return false;
  }
  catchup_request(a);
  return true;
}
#else
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool catchup_record(Actor<R,S,H,B,N,Bytes>& a, uint32_t source, uint64_t sequence,
                                                   uint32_t kind, const uint8_t* payload, uint32_t length) {
  auto& c = a.catchup;
  if (!c.active || source >= N || source == a.link.identity || ((c.ignored >> source) & 1)) return false;
  if (sequence < c.next[source]) { ++c.stale; return true; }
  if (c.stretch) return false; // busy staging: the peer sends it again
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a node's header and fragment records go into this peer's assembly;
  // the node is taken when its last fragment arrives (a journal that ends
  // inside a node's fragments leaves it incomplete: never half applied).
  if (kind == FRAG_HEAD_KIND || kind == FRAG_PART_KIND) {
    const auto fed = length >= 4 && auth::read32(payload) == kind ? feed(a.catchup_asm[source], payload, length, a.scratch.frag) : uint32_t(FEED_REFUSED);
    if (fed == FEED_REFUSED || fed == FEED_NONE) { ++a.frag_refused; catchup_ignore(a, source); return false; }
    if (fed == FEED_HELD) { c.next[source] = sequence + 1; ++c.records; catchup_request(a); return true; }
    copy_command(c.parsed, a.catchup_asm[source].cmd); ++a.frag_complete; kind = c.parsed.kind;
    if (!node_record(kind)) { catchup_ignore(a, source); return false; }
  } else {
    wire::Reader reader{payload, length, 0, true}; decode_command(reader, c.parsed);
    if (!reader.end() || c.parsed.kind != kind || !served_record(kind)) { catchup_ignore(a, source); return false; }
  }
#else
  wire::Reader reader{payload, length, 0, true}; decode_command(reader, c.parsed);
  if (!reader.end() || c.parsed.kind != kind || !served_record(kind)) { catchup_ignore(a, source); return false; }
#endif
  c.next[source] = sequence + 1; ++c.records;
  const bool ok = node_record(kind) ? catchup_node(a, source, c.parsed) : catchup_certificate(a, c.parsed);
  if (!ok) { catchup_ignore(a, source); return false; }
  catchup_request(a);
  return true;
}
#endif
// Whether executor entry `from` is entry `to` or descends from it there.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool catchup_descends(const Actor<R,S,H,B,N,Bytes>& a, uint32_t from, uint32_t to) {
  for (unsigned step = 0; step < B && from < B; ++step) {
    if (from == to) return true;
    if (!from) return false;
    from = catchup_find(a, a.catchup.entries[from].node.parent);
  }
  return false;
}
// Falcon-covered history past the last certificate a peer's journal carried.
// A journal carries a certificate only in a DECISION record, so the stretch
// between the newest one journaled and the newest decision has none there
// until a later decision is journaled, which an idle market never makes. The
// checkpoints this validator holds itself (its book: the newest of each
// signer, each Falcon-verified when it arrived, of its regime) are such a
// certificate when they name, with quorum weight, a node of the executor or
// nodes descending from it there: the highest such node is committed by them
// (CATCH_UP_COMMIT; the replica verifies the certificate again). These are the
// same checkpoints that set the Falcon floor, so history at or below the floor
// is still committed only on Falcon certificates. Built once per node.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool catchup_own(Actor<R,S,H,B,N,Bytes>& a) {
  auto& c = a.catchup; const auto& book = a.book; const auto& w = a.committee.weights;
  uint32_t at[N]; uint32_t best = B;
  for (unsigned i = 0; i < N; ++i) at[i] = book.valid[i] ? catchup_find(a, book.held[i].node.id) : B;
  for (unsigned i = 0; i < N; ++i) {
    const uint32_t t = at[i];
    if (!t || t >= B || (best < B && c.entries[t].node.view <= c.entries[best].node.view)) continue;
    uint64_t weight = 0;
    for (unsigned k = 0; k < N; ++k)
      if (at[k] < B && catchup_descends(a, at[k], t)) weight = weight > UINT64_MAX - w[k] ? UINT64_MAX : weight + w[k];
    if (weight >= a.committee.quorum) best = t;
  }
  if (best == B || equal(c.own_tried, c.entries[best].node.id, 32) || !catchup_path(a, best)) return false;
  copy32(c.own_tried, c.entries[best].node.id);
  zero_fill(c.staged); c.staged.kind = CATCH_UP_COMMIT; c.staged.restart.count = 1;
  auto& q = c.staged.restart.reports[0].certificate; q.count = q.header_count = 0;
  for (unsigned i = 0; i < N; ++i)
    if (at[i] < B && catchup_descends(a, at[i], best)) q.checkpoints[q.count++] = book.held[i];
  // The headers linking each named node down to the covered one.
  for (unsigned e = 1; e < c.count && e < B; ++e)
    if (e != best && catchup_descends(a, e, best) && q.header_count < RESTART_HEADERS) q.headers[q.header_count++] = c.entries[e].node;
  c.stretch = 2; return true;
}
// One record of the stretch a turn: its nodes (CATCH_UP_NODE), then its
// commit. True when a record was staged or waits (the turn ends here).
// Leaving: once nothing is being staged and the committed view reaches the
// highest decision view verified, catch-up ends ("caught up", by state).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Admission>
static __device__ __noinline__ bool catchup_drive(Actor<R,S,H,B,N,Bytes>& a, Admission admission) {
  auto& c = a.catchup; auto& r = a.replica;
  if (!c.active) return false;
  if (!c.stretch) {
    auto at = find(r.history, r.stable.safety.committed);
    if (a.learned_commit.count) catchup_target(a, a.learned_commit.statement);
    // Caught up: the committed node is the newest decided node this validator
    // knows of, or that node is in hand and extends the committed node by one
    // step, which the ordinary path (a fetch the peers' kept proposals serve,
    // and its decision) takes from here. Without the second case a validator
    // one decision behind would chase the tip through journals for ever: the
    // peers journal a decision only after making it.
    const auto t = catchup_find(a, c.target_id);
    if (at < B && (r.history.entries[at].node.view >= c.target_view ||
                   (t < B && equal(c.entries[t].node.parent, r.stable.safety.committed, 32)))) {
      c.active = 0; ++c.exits; transport::erase(a.link, SLOT_JOURNAL);
#if TC_CATCHUP_RING
      // The executor's entries are let go of: held by the stream ring through
      // `count`, they kept its floor after the catch-up had ended (part 3).
      c.count = 0;
#endif
      // A fetch needed from here names the committed node as it is now.
      a.fetch_pending = 0; transport::erase(a.link, SLOT_FETCH);
      return false;
    }
#if TC_CATCHUP_AHEAD
    // A decision kept while the last stretch was staged: its stretch now, if its node is still ahead of the root.
    if (c.pending_valid) {
      c.pending_valid = 0;
      const auto t = catchup_find(a, c.pending.commit.statement.node);
      if (t < B && t && c.pending.commit.statement.view > falcon_floor(a) && catchup_path(a, t)) {
        c.proof = c.pending; c.stretch = 1;
      }
    }
    if (!c.stretch && !catchup_own(a)) return false;
#else
    if (!catchup_own(a)) return false;
#endif
  }
  auto& command = a.scratch.command;
  while (c.path_at < c.path_length) {
    const auto& e = c.entries[c.path[c.path_at]];
    zero_fill(command); command.kind = CATCH_UP_NODE; command.node = e.node; command.count = e.count;
#if TC_STREAM_RING
    events_share(command.events, e.events); // shared: written once
#else
    for (unsigned i = 0; i < e.count; ++i) command.events[i] = e.events[i];
#endif
#if TC_MAKER_SLOTS
    catchup_give_section(command, e);
#endif
#if TC_MAKER_SLOTS
    // Read before stage: `command` is the replica scratch's, which staging reuses.
    const bool section_entries = command.section_len >= 2 && (command.section[0] || command.section[1]);
#endif
    auto result = stage(r, a.genesis, a.committee, command, LOCAL, a.scratch, admission);
#if TC_CATCHUP_DIAG
    if (result == STAGED) TC_CU(a, CU_NODE_STAGED);
    if (result == REJECTED) TC_CU(a, CU_REEXEC);
    if (result == MEMORY_UNAVAILABLE) TC_CU(a, CU_NODE_NO_ROOM);
#endif
#if TC_MAKER_SLOTS
    if (result == STAGED && section_entries) ++a.catchup_sections_nonempty;
#endif
    if (result == STAGED) { ++c.staged_nodes; return true; }
    if (result == WAITING_FOR_GPU || result == WAITING_FOR_IO) return true;
#if TC_SETTLEMENT
    // Its import row is not in this validator's ring yet: the same node is
    // staged again next turn (held, not refused; the host posts the row).
    if (result == WAITING_FOR_IMPORT) { ++a.catchup_import_waits; return true; }
#endif
    if (result == NO_CHANGE) { ++c.path_at; continue; }
    if (result == REJECTED) { catchup_ignore(a, e.source); catchup_reset(a); return false; } // its events did not re-execute
    if (result == STORAGE_EXHAUSTED) {
      // Diagnostic, as actor_stage records it (this path stages directly); origin 9: catch-up.
      if (!a.memory_kind) { a.memory_kind = CATCH_UP_NODE; a.memory_result = result; a.memory_origin = 9; a.memory_history = r.history.count; }
      a.error = ACTOR_MEMORY;
    }
    c.stretch = 0; return false; // no room in the tree now: found again after the next commit
  }
  if (c.stretch == 1) { zero_fill(command); command.kind = DECISION; command.proof = c.proof.prepare; command.decision = c.proof.commit; }
  const auto& commit = c.stretch == 1 ? command : c.staged;
  auto result = stage(r, a.genesis, a.committee, commit, LOCAL, a.scratch, admission);
#if TC_CATCHUP_DIAG
  if (result == STAGED) TC_CU(a, CU_COMMIT_STAGED);
  else if (result != WAITING_FOR_GPU && result != WAITING_FOR_IO) TC_CU(a, CU_COMMIT_REFUSED);
#endif
  if (result == STAGED) {
    if (c.stretch == 1) { ++c.fast_commits; c.fast_nodes += c.path_length; } else { ++c.falcon_commits; c.falcon_nodes += c.path_length; }
    c.stretch = 0; return true;
  }
  if (result == WAITING_FOR_GPU || result == WAITING_FOR_IO) return true;
  c.stretch = 0; return false;
}
