// Serving journals, pins, the commit cursor, checkpoints and conflicts, fallback and settled
// records, evidence, acknowledgements and journal replay (serve_journal .. restore_evidence).
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// Serving: a peer's journal request answered from this validator's own
// journal store with the next record it may serve, on that peer's response
// slot. Nothing is decided here about the requester.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool serve_journal(Actor<R,S,H,B,N,Bytes>& a, uint32_t source, wire::Reader& reader) {
  uint8_t base[32]; reader.bytes(base, 32); const uint64_t position = reader.u64(); uint64_t cursor = 0;
  for (unsigned i = 0; i < N; ++i) { auto v = reader.u64(); if (i == a.link.identity) cursor = v; }
#if TC_CLIENT_CATCHUP
  if (!reader.end() || source > N) return false;  // the client (source N) is served too (client.cuh catch-up)
#else
  if (!reader.end() || source >= N) return false;
#endif
  auto& st = a.store; if (!st.bytes) return true;
#if TC_CATCHUP_DIAG
  TC_CU(a, CU_SERVE_REQUESTS);
#endif
  uint64_t from = cursor ? cursor : store_locate(st, position);
#if TC_CATCHUP_DIAG
  if (!from) TC_CU(a, CU_SERVE_UNLOCATED);
#endif
  const uint8_t* record = nullptr;
#if TC_CATCHUP_BULK
  if (source < N) {
    // A validator: every record from `from` that fits, whole, in one message (base, count, then each record as seq,
    // kind, length, bytes), up to TC_CATCHUP_BULK_MAX. The client keeps the one-record form (client.cuh).
    auto w = start_message(a, JOURNAL_RECORD);
    w.bytes(base, 32); const uint32_t count_at = w.used; w.u32(0);
    uint32_t count = 0;
    for (auto seq = from ? store_next(st, from, record) : 0; seq && count < TC_CATCHUP_BULK_MAX; seq = store_next(st, seq + 1, record)) {
      const uint32_t kind = auth::read32(record + 80), length = auth::read32(record + 84);
      if (uint64_t(length) + 56 + 32 + 16 > Bytes) continue;           // never one message (as below)
#ifdef TC_CATCHUP_WITHHOLD
      if (a.link.identity == TC_CATCHUP_WITHHOLD && node_record(kind)) { TC_CU(a, CU_SERVE_WITHHELD); continue; }
#endif
#ifdef TC_BREAK_CATCHUP_SERVE_NO_CERTS
      if (!node_record(kind)) continue;
#endif
      if (uint64_t(w.used) + 16 + length > Bytes) break;               // the next one does not fit: the next answer
      w.u64(seq); w.u32(kind); w.u32(length); w.bytes(record + journal::HEADER_BYTES, length);
      ++count; ++st.served;
    }
    if (!count) return true;
    auth::write32(w.data + count_at, count);
    atomicAdd(&tc_catchup_bulk_counts[0], 1ull); atomicAdd(&tc_catchup_bulk_counts[1], (unsigned long long)count);
    return emit(a, ACTOR_SLOTS+H+source, w, uint64_t(1)<<source);
  }
#endif
  for (auto seq = from ? store_next(st, from, record) : 0; seq; seq = store_next(st, seq + 1, record)) {
    const uint32_t kind = auth::read32(record + 80), length = auth::read32(record + 84);
#if TC_CATCHUP_DIAG
    if (uint64_t(length) + 56 + 32 + 16 > Bytes) {
      TC_CU(a, CU_SERVE_OVERSIZE);
      if (length > TC_CU_GET(a, CU_SERVE_OVERSIZE_MAX)) { TC_CU_SET(a, CU_SERVE_OVERSIZE_MAX, length); TC_CU_SET(a, CU_SERVE_OVERSIZE_KIND, kind); }
    }
#endif
    if (uint64_t(length) + 56 + 32 + 16 > Bytes) continue; // cannot be one message here (never at these sizes)
#ifdef TC_CATCHUP_WITHHOLD
    // TEST ONLY (-DTC_CATCHUP_WITHHOLD=v; no other build has this code):
    // validator v withholds every node record: it serves certificates only.
    if (a.link.identity == TC_CATCHUP_WITHHOLD && node_record(kind)) { TC_CU(a, CU_SERVE_WITHHELD); continue; }
#endif
#ifdef TC_BREAK_CATCHUP_SERVE_NO_CERTS
    // Broken build: no validator serves a certificate (DECISION, HELD records):
    // nothing a requester holds is certified, so it must commit nothing from them.
    if (!node_record(kind)) continue;
#endif
    auto w = start_message(a, JOURNAL_RECORD);
    w.bytes(base, 32); w.u64(seq); w.u32(kind); w.u32(length); w.bytes(record + journal::HEADER_BYTES, length);
#ifdef TC_CATCHUP_LIAR
    // TEST ONLY (a runtime test build with -DTC_CATCHUP_LIAR=v; no other build
    // has this code): validator v lies in every record it serves. Its own
    // store is not touched. A node record gets another state commitment, its
    // id recomputed to match (a well-formed header on a real parent: only the
    // lack of a certificate or re-execution can refuse it); any other record
    // (a decision's or a held certificate) gets one byte flipped inside its
    // certificate (a DECISION: byte 8 of its first signature).
    if (a.link.identity == TC_CATCHUP_LIAR && w.ok) {
      uint8_t* p = w.data + (w.used - length);
      // A node's wire bytes: 148, the slot hash and the time when on (codec.cuh).
#if TC_MAKER_SLOTS && TC_NODE_TIME
      constexpr uint32_t NODE_WIRE = 188;
#elif TC_MAKER_SLOTS
      constexpr uint32_t NODE_WIRE = 180;
#elif TC_NODE_TIME
      constexpr uint32_t NODE_WIRE = 156;
#else
      constexpr uint32_t NODE_WIRE = 148;
#endif
      if (node_record(kind) && length >= NODE_WIRE + 4) {
        wire::Reader nr{p + 4, NODE_WIRE, 0, true}; Node n; wire::decode(nr, n);
        n.state[0] ^= 1; node_id(a.genesis.id, n, n.id);  // the id every validator checks (catchup_node)
        wire::Writer nw{p + 4, NODE_WIRE, 0, true}; wire::encode(nw, n);
      } else if (length > 112) p[kind == DECISION ? 104 : length / 2] ^= 1;
    }
#endif
    ++st.served;
#if TC_CATCHUP_DIAG
    TC_CU(a, CU_SERVED);
#endif
    return emit(a, ACTOR_SLOTS+H+source, w, uint64_t(1)<<source);
  }
#if TC_CATCHUP_DIAG
  TC_CU(a, CU_SERVE_NONE);
#endif
  return true;
}
// Whether this validator can serve the next step of a walk from `base`: it
// holds base, or a node whose parent is base.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool serves_after(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t base[32]) {
  if (find(a.replica.history, base) < B) return true;
  for (unsigned i = 0; i < a.evidence_count; ++i) if (equal(a.evidence[i].node.parent, base, 32)) return true;
  for (unsigned i = 0; i < a.settled_count; ++i) if (equal(a.settled[i].node.parent, base, 32)) return true;
  return false;
}
// Pm moved: account its lag behind Cm (diagnostic; when the committed node
// it names joined the chain, to now).
// The pinned state follows Pm (pinned state: Actor::pin). Pm's node is copied
// when the tree still holds it; otherwise it is reached from the pinned node
// by executing again, in order, the events of the committed proposals between
// them, which the ring of settled proposals keeps (the B newest; each checked
// against its header's history digest). When the ring no longer links the pin
// to Pm the pin stays where it is (still at or below Pm: the rule holds, the
// fallback then fetches more history, re-executed: certified_fetch), counted
// in pin_stale. Called when Pm moves and before the tree is pruned; nothing
// consensus reads changes (the pin is read only by a halted validator).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void pin_note(Actor<R,S,H,B,N,Bytes>& a) {
#if TC_CORE_B
  // Core B: no pinned state (history entries hold none, and a node's events are not re-run to its order root here):
  // the fallback's Pm state is not kept on this path.
  return;
#endif
  const auto& t = a.replica.history; const auto& pm = a.ack.node;
  if (!a.ack.node_valid || a.replica.stable.halted || regime_open(a.replica.stable)) return;
  if (a.pin_valid && (equal(a.pin.node.id, pm.id, 32) || a.pin.node.position > pm.position)) return;
  auto at = find(t, pm.id);
  if (at < B) { a.pin = t.entries[at]; a.pin_valid = 1; ++a.pin_moves; return; }
  if (!a.pin_valid) return;
  // Only nodes of the committed chain (its headers), never a voided branch's
  // that a ring still holds after a fallback.
  auto on_chain = [&](const Node& n) { return chain_find(a.chain, n.id) < B; };
  for (unsigned step = 0; step < B && !equal(a.pin.node.id, pm.id, 32); ++step) {
    const Node* node = nullptr; const auth::Request* events = nullptr; uint32_t count = 0;
#if TC_MAKER_SLOTS
    const uint8_t* section = nullptr; uint32_t section_len = 0;
    for (unsigned i = 0; i < a.settled_count && !node; ++i)
      if (equal(a.settled[i].node.parent, a.pin.node.id, 32) && a.settled[i].node.position <= pm.position && on_chain(a.settled[i].node)) {
        node = &a.settled[i].node; events = a.settled[i].events; count = a.settled[i].count;
        section = a.settled[i].section; section_len = a.settled[i].section_len;
      }
    for (unsigned i = 0; i < a.led_count && !node; ++i)
      if (equal(a.led[i].node.parent, a.pin.node.id, 32) && a.led[i].node.position <= pm.position && on_chain(a.led[i].node)) {
        node = &a.led[i].node; events = a.led[i].events; count = a.led[i].count;
        section = a.led[i].section; section_len = a.led[i].section_len;
      }
    if (!node || count > H) { ++a.pin_stale; return; }
    // The node's section first, then its events; its state root checked too
    // (replay_node, history.cuh): events it executed once, never refused again.
    { auth::Result result; uint8_t root[32];
      if (!replay_node(a.pin.execution, a.genesis, *node, events, count, section, section_len, a.scratch.auth, result, root)) {
        a.pin_valid = 0; a.error = ACTOR_STATE; return; } }
#else
    for (unsigned i = 0; i < a.settled_count && !node; ++i)
      if (equal(a.settled[i].node.parent, a.pin.node.id, 32) && a.settled[i].node.position <= pm.position && on_chain(a.settled[i].node)) {
        node = &a.settled[i].node; events = a.settled[i].events; count = a.settled[i].count;
      }
    for (unsigned i = 0; i < a.led_count && !node; ++i)
      if (equal(a.led[i].node.parent, a.pin.node.id, 32) && a.led[i].node.position <= pm.position && on_chain(a.led[i].node)) {
        node = &a.led[i].node; events = a.led[i].events; count = a.led[i].count;
      }
#if TC_STREAM_RING
    if (node && count && !events) node = nullptr; // its events passed by the stream ring: as one not kept
#endif
    if (!node || count > H) { ++a.pin_stale; return; }
#if TC_FORMAT_B
    auth::Result result; const uint64_t from = a.pin.node.position;
    for (unsigned k = 0; k < count; ++k)
      if (auth::apply(a.pin.execution, a.genesis, events[k].bytes, events[k].length, result, a.scratch.auth) != auth::APPLIED) {
        a.pin_valid = 0; a.error = ACTOR_STATE; return;   // events it executed once: never refused again
      }
    // Format B: the node's event root from the leaves just produced.
    { uint8_t root[32];
      if (!auth::node_events(a.pin.execution, a.genesis, from, root) || !equal(root, node->history, 32)) {
        a.pin_valid = 0; a.error = ACTOR_STATE; return; } }
    auth::set_version(a.pin.execution, node->id, 0);
#else
    auth::Result result;
    for (unsigned k = 0; k < count; ++k)
      if (auth::apply(a.pin.execution, a.genesis, events[k].bytes, events[k].length, result, a.scratch.auth) != auth::APPLIED) {
        a.pin_valid = 0; a.error = ACTOR_STATE; return;   // events it executed once: never refused again
      }
    if (!equal(a.pin.execution.history, node->history, 32)) { a.pin_valid = 0; a.error = ACTOR_STATE; return; }
#endif
#endif
    a.pin.node = *node; a.pin.event_count = count; a.pin.first = 0;
#if TC_STREAM_RING
    if (!events_store(a.pin.events, events, count)) { a.pin_valid = 0; ++a.pin_stale; return; }
#else
    for (unsigned k = 0; k < count; ++k) a.pin.events[k] = events[k];
#endif
    ++a.pin_reexecuted;
  }
  if (equal(a.pin.node.id, pm.id, 32)) ++a.pin_moves; else ++a.pin_stale;
}
// Halted: the pinned node goes back into the tree, first (parents before
// children), so the FALLBACK finds Pm and the fetch of F walks down to it
// (CERTIFIED_HISTORY re-executes each node from its parent's state).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void pin_restore(Actor<R,S,H,B,N,Bytes>& a) {
  auto& t = a.replica.history;
  if (!a.pin_valid || find(t, a.pin.node.id) < B || t.count >= B) return;
  for (unsigned i = t.count; i > 0; --i) t.entries[i] = t.entries[i-1];
  t.entries[0] = a.pin; ++t.count;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void actor_cursor(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica;
  // Pm can move without the cover (a checkpoint naming a newer `held` on a
  // node already covered): the pin follows Pm either way.
  const bool acknowledged = ack_cursor(a.committee, a.ack, a.chain, r.history, r.stable.safety.committed);
  if (!book_cursor(a.committee, a.book, a.chain, r.history, r.stable.safety.committed)) { if (acknowledged) pin_note(a); return; }
  ack_cursor(a.committee, a.ack, a.chain, r.history, r.stable.safety.committed);
  auto at = chain_find(a.chain, a.book.covered.id);
  if (at < B && a.chain.at_ns[at]) {
    auto lag = device_ns() - a.chain.at_ns[at];
    a.signer.lag_sum_ns += lag; ++a.signer.lag_count;
    if (lag > a.signer.lag_max_ns) a.signer.lag_max_ns = lag;
  }
  pin_note(a);
}
// The committed node moved: its headers join the chain (before the history
// tree lets go of them) and Pm is looked at again.
#if TC_S5C_COVERAGE
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN const Command<N,H>* stored_proposal(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]);
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void actor_committed(Actor<R,S,H,B,N,Bytes>& a) {
#if TC_S5C_COVERAGE
  {
    // Test accounting: the proposer of every newly committed node, by position
    // (from the stored proposal's signature; walked back to what is known).
    const auto& h = a.replica.history; auto at = find(h, a.replica.stable.safety.committed);
    for (uint32_t steps = 0; at < B && steps < B; ++steps) {
      const auto& node = h.entries[at].node; const auto parent = find(h, node.parent);
      if (parent >= B) break;
      const uint64_t lo = h.entries[parent].node.position;
      if (node.position < COV_POSITIONS && tc_cov_lead[node.position]) break; // known from here back
      const auto* c = stored_proposal(a, node.id);
      const uint8_t who = c ? uint8_t(c->proposal.signature.signer + 1) : uint8_t(0);
      for (uint64_t p = lo + 1; p <= node.position && p < COV_POSITIONS; ++p) if (who) tc_cov_lead[p] = who;
      if (!who) break;
      at = parent;
    }
  }
#endif
  chain_record(a.chain, a.replica.history, a.replica.stable.safety.committed);
  actor_cursor(a);
}
// The fallback build's part of a checkpoint request and hand-over, kept out of
// the hand-off model's text (fallback.cuh): the regime, base and `held` the
// checkpoint binds, and the idle rule with B1 (sign again on the same node when
// the highest certificate held changed); the own checkpoint's `held` noted.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool checkpoint_request_fields(Actor<R,S,H,B,N,Bytes>& a, const Node& node) {
  auto& w = a.signer; const auto& st = a.replica.stable; uint8_t held[32];
  // Only a certificate journaled by a HELD record is named (review finding 1).
  for (auto& b : held) b = 0;
  if (auto* n = held_journaled(a.replica)) copy32(held, n->id);
  if (!checkpoint_due(a.own_valid, a.own, node, st.regime, held)) return false;
  w.regime = st.regime; w.regime_pad = 0; copy32(w.base, regime_base(st)); copy32(w.held, held);
  return true;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void ack_note_own(Actor<R,S,H,B,N,Bytes>& a) {
  ack_note(a.ack, a.own, a.chain, a.replica.history, a.replica.stable.safety.committed);
}
// handoff-model: begin (tests/handoff_model.py compiles this text)
// The hand-over of a signed checkpoint: the newest own checkpoint, broadcast
// to every validator and the client on `link`, and retransmitted from its slot
// until a newer one replaces it. The authority's side only. `link` is the
// actor's own (a host running both sides in turn, the network fixture) or a
// link for checkpoints alone, beside the consensus traffic (the runtime), so
// that when a checkpoint goes out cannot change what consensus messages do.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Link>
TC_FN void hand_over(Actor<R,S,H,B,N,Bytes>& a, Link& link, uint32_t slot) {
  auto& w = a.signer;
  a.own = w.result; a.own_valid = 1; ++w.signed_count; w.sign_ns += w.last_ns;
  book_hold(a.book, a.own); ack_note_own(a); actor_cursor(a);
  auto m = start_message(a, CHECKPOINT_MESSAGE); wire::encode(m, a.own);
  if (!m.ok || !transport::queue(link, slot, m.data, m.used, (uint64_t(1)<<(N+1))-1)) a.error = ACTOR_ENCODING;
}
// What the authority may ask the signer for: its newest durably committed
// node (checkpoint_target), unless that is the one last checkpointed (the
// idle rule). Nothing for a stopped validator.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool request_checkpoint(Actor<R,S,H,B,N,Bytes>& a) {
  auto& w = a.signer; Node node; uint8_t decision[32];
  if (a.replica.stable.stopped || !checkpoint_target(a.replica, a.committee, node, decision)) return false;
  if (!checkpoint_request_fields(a, node)) return false; // the idle rule with B1; regime, base, held
  w.node = node; copy32(w.decision, decision); signer_publish(w, SIGNER_REQUESTED);
  return true;
}
// handoff-model: end
// Both sides in one call, one after the other (spec A3): for a host that runs
// the signer in its own launch between the authority's (the network fixture).
// The runtime splits them: checkpoint_handoff in the validator's turn,
// signer_work in a launch that may overlap the step lease.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool checkpoint_work(Actor<R,S,H,B,N,Bytes>& a) {
  auto& w = a.signer;
  if (a.error || a.replica.recovering || a.replica.stable.stopped) return false; // a stopped validator signs nothing
  if (signer_state(w) == SIGNER_IDLE && !request_checkpoint(a)) return false;
  signer_work(w);
  if (signer_state(w) != SIGNER_SIGNED) return false;
  __threadfence();
  if (w.failed) { a.error = ACTOR_SIGNING; return false; }
  hand_over(a, a.link, SLOT_CHECKPOINT); atomicExch(&w.state, SIGNER_IDLE);
  return true;
}
// ---- Falcon equivocation proofs carried (14 November) ---------------------------
// A header this validator holds, by id, from any of its sources: its committed
// chain, its history tree (and genesis), the held certificate's headers and
// checkpoint nodes, the book's held and placed checkpoint nodes, the halt
// evidence, the catch-up executor. Null: none. Where it came from does not
// matter to a peer: every header of a path must hash to its id
// (conflict_linked), so only true headers make a proof.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN const Node* actor_header(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]) {
  const auto& r = a.replica;
  auto c = chain_find(a.chain, id); if (c < B) return &a.chain.headers[c];
  auto t = find(r.history, id); if (t < B) return &r.history.entries[t].node;
  if (equal(r.history.genesis.id, id, 32)) return &r.history.genesis;
  if (r.held_valid) {
    for (unsigned i = 0; i < r.held.header_count && i < RESTART_HEADERS; ++i) if (equal(r.held.headers[i].id, id, 32)) return &r.held.headers[i];
    for (unsigned i = 0; i < r.held.count && i < N; ++i) if (equal(r.held.checkpoints[i].node.id, id, 32)) return &r.held.checkpoints[i].node;
  }
  for (unsigned i = 0; i < N; ++i) {
    if (a.book.valid[i] && equal(a.book.held[i].node.id, id, 32)) return &a.book.held[i].node;
    if (a.book.placed_valid[i] && equal(a.book.placed[i].node.id, id, 32)) return &a.book.placed[i].node;
    if (a.halt_latched[i] && equal(a.halt_evidence[i].node.id, id, 32)) return &a.halt_evidence[i].node;
  }
  for (unsigned i = 0; i < a.catchup.count && i < B; ++i) if (equal(a.catchup.entries[i].node.id, id, 32)) return &a.catchup.entries[i].node;
  return nullptr;
}
// The path for a pair this validator already judged (the tree path, or made
// here), into proofs[signer]. False: its headers do not show it.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool actor_conflict_path(Actor<R,S,H,B,N,Bytes>& a, const Checkpoint& x, const Checkpoint& y) {
  if (x.signer >= N) return false;
  const auto& actor = a;
  auto find = [&actor](const uint8_t* id) { return actor_header(actor, id); };
  if (!conflict_make(a.committee.genesis, x, y, find, a.proofs[x.signer])) return false;
  a.proof_valid[x.signer] = 1; return true;
}
// Make proofs from what this validator holds, for each signer with none yet:
// once it holds halt evidence or is halted (never in an ordinary run). The
// spec's immediate cross-check (2.11): a signer whose halt evidence is off this
// validator's chain and who also signed a checkpoint on it past the fork has
// equivocated. Candidates: each signer's latched halt evidence, the book's held
// and placed checkpoints, and its checkpoint in the held certificate (the one a
// catch-up commit or the cover made durable), all of this regime; every pair is
// walked (conflict_make). Run again only when a source moved (proof_mark).
// When the headers held do not reach the lower view, nothing is made: the
// validator stays halted, tries again as its chain, its certificates and its
// checkpoints move, and every validator holding the evidence tries too.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void conflict_produce(Actor<R,S,H,B,N,Bytes>& a) {
  const auto& r = a.replica; const auto& st = r.stable;
  bool latched = false; for (unsigned i = 0; i < N; ++i) latched |= a.halt_latched[i] != 0;
  if (!latched && !st.halted) return;
  uint64_t mark = auth::read64(st.safety.committed) ^ (r.held_valid ? auth::read64(r.held_node.id) * 3 : 0) ^
                  a.checkpoints_received * 5 ^ a.catchup.nodes * 7 ^ uint64_t(r.history.count) * 11 ^ uint64_t(a.chain.count) * 13 ^ 1;
  if (mark == a.proof_mark) return;
  a.proof_mark = mark;
  const uint8_t* base = regime_base(st); const uint32_t market = st.safety.market;
  for (unsigned s = 0; s < N; ++s) {
    if (a.conflict_valid[s] || s == a.link.identity) continue;
    const Checkpoint* candidate[4]; unsigned n = 0;
    if (a.halt_latched[s]) candidate[n++] = &a.halt_evidence[s];
    if (a.book.valid[s]) candidate[n++] = &a.book.held[s];
    if (a.book.placed_valid[s]) candidate[n++] = &a.book.placed[s];
    if (r.held_valid)
      for (unsigned i = 0; i < r.held.count && i < N; ++i) if (r.held.checkpoints[i].signer == s) { candidate[n++] = &r.held.checkpoints[i]; break; }
    for (unsigned i = 0; i < n && !a.conflict_valid[s]; ++i) {
      if (!in_regime<N>(*candidate[i], market, st.regime, base)) continue;
      for (unsigned j = i + 1; j < n && !a.conflict_valid[s]; ++j) {
        if (!in_regime<N>(*candidate[j], market, st.regime, base) || equal(candidate[i]->node.id, candidate[j]->node.id, 32)) continue;
        if (!actor_conflict_path(a, *candidate[i], *candidate[j])) continue;
        a.conflicts[s][0] = a.proofs[s].x; a.conflicts[s][1] = a.proofs[s].y; a.conflict_valid[s] = 1; ++a.conflicts_made;
      }
    }
  }
}
// A validator's checkpoint received: verified unless held byte for byte,
// kept if newer than the one held from its signer, and Pm looked at again.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool accept_checkpoint(Actor<R,S,H,B,N,Bytes>& a, wire::Reader& reader) {
  auto& cp = a.parsed_checkpoint; wire::decode(reader, cp);
  if (!reader.end() || cp.signer >= N) return false;
  if (a.book.valid[cp.signer] && identical(a.book.held[cp.signer], cp)) return true;
  if (!verify_checkpoint(a.committee, a.replica.stable.safety.market, cp, a.scratch.crypto)) { ++a.checkpoints_refused; return false; }
  ++a.checkpoints_received;
  // Another regime's checkpoint (an earlier one's above F, spec 2.5 B3, or a
  // peer already past a fallback this validator has not made) is neither
  // cover nor evidence here.
  const auto& st = a.replica.stable;
  if (!in_regime<N>(cp, st.safety.market, st.regime, regime_base(st))) return true;
  if (!a.halt_latched[cp.signer] && relation_to_committed(a.chain, a.replica.history, cp.node) == INCOMPARABLE) {
    a.halt_evidence[cp.signer] = cp; a.halt_latched[cp.signer] = 1;
  }
  ack_note(a.ack, cp, a.chain, a.replica.history, st.safety.committed);
  if (a.book.valid[cp.signer] && pair_incomparable(a.replica.history, a.book.held[cp.signer], cp) && !a.conflict_valid[cp.signer]) {
    a.conflicts[cp.signer][0] = a.book.held[cp.signer]; a.conflicts[cp.signer][1] = cp; a.conflict_valid[cp.signer] = 1;
    // Its headers too, so that a peer holding neither node can check it (the
    // two paths agree: conflict_make keeps only a path conflict_linked accepts).
    if (!actor_conflict_path(a, a.conflicts[cp.signer][0], cp)) ++a.conflicts_unwalked;
  }
  // Evidence of a fork is kept even when it is not newer than what is held.
  // (d) no longer ends the decision's retransmission on a checkpoint (13
  // November). Checkpoints are signed beside the protocol, when the host's
  // hand-over schedule lets the signer run, so their arrival is not a function
  // of the order of turns: ending a retransmission on one changed which frames
  // a validator posted, hence when later messages arrived, hence the order the
  // leader certified. On d2f7f12e the 202-order demo run gave two roots
  // under the schedules and another node every run; with this removed, eight
  // schedules gave one root, node and record count (measured 13 November).
  // Votes, which end the proposal's and the
  // certificates' retransmissions, are protocol messages and stay.
  if (!regime_hold(a.book, cp, st.safety.market, st.regime, regime_base(st))) {
    if (relation_to_committed(a.chain, a.replica.history, cp.node) == INCOMPARABLE &&
        relation_to_committed(a.chain, a.replica.history, a.book.held[cp.signer].node) != INCOMPARABLE)
      a.book.held[cp.signer] = cp;
    // Not newer for the cover, but Pm follows `held` too (spec 2.6, B1): the
    // same node checkpointed again naming a newer held certificate (the idle
    // rule) may move Pm. Scenario 11 on the merged tree, 14 November: held
    // durable and the second checkpoints signed at validators 0 to 2, Pm at
    // genesis at all (measured); each looked at Pm only at its own hand-over,
    // before the others' arrived (inferred). The client already looks at Pm
    // on every checkpoint.
    if (ack_cursor(a.committee, a.ack, a.chain, a.replica.history, st.safety.committed)) pin_note(a);
  } else actor_cursor(a);
  return true;
}
// A peer's Falcon equivocation proof (CONFLICT_MESSAGE): checked from the
// message alone (conflict_accept), with no reference to this validator's tree
// or chain, and kept as the proof of its signer (one a signer, the first that
// checks). actor_halt counts it as the tree path's proofs are counted, and a
// STOP made of it carries it and forwards it, so it spreads.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool accept_conflict(Actor<R,S,H,B,N,Bytes>& a, wire::Reader& reader) {
  auto& p = a.parsed_conflict; wire::decode(reader, p);
  if (!reader.end() || p.x.signer >= N) return false;
  const auto& st = a.replica.stable;
  if (st.stopped || a.conflict_valid[p.x.signer]) return true; // nothing to add
  if (!conflict_accept(a.committee, st.safety.market, st.regime, regime_base(st), p, a.scratch.crypto)) { ++a.conflicts_refused; return false; }
  const auto s = p.x.signer;
  a.proofs[s] = p; a.proof_valid[s] = 1;
  a.conflicts[s][0] = p.x; a.conflicts[s][1] = p.y; a.conflict_valid[s] = 1; ++a.conflicts_received;
  return true;
}
// A FALLBACK record is durable (or replayed): what the actor holds follows.
// The committed chain ends at this validator's own Pm (the record's root);
// the book starts again; acknowledgements of the old regime are void (Pm
// stays where it was until the regime's checkpoints move it: the exit freeze
// lifts itself). Nothing past Pm is void yet: F becomes final, and what lies
// past it void, at the regime's first commit (actor_settled). History stays,
// so this validator can serve F's to a peer that lacks it.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void actor_fell_back(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica; const auto& root = r.stable.root;
  chain_truncate(a.chain, root); book_restart(a.book, root);
  for (auto& v : a.ack.valid) v = 0;
  if (!a.ack.node_valid || (chain_find(a.chain, a.ack.node.id) == B && !equal(a.ack.node.id, root.id, 32))) a.ack.node = a.chain.headers[0];
  unsigned kept = 0;
  for (unsigned i = 0; i < a.evidence_count; ++i)
#if TC_S5C_COMMAND
    if (find(r.history, a.evidence[i].node.id) < B) { if (kept != i) command_copy(a.evidence[kept], a.evidence[i]); ++kept; }
#else
    if (find(r.history, a.evidence[i].node.id) < B) { if (kept != i) a.evidence[kept] = a.evidence[i]; ++kept; }
#endif
  a.evidence_count = kept;
  a.execution_ready = a.tail_kept = a.tail_carried = a.tentative_count = 0; a.reports_ready = 0; a.lead_view = 0;
  a.learned_prepare = {}; a.learned_precommit = {}; a.learned_commit = {}; a.learned_timeout = {}; a.decision_prepare = {};
  a.restarts.count = 0; a.restarts_tried = 0; a.fallback_pending = 0; a.restart_wait_since = 0; a.first_skips = 0; a.first_wanting = 0;
  a.regime_first = r.stable.safety.view;
  a.local_view = 0; // the view starts again under the new regime
  // Halt evidence latched in the regime before is of that regime (as the
  // book's, restarted above): none carries into this one.
  for (auto& v : a.halt_latched) v = 0;
  catchup_rebase(a); // a catch-up in progress roots again at the committed node, Pm
}
// The regime's first commit settled F (regime_settle): the book is the
// regime's, F its base; the client is told, with the reports of the first
// proposal the commit followed and its view (it checks them itself,
// client_fallback): everything of the regime before past F is void, and
// nonces used there are usable again from F's state (spec 2.11 step 3, rule 5).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void actor_settled(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica; const auto& f = r.stable.base;
  book_restart(a.book, f);
  for (auto& v : a.ack.valid) v = 0;
  auto at = find(r.history, r.stable.safety.committed);
  for (unsigned step = 0; at < B && step < B && !r.history.entries[at].first; ++step) at = find(r.history, r.history.entries[at].node.parent);
  if (at == B) return;
  const auto& first = r.history.entries[at].node;
  const Command<N,H>* proposal = nullptr;
  for (unsigned i = 0; i < a.evidence_count && !proposal; ++i)
    if (a.evidence[i].restart.count && equal(a.evidence[i].node.id, first.id, 32)) proposal = &a.evidence[i];
  for (unsigned i = 0; i < a.settled_count && !proposal; ++i)
    if (a.settled[i].restart.count && equal(a.settled[i].node.id, first.id, 32)) proposal = &a.settled[i];
  if (!proposal) return;
  auto& c = a.fallback_command; zero_fill(c); c.kind = FALLBACK; c.restart = proposal->restart;
  c.first_view = first.view; c.root = f;
  emit_command(a, SLOT_FALLBACK, c, (uint64_t(1)<<(N+1))-1);
}
// The evidence of a durable HALT or STOP record (a.halt_command) to every
// peer and the client, one message a slot: a HALT's checkpoints, one each.
// A STOP's pair k (evidence 2k, 2k+1): the first checkpoint to everyone, as
// before, and with a header path (14 November) the whole proof as one
// CONFLICT message to the validators (peers holding neither node can check
// it; the client takes no proof), otherwise the second checkpoint.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void forward_evidence(Actor<R,S,H,B,N,Bytes>& a) {
  const auto& c = a.halt_command; const uint64_t everyone = (uint64_t(1)<<(N+1))-1;
  for (unsigned i = 0; i < c.evidence_count && i < 8; ++i) {
    if (c.kind == STOP && (i & 1)) {
      wire::Writer m{a.scratch.encoded, Bytes, 0, true};
      const auto kind = stop_pair_message(m, a.genesis.id, a.replica.stable.safety.market, c, i / 2, a.parsed_conflict);
      if (emit(a, SLOT_EVIDENCE + i, m, kind == CONFLICT_MESSAGE ? validator_destinations(a) : everyone) && kind == CONFLICT_MESSAGE)
        ++a.conflicts_forwarded;
      continue;
    }
    auto m = start_message(a, CHECKPOINT_MESSAGE); wire::encode(m, c.evidence[i]);
    emit(a, SLOT_EVIDENCE + i, m, everyone);
  }
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool actor_acknowledge(Actor<R,S,H,B,N,Bytes>& a, const journal::Ack& ack) {
  uint8_t before[32]; copy32(before, a.replica.stable.safety.committed);
  const bool was_halted = a.replica.stable.halted, was_stopped = a.replica.stable.stopped;
  const bool was_open = regime_open(a.replica.stable);
  const auto fallbacks = a.replica.stable.fallbacks;
  if (!acknowledge(a.replica, ack)) return false;
  // The record is durable: it joins this validator's journal store (served to
  // peers catching up; nothing this validator decides reads it).
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a staged node is several records (header, fragments): each one.
  for (uint32_t at = 0; at + journal::HEADER_BYTES <= a.replica.journal.length;) {
    const uint32_t one = journal::HEADER_BYTES + auth::read32(a.replica.journal.bytes + at + 84) + journal::FOOTER_BYTES;
    store_append(a.store, a.replica.journal.bytes + at, one); at += one;
  }
#else
  store_append(a.store, a.replica.journal.bytes, a.replica.journal.length);
#endif
  sync_committee(a.committee, a.replica); // the chain bound (node_scheme)
#if TC_NODISK
  // TEST counter (section 18.5): a key in force whose admitting node's view is above this validator's decided
  // view, i.e. in force before its node was decided here. Never with the rule; the broken build
  // TC_BREAK_KEY_AT_INCLUSION puts a key in force when its node is stored and shows here.
  for (unsigned v = 0; v < N; ++v)
    if (a.replica.stable.key_epoch[v] && a.replica.stable.key_view[v] > a.replica.stable.safety.decided.statement.view)
      atomicAdd(&tc_nd_key_early[a.link.identity & 7], 1ull);
#endif
  if (a.replica.stable.fallbacks != fallbacks) { actor_fell_back(a); return !a.error; } // the client is told at the regime's first commit
  // A HALT or STOP record just became durable: forward its evidence (the
  // checkpoints it was staged with, a.halt_command) to every peer and the
  // client, once (spec 2.11 step 1; review of 11 November, finding 5).
  if ((!was_halted && a.replica.stable.halted) || (!was_stopped && a.replica.stable.stopped)) forward_evidence(a);
  // A halt implies the sunset: votes are Falcon from here on (sync_committee,
  // above). Orders stay signed by Ed25519 session keys after a sunset, so a
  // forger who breaks Ed25519 could still trade any session within its
  // reserved collateral (spec 2.13; the client-order gap, named and not
  // closed: Falcon session keys are a candidate, not built).
  if (!equal(before, a.replica.stable.safety.committed, 32)) {
#if TC_LYING_PROOF
    // The receipts this follower refused, against its own stored nodes now committed (lying_proof.cuh).
    if (a.link.identity < 8)
      proof_walk(a.link.identity, a.committee, a.replica.stable.safety.market, a.replica.history,
                 a.replica.stable.safety.committed, before, &a.replica.stable.safety.decided,
                 tc_proof_pending[a.link.identity], tc_proof_pending_count[a.link.identity], a.receipt_scratch, a.scratch.crypto);
#endif
#if TC_CB_CHAIN_CLIENT_PROOFS
    coreb::chain_client_publish(a, before);
#endif
    actor_committed(a);
    if (was_open && !regime_open(a.replica.stable)) actor_settled(a); // F final: the regime's first commit
    auto& at = a.decisions_logged; a.decision_view[at % 32] = a.replica.stable.safety.decided.statement.view;
    a.decision_ns[at % 32] = device_ns(); ++at;
    actor_settle(a);
    catchup_rebase(a);
  }
  if (a.evidence_pending) {
    remember(a, a.pending_evidence); a.evidence_pending = 0;
    if (a.fetch_pending && equal(a.wanted,a.pending_evidence.node.id,32)) {
      a.fetch_pending = 0; transport::erase(a.link,SLOT_FETCH);
    }
  }
  return !a.error;
}
// Recovery uses the same semantic replay, then restores PUBLIC availability
// evidence. It does not reconstruct certificates from identities or counters.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes, typename Admission = ScalarHistoryAdmission>
static __device__ __noinline__ journal::ReadResult actor_replay(Actor<R,S,H,B,N,Bytes>& a, const uint8_t* bytes,
                                                               uint64_t available, uint32_t& consumed, Admission admission = {}) {
  uint8_t before[32]; copy32(before, a.replica.stable.safety.committed);
  const bool was_open = regime_open(a.replica.stable);
  auto result = replay(a.replica, a.genesis, a.committee, bytes, available, consumed, a.scratch, admission);
  if (result == journal::RECORD) {
    store_append(a.store, bytes, consumed); // its own journal, replayed: served again
    sync_committee(a.committee, a.replica); // a halt implies the sunset; a regime, Falcon only; the chain bound
    if (a.scratch.command.kind == FALLBACK) { a.fallback_command = a.scratch.command; actor_fell_back(a); return result; }
    if (a.scratch.command.kind == HALT || a.scratch.command.kind == STOP) {
      // Durable evidence is forwarded again after a restart (review finding
      // 2): queued now, sent once recovery is done, retransmitted from its slots.
      a.halt_command = a.scratch.command;
#if TC_IDLE_HALT
      a.halt_zero = 0;
#endif
      // The shared word is device memory and did not survive the restart: set
      // it again from the journal before any market of this validator leaves
      // recovery (the host replays every market's journal to its end before
      // it finishes any recovery; a recovering actor signs nothing).
      share_replayed(a.share, a.halt_command);
      forward_evidence(a);
    }
    remember(a, a.scratch.command);
    if (!equal(before, a.replica.stable.safety.committed, 32)) {
      actor_committed(a);
      if (was_open && !regime_open(a.replica.stable)) actor_settled(a);
      actor_settle(a);
    }
  }
  // A locally proposed history's signature can be regenerated only after the
  // replayed journal receives its flush acknowledgement. See restore_evidence.
  return result;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool restore_evidence(Actor<R,S,H,B,N,Bytes>& a) {
  if (a.replica.recovering || a.replica.journal.pending) return false;
  for (unsigned i = 0; i < a.evidence_count; ++i) {
    auto& command = a.evidence[i];
    if (command.kind != LEADER_PROPOSAL) continue;
    command.proposal.statement = statement(command.node.market, PROPOSE, command.node.view, command.node.id);
    certificate_id(a.genesis.id, command.proof.statement, command.proposal.statement.justify);
    if (fast_held(a, command.proposal.statement.node)) return true; // halt evidence: nothing re-signed
    if (!sign_vote(a.committee, command.proposal.statement, a.link.identity, vote_key(a),
                   command.proposal.signature, a.scratch.crypto)) return false;
    command.kind = STORE_PREFIX;
    // One signature per scheduling step keeps recovery within display leases.
    return true;
  }
  return true;
}
#if TC_STREAM_RING
// The validator's stream ring, empty, registered by its address (event_ring.cuh
// ring_for), with the span sets whose oldest start is its floor: what the
// validator holds (the tree, the evidence ring, the pending evidence, the pin,
// the catch-up tree while catching up, the live fragment assemblies, the
// outputs kept until they are sent). The settled and led rings are caches,
// not held (a span the ring passed reads as not stored). Transient decodes
// (the replica scratch's command) are consumed within the turn.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void actor_ring_init(Actor<R,S,H,B,N,Bytes>& a, uint32_t identity) {
  ring_init(a.ring, a.ring_slots, a.RING_EVENTS);
#if TC_S5C_LEAF_RING
  ring_leaves(a.ring, a.ring_leaf_bytes, a.ring_leaf_tags);
#endif
  a.ring_holds = a.ring_pad = 0;
  ring_register(identity, &a, sizeof(a), &a.ring);
  using E = typename History<R,S,H,B>::Entry; using C = Command<N,H>;
  ring_add_set(a.ring, &a.replica.history.entries[0].events, sizeof(E), B, &a.replica.history.count);
  ring_add_set(a.ring, &a.evidence[0].events, sizeof(C), B, &a.evidence_count);
  ring_add_set(a.ring, &a.pending_evidence.events, 0, 1, &a.evidence_pending);
#if TC_CATCHUP_RING
  // TC_CATCHUP_RING: the pinned node's events
  // are not held by the ring. Nothing reads them (the pin is read for its node and
  // state: pin_note, pin_restore, the fallback); held, they kept the ring's floor at
  // Pm, which a validator catching up on Falcon certificates never moves (no commit
  // certificate, so no checkpoint of its own), and after one ring of events every
  // catch-up record was refused. Like the settled and led rings: a cache.
#else
  ring_add_set(a.ring, &a.pin.events, 0, 1, &a.pin_valid);
#endif
  ring_add_set(a.ring, &a.catchup.entries[0].events, sizeof(a.catchup.entries[0]), B, &a.catchup.count);
  ring_add_set(a.ring, &a.catchup.parsed.events, 0, 1, &a.catchup.active);
  ring_add_set(a.ring, &a.catchup.staged.events, 0, 1, &a.catchup.active);
  ring_add_set(a.ring, &a.replica.output.command.events, 0, 1, &a.replica.output_ready);
  ring_add_set(a.ring, &a.replica.pending_output.command.events, 0, 1, &a.replica.pending_output.kind);
#if TC_PROPOSAL_FRAGMENTS
  ring_add_set(a.ring, &a.scratch.replay_asm.cmd.events, 0, 1, &a.scratch.replay_asm.live);
  for (unsigned i = 0; i < N; ++i) {
    ring_add_set(a.ring, &a.assembly[i].cmd.events, 0, 1, &a.assembly[i].live);
    ring_add_set(a.ring, &a.catchup_asm[i].cmd.events, 0, 1, &a.catchup_asm[i].live);
  }
#endif
#if TC_CORE_B
  coreb::ring_sets(a);  // the execution queue's spans and the held proposal's
#endif
#if TC_CORE_B_CATCHUP
  coreb::cbc_ring_sets(a);  // core B's catch-up: the fetched bodies' spans until staged and executed
#endif
}
#endif
