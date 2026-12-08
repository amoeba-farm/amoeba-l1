#pragma once
// Core B catch-up (TC_CORE_B_CATCHUP, off by default). Included by runtime.cu after
// core_b_result.cuh. With the switch off nothing here is compiled and every other file preprocesses as before.
//
// A validator that is behind on a core B chain (a verified decision names a node it lacks, two or more views past its
// committed node; a fetched node's parent missing; a full tree: the old path's catchup_start triggers, all routed here)
// gets to the head by the rule below. Nothing here changes what is voted, locked or certified: every node and every
// decision goes through the replica's own stage() -> evaluate() checks (STORE_PREFIX: the leader's proposal signature,
// the justify certificate, the view's leader, check_history, core B's vote_check; DECISION: decide()'s certificate
// checks), as catchup_drive stages the journal path's records. While it catches up the validator signs nothing (the old
// path's a.catchup.active: no vote, proposal or timeout; drive returns before them).
//
// 1. The decided chain (headers). The validator asks every peer (COMMAND_MESSAGE kind 69: its newest decided node's id
//    and position) and each answers (kind 70) with the decided nodes after it that it still holds, oldest first: per
//    node the proposal as the leader signed it (encode_command's STORE_PREFIX fields without the events: the node, its
//    justify certificate, the leader's signed proposal vote, reports...) and, for the node a decision certificate named
//    when this peer committed it, that decision (PREPARE + COMMIT certificates). A header is taken only if its id is
//    the hash of its fields, its parent is the previous header (the first: this validator's newest), its view is above
//    and its position is its parent's plus its count. A header is decided when it or a header after it carries a
//    decision that is_decided_proof accepts (the same checks as a live DECISION: phases, views, node, market,
//    verify_certificate on both), or it is the node of the newest verified live decision. Only decided headers are
//    acted on. A message with a bad certificate is refused whole, its sender ignored until this catch-up ends.
// 2. The events (bodies), by root, from the peers in turn: a decided node's order root (node.history: RFC 6962 over the
//    record leaves of its events, in order) is the id of one kept-set body (BODY_KEPT) the peer gathers from its own
//    stream ring (CBGATHER) and sends as batch frames (the bulk sender). The asker's VERIFY job checks that the root
//    over the body's records is that id before anything reads it. A body that fails is let go, its sender skipped for
//    that node, and another peer asked. Up to CBC_WINDOW bodies in flight, from different peers.
// 3. Execution. A held body is copied into a fresh span of the stream ring (CBCOPY: S3's COPY job); the node is staged
//    as STORE_PREFIX (its order root is the VERIFY job's, computed here over these records), then its decision; the
//    commit queues it for the execution job (core_b_exec.cuh, unchanged), which checks every signature itself (a fetched
//    body carries no intake note). One node at a time: the next node is staged only once every committed node is
//    executed.
// 4. Results. A decided node's carried result digest (node.state) is one a quorum of its voters computed themselves
//    (vote_check), so before a node is staged its carried digest must be one this validator computed (its results
//    ring). If it is not, this validator's execution differs from the quorum's: it is marked diverged (core_b_result.cuh
//    rv_diverge: no vote ever after) and stops. The newest node's own result is checked by the live result votes.
// 5. Leaving. Once its committed node is the newest decision it verified, every decided node is executed and nothing
//    is buffered, it is an ordinary validator again (it votes on the next proposal as any follower).
//
// Serving (every validator): at each commit (actor_settle, before the tree is pruned) each newly committed node's
// header is kept in an archive (CBC_ARCH entries) with the span its events occupy in this validator's stream ring.
// Live spans can be gathered on request (EventSpan::live: head - start <= size). With TC_CB_ARCHIVE_BODY, execution
// also retains the ordered signed bytes in a bounded append-only GPU buffer. Those bytes remain servable after the
// event ring is reused and for as long as the matching header stays in the archive. Recovery beyond these bounds
// needs a journal or certified snapshot.
//
// The decision proof is behind one interface (is_decided_proof). Unchained Basic HotStuff (this tree): a PREPARE and a
// COMMIT certificate of one view on the node itself. Chained decisions (three-chain: `decided` is a
// prepare-phase certificate on the committed node's descendant): the proof is that certificate with the headers of the
// chain it certifies, checked by the same rule decide() then uses; the headers it names are in the same answer
// (a header with no own proof is decided by a later one's), so only is_decided_proof and the DECISION staged in
// cbc_drive change.
#if TC_CORE_B && TC_CORE_B_CATCHUP
namespace tc::consensus::coreb {
TC_FN void rv_diverge(uint32_t v, uint64_t position, uint32_t votes);  // core_b_result.cuh

constexpr uint32_t CBC_ASK_KIND = 69, CBC_HEADS_KIND = 70;
#ifndef TC_CBC_SLOTS
#define TC_CBC_SLOTS 64
#endif
#ifndef TC_CBC_ARCH
#define TC_CBC_ARCH 512
#endif
// Storage sizes (not protocol rules): headers buffered by a catching-up validator, archive entries a server keeps, the
// largest header (a proposal's fields and its decision; ~1.5-3 KB with fast keys, larger with reports or Falcon votes),
// bodies in flight, copies ahead of the staging, the serve queue.
#ifndef TC_CBC_FRAMES
#define TC_CBC_FRAMES 256
#endif
// CBC_FRAMES: the batch frames a server sends a catching-up peer per request (its flow-control window). Measured on
// the rig (21 November, cbc-cut-100k): bodies sent whole (~760 frames, three servers at once) lost about half their
// frames at the receiving bridge's socket, and nothing asked for them again; a window per request, re-sent when the
// request comes again (the transport's own retransmission of it), loses little and recovers what it loses.
// Since section 4.7 the window is a stream: the server sends on as the asker's first missing frame moves (it never waits
// for a window to be asked), at most CBC_FRAMES ahead of it (the asker's room: one store entry holds the whole body), and
// resends at once a frame the asker reports missing behind frames it holds (a gap: UDP keeps order, so it was lost).
constexpr uint32_t CBC_SLOTS = TC_CBC_SLOTS, CBC_ARCH = TC_CBC_ARCH, CBC_HDR = 12288, CBC_COPIES = 4, CBC_FRAMES = TC_CBC_FRAMES;
constexpr uint32_t CBC_MW = 4;  // the held bitmap's words: frames [first missing, + 256)
constexpr uint32_t CBC_RESEND = 16;  // frames resent when an ask comes again unchanged
constexpr uint64_t CBC_BODY_RETRY_NS = 750'000'000;
static_assert(CBC_FRAMES <= 64 * CBC_MW, "the window fits the held bitmap");
enum CbcState : uint32_t { C_FREE, C_HEAD, C_WANTED, C_HELD, C_COPYING, C_COPIED, C_NODE, C_DECISION };
struct alignas(16) CbcSlot {
  EventSpan span;                 // its events (CBCOPY), held (a ring set) until the slot is let go
  uint64_t position, view, progress_ns, entry_gen;
  uint32_t count, len, cmd_off, state, has_dec, source, entry, tried, peer, first_missing, stall, progress_frames;
  uint64_t held_mask[CBC_MW];     // the frames [first_missing, first_missing + 256) held (the ask carries it)
  uint8_t id[32], parent[32], history[32], carried[32];
  uint8_t bytes[CBC_HDR];         // u32 has_dec | [PREPARE, COMMIT certificates] | encode_command(STORE_PREFIX, no events)
};
struct alignas(16) ArchEntry {
  EventSpan span;                 // the node's events in this validator's ring (not held: served while live)
#if TC_CB_ARCHIVE_BODY
  const uint8_t* compact_body;
  uint32_t compact_length, compact_pad;
#endif
  uint64_t position, view;
  uint32_t count, len, valid, pad;
  uint8_t id[32], parent[32], history[32];
  uint8_t bytes[CBC_HDR];
};
struct CbcStats {
  uint64_t activations, exits, asks_sent, heads_msgs, heads_taken, heads_dup, heads_refused, heads_bad_link, heads_gone;
  uint64_t bodies_wanted, bodies_retried, bodies_held, bodies_bad, copies, copy_orders, nodes_staged, decisions_staged;
  uint64_t stage_rejected, digests_checked, digest_mismatch, orders_executed, nodes_executed, start_ns, exit_ns, busy_ns;
  uint64_t start_position, exit_position, votes_after_exit, served_asks, served_heads, served_bodies, serve_gone;
  uint64_t serve_unknown, serve_queue_full, arch_kept, arch_missing, arch_too_big, liar_heads, liar_bodies, first_exit_ns;  // arch_too_big: header or body cannot fit
  uint64_t first_start_ns, last_body_ns, frames_sent, windows_resent, bodies_reassigned, gathers, dbg_slot, dbg_entry, dbg_missing, dbg_received, dbg_frames, dbg_drives;
  uint64_t nobody_sent, nobody_taken, wants_moved, ahead_held, bodies_local, gaps_resent;  // section 4.6: refusals said and heard, live wants moved on, bodies not asked (store room), bodies held here already
};
// A server's sending of one body to one catching-up peer (per requester).
struct alignas(16) CbcServe {
  uint32_t state, arch, frames, total, next, until, last_f, last_w;  // state: 0 idle, 1 gather wanted, 2 gathering, 3 ready
  uint32_t entry, from_store; uint64_t entry_gen;  // a held kept set of the store (a live want), not an archived node
  uint64_t start, heads_next, heads_pos, pad0;
  uint64_t mask[CBC_MW];  // the frames [last_f, last_f + 256) the asker holds (bit i: frame last_f + i)
  uint32_t gap, gap_end, gap_f, gap_hi;  // frames to resend now (missing behind frames the asker holds); for which first
                                         // missing frame gaps were last scheduled, and up to where
  uint8_t root[32], heads_base[32];
  uint8_t nobody[32]; uint32_t nobody_on, pad[3];  // a body this server said it cannot serve (in its heads answer, flag 4)
#if TC_CB_ARCHIVE_BODY
  const uint8_t* compact_body;
#endif
};
struct alignas(16) CbcLane {
  // the catching-up side
  uint32_t active, head, tail, failed;   // slots [head, tail) (indices mod CBC_SLOTS), oldest first
  uint32_t ignored, rr, copy_slot, copy_busy;
  uint64_t asked_view, asked_position, copy_gen, exited_at_position;
  uint64_t bodies_timed_out;
  uint8_t asked_tip[32];
  CbcSlot slot[CBC_SLOTS];
  uint32_t done_sent, pad1[3];
  // the serving side
  ArchEntry arch[CBC_ARCH];
  uint32_t arch_next, gather_busy, gather_for, pad2;
  uint64_t arch_position, pad3;
  CbcServe serve[batch::WIRE_IDS];
};
__device__ CbcLane tc_cbc[batch::WIRE_IDS];
// Each server's gathered bodies, one per requester, and its frame.
#if TC_CBC_LARGE_BODY_SPARSE
__device__ uint8_t* tc_cbc_out[batch::WIRE_IDS][batch::WIRE_IDS];
#elif !TC_CB_SLIM_TERM_ORDERING
__device__ uint8_t tc_cbc_out[batch::WIRE_IDS][batch::WIRE_IDS][batch::WIRE_BODY_CAPACITY];
#endif
__device__ transport::Frame tc_cbc_frame[batch::WIRE_IDS];
__device__ CbcStats tc_cbc_stats[batch::WIRE_IDS];
TC_FN CbcLane& cbc_of(uint32_t v) { return tc_cbc[v & (batch::WIRE_IDS - 1)]; }
TC_FN CbcStats& cbc_stats(uint32_t v) { return tc_cbc_stats[v & (batch::WIRE_IDS - 1)]; }
TC_FN CbcSlot& cbc_at(CbcLane& C, uint32_t k) { return C.slot[k % CBC_SLOTS]; }

TC_FN bool cbc_body_available(const ArchEntry& entry) {
#if TC_CB_ARCHIVE_BODY
  if (entry.compact_length) return true;
#endif
  return entry.span.live();
}

// An empty node still carries a signed link and has no body to fetch. Its
// header can bridge retained nonempty bodies after the event ring wraps.
TC_FN bool cbc_header_available(const ArchEntry& entry) {
  return !entry.count || cbc_body_available(entry);
}

#if TC_CB_ARCHIVE_BODY
__device__ void cbc_keep_body(uint32_t v, const Node& node, const uint8_t* body, uint32_t length) {
  auto& archive = cbc_of(v);
  for (uint32_t i = 0; i < archive.arch_next && i < CBC_ARCH; ++i) {
    auto& entry = archive.arch[(archive.arch_next - 1 - i) % CBC_ARCH];
    if (!entry.valid || entry.view != node.view || !equal(entry.id, node.id, 32)) continue;
    entry.compact_body = body;
    entry.compact_length = length;
    return;
  }
}
#endif
// An actor type's H (events a node may hold) and its response slots' base.
template<typename T> struct CbcDims;
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes> struct CbcDims<Actor<R,S,H,B,N,Bytes>> {
  static constexpr uint32_t H_ = H, N_ = N, B_ = B;
};

#if TC_CORE_B_CHAIN
// ==== CHAIN3: catch-up under the chained rule ============
// State of the chained branch, kept apart from CbcLane (its layout is the catch-up agent's). Per validator identity:
// the newest buffered slot view the chained predicate decided (slots at or below it are decided), per buffer slot the
// tail at which the predicate last failed for it (not tried again until more headers came), the archive's newest view
// (empty nodes share their parent's position, so the archive walks by view), the trigger's tip and decision clock,
// the view of the slot whose certificate was last staged as a decision, and counters (tc_cbc3_read).
__device__ uint64_t tc_cbc3_dview[batch::WIRE_IDS];
__device__ uint32_t tc_cbc3_tried[batch::WIRE_IDS][CBC_SLOTS];
__device__ uint64_t tc_cbc3_arch_view[batch::WIRE_IDS];
__device__ uint64_t tc_cbc3_tip_view[batch::WIRE_IDS], tc_cbc3_tip_dec[batch::WIRE_IDS];
__device__ uint64_t tc_cbc3_dec_at[batch::WIRE_IDS];
struct Cbc3Stats {
  uint64_t predicate_tries, predicate_ok, predicate_no, carried_taken, decisions_staged, decisions_refused;
  uint64_t starts, walk_declined, carried_missing, empty_slots, exits_near, behind_seen, stuck_seen, tree_full_seen;
  uint64_t walk_on, slots_dropped;
};
__device__ Cbc3Stats tc_cbc3_stats[batch::WIRE_IDS];
TC_FN Cbc3Stats& cbc3_stats(uint32_t v) { return tc_cbc3_stats[v & (batch::WIRE_IDS - 1)]; }
// Scratch for the predicate's three headers and certificates (out of the call stack: the stack check).
template<typename Cert> __device__ Cert tc_cbc3_q[batch::WIRE_IDS][4];  // [3]: a spare
__device__ Node tc_cbc3_n[batch::WIRE_IDS][3];
#endif
// ---- the decision proof (the one interface the chained form replaces) -------------------------------------------
// Unchained Basic HotStuff: `p` a PREPARE and `q` a COMMIT certificate of node n's own view, on n, of this market, each
// verified (verify_certificate: the signers' keys in force at the statement's view), as accept_message checks a live
// DECISION and decide() checks it again when it is staged.
// Chained: a prepare-phase certificate on a descendant of n completing the three-chain; the headers
// between are in the same answer. Replace this body (and the DECISION built in cbc_drive) with that rule.
#if TC_CORE_B_CHAIN
// CHAIN3: under the chained rule a header's carried decision is the pair a DECISION message carries: `p` = QC(n), a
// prepare-phase certificate on n at n's view, and `q` = QC(x), a prepare-phase certificate CBC_DEPTH views later (on n's
// grandchild x of the three-chain that decided n at the server). Both verified as the live rule verifies certificates
// (verify_prepare). This only says the pair is genuine; it decides nothing by itself: a slot is decided only by the
// chained predicate over the buffered headers (cbc3_scan: chain_headers_decide), and committed only by the live rule
// (a DECISION staged through evaluate's chain_learn on nodes held in the tree).
template<typename A, typename Cert>
__device__ __noinline__ bool is_decided_proof(A& a, const Node& n, const Cert& p, const Cert& q) {
  const auto market = a.replica.stable.safety.market; const auto& genesis = a.replica.history.genesis;
  if (p.statement.phase != PREPARE || q.statement.phase != PREPARE || p.statement.market != market || q.statement.market != market ||
      p.statement.view != n.view || q.statement.view != p.statement.view + CBC_DEPTH || !equal(p.statement.node, n.id, 32)) return false;
  return verify_prepare(a.committee, p, genesis, a.scratch.crypto) && verify_prepare(a.committee, q, genesis, a.scratch.crypto);
}
#else
template<typename A, typename Cert>
__device__ __noinline__ bool is_decided_proof(A& a, const Node& n, const Cert& p, const Cert& q) {
  const auto market = a.replica.stable.safety.market;
  if (p.statement.phase != PREPARE || q.statement.phase != COMMIT || p.statement.view != q.statement.view ||
      p.statement.market != market || q.statement.market != market || q.statement.view != n.view ||
      !equal(p.statement.node, n.id, 32) || !equal(q.statement.node, n.id, 32)) return false;
  return verify_certificate(a.committee, p, a.scratch.crypto) && verify_certificate(a.committee, q, a.scratch.crypto);
}
#endif

// ---- header bytes ------------------------------------------------------------------------------------------------
// decode_command's STORE_PREFIX case without its events and without taking a span (the caller sets c.events).
template<uint32_t N, uint32_t H>
TC_FN void cbc_decode_store(wire::Reader& r, Command<N,H>& c) {
  zero_fill(c); c.kind = r.u32();
  if (c.kind != STORE_PREFIX) { r.ok = false; return; }
  wire::decode(r, c.node); c.count = r.u32();
  if (c.count > H) { r.ok = false; return; }
  wire::decode(r, c.proof); wire::decode(r, c.proposal);
  decode_reports(r, c.reports); wire::decode(r, c.decision);
  wire::decode(r, c.restart);
  if (c.node.sunset) wire::decode(r, c.sunset);
#if TC_NODISK
  if (c.node.key_epoch) {
    c.key_grant = {}; c.key_grant.validator = c.node.key_validator; c.key_grant.epoch = c.node.key_epoch;
    c.key_grant.purposes = c.node.key_purposes; copy32(c.key_grant.key, c.node.key_pub);
    c.key_grant.length = r.u32();
    if (c.key_grant.length < 2 || c.key_grant.length > sizeof(c.key_grant.signature)) { r.ok = false; return; }
    r.bytes(c.key_grant.signature, c.key_grant.length);
  }
#endif
}
// The decision part of header bytes into p, q (has_dec); the offset of the command part. False: malformed.
template<typename Cert>
TC_FN bool cbc_decision(const uint8_t* b, uint32_t len, Cert& p, Cert& q, uint32_t& has_dec, uint32_t& cmd_off) {
  wire::Reader r{b, len, 0, true}; has_dec = r.u32();
  if (has_dec > 1) return false;
  if (has_dec) { wire::decode(r, p); wire::decode(r, q); }
  cmd_off = r.used; return r.ok;
}
// The node and count of the command part.
TC_FN bool cbc_node(const uint8_t* b, uint32_t len, Node& n, uint32_t& count) {
  wire::Reader r{b, len, 0, true};
  if (r.u32() != STORE_PREFIX) return false;
  wire::decode(r, n); count = r.u32(); return r.ok;
}

// ---- serving: the archive (actor_settle) ----------------------------------------------------------------------------
// The STORE_PREFIX command this validator holds for node `id` (its evidence or settled ring), or null.
template<typename A> __device__ auto cbc_command(const A& a, const uint8_t id[32]) -> decltype(&a.evidence[0]) {
  for (uint32_t i = 0; i < a.evidence_count; ++i) if (a.evidence[i].kind == STORE_PREFIX && equal(a.evidence[i].node.id, id, 32)) return &a.evidence[i];
  for (uint32_t i = 0; i < a.settled_count; ++i) if (a.settled[i].kind == STORE_PREFIX && equal(a.settled[i].node.id, id, 32)) return &a.settled[i];
  return nullptr;
}
// actor_settle, before prune (the tree still holds every newly committed node): each, oldest first, into the archive.
template<typename A> __device__ __noinline__ void cbc_archive(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return;
  auto& C = cbc_of(v); auto& st = cbc_stats(v); const auto& r = a.replica; const auto& tree = r.history;
  constexpr uint32_t B = A::BRANCHES_;
  uint32_t path[B], n = 0, at = find(tree, r.stable.safety.committed);
#if TC_CORE_B_CHAIN
  // CHAIN3: by view (an empty node, which the chained rule decides like any other, has its parent's position).
  while (at < B && n < B && tree.entries[at].node.view > tc_cbc3_arch_view[v] && tree.entries[at].node.view) {
#else
  while (at < B && n < B && tree.entries[at].node.position > C.arch_position && tree.entries[at].node.view) {
#endif
    path[n++] = at; at = find(tree, tree.entries[at].node.parent);
  }
  for (uint32_t k = n; k-- > 0;) {
    const auto& e = tree.entries[path[k]]; const Node& x = e.node;
    C.arch_position = x.position;
#if TC_CORE_B_CHAIN
    tc_cbc3_arch_view[v] = x.view;
#endif
    auto& E = C.arch[C.arch_next % CBC_ARCH];
    E.valid = 0;
#if TC_CB_ARCHIVE_BODY
    E.compact_length = 0;
#endif
    wire::Writer w{E.bytes, CBC_HDR, 0, true};
#if TC_CORE_B_CHAIN
    // CHAIN3 (the heads answer's certificate fields): under the chained rule `decided` is QC(x) for the committed node x and
    // `decided_prepare` the QC CBC_DEPTH views later that decided it (chain_learn); served as that pair, in a DECISION
    // message's order (proof = QC(x), decision = QC(grandchild)). A catching-up peer reads QC(x) from it: the certificate
    // on the newest archived node, which no archived header's justify carries (its child is not committed here yet).
    const auto& dq = r.stable.safety.decided; const auto& dx = r.stable.decided_prepare;
    const bool dec = equal(dq.statement.node, x.id, 32) && dq.statement.phase == PREPARE && dq.statement.view == x.view && dq.count &&
                     dx.statement.phase == PREPARE && dx.statement.view == dq.statement.view + CBC_DEPTH && dx.count;
    w.u32(dec ? 1u : 0u);
    if (dec) { wire::encode(w, dq); wire::encode(w, dx); }
#else
    const bool dec = equal(r.stable.safety.decided.statement.node, x.id, 32) && r.stable.safety.decided.statement.phase == COMMIT &&
                     equal(r.stable.decided_prepare.statement.node, x.id, 32) && r.stable.decided_prepare.statement.phase == PREPARE;
    w.u32(dec ? 1u : 0u);
    if (dec) { wire::encode(w, r.stable.decided_prepare); wire::encode(w, r.stable.safety.decided); }
#endif
    if (const auto* c = cbc_command(a, x.id)) encode_command(w, *c, false);
    else {
      // A node this validator took by its own catch-up: its header's command part, as it was served.
      bool found = false;
      for (uint32_t s = C.head; s != C.tail && !found; ++s) {
        const auto& S = cbc_at(C, s);
        if (S.state != C_FREE && equal(S.id, x.id, 32)) { w.bytes(S.bytes + S.cmd_off, S.len - S.cmd_off); found = true; }
      }
      if (!found) { ++st.arch_missing; continue; }
    }
    if (!w.ok) { ++st.arch_too_big; continue; }
    E.len = w.used; E.span = e.events; E.position = x.position; E.view = x.view; E.count = e.event_count;
    copy32(E.id, x.id); copy32(E.parent, x.parent); copy32(E.history, x.history); E.valid = 1;
    ++C.arch_next; ++st.arch_kept;
  }
}
// The archive entry whose parent is `id` (the node after it), CBC_ARCH if none.
TC_FN uint32_t arch_child(const CbcLane& C, const uint8_t id[32]) {
  for (uint32_t i = 0; i < CBC_ARCH; ++i) if (C.arch[i].valid && equal(C.arch[i].parent, id, 32)) return i;
  return CBC_ARCH;
}
TC_FN uint64_t arch_oldest(const CbcLane& C) {
  uint64_t o = UINT64_MAX;
  for (uint32_t i = 0; i < CBC_ARCH; ++i)
    if (C.arch[i].valid && cbc_header_available(C.arch[i]) && C.arch[i].position < o) o = C.arch[i].position;
  return o;
}
// The ask (kind 69, from a catching-up peer, on its SLOT_JOURNAL to every peer; the transport retransmits it until it
// changes): u32 69 | base id (32) | base position u64 | u32 flags (1: caught up, stop) | u32 n | n x (u32 peer | order
// root (32) | u32 first frame | u32 frames | u64 frames held from the first). The headers after the base, when the base or this archive moved since the
// last answer to that peer (the answer slot is retransmitted meanwhile); and the body this server is asked for.
constexpr uint32_t CBC_ASK_FIXED = 4 + 32 + 8 + 4 + 4, CBC_ASK_ENTRY = 4 + 32 + 4 + 4 + 8 * CBC_MW;
TC_FN bool cbc_bit(const uint64_t* m, uint32_t i) { return i < 64 * CBC_MW && ((m[i >> 6] >> (i & 63)) & 1); }
template<typename A> __device__ __noinline__ void cbc_heads_answer(A& a, uint32_t source, const uint8_t* base, uint64_t base_position) {
  const uint32_t v = a.link.identity; auto& C = cbc_of(v); auto& st = cbc_stats(v);
  auto w = start_message(a, COMMAND_MESSAGE);
  w.u32(CBC_HEADS_KIND); w.bytes(base, 32); const uint32_t count_at = w.used; w.u32(0); w.u32(0);
  uint32_t n = 0, flags = 0, at = arch_child(C, base);
  const uint32_t room = sizeof(a.scratch.encoded) - 64;
  if (at == CBC_ARCH) flags = base_position < arch_oldest(C) ? 1u : 2u;
  else if (!cbc_header_available(C.arch[at])) { flags = 1; ++st.serve_gone; }
  while (at < CBC_ARCH && C.arch[at].valid && cbc_header_available(C.arch[at]) && w.used + 4 + C.arch[at].len <= room) {
    const auto& E = C.arch[at];
    const uint32_t off = w.used + 4;
    w.u32(E.len); w.bytes(E.bytes, E.len);
#if defined(TC_TEST_CBC_LIAR)
    // TEST ONLY: validator TC_TEST_CBC_LIAR serves its first decided header with one bit of its COMMIT certificate's
    // last signature flipped (the decision part's last byte): the asker must refuse the message and take the headers
    // from another peer.
    if (v == uint32_t(TC_TEST_CBC_LIAR) && !st.liar_heads && auth::read32(E.bytes) == 1 && w.ok) {
      uint32_t has = 0, cmd_off = 0;
      if (cbc_decision(E.bytes, E.len, a.scratch.command.proof, a.scratch.command.decision, has, cmd_off) && cmd_off > 8) {
        a.scratch.encoded[off + cmd_off - 1] ^= 1; ++st.liar_heads;
      }
    }
#endif
    (void)off;
    ++n; ++st.served_heads;
    const uint32_t next = (at + 1) % CBC_ARCH;
    if (!C.arch[next].valid || !equal(C.arch[next].parent, E.id, 32)) break;
    at = next;
  }
  // Flag 4: a body asked of this server it cannot serve (its archive has no live span of it, or never had it): the asker
  // moves to another peer at once. Its root after the headers.
  if (C.serve[source].nobody_on) { flags |= 4; w.bytes(C.serve[source].nobody, 32); }
  if (!w.ok) return;
  auth::write32(w.data + count_at, n); auth::write32(w.data + count_at + 4, flags);
  emit(a, ACTOR_SLOTS + CbcDims<A>::H_ + source, w, uint64_t(1) << source);
}
// Tell `source` this server cannot serve the body `root` (the heads answer again, with flag 4), or (root null) that a
// refusal said before no longer holds (it serves that body now).
template<typename A> __device__ void cbc_refuse(A& a, uint32_t source, const uint8_t* root) {
  auto& S = cbc_of(a.link.identity).serve[source];
  if (root) {
    if (S.nobody_on && equal(S.nobody, root, 32)) return;  // said already (the transport resends it)
    copy32(S.nobody, root); S.nobody_on = 1; ++cbc_stats(a.link.identity).nobody_sent;
  } else {
    if (!S.nobody_on || !equal(S.nobody, S.root, 32)) return;
    S.nobody_on = 0;
  }
  cbc_heads_answer(a, source, S.heads_base, S.heads_pos);
}
template<typename A> __device__ __noinline__ bool cbc_ask_take(A& a, uint32_t source, const uint8_t* p, uint32_t len) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS || source >= A::N_ || source >= batch::WIRE_IDS || source == v || len < CBC_ASK_FIXED) return false;
#if TC_CBC_LARGE_BODY_SPARSE
  if (!tc_cbc_out[v][source]) return false;
#endif
  const uint32_t flags = auth::read32(p + 44), n = auth::read32(p + 48);
  if (n > 4 * A::N_ || len != CBC_ASK_FIXED + n * CBC_ASK_ENTRY) return false;
  auto& C = cbc_of(v); auto& st = cbc_stats(v); auto& S = C.serve[source]; ++st.served_asks;
  if (flags & 1) {  // caught up: nothing more for it
    if (S.state || S.heads_next) { S.state = 0; S.heads_next = 0; for (auto& b : S.heads_base) b = 0; transport::erase(a.link, ACTOR_SLOTS + CbcDims<A>::H_ + source); }
    return true;
  }
  const uint8_t* base = p + 4;
  if (!(flags & 2) && (!equal(base, S.heads_base, 32) || S.heads_next != C.arch_next + 1)) {  // flag 2: bodies only (live wants)
    copy32(S.heads_base, base); S.heads_next = C.arch_next + 1; S.heads_pos = auth::read64(p + 36);
    cbc_heads_answer(a, source, base, S.heads_pos);
  }
  const uint8_t* q = nullptr;
  for (uint32_t i = 0; i < n; ++i) if (auth::read32(p + CBC_ASK_FIXED + i * CBC_ASK_ENTRY) == v) { q = p + CBC_ASK_FIXED + i * CBC_ASK_ENTRY + 4; break; }
  if (!q) { S.state = 0; return true; }  // asked for no body here (now)
  const uint8_t* root = q; const uint32_t f = auth::read32(q + 32), fw0 = auth::read32(q + 36), fw = fw0 < CBC_FRAMES ? fw0 : CBC_FRAMES;
  uint64_t held[CBC_MW]; uint32_t top = 0;  // top: 1 + the highest frame offset held (0: none held after f)
  for (uint32_t i = 0; i < CBC_MW; ++i) { held[i] = auth::read64(q + 40 + 8 * i); if (held[i]) top = 64 * i + 64 - __clzll(held[i]); }
  auto same_mask = [&]() { for (uint32_t i = 0; i < CBC_MW; ++i) if (held[i] != S.mask[i]) return false; return true; };
  auto keep_mask = [&]() { for (uint32_t i = 0; i < CBC_MW; ++i) S.mask[i] = held[i]; };
  if (!S.state || !equal(S.root, root, 32)) {
    // A kept set held in the store (a live want), else a decided node's body from the archive.
    for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
      const auto& E = batch::tc_wire[v][k];
      if (E.state != batch::W_HELD || !equal(E.root, root, 32)) continue;
      copy32(S.root, root); S.from_store = 1; S.entry = k; S.entry_gen = E.generation; S.state = 1;
      S.last_f = f; S.last_w = fw; keep_mask(); S.next = S.until = 0; S.gap = S.gap_end = S.gap_f = S.gap_hi = 0;
      cbc_refuse(a, source, nullptr);
      return true;
    }
    S.from_store = 0;
    uint32_t at = CBC_ARCH;
    for (uint32_t i = 0; i < CBC_ARCH; ++i) if (C.arch[i].valid && equal(C.arch[i].history, root, 32)) { at = i; break; }
    if (at == CBC_ARCH) { ++st.serve_unknown; S.state = 0; cbc_refuse(a, source, root); return true; }
    if (!cbc_body_available(C.arch[at])) { ++st.serve_gone; S.state = 0; cbc_refuse(a, source, root); return true; }
    copy32(S.root, root); S.arch = at; S.start = C.arch[at].span.start; S.state = 1; S.last_f = f; S.last_w = fw; S.next = S.until = 0;
    keep_mask(); S.gap = S.gap_end = S.gap_f = S.gap_hi = 0;
    cbc_refuse(a, source, nullptr);
    return true;
  }
  if (S.state == 3) {
    const uint32_t end = f + fw < S.frames ? f + fw : S.frames;
    // Asked again unchanged (the transport's retransmission of the ask): the window's frames it still lacks, again.
    // Asked again unchanged (the transport's retransmission of the ask: nothing arrived since): the first CBC_RESEND frames
    // it still lacks, again; not the whole window (on the rig, a slow receiver's retransmitted asks made the servers resend
    // 256 frames each time: ~32,000 frames for 2-6 bodies). The stream goes on as the next frames arrive.
    if (f == S.last_f && fw == S.last_w && same_mask()) {
      const uint32_t hi = f + CBC_RESEND < S.next ? f + CBC_RESEND : S.next;
      if (f < hi) { S.gap = f; S.gap_end = hi; } else S.next = f < S.frames ? f : S.frames;
      if (S.until < end) S.until = end;
      ++st.windows_resent;
    }
    else {
      if (S.next < f) S.next = f;
      if (S.until < end) S.until = end;
      // Frames it holds after its first missing one, which was sent before them: lost on the way. Resent now, the gaps
      // up to what was sent, not after the stream's end.
      // Only frames below the highest one it holds (frames above it may still be on the way).
      // Each gap once for a given first missing frame (a resend still on the way is not resent at every ask): only gaps
      // above those already scheduled; all of them again once the first missing frame moves, or when the ask comes
      // again unchanged (above).
      if (top && f < S.next) {
        const uint32_t hi = S.next < f + top ? S.next : f + top, from = (S.gap_f == f && S.gap_hi > f) ? S.gap_hi : f;
        if (from < hi) { S.gap = from; S.gap_end = hi; S.gap_f = f; S.gap_hi = hi; }
      }
    }
  }
  S.last_f = f; S.last_w = fw; keep_mask();
  return true;
}
TC_FN void cbc_ready(CbcServe& S, uint32_t total) {
  S.total = total; S.frames = batch::wire_frames(total); S.state = 3;
  S.next = S.last_f < S.frames ? S.last_f : S.frames;
  S.until = S.last_w < S.frames - S.next ? S.next + S.last_w : S.frames;
}
// wire_queue(_slots), the slot free: the next body a peer asked for, gathered from the ring into its buffer (CBGATHER).
template<typename A> __device__ bool cbc_serve_queue(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return false;
  auto& C = cbc_of(v); auto& j = batch::tc_batch;
  if (C.gather_busy) return false;
  for (uint32_t r = 0; r < batch::WIRE_IDS; ++r) {
    auto& S = C.serve[r];
    if (S.state != 1) continue;
    if (S.from_store) {
      auto& B = batch::tc_wire[v][S.entry];
      if (B.generation != S.entry_gen || B.state != batch::W_HELD) { ++cbc_stats(v).serve_gone; S.state = 0; cbc_refuse(a, r, S.root); continue; }
      ++B.pins;  // held while it is gathered and sent (let go when the peer asks for another, or at the end)
      C.gather_busy = 1; C.gather_for = r; S.state = 2; ++cbc_stats(v).gathers;
      batch::wire_job(a, batch::CBANSWER);
      j.wire = &B; j.wire_out = tc_cbc_out[v][r]; j.count = B.admitted;
      TC_POST(j);
      return true;
    }
    const auto& E = C.arch[S.arch];
    if (!E.valid || E.span.start != S.start || !equal(E.history, S.root, 32)) { ++cbc_stats(v).serve_gone; S.state = 0; cbc_refuse(a, r, S.root); continue; }
#if TC_CB_ARCHIVE_BODY
    if (E.compact_length) {
      S.compact_body = E.compact_body;
      cbc_ready(S, E.compact_length);
      ++cbc_stats(v).served_bodies;
      auto& storage = tc_body_archive[v];
      ++storage.served;
      if (!E.span.live()) ++storage.served_after_reuse;
      continue;
    }
#endif
    if (!E.span.live()) { ++cbc_stats(v).serve_gone; S.state = 0; cbc_refuse(a, r, S.root); continue; }
    if (E.count > batch::MAX) { ++cbc_stats(v).arch_too_big; S.state = 0; cbc_refuse(a, r, S.root); continue; }
    C.gather_busy = 1; C.gather_for = r; S.state = 2; ++cbc_stats(v).gathers;
    batch::wire_job(a, batch::CBGATHER);
    j.wire = nullptr; j.wire_src_req = E.span.at; j.wire_out = tc_cbc_out[v][r]; j.count = E.count;
    TC_POST(j);
    return true;
  }
  return false;
}
// The gather job: the node's events (ring slots, contiguous) as one kept-set body (BODY_KEPT: kind, count, offsets,
// indexes, records), as run_answer lays out an answer.
template<typename A> __device__ __noinline__ void run_gather(parallel::GridGroup g) {
  auto& j = batch::tc_batch; const uint32_t R0 = g.rank(), G = g.size(), k = j.count, head = batch::BODY_HEAD + 8 * k;
  const auth::Request* ev = j.wire_src_req;
  if (!R0) j.t[0] = batch::clock_now();
  auto size = [&](uint32_t p) -> uint32_t { const uint32_t l = ev[p].length; return 4 + (l <= sizeof(ev[p].bytes) ? l : 0); };
  batch::block_sums(k, size, j.pos, j.sums, &j.wire_total);
  g.sync();
  uint8_t* out = j.wire_out;
  const bool fits = head + j.wire_total <= batch::WIRE_BODY_CAPACITY;
  for (uint32_t p = R0; fits && p < k; p += G) {
    const uint32_t l = ev[p].length <= sizeof(ev[p].bytes) ? ev[p].length : 0, o = head + j.pos[p];
    auth::write32(out + batch::BODY_HEAD + 4 * p, o); auth::write32(out + batch::BODY_HEAD + 4 * k + 4 * p, p);
    auth::write32(out + o, l);
    for (uint32_t b = 0; b < l; ++b) out[o + 4 + b] = ev[p].bytes[b];
  }
  g.sync();
  if (!R0) {
    auth::write32(out, batch::BODY_KEPT); auth::write32(out + 4, k);
    j.wire_total = fits ? head + j.wire_total : 0;
#if defined(TC_TEST_CBC_LIAR)
    // TEST ONLY: validator TC_TEST_CBC_LIAR serves every third body it gathers with one request byte flipped: the
    // asker's VERIFY must refuse it (its root differs from the id) and fetch the body from another peer.
    { const uint32_t v = j.identity & (batch::WIRE_IDS - 1);
      if (v == uint32_t(TC_TEST_CBC_LIAR) && fits && k && (cbc_stats(v).gathers % 3) == 1) { out[head + 8] ^= 1; ++cbc_stats(v).liar_bodies; } }
#endif
    j.t[1] = batch::clock_now();
#if TC_JOBS_BESIDE
    if (!j.beside) j.phase = batch::READY;  // beside: its kernel releases READY
#else
    j.phase = batch::READY;
#endif
  }
  g.sync();
}
template<typename A> __device__ void cbc_gather_finish(A& a) {
  auto& j = batch::tc_batch; const uint32_t v = a.link.identity; auto& C = cbc_of(v);
  C.gather_busy = 0;
  auto& S = C.serve[C.gather_for];
  if (S.state != 2) return;  // asked for something else meanwhile
  if (S.from_store) {
    auto& B = batch::tc_wire[v][S.entry];
    if (B.generation == S.entry_gen && B.pins) --B.pins;
  } else {
    const auto& E = C.arch[S.arch];
    // The ring passed the span while it was read (head moved past start + size).
    if (!E.valid || E.span.start != S.start || !E.span.live()) {
      ++cbc_stats(v).serve_gone; S.state = 0; cbc_refuse(a, C.gather_for, S.root); return;
    }
  }
  if (!j.wire_total) {
    ++cbc_stats(v).arch_too_big; S.state = 0; cbc_refuse(a, C.gather_for, S.root); return;
  }
#if TC_CB_ARCHIVE_BODY
  S.compact_body = nullptr;
#endif
  cbc_ready(S, j.wire_total);
  ++cbc_stats(v).served_bodies;
}
TC_FN void cbc_gather_abandon(uint32_t v) { auto& C = cbc_of(v); C.gather_busy = 0; if (C.serve[C.gather_for].state == 2) C.serve[C.gather_for].state = 1; }
// bulk_send (each turn, after the protocol frames and the S3 answer): each requester's window of its body's frames.
template<typename A> __device__ void cbc_send(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return;
  auto& C = cbc_of(v); auto& e = a.link; auto& fr = tc_cbc_frame[v]; auto& st = cbc_stats(v);
  const uint8_t bd[16] = "TC/batch/v1";
  for (uint32_t r = 0; r < batch::WIRE_IDS && !e.failed; ++r) {
    auto& S = C.serve[r];
    const uint8_t* body = tc_cbc_out[v][r];
#if TC_CB_ARCHIVE_BODY
    if (S.compact_body) body = S.compact_body;
#endif
    while (S.state == 3 && S.gap < S.gap_end && net::tx_space(e.tx)) {  // the gaps first
      const uint32_t x = S.gap;
      if (x < S.last_f || x >= S.frames || cbc_bit(S.mask, x - S.last_f)) { ++S.gap; continue; }
      uint32_t length = 0;
      if (!transport::encode(fr, body, S.total, S.root, x, e.identity + 1, r + 1, length)) { S.state = 0; break; }
      for (unsigned k = 0; k < 16; ++k) fr.bytes[42 + k] = bd[k];
      if (!net::post(e.tx, fr, length)) break;
      net::submit(e.tx); ++e.sent_frames; ++S.gap; ++st.frames_sent; ++st.gaps_resent;
    }
    while (S.state == 3 && S.next < S.until && net::tx_space(e.tx)) {
      if (S.next >= S.last_f && cbc_bit(S.mask, S.next - S.last_f)) { ++S.next; continue; }  // held there
      uint32_t length = 0;
      if (!transport::encode(fr, body, S.total, S.root, S.next, e.identity + 1, r + 1, length)) { S.state = 0; break; }
      for (unsigned k = 0; k < 16; ++k) fr.bytes[42 + k] = bd[k];
      if (!net::post(e.tx, fr, length)) break;
      net::submit(e.tx); ++e.sent_frames; ++S.next; ++st.frames_sent;
    }
  }
}

// The store entry holding slot S's body: any state (W_PART pinned while it arrives), by its id = the order root.
// Also a batch held here already, of either kind, whose kept set is exactly the node's events: its root is the node's
// order root (the same RFC 6962 tree over the same records in the same order) and its count the node's. A node made of
// one client batch this validator holds is such a case; its fetched copy is dropped at its first frame (held_copy), so
// before this the slot waited on a body that never landed (rig, cut 3 s: frames_dup 66,181, stuck at 6,152; 4.6).
TC_FN uint32_t cbc_entry(uint32_t v, const CbcSlot& S) {
  for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
    const auto& E = batch::tc_wire[v][k];
    if (E.state == batch::W_HELD && E.admitted == S.count && equal(E.root, S.history, 32)) return k;
  }
  for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
    const auto& E = batch::tc_wire[v][k];
    if (E.state == batch::W_FREE || E.kind == batch::BODY_CLIENT) continue;
    if ((E.state == batch::W_PART || E.state == batch::W_EMPTY) &&
        (S.state != C_WANTED || E.source != S.peer)) continue;
    if (equal(E.id, S.history, 32)) return k;
  }
  return batch::WIRE_SLOTS;
}
TC_FN void cbc_unpin(uint32_t v, CbcSlot& S) {
  if (S.entry >= batch::WIRE_SLOTS) return;
  auto& E = batch::tc_wire[v][S.entry];
  if (E.generation == S.entry_gen && E.pins) --E.pins;
  S.entry = batch::WIRE_SLOTS;
}
// ---- catching up ----------------------------------------------------------------------------------------------------
template<typename A> __device__ uint64_t cbc_committed_position(const A& a) {
  const auto& r = a.replica; const uint32_t c = find(r.history, r.stable.safety.committed);
  return c < A::BRANCHES_ ? r.history.entries[c].node.position : 0;
}
// The newest decided node this validator holds or has buffered (what the next header must extend).
template<typename A> __device__ void cbc_tip(A& a, const uint8_t*& id, uint64_t& position, uint64_t& view) {
  auto& C = cbc_of(a.link.identity); const auto& r = a.replica;
  if (C.tail != C.head) { const auto& S = cbc_at(C, C.tail - 1); id = S.id; position = S.position; view = S.view; return; }
  const uint32_t c = find(r.history, r.stable.safety.committed);
  id = r.stable.safety.committed;
  position = c < A::BRANCHES_ ? r.history.entries[c].node.position : 0; view = c < A::BRANCHES_ ? r.history.entries[c].node.view : 0;
}
// The ask: the base the headers must follow, and each body this validator is fetching, by peer, from its first missing
// frame. Queued every drive while catching up; the transport sends it when it changed and retransmits it otherwise.
TC_FN uint32_t cbc_first_missing(const batch::Entry& E);
// The frames held of the store entry `id` from `source` (first missing, the 64 after it).
TC_FN void cbc_held(const batch::Entry& E, uint32_t f, uint64_t* mask) {
  const uint32_t frames = batch::wire_frames(E.total);
  for (uint32_t i = 0; i < CBC_MW; ++i) mask[i] = 0;
  for (uint32_t i = 0; i < 64 * CBC_MW; ++i) { const uint32_t x = f + i; if (x < frames && ((E.present[x >> 6] >> (x & 63)) & 1)) mask[i >> 6] |= uint64_t(1) << (i & 63); }
}
TC_FN void cbc_progress(uint32_t v, const uint8_t id[32], uint32_t source, uint32_t& f, uint64_t* mask) {
  f = 0; for (uint32_t i = 0; i < CBC_MW; ++i) mask[i] = 0;
  for (uint32_t k = 0; k < batch::WIRE_SLOTS; ++k) {
    const auto& E = batch::tc_wire[v][k];
    if (E.state != batch::W_PART || E.source != source || !equal(E.id, id, 32)) continue;
    f = cbc_first_missing(E); cbc_held(E, f, mask);
    return;
  }
}
// flags: 1 nothing more (caught up, no wants); 2 bodies only (live wants, not catching up: no headers wanted).
template<typename A> __device__ void cbc_ask(A& a, bool done = false) {
  const uint32_t v = a.link.identity; auto& C = cbc_of(v); auto& L = batch::tc_wire_lane[v];
  const uint8_t* id; uint64_t position, view; cbc_tip(a, id, position, view);
  auto w = start_message(a, COMMAND_MESSAGE);
  const uint32_t flags_at = w.used + 4 + 32 + 8;
  w.u32(CBC_ASK_KIND); w.bytes(id, 32); w.u64(position); w.u32(0);
  const uint32_t count_at = w.used; w.u32(0); uint32_t n = 0, busy = 0;
  for (uint32_t s = C.head; C.active && s != C.tail && n < A::N_; ++s) {
    const auto& S = cbc_at(C, s);
    if (S.state != C_WANTED) continue;
    w.u32(S.peer); w.bytes(S.history, 32); w.u32(S.first_missing); w.u32(CBC_FRAMES); for (uint32_t i = 0; i < CBC_MW; ++i) w.u64(S.held_mask[i]);
    ++n; busy |= 1u << S.peer;
  }
  // Live wants (batch_wire.cuh want): a kept set a parked reference waits on, one a peer at a time, oldest first.
  for (uint32_t t = 0; t < batch::WANTS && n < 4 * A::N_; ++t) {
    const uint32_t q = (L.want_next + t) % batch::WANTS;
    if (!L.want_live[q]) continue;
    bool held = false;
    for (uint32_t k = 0; k < batch::WIRE_SLOTS && !held; ++k) held = batch::tc_wire[v][k].state == batch::W_HELD && equal(batch::tc_wire[v][k].root, L.want_root[q], 32);
    if (held) { L.want_live[q] = 0; continue; }  // came (or held another way): no longer wanted
    const uint32_t d = L.want_dest[q];
    if (d >= A::N_ || d == v || ((busy >> d) & 1)) continue;
    uint32_t f; uint64_t m[CBC_MW]; cbc_progress(v, L.want_root[q], d, f, m);
    w.u32(d); w.bytes(L.want_root[q], 32); w.u32(f); w.u32(CBC_FRAMES); for (uint32_t i = 0; i < CBC_MW; ++i) w.u64(m[i]);
    ++n; busy |= 1u << d;
  }
  const bool nothing = done || (!C.active && !n);
  if (nothing && C.done_sent) return;  // told already
  C.done_sent = nothing ? 1 : 0;
  auth::write32(w.data + flags_at, nothing ? 1u : (C.active ? 0u : 2u));
  if (!w.ok) return;
  auth::write32(w.data + count_at, n);
  const uint64_t peers = validator_destinations(a) & ~(uint64_t(1) << v);
  if (!equal(C.asked_tip, id, 32)) { copy32(C.asked_tip, id); ++cbc_stats(v).asks_sent; }
  emit(a, SLOT_JOURNAL, w, peers);
}
#if TC_CORE_B_CHAIN
template<typename A> __device__ bool cbc3_should_start(A& a);  // CHAIN3, below
#endif
template<typename A> __device__ void cbc_start(A& a) {
  auto& c = a.catchup; if (c.active) return;
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return;
#if TC_CORE_B_CHAIN
  // CHAIN3: every route in (catchup_start's old triggers too) takes the chained trigger: behind by more than the chain's
  // pending depth AND unable to stage the next node. Otherwise the live way goes on (fetch_parent walks on: actor.cuh).
  if (!cbc3_should_start(a)) return;
  ++cbc3_stats(v).starts; tc_cbc3_dview[v] = 0; tc_cbc3_dec_at[v] = 0;
  for (uint32_t k = 0; k < CBC_SLOTS; ++k) tc_cbc3_tried[v][k] = 0;
#endif
  auto& C = cbc_of(v); auto& st = cbc_stats(v);
  c.active = 1; ++c.activations; c.ignored = 0; c.count = 0; c.stretch = 0;
  a.fetch_pending = 0; transport::erase(a.link, SLOT_FETCH);
  if (a.learned_commit.count) catchup_target(a, a.learned_commit.statement);
  for (uint32_t s = C.head; s != C.tail; ++s) { auto& S = cbc_at(C, s); cbc_unpin(v, S); S.state = C_FREE; S.span = {}; }
  C.active = 1; C.head = C.tail = 0; C.ignored = 0; C.copy_busy = 0; C.done_sent = 0; for (auto& b : C.asked_tip) b = 0;
  ++st.activations; st.start_ns = now_ns(); if (!st.first_start_ns) st.first_start_ns = st.start_ns;
  st.start_position = cbc_committed_position(a);
  cbc_ask(a);
}
TC_FN void cbc_drop_entry(uint32_t v, CbcSlot& S);
// `source` cannot serve the body `root`: a catch-up slot that asked it, and a live want that asked it, move on now.
template<typename A> __device__ void cbc_refused(A& a, uint32_t source, const uint8_t* root) {
  const uint32_t v = a.link.identity; auto& C = cbc_of(v); auto& st = cbc_stats(v); auto& L = batch::tc_wire_lane[v];
  for (uint32_t s = C.head; C.active && s != C.tail; ++s) {
    auto& S = cbc_at(C, s);
    if (S.state != C_WANTED || S.peer != source || !equal(S.history, root, 32)) continue;
    cbc_drop_entry(v, S); S.tried |= 1u << source; S.state = C_HEAD; ++st.nobody_taken;
  }
  for (uint32_t q = 0; q < batch::WANTS; ++q) {
    if (!L.want_live[q] || L.want_dest[q] != source || !equal(L.want_root[q], root, 32)) continue;
    for (uint32_t t = 1; t < A::N_; ++t) {
      const uint32_t d = (source + t) % A::N_;
      if (d != v) { L.want_dest[q] = d; break; }
    }
    ++st.wants_moved;
  }
}
// frame_take (batch_wire.cuh): whether `id` is a decided node's body this validator's catch-up asked for.
TC_FN bool cbc_wanted(uint32_t v, const uint8_t id[32], uint32_t source) {
  const auto& C = cbc_of(v);
  for (uint32_t s = C.head; C.active && s != C.tail; ++s) {
    const auto& S = C.slot[s % CBC_SLOTS];
    if (S.state == C_WANTED && (source == UINT32_MAX || S.peer == source) && equal(S.history, id, 32)) return true;
  }
  return false;
}
#if TC_CBC_LARGE_BODY
// A large buffer must never be occupied by a later body while the oldest
// missing body is waiting on it. The peer assignment and signed order root
// are established before its first frame can reserve the entry.
TC_FN bool cbc_wanted_large(uint32_t v, uint32_t source, const uint8_t id[32]) {
  const auto& C = cbc_of(v);
  for (uint32_t s = C.head; C.active && s != C.tail; ++s) {
    const auto& S = C.slot[s % CBC_SLOTS];
    if (S.state == C_HEAD) return false;
    if (S.state == C_WANTED) return S.peer == source && equal(S.history, id, 32);
  }
  return false;
}
#endif
// kind 70 from `source`: decided headers after `base`. Each is checked (id, link, view, position) and its decision, if it
// carries one (is_decided_proof); a message with a bad certificate or a bad link is refused whole, its sender ignored.
template<typename A> __device__ __noinline__ bool cbc_heads_take(A& a, uint32_t source, const uint8_t* p, uint32_t len) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS || source >= A::N_ || source == v || len < 4 + 32 + 8) return false;
  auto& C = cbc_of(v); auto& st = cbc_stats(v);
  if ((auth::read32(p + 40) & 4) && len >= 44 + 32) cbc_refused(a, source, p + len - 32);
  if (!a.catchup.active || !C.active || ((C.ignored >> source) & 1)) return true;
  ++st.heads_msgs;
  const uint32_t n = auth::read32(p + 36), flags = auth::read32(p + 40);
  if (flags & 1) ++st.heads_gone;
  wire::Reader r{p + 44, len - 44, 0, true};
  auto& cmd = a.scratch.command; uint32_t taken = 0;
  for (uint32_t i = 0; i < n && r.ok; ++i) {
    const uint32_t hl = r.u32();
    if (!r.ok || hl > r.size - r.used || hl > CBC_HDR) { r.ok = false; break; }
    const uint8_t* hb = r.data + r.used; r.used += hl;
    uint32_t has_dec = 0, cmd_off = 0, count = 0; Node x;
    if (!cbc_decision(hb, hl, cmd.proof, cmd.decision, has_dec, cmd_off) || !cbc_node(hb + cmd_off, hl - cmd_off, x, count)) { r.ok = false; break; }
    const uint8_t* tip; uint64_t tip_position, tip_view; cbc_tip(a, tip, tip_position, tip_view);
#if TC_CORE_B_CHAIN
    if (x.view <= tip_view) { ++st.heads_dup; continue; }   // CHAIN3: held already, by view (an empty node keeps its parent's position)
#else
    if (x.position <= tip_position) { ++st.heads_dup; continue; }   // held already (another peer's answer came first)
#endif
    if (C.tail - C.head >= CBC_SLOTS) break;                         // no room: asked again as the buffer drains
    uint8_t id[32]; node_id(a.genesis.id, x, id);
    if (!equal(id, x.id, 32) || x.market != a.replica.stable.safety.market || count > CbcDims<A>::H_) { ++st.heads_bad_link; r.ok = false; break; }
    // Not the next node after this validator's newest (an answer to an older ask, after a refusal moved the tip back):
    // nothing more is taken from this message. A wrong link from a liar is passed over the same way.
    if (!equal(x.parent, tip, 32) || x.view <= tip_view || x.position != tip_position + count) { ++st.heads_dup; break; }
    if (has_dec && !is_decided_proof(a, x, cmd.proof, cmd.decision)) { ++st.heads_refused; r.ok = false; break; }
    auto& S = cbc_at(C, C.tail);
    for (uint32_t b = 0; b < hl; ++b) S.bytes[b] = hb[b];
    S.len = hl; S.cmd_off = cmd_off; S.has_dec = has_dec; S.source = source; S.count = count; S.position = x.position; S.view = x.view;
    copy32(S.id, x.id); copy32(S.parent, x.parent); copy32(S.history, x.history); copy32(S.carried, x.state);
    S.span = {}; S.tried = 0; S.peer = 0; S.entry = batch::WIRE_SLOTS; S.state = C_HEAD; ++C.tail; ++taken; ++st.heads_taken;
  }
  if (!r.ok) {
    // Refused whole: what it added goes too, and nothing more is read from this peer in this catch-up.
    C.tail -= taken; C.ignored |= 1u << source;
    const uint32_t peers = ((1u << A::N_) - 1) & ~(1u << v);
    if ((C.ignored & peers) == peers) C.ignored = 0;  // every peer refused once: each is read again (each message checked anyway)
    for (auto& b : C.asked_tip) b = 0;  // ask again (the others)
  }
  cbc_ask(a);
  return true;
}
// How far the buffer is decided: slots [head, decided) (a header with its own proof, or the newest live decision's node,
// decides it and every header before it).
template<typename A> __device__ uint32_t cbc_decided(const A& a) {
#if TC_CORE_B_CHAIN
  // CHAIN3: the slots to act on (fetch bodies, stage): those the chained predicate decided (views at or below
  // tc_cbc3_dview, cbc3_scan) and the CBC_DEPTH after the newest of them (its child and grandchild: the live rule commits
  // a node only with both in the tree). Nothing while nothing is decided.
  { const auto& C = cbc_of(a.link.identity); const uint64_t dv = tc_cbc3_dview[a.link.identity & (batch::WIRE_IDS - 1)];
    uint32_t d = C.head;
    for (uint32_t s = C.head; s != C.tail; ++s) if (C.slot[s % CBC_SLOTS].view <= dv) d = s + 1;
    if (d == C.head) return d;
    return C.tail - d < CBC_DEPTH ? C.tail : d + uint32_t(CBC_DEPTH); }
#endif
  const auto& C = cbc_of(a.link.identity); uint32_t d = C.head;
  for (uint32_t s = C.head; s != C.tail; ++s) {
    const auto& S = C.slot[s % CBC_SLOTS];
    if (S.has_dec || (a.learned_commit.count && equal(a.learned_commit.statement.node, S.id, 32))) d = s + 1;
  }
  return d;
}
// The first frame of slot S's body not held yet (0 before any arrived).
TC_FN uint32_t cbc_first_missing(const batch::Entry& E) {
  const uint32_t frames = batch::wire_frames(E.total);
  for (uint32_t w = 0; w < (frames + 63) / 64; ++w) {
    const uint64_t m = E.present[w];
    if (~m) { const uint32_t f = 64 * w + __ffsll(~m) - 1; return f < frames ? f : frames; }
  }
  return frames;
}
// Let go of slot S's store entry (its pin and the entry itself: a partial or refused body). Before, the callers unpinned
// first, which forgot the entry, so nothing was dropped (a refused body stayed W_EMPTY until evicted).
TC_FN void cbc_drop_entry(uint32_t v, CbcSlot& S) {
  if (S.entry < batch::WIRE_SLOTS) {
    auto& E = batch::tc_wire[v][S.entry];
    const bool owns = E.generation == S.entry_gen && E.source == S.peer;
    cbc_unpin(v, S);
    if (owns && !E.pins && (E.state == batch::W_PART || E.state == batch::W_EMPTY)) {
      E.state = batch::W_FREE;
      ++E.generation;
    }
  }
  S.entry = batch::WIRE_SLOTS;
}
// Bodies: one in flight from each peer (its frames come in windows: cbc_ask, cbc_ask_take); a held one goes on to its
// copy. Retry another peer after a verification failure or a quiet window without any new frames.
template<typename A> __device__ void cbc_bodies(A& a) {
  const uint32_t v = a.link.identity; auto& C = cbc_of(v); auto& st = cbc_stats(v);
  const uint32_t d = cbc_decided(a); uint32_t busy = 1u << v, completed = 0;
  const uint64_t now = now_ns();
  ++st.dbg_drives;
  if (C.head != C.tail) {  // diagnostic: the oldest slot's state and its entry's
    const auto& S0 = cbc_at(C, C.head); st.dbg_slot = S0.state | (uint64_t(S0.peer) << 8) | (uint64_t(d - C.head) << 16);
    const uint32_t k0 = cbc_entry(v, S0);
    if (k0 < batch::WIRE_SLOTS) { const auto& E0 = batch::tc_wire[v][k0]; st.dbg_entry = E0.state | (uint64_t(E0.source) << 8) | (uint64_t(E0.kind) << 16);
      st.dbg_missing = S0.first_missing; st.dbg_received = E0.received; st.dbg_frames = batch::wire_frames(E0.total); }
    else st.dbg_entry = 0xff;
  }
  for (uint32_t s = C.head; s != d; ++s) { const auto& S = cbc_at(C, s); if (S.state == C_WANTED) busy |= 1u << S.peer; }
  for (uint32_t s = C.head; s != d && s != C.head + CBC_SLOTS; ++s) {
    auto& S = cbc_at(C, s);
#if TC_CORE_B_CHAIN
    // CHAIN3: an empty node (the chained rule proposes them to finish a three-chain) has no body: nothing to ask or copy.
    if (S.state == C_HEAD && !S.count) { S.span = {}; S.state = C_COPIED; ++cbc3_stats(v).empty_slots; continue; }
#endif
    if (S.state == C_HEAD) {  // held here already (a batch of exactly its events): nothing to ask
      const uint32_t k = cbc_entry(v, S);
      if (k < batch::WIRE_SLOTS && batch::tc_wire[v][k].state == batch::W_HELD && batch::tc_wire[v][k].admitted == S.count &&
          equal(batch::tc_wire[v][k].root, S.history, 32)) {
        auto& E = batch::tc_wire[v][k]; ++E.pins; S.entry = k; S.entry_gen = E.generation;
        S.state = C_HELD; ++st.bodies_held; ++st.bodies_local; continue;
      }
    }
    if (S.state == C_WANTED) {
      const uint32_t k = cbc_entry(v, S);
      if (k < batch::WIRE_SLOTS) {
        auto& E = batch::tc_wire[v][k];
        if (S.entry != k || S.entry_gen != E.generation) {
          cbc_unpin(v, S);
          ++E.pins; S.entry = k; S.entry_gen = E.generation;
          S.progress_frames = 0;
        }
        if (E.state == batch::W_HELD && E.admitted == S.count && equal(E.root, S.history, 32)) {
          S.state = C_HELD; ++st.bodies_held; ++completed; st.last_body_ns = now; busy &= ~(1u << S.peer); continue;
        }
        if (E.state == batch::W_EMPTY || E.state == batch::W_HELD) {
          ++st.bodies_bad; cbc_drop_entry(v, S); S.tried |= 1u << S.peer; busy &= ~(1u << S.peer);
          S.state = C_HEAD;
        } else if (E.state == batch::W_PART) {
          if (E.received > S.progress_frames) {
            S.progress_frames = E.received; S.progress_ns = now; S.stall = 0;
          }
          S.first_missing = cbc_first_missing(E);
          cbc_held(E, S.first_missing, S.held_mask);
        }
      }
    }
    if (S.state == C_HEAD) {
      // Store room: bodies asked, held or being copied each pin a store entry (16), and the pool's client batches are
      // needed too. At most CBC_COPIES of them at once, except the oldest slot not copied yet, which the next staging
      // waits on (m4c-1m: twelve later bodies held, the oldest never landed: store_full, stuck at 665,608).
      uint32_t pinned = 0; bool oldest = true;
      for (uint32_t t = C.head; t != s; ++t) {
        const uint32_t x = cbc_at(C, t).state;
        if (x == C_WANTED || x == C_HELD || x == C_COPYING) ++pinned;
        if (x == C_HEAD || x == C_WANTED || x == C_HELD || x == C_COPYING) oldest = false;
      }
      if (!oldest && pinned >= CBC_COPIES) { ++st.ahead_held; continue; }
      uint32_t p = A::N_;
      for (uint32_t t = 0; t < A::N_ && p == A::N_; ++t) {
        const uint32_t q = (C.rr + t) % A::N_;
        if (!((busy >> q) & 1) && !((C.ignored >> q) & 1) && !((S.tried >> q) & 1)) p = q;
      }
      if (p == A::N_ && S.tried) { S.tried = 0; continue; }  // every peer tried: each again (next drive)
      if (p == A::N_) continue;                              // every peer busy with an earlier body
      ++C.rr; S.peer = p; S.state = C_WANTED; S.first_missing = 0; S.stall = 0;
      S.progress_frames = 0; S.progress_ns = now;
      for (auto& m : S.held_mask) m = 0;
      S.entry = batch::WIRE_SLOTS; busy |= 1u << p; ++st.bodies_wanted;
    }
  }
  for (uint32_t s = C.head; s != d; ++s) {
    auto& S = cbc_at(C, s);
    if (S.state != C_WANTED) continue;
    if (S.entry < batch::WIRE_SLOTS) {
      const auto& E = batch::tc_wire[v][S.entry];
      if (E.generation == S.entry_gen && (E.state == batch::W_DONE || E.state == batch::W_JOB)) continue;
    }
    const bool timed_out = now - S.progress_ns >= CBC_BODY_RETRY_NS;
    if (!timed_out && (S.progress_frames || (S.stall += completed) < 3)) continue;
    cbc_drop_entry(v, S); S.tried |= 1u << S.peer; S.state = C_HEAD; ++st.bodies_reassigned;
    if (timed_out) ++C.bodies_timed_out;
  }
}
// wire_queue(_slots): the oldest held body copied into a fresh span of this validator's ring (CBCOPY, run_copy).
template<typename A> __device__ bool cbc_queue(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return false;
  auto& C = cbc_of(v); auto& j = batch::tc_batch;
  if (!C.active || C.copy_busy) return false;
  uint32_t copied = 0;
  for (uint32_t s = C.head; s != C.tail; ++s) {
    auto& S = cbc_at(C, s);
    if (S.state == C_COPIED) { if (++copied >= CBC_COPIES) return false; continue; }
    if (S.state != C_HELD) continue;
    if (S.entry >= batch::WIRE_SLOTS) { S.state = C_HEAD; return false; }
    auto& E = batch::tc_wire[v][S.entry];
    if (E.generation != S.entry_gen || E.state != batch::W_HELD) { S.entry = batch::WIRE_SLOTS; S.state = C_HEAD; return false; }
    // The span is taken through an actor-resident span (the ring is found by the span's address), then kept in the slot.
    auto& tmp = a.catchup.parsed.events;
    if (!events_fresh(tmp, S.count)) return false;  // the ring is full of held events: later
    S.span = tmp; tmp = {};
    auto& run = j.runs[0];
    run.dst = S.span.at; run.entry = &E; run.from = 0; run.count = S.count; run.slot = S.entry; run.first = 0;
    run.generation = E.generation; run.span = S.span; run.lnum = 0; run.lslot = 0;
    j.wire_runs = 1; j.run_start[0] = 0; j.run_start[1] = S.count;
    C.copy_busy = 1; C.copy_slot = s; C.copy_gen = S.position; S.state = C_COPYING;
    batch::wire_job(a, batch::CBCOPY); j.wire = nullptr; TC_POST(j);
    return true;
  }
  return false;
}
template<typename A> __device__ void cbc_copy_finish(A& a) {
  const uint32_t v = a.link.identity; auto& C = cbc_of(v); auto& st = cbc_stats(v);
  C.copy_busy = 0;
  if (!C.active) return;
  auto& S = cbc_at(C, C.copy_slot);
  if (S.state != C_COPYING || S.position != C.copy_gen) return;
  cbc_unpin(v, S); S.state = C_COPIED; ++st.copies; st.copy_orders += S.count;
}
TC_FN void cbc_copy_abandon(uint32_t v) {
  auto& C = cbc_of(v); C.copy_busy = 0;
  auto& S = cbc_at(C, C.copy_slot); if (S.state == C_COPYING) { S.span = {}; S.state = C_HELD; }
}
// Every slot at or below the committed position that is executed: let go (its span, its entry).
template<typename A> __device__ void cbc_retire(A& a) {
  const uint32_t v = a.link.identity; auto& C = cbc_of(v); auto& st = cbc_stats(v); const auto& L = lane_of(v);
  const uint64_t committed = cbc_committed_position(a);
#if TC_CORE_B_CHAIN
  // CHAIN3: committed by view (an empty node has its parent's position, so a position test would let an undecided empty
  // slot go); executed by position (an empty node is not executed: its position is its parent's).
  const uint32_t cat = find(a.replica.history, a.replica.stable.safety.committed);
  const uint64_t committed_view = cat < A::BRANCHES_ ? a.replica.history.entries[cat].node.view : 0;
#endif
  while (C.head != C.tail) {
    auto& S = cbc_at(C, C.head);
#if TC_CORE_B_CHAIN
    if (S.view > committed_view || S.position > L.executed_position || S.state == C_COPYING) break;
#else
    if (S.position > committed || S.position > L.executed_position || S.state == C_COPYING) break;
#endif
    if (S.state == C_NODE || S.state == C_DECISION) { ++st.nodes_executed; st.orders_executed += S.count; }
    cbc_unpin(v, S); S.span = {}; S.state = C_FREE; ++C.head;
  }
}
#if TC_CORE_B_CHAIN
// ==== CHAIN3: the chained branch of the catch-up ===========================
// The QC on buffered slot s's node, into `out`: the justify of the header after it (its proof: QC(parent) = QC(s), the
// buffer links each header to the one before), else the pair slot s itself carries (proof = QC(s): the server's
// `decided` when it committed s), else a certificate learned live on that node (a proposal's justify, a certificate
// message, a decision). Not verified here: the predicate (chain_headers_decide) and the live rule (chain_learn) verify.
template<typename A, typename Cert> __device__ bool cbc3_qc_of(A& a, const CbcLane& C, uint32_t s, Cert& out, Cert& spare) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
  const CbcSlot& S = C.slot[s % CBC_SLOTS];
  auto mine = [&](const Cert& q) { return q.count && q.statement.phase == PREPARE && q.statement.view == S.view && equal(q.statement.node, S.id, 32); };
  if (s + 1 != C.tail) {
    const CbcSlot& X = C.slot[(s + 1) % CBC_SLOTS];
    wire::Reader r{X.bytes + X.cmd_off, X.len - X.cmd_off, 0, true};
    if (r.u32() == STORE_PREFIX) { wire::decode(r, tc_cbc3_n[v][2]); (void)r.u32(); wire::decode(r, out); if (r.ok && mine(out)) return true; }
  }
  if (S.has_dec) {
    uint32_t h = 0, off = 0;
    if (cbc_decision(S.bytes, S.len, out, spare, h, off) && h && mine(out)) { ++cbc3_stats(v).carried_taken; return true; }
  }
  const Cert* live[4] = {&a.learned_prepare, &a.decision_prepare, &a.learned_commit, &a.replica.stable.safety.prepared};
  for (uint32_t i = 0; i < 4; ++i) if (mine(*live[i])) { cbc_copy(out, *live[i]); return true; }
  return false;
}
// The chained predicate over the buffer (the commit rule read from headers, chain_headers_decide, selftested by
// tc_consensus_chain_proof): slot s is decided when slots s+1 and s+2 hold its child and grandchild (the buffer links each
// header to the one before), of views v, v+1, v+2, and QC(s), QC(s+1), QC(s+2) all verify. Every slot before it is
// decided with it. At most two evaluations (three certificate checks each) a drive.
template<typename A> __device__ __noinline__ void cbc3_scan(A& a) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
  auto& C = cbc_of(v); auto& st3 = cbc3_stats(v);
  using Cert = decltype(a.scratch.command.proof);
  auto& Q = tc_cbc3_q<Cert>[v]; auto& Nn = tc_cbc3_n[v];
  uint32_t budget = 2;
  for (uint32_t s = C.head; s != C.tail && s + 1 != C.tail && s + 2 != C.tail && budget; ++s) {
    const CbcSlot& S0 = cbc_at(C, s); const CbcSlot& S1 = cbc_at(C, s + 1); const CbcSlot& S2 = cbc_at(C, s + 2);
    if (S0.view <= tc_cbc3_dview[v]) continue;
    if (S1.view != S0.view + 1 || S2.view != S1.view + 1) continue;   // not a three-chain of consecutive views
    if (tc_cbc3_tried[v][s % CBC_SLOTS] == C.tail + 1) continue;      // failed with these headers: again when more come
    // QC(s) and QC(s+1): the justifies of slots s+1 and s+2; QC(s+2) from wherever it is held.
    if (!cbc3_qc_of(a, C, s, Q[0], Q[3]) || !cbc3_qc_of(a, C, s + 1, Q[1], Q[3]) || !cbc3_qc_of(a, C, s + 2, Q[2], Q[3])) continue;
    uint32_t c0 = 0, c1 = 0, c2 = 0;
    if (!cbc_node(S0.bytes + S0.cmd_off, S0.len - S0.cmd_off, Nn[0], c0) || !cbc_node(S1.bytes + S1.cmd_off, S1.len - S1.cmd_off, Nn[1], c1) ||
        !cbc_node(S2.bytes + S2.cmd_off, S2.len - S2.cmd_off, Nn[2], c2)) { tc_cbc3_tried[v][s % CBC_SLOTS] = C.tail + 1; continue; }
    --budget; ++st3.predicate_tries;
    if (chain_headers_decide(a.committee, a.replica.history.genesis, a.genesis.id, Nn[0], Q[0], Nn[1], Q[1], Nn[2], Q[2], a.scratch.crypto)) {
      tc_cbc3_dview[v] = S0.view; ++st3.predicate_ok;
    } else { tc_cbc3_tried[v][s % CBC_SLOTS] = C.tail + 1; ++st3.predicate_no; }
  }
}
// Behind by more than the chain's normal pending depth: the newest verified decision names a node this validator does
// not hold, more than CBC_DEPTH + 1 views past its committed node. (A follower that holds every node up to the one before
// the decided node g, the newest proposal of g still coming, has committed g's great-grandparent: CBC_DEPTH + 1 views
// below g when the views are consecutive. That is the chain's normal lag, not a reason to stop voting.)
template<typename A> __device__ bool cbc3_behind(const A& a) {
  const auto& r = a.replica;
  if (!a.learned_commit.count || find(r.history, a.learned_commit.statement.node) < A::BRANCHES_) return false;
  const uint32_t at = find(r.history, r.stable.safety.committed);
  if (at >= A::BRANCHES_) return false;
  return a.learned_commit.statement.view > r.history.entries[at].node.view + CBC_DEPTH + 1;
}
// Unable to stage the next node: the tree is full, or nothing this validator holds moved since a verified decision
// newer than the one it had when its newest node was stored (the chain decided on while it stored nothing: the node
// after its newest is not coming by the live way). Event-driven by decisions: no timer.
template<typename A> __device__ void cbc3_track(const A& a) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1); const auto& tree = a.replica.history;
  uint64_t tip = 0; for (uint32_t i = 0; i < tree.count && i < A::BRANCHES_; ++i) if (tree.entries[i].node.view > tip) tip = tree.entries[i].node.view;
  if (tip != tc_cbc3_tip_view[v]) { tc_cbc3_tip_view[v] = tip; tc_cbc3_tip_dec[v] = a.learned_commit.count ? a.learned_commit.statement.view : 0; }
}
template<typename A> __device__ bool cbc3_stuck(const A& a) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
  if (a.replica.history.count >= A::BRANCHES_) { ++cbc3_stats(v).tree_full_seen; return true; }
  return a.learned_commit.count && a.learned_commit.statement.view > tc_cbc3_tip_dec[v];
}
template<typename A> __device__ void cbc3_walk_declined(A& a) { ++cbc3_stats(a.link.identity).walk_declined; }
// The chained trigger (every route into the catch-up: cbc_drive's own and catchup_start's): behind AND stuck.
template<typename A> __device__ bool cbc3_should_start(A& a) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
  cbc3_track(a);
  if (!cbc3_behind(a)) return false;
  ++cbc3_stats(v).behind_seen;
  if (!cbc3_stuck(a)) return false;
  ++cbc3_stats(v).stuck_seen;
  return true;
}
// The decision the newest staged slot's certificate gives (the live rule's own step, staged as a DECISION message:
// proof = QC(g), decision = QC(P), evaluate -> chain_learn on nodes held in the tree): P the newest staged slot, its
// parent and grandparent g staged and g not committed, of consecutive views. True: staged or waiting (the turn ends).
template<typename A, typename Admission> __device__ __noinline__ bool cbc3_decide(A& a, Admission admission, uint32_t s, bool& acted) {
  const uint32_t v = a.link.identity & (batch::WIRE_IDS - 1);
  auto& C = cbc_of(v); auto& st = cbc_stats(v); auto& st3 = cbc3_stats(v); auto& r = a.replica;
  acted = false;
  if (s == C.head || s - C.head < 3) return false;
  const uint32_t sp = s - 1;
  const CbcSlot& P = cbc_at(C, sp); const CbcSlot& M = cbc_at(C, sp - 1); const CbcSlot& G = cbc_at(C, sp - 2);
  if (P.state != C_NODE || M.state != C_NODE || G.state != C_NODE) return false;
  if (P.view != M.view + 1 || M.view != G.view + 1 || tc_cbc3_dec_at[v] == P.view) return false;
  auto& command = a.scratch.command;
  zero_fill(command); command.kind = DECISION;
  using Cert = decltype(a.scratch.command.proof);
  if (!cbc3_qc_of(a, C, sp, command.decision, tc_cbc3_q<Cert>[v][3]) || !cbc3_qc_of(a, C, sp - 2, command.proof, tc_cbc3_q<Cert>[v][3])) return false;
  acted = true;
  const auto result = stage(r, a.genesis, a.committee, command, LOCAL, a.scratch, admission);
  if (result == WAITING_FOR_GPU || result == WAITING_FOR_IO) { acted = false; return true; }
  tc_cbc3_dec_at[v] = P.view;
  if (result == STAGED || result == NO_CHANGE) {
    for (uint32_t k = C.head; k != sp - 1; ++k) if (cbc_at(C, k).state == C_NODE) cbc_at(C, k).state = C_DECISION;
    ++st.decisions_staged; ++st3.decisions_staged;
    return result == STAGED;
  }
  ++st3.decisions_refused;  // refused by the live rule (counted): a later certificate (or the live path) commits it
  return false;
}
#endif
// One step of a catch-up a turn. True: something was staged or waits (the turn ends); false: drive goes on (it signs
// nothing while a.catchup.active: drive returns before votes, proposals and timeouts).
template<typename A, typename Admission> __device__ __noinline__ bool cbc_drive(A& a, Admission admission) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return false;
  auto& C = cbc_of(v); auto& st = cbc_stats(v); auto& c = a.catchup; auto& r = a.replica; const auto& L = lane_of(v);
  constexpr uint32_t B = A::BRANCHES_;
  if (!c.active) {  // live wants (bodies only), windowed; nothing to build when no want is live and "done" was told
    bool any = !C.done_sent;
    for (uint32_t q = 0; q < batch::WANTS && !any; ++q) any = batch::tc_wire_lane[v].want_live[q] != 0;
    if (any) cbc_ask(a);
  }
  if (!c.active) {
    // The rule's own trigger (beside catchup_start's): a verified decision of a node this validator lacks, two views
    // past its committed node, or one view right after a catch-up ended there (the proposal in flight then was not taken).
    if (!a.learned_commit.count || r.stable.halted || C.failed) return false;
#if TC_CORE_B_CHAIN
    // CHAIN3: the chained trigger (cbc3_should_start, in cbc_start). The unchained one (a decision two views past the
    // committed node) fires at the chained rule's normal distance of the newest decided node from the tip.
    cbc_start(a);
#else
    const uint32_t at = find(r.history, r.stable.safety.committed);
    if (at >= B || find(r.history, a.learned_commit.statement.node) < B) return false;
    const auto& cn = r.history.entries[at].node; const uint64_t lv = a.learned_commit.statement.view;
    if (lv > cn.view + 1 || (lv > cn.view && st.exits && C.exited_at_position == cn.position)) cbc_start(a);
#endif
    if (!c.active) return false;
  }
  if (C.failed) return false;
  if (a.learned_commit.count) catchup_target(a, a.learned_commit.statement);
  cbc_retire(a);
#if TC_CORE_B_CHAIN
  // CHAIN3: decide what the buffer proves (the chained predicate), then leave once no decided slot is left uncommitted,
  // every committed node is executed and this validator is no longer behind by more than the pending depth (the
  // trigger's own test): the newest nodes, which no peer has archived yet, come the live way (proposals, fetches; nodes
  // staged here stay in the tree). Slots still buffered (undecided) are let go.
  cbc3_scan(a);
  {
    const uint32_t at = find(r.history, r.stable.safety.committed); const uint64_t dv = tc_cbc3_dview[v & (batch::WIRE_IDS - 1)];
    bool left = false;
    for (uint32_t s = C.head; s != C.tail && !left; ++s) left = cbc_at(C, s).view <= dv;
    if (at < B && !left && L.q_head == L.q_tail && !L.exec_busy && !cbc3_behind(a)) {
      for (uint32_t s = C.head; s != C.tail; ++s) { auto& X = cbc_at(C, s); if (X.state == C_COPYING) return false; }
      for (uint32_t s = C.head; s != C.tail; ++s) { auto& X = cbc_at(C, s); cbc_unpin(v, X); X.span = {}; X.state = C_FREE; ++cbc3_stats(v).slots_dropped; }
      C.head = C.tail;
      if (r.history.entries[at].node.view < c.target_view) ++cbc3_stats(v).exits_near;
      c.target_view = r.history.entries[at].node.view;  // the unchained exit test below then holds
    }
  }
#endif
  // Caught up: the committed node is the newest decision verified, every committed node executed, nothing buffered.
  {
    const uint32_t at = find(r.history, r.stable.safety.committed);
    if (at < B && C.head == C.tail && L.q_head == L.q_tail && !L.exec_busy && r.history.entries[at].node.view >= c.target_view) {
      c.active = 0; C.active = 0; ++c.exits; ++st.exits;
      cbc_ask(a, true);  // to every peer: caught up (they stop sending to it); retransmitted by the transport, as any ask
      a.fetch_pending = 0; transport::erase(a.link, SLOT_FETCH);
      st.exit_ns = now_ns(); if (!st.first_exit_ns) st.first_exit_ns = st.exit_ns; st.busy_ns += st.exit_ns - st.start_ns;
      st.exit_position = r.history.entries[at].node.position; C.exited_at_position = st.exit_position;
      return false;
    }
  }
  cbc_bodies(a);
  cbc_ask(a);
  // The next node to stage: the oldest buffered slot not staged yet.
  uint32_t s = C.head;
  while (s != C.tail && (cbc_at(C, s).state == C_NODE || cbc_at(C, s).state == C_DECISION)) ++s;
#if TC_CORE_B_CHAIN
  // CHAIN3: the newest staged slot's certificate, as the live rule takes it (cbc3_decide), before the next node is staged:
  // the next node's carried result is of a node its leader had decided, which that certificate (its justify) decides.
  { bool acted = false; const bool waits = cbc3_decide(a, admission, s, acted); if (acted || waits) return waits; }
  if (false)
#endif
  // A node staged whose decision is next (its own proof, or the newest live decision's).
  {
    const uint32_t prev = s == C.head ? UINT32_MAX : s - 1;
    if (prev != UINT32_MAX) {
      auto& P = cbc_at(C, prev);
      const bool live = a.learned_commit.count && a.decision_prepare.count && equal(a.learned_commit.statement.node, P.id, 32) &&
                        equal(a.decision_prepare.statement.node, P.id, 32);
      if (P.state == C_NODE && (P.has_dec || live) && find(r.history, P.id) < B) {
        auto& command = a.scratch.command;
        zero_fill(command); command.kind = DECISION;
        if (P.has_dec) { uint32_t h = 0, off = 0; cbc_decision(P.bytes, P.len, command.proof, command.decision, h, off); }
        else { command.proof = a.decision_prepare; command.decision = a.learned_commit; }
        const auto result = stage(r, a.genesis, a.committee, command, LOCAL, a.scratch, admission);
        if (result == STAGED || result == NO_CHANGE) { P.state = C_DECISION; ++st.decisions_staged; return result == STAGED; }
        if (result == WAITING_FOR_GPU || result == WAITING_FOR_IO) return true;
        ++st.stage_rejected; P.state = C_DECISION;  // refused by decide(): counted; the live path (or a later decision) commits it
        return false;
      }
    }
  }
  if (s == C.tail) return false;
  auto& S = cbc_at(C, s);
  if (s >= cbc_decided(a) || S.state != C_COPIED) return false;          // not decided yet, or its body not copied yet
  if (L.q_head != L.q_tail || L.exec_busy) return false;                 // every committed node executed first
  if (find(r.history, S.parent) == B) {
    // Its parent is neither committed nor staged: committed by another route past it? Then let it go (cbc_retire).
#if TC_CORE_B_CHAIN
    { const uint32_t ca = find(r.history, r.stable.safety.committed);  // CHAIN3: by view (empty nodes share positions)
      if (ca < B && S.view <= r.history.entries[ca].node.view) { S.state = C_DECISION; return false; } }
#else
    if (S.position <= cbc_committed_position(a)) { S.state = C_DECISION; return false; }
#endif
    return false;
  }
  // The result it carries must be one this validator computed (a quorum of its voters computed it): else this
  // validator's execution differs from theirs. Fatal, as a live result mismatch is: it never votes again.
  ++st.digests_checked;
#if TC_CORE_B_CHAIN
  // CHAIN3: under the chained rule a node is staged before it is decided (it completes its ancestors' three-chain), and it
  // carries the newest result its leader computed, of a node that leader had decided: cbc3_decide has staged what its
  // justify decides and every committed node is executed, so the result is normally here. If it is not (a leader that
  // proposed on a timeout certificate's highest certificate may have decided more than its justify shows), it waits:
  // counted, never staged without it; a divergence shows in the live result votes after the catch-up.
  if (!result_find(L, S.carried)) { ++cbc3_stats(v).carried_missing; return false; }
  if (!S.count) {  // an empty node: its order root is the empty tree's (the ORDER job's root over no events)
    uint8_t empty[32]; proposal::empty_root(empty);
    if (!equal(empty, S.history, 32)) { ++st.stage_rejected; C.ignored |= 1u << S.source;
      for (uint32_t k = s; k != C.tail; ++k) { auto& X = cbc_at(C, k); cbc_unpin(v, X); X.span = {}; X.state = C_FREE; }
      C.tail = s; for (auto& b : C.asked_tip) b = 0; return false; }
  }
#else
  if (!result_find(L, S.carried)) {
    ++st.digest_mismatch; C.failed = 1; rv_diverge(v, S.position, 1); return false;
  }
#endif
  auto& command = a.scratch.command;
  wire::Reader rd{S.bytes + S.cmd_off, S.len - S.cmd_off, 0, true};
  cbc_decode_store(rd, command);
  if (!rd.end() || command.count != S.count || !equal(command.node.id, S.id, 32)) { ++st.stage_rejected; C.failed = 1; return false; }
  command.events = S.span;
  order_put(lane_of(v), S.id, S.history);  // its order root: the VERIFY job's root over these very records (== node.history)
  const auto result = stage(r, a.genesis, a.committee, command, LOCAL, a.scratch, admission);
  if (result == STAGED || result == NO_CHANGE) { S.state = C_NODE; ++st.nodes_staged; return result == STAGED; }
  if (result == WAITING_FOR_GPU || result == WAITING_FOR_IO) return true;
  // Refused by the replica (a proposal signature, a justify certificate: fields the node id does not bind): the
  // headers from here are dropped, their sender ignored, and asked again from the others.
  ++st.stage_rejected; C.ignored |= 1u << S.source;
  for (uint32_t k = s; k != C.tail; ++k) { auto& X = cbc_at(C, k); cbc_unpin(v, X); X.span = {}; X.state = C_FREE; }
  C.tail = s; for (auto& b : C.asked_tip) b = 0;
  return false;
}
// publish_output: a vote sent (counted once this validator has caught up at least once).
template<typename A> __device__ void cbc_vote_sent(A& a) {
  const uint32_t v = a.link.identity;
  if (v < batch::WIRE_IDS && cbc_stats(v).exits && !a.catchup.active) ++cbc_stats(v).votes_after_exit;
}
// actor_ring_init: the buffered slots' spans are held.
template<typename A> __device__ void cbc_ring_sets(A& a) {
  const uint32_t v = a.link.identity;
  if (v >= batch::WIRE_IDS) return;
  ring_add_set(a.ring, &cbc_of(v).slot[0].span, sizeof(CbcSlot), CBC_SLOTS, nullptr);
}
}  // namespace tc::consensus::coreb
#endif
