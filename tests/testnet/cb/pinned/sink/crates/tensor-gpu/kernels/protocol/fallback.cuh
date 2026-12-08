#pragma once
#include "checkpoint.cuh"

namespace tc::consensus {
// Fallback, the Falcon-only regime, the fallback point and the stop (spec
// 2.5, 2.6, 2.11). The
// messages are in restart.cuh; the FALLBACK record's evaluation is here.

// ---- Placing nodes the reports name -------------------------------------------
// What a verifier can show about two nodes from what it holds: its history
// tree (back to Pm since the retention of the fallback build) and the headers
// the restart reports carry (their certificates' headers and every named
// node). Views strictly grow from a parent to its child, so walking down from
// the node of the higher view either meets the other node at its view (one
// chain) or passes its view without meeting it (two branches).
enum Placement : uint32_t { SAME_NODE, ONE_CHAIN, TWO_BRANCHES, NOT_SHOWN };
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
TC_FN const Node* known_header(const History<R,S,H,B>& tree, const RestartSet<N>& set, const uint8_t id[32]) {
  if (equal(tree.genesis.id, id, 32)) return &tree.genesis;
  auto at = find(tree, id);
  if (at < B) return &tree.entries[at].node;
  for (unsigned r = 0; r < set.count && r < N; ++r) {
    const auto& report = set.reports[r];
    for (unsigned i = 0; i < report.certificate.header_count && i < RESTART_HEADERS; ++i)
      if (equal(report.certificate.headers[i].id, id, 32)) return &report.certificate.headers[i];
    for (unsigned i = 0; i < report.certificate.count && i < N; ++i)
      if (equal(report.certificate.checkpoints[i].node.id, id, 32)) return &report.certificate.checkpoints[i].node;
    if (report.own_valid && equal(report.own.node.id, id, 32)) return &report.own.node;
    for (unsigned i = 0; i < report.past_count && i < N; ++i)
      if (equal(report.past[i].node.id, id, 32)) return &report.past[i].node;
  }
  return nullptr;
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
TC_FN Placement place_pair(const History<R,S,H,B>& tree, const RestartSet<N>& set, const Node& x, const Node& y) {
  if (equal(x.id, y.id, 32)) return SAME_NODE;
  const Node& low = x.view <= y.view ? x : y;
  const Node* at = x.view <= y.view ? &y : &x;
  for (unsigned step = 0; step < B + N * (RESTART_HEADERS + 2 * N + 1) + 1; ++step) {
    if (equal(at->id, low.id, 32)) return ONE_CHAIN;
    if (at->view <= low.view) return TWO_BRANCHES;
    at = known_header(tree, set, at->parent);
    if (!at) return NOT_SHOWN;
  }
  return NOT_SHOWN;
}

// ---- The restart point (spec 2.11 steps 2 and 3) --------------------------------
// From a quorum of restart reports: each one valid (its Falcon signature, its
// certificate, its checkpoints, all of this regime and base); the reported
// certificates on one chain; no Falcon-failure proof among the checkpoints
// they carry. F is the highest node any reported certificate covers (B1,
// decided 11 November); the regime's first view is one more than the
// highest view any report names.
struct RestartPoint { Node fallback; uint64_t first_view; uint32_t proofs, pad; };
template<uint32_t N>
TC_FN bool in_regime(const Checkpoint& cp, uint32_t market, uint64_t regime, const uint8_t base[32]) {
  return cp.market == market && cp.regime == regime && equal(cp.base, base, 32);
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ Transition restart_point(const Committee<N>& c, uint32_t market, uint64_t regime,
                                                        const uint8_t base[32], const Node& base_node,
                                                        const RestartSet<N>& set, const History<R,S,H,B>& tree,
                                                        RestartPoint& point, RestartProofs<N>& proofs,
                                                        CryptoScratch& s) {
  point = {}; proofs.count = 0;
  if (!c.quorum || !set.count || set.count > N) return BAD_MESSAGE;
  uint64_t weight = 0, highest_view = 0;
  const Node* high = nullptr;
  for (unsigned r = 0; r < set.count; ++r) {
    const auto& report = set.reports[r];
    if (!restart_shape(report) || (r && report.signer <= set.reports[r-1].signer) || report.market != market ||
        report.regime != regime || !equal(report.base, base, 32) || !restart_signature_valid(c, report, s)) return BAD_MESSAGE;
    // Its certificate, of this regime (earlier-regime checkpoints are void, B3).
    Node m = base_node;
    if (report.certificate.count) {
      for (unsigned i = 0; i < report.certificate.count; ++i)
        if (!in_regime<N>(report.certificate.checkpoints[i], market, regime, base)) return BAD_MESSAGE;
      if (!verify_checkpoint_certificate(c, market, report.certificate, m, s)) return BAD_MESSAGE;
    }
    if (report.own_valid && (report.own.signer != report.signer || !in_regime<N>(report.own, market, regime, base) ||
                             !verify_checkpoint(c, market, report.own, s))) return BAD_MESSAGE;
    for (unsigned i = 0; i < report.past_count; ++i)
      if (!in_regime<N>(report.past[i], market, regime, base) || !verify_checkpoint(c, market, report.past[i], s)) return BAD_MESSAGE;
    if (c.weights[report.signer] > UINT64_MAX - weight) return BAD_MESSAGE;
    weight += c.weights[report.signer];
    if (report.view > highest_view) highest_view = report.view;
    // One chain: this report's certificate against the highest so far.
    if (!high) { point.fallback = m; high = &point.fallback; continue; }
    auto relation = place_pair(tree, set, *high, m);
    if (relation == NOT_SHOWN) return UNAVAILABLE_HISTORY; // cannot check yet: wait, fetch
    if (relation == TWO_BRANCHES) point.proofs = 1;         // conflicting certificates: Falcon failed
    else if (m.view > high->view) point.fallback = m;       // the highest certificate: F
  }
  if (weight < c.quorum) return BAD_MESSAGE;
  if (highest_view == UINT64_MAX) return VIEW_EXHAUSTED;
  point.first_view = highest_view + 1;
  // Falcon equivocation proofs among everything the reports carry: one key's
  // two checkpoints of this regime and base on nodes on two branches. Proofs
  // of more than a third of the weight: Falcon failed, stop for good.
  uint64_t proven = 0; uint32_t proven_mask = 0;
  auto consider = [&](const Checkpoint& x, const Checkpoint& y) {
    if (x.signer != y.signer || x.signer >= N || ((proven_mask >> x.signer) & 1)) return;
    if (place_pair(tree, set, x.node, y.node) != TWO_BRANCHES) return;
    proofs.evidence[proofs.count++] = x; proofs.evidence[proofs.count++] = y;
    proven_mask |= 1u << x.signer; proven += c.weights[x.signer];
  };
  auto each = [&](auto&& visit) {
    for (unsigned r = 0; r < set.count; ++r) {
      const auto& report = set.reports[r];
      for (unsigned i = 0; i < report.certificate.count; ++i) visit(report.certificate.checkpoints[i]);
      if (report.own_valid) visit(report.own);
      for (unsigned i = 0; i < report.past_count; ++i) visit(report.past[i]);
    }
  };
  each([&](const Checkpoint& x) { each([&](const Checkpoint& y) { if (proofs.count + 2 <= 2 * N) consider(x, y); }); });
  if (halt_weight(c, proven)) return FALCON_FAILED;
  if (point.proofs) return FALCON_FAILED; // conflicting certificates without the proofs shown: never fall back on them
  return ACCEPT;
}
// The restart set without its report `skip` (review of 768b716a, finding 8):
// a report that makes the whole set fail (a view of 2^64-1, one that does not
// verify) is left out in turn, so a quorum of honest reports restarts whatever
// one other says. False when nothing is left out (skip past the end).
template<uint32_t N> TC_FN bool restart_without(const RestartSet<N>& all, unsigned skip, RestartSet<N>& out) {
  if (skip >= all.count) return false;
  out.count = 0;
  for (unsigned i = 0; i < all.count; ++i) if (i != skip) out.reports[out.count++] = all.reports[i];
  return true;
}
// ---- Agreeing on F (spec 2.11 step 3, the fallback review's finding 5) -----------
// No validator computes F for itself. The regime's first proposal fixes it:
// a node in view v whose parent is F, beside a quorum of valid restart reports
// of the regime before in which F is the highest node a checkpoint
// certificate covers, its justify F's base certificate, v above every view
// the reports name. A validator stores (and so may vote for) ANY valid one,
// whatever F it would have chosen; the tree marks it the regime's first
// (node_term anchors its term at F; first_justified lets its base
// certificate justify it). `replica.proofs` is the scratch of the check.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ bool first_node(const Committee<N>& c, Replica<R,S,H,B,N,Bytes>& replica,
                                               const History<R,S,H,B>& tree, const Command<N,H>& cmd, CryptoScratch& s) {
  const auto& st = replica.candidate;
  if (!regime_open(st)) return false;
  static const uint8_t zero[32] = {};
  const uint64_t prior = st.regime - 1;
  RestartPoint point;
  if (restart_point(c, st.safety.market, prior, prior ? st.prior_base.id : zero, prior ? st.prior_base : tree.genesis,
                    cmd.restart, tree, point, replica.proofs, s) != ACCEPT) return false;
  return equal(cmd.node.parent, point.fallback.id, 32) && cmd.node.view >= point.first_view &&
         same(cmd.proof.statement, base_certificate<N>(point.fallback).statement);
}
// The FALLBACK record (called from evaluate, replica.cuh): journaled, and
// acknowledged durable, before this validator's first vote in the regime it
// begins; the one place `committed` moves backward, only after a durable
// HALT. It is staged on a first proposal (its reports and view v; the
// proposal's own checks are STORE_PREFIX's, under the new regime), or by the
// leader of v before it makes one. It sets (rule 4):
// - `committed` to this validator's OWN acknowledged checkpointed node Pm
//   (the record's root, from the actor's acknowledgement cursor), never to F;
// - prepared, locked and decided to the regime root (view 0, the same at
//   every validator: zero_certificate), so the lock admits any valid F;
// - the regime to r+1; the view to v. v must be above this validator's own
//   view, or it refuses (WRONG_VIEW) and stays halted: the condition that
//   makes every term of the new regime exceed every old one (regime_term).
// F must be in this tree (fetched while halted: CERTIFIED_HISTORY) and at or
// above Pm; Pm on this validator's committed chain. F is final only at the
// regime's first commit (regime_settle); until then `base` is this
// proposal's F and no checkpoint is made (nothing is decided).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ Transition evaluate_fallback(Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& committee,
                                                            const Command<N,H>& cmd, ReplicaScratch<N,H,Bytes>& scratch) {
  auto& st = replica.candidate; auto& s = st.safety; auto& tree = replica.history;
  if (!st.halted || st.stopped) return BAD_MESSAGE;
  RestartPoint point;
  const Node& base_node = st.regime ? st.base : tree.genesis;
  auto status = restart_point(committee, s.market, st.regime, regime_base(st), base_node, cmd.restart, tree, point,
                              replica.proofs, scratch.crypto);
  // Variant B (spec 2.11, finding 12): the Falcon vote pairs this validator
  // holds count with the checkpoint pairs the reports show, each key once.
  if (TC_STOP_COUNTS_VOTE_PAIRS && status == ACCEPT) {
    uint32_t keys = 0; uint64_t weight = 0;
    for (unsigned i = 0; i + 1 < replica.proofs.count && i < 2 * N; i += 2) keys |= 1u << replica.proofs.evidence[i].signer;
    for (unsigned i = 0; i < N; ++i) if (replica.vote_pair_valid[i]) keys |= 1u << i;
    for (unsigned i = 0; i < N; ++i) if ((keys >> i) & 1) weight = weight > UINT64_MAX - committee.weights[i] ? UINT64_MAX : weight + committee.weights[i];
    if (halt_weight(committee, weight)) status = FALCON_FAILED;
  }
  replica.falcon_failed = status == FALCON_FAILED;
  if (status != ACCEPT) return status;
  if (cmd.first_view < point.first_view) return BAD_MESSAGE;   // not above every reported view
  if (cmd.first_view <= s.view) return WRONG_VIEW;             // not above this validator's own: refuse, time out
  auto at = find(tree, point.fallback.id);
  if (at == B) { // F's history is needed: fetch it (CERTIFIED_HISTORY)
    copy32(replica.fallback_wanted, point.fallback.id); replica.fallback_wanted_valid = 1;
    return UNAVAILABLE_HISTORY;
  }
  const Node f = tree.entries[at].node;
  // The record's root is this validator's Pm. After a restart before the
  // FALLBACK the acknowledgement cursor is not journaled and the actor names a
  // stand-in, which may lie above F or off F's chain (the fallback agreement work's
  // limit (c): the validator then refused every first proposal until it
  // caught up). Such a root is not used: `committed` goes to the deepest node
  // of its committed chain that F extends. That node is at or above the true
  // Pm (Pm is on both chains: Pm <= Cm, and F >= every acknowledged node) and
  // at or below F, so rule 4's two conditions hold. Decided by the take-over
  // builder, 12 November (record).
  auto pm = find(tree, cmd.root.id);
  if (pm == B || (!equal(cmd.root.id, s.committed, 32) && !extends(tree, s.committed, cmd.root.id)) ||
      (!equal(f.id, cmd.root.id, 32) && !extends(tree, f.id, cmd.root.id))) {
    pm = find(tree, s.committed);
    for (unsigned step = 0; pm < B && step < B; ++step) {
      const auto& x = tree.entries[pm].node;
      if (equal(f.id, x.id, 32) || extends(tree, f.id, x.id)) break;
      if (!x.view) { pm = B; break; }
      pm = find(tree, x.parent);
    }
    if (pm == B) return UNAVAILABLE_HISTORY;
  }
  const Node root = tree.entries[pm].node;
  if (st.regime == UINT64_MAX) return VIEW_EXHAUSTED;
  st.prior_base = st.regime ? st.base : tree.genesis;
  st.halted = 0; st.restarted = 0; st.restart_view = 0; ++st.regime; ++st.fallbacks;
  st.base = f; st.base_final = 0; st.root = root;
  copy32(s.committed, root.id);
  // Terms are anchored at F, never at Pm (regime_term, first_term): these
  // describe the first proposal's F; a node of the regime takes its term
  // from its first node (node_term), the same at every validator.
  s.committed_term = regime_term<N>(cmd.first_view, f.view); s.committed_start = f.position; copy32(s.committed_base, f.id);
  s.prepared = s.locked = s.decided = root_certificate<N>(committee.genesis, s.market, st.regime);
  st.decided_prepare = s.prepared; st.latest_timeout = {}; st.proposed = {}; st.announced = {};
  s.failed_views = 0;
  enter_view(s, s.view > cmd.first_view ? s.view : cmd.first_view);
  return ACCEPT;
}
// The regime's first commit settles F (rule 5): the parent of the first node
// on the committed chain. Results of the regime before above F are void from
// here (the actor and the client are told: actor_settled).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
TC_FN void regime_settle(RuntimeState<N>& st, const History<R,S,H,B>& tree) {
  if (!regime_open(st)) return;
  auto at = find(tree, st.safety.committed);
  for (unsigned step = 0; at < B && step < B; ++step) {
    const auto& e = tree.entries[at];
    if (equal(e.node.id, st.root.id, 32) || !e.node.view) return;
    if (e.first) {
      auto f = find(tree, e.node.parent);
      if (f < B) { st.base = tree.entries[f].node; st.base_final = 1; }
      return;
    }
    at = find(tree, e.node.parent);
  }
}
// ---- Fetching F while halted (spec 2.11, the fallback review's finding 9) --------
// The CERTIFIED_HISTORY record: a node and its events, accepted while halted
// (or while the regime a fallback began is open, for another first
// proposal's F) only when
// - a Falcon checkpoint certificate the record carries, of the regime whose
//   history it is, covers a node m (verify_checkpoint_certificate: Falcon
//   roots, every header hashing to its own id);
// - the node is m or is shown to be an ancestor of m through the
//   certificate's headers (hash link: each child names its parent's id);
// - its events, executed from its parent's state, give its history digest
//   and state commitment (admit: re-execution).
// No fast-key certificate is read: those are in doubt after a halt.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ Transition evaluate_certified_history(Replica<R,S,H,B,N,Bytes>& replica, const auth::Genesis<R>& genesis,
                                                                     const Committee<N>& committee, const Command<N,H>& cmd,
                                                                     ReplicaScratch<N,H,Bytes>& scratch) {
  const auto& st = replica.candidate; auto& tree = replica.history;
  if (st.stopped || (!st.halted && !regime_open(st))) return BAD_MESSAGE;
  static const uint8_t zero[32] = {};
  const uint64_t regime = st.halted ? st.regime : st.regime - 1;
  const uint8_t* base = st.halted ? regime_base(st) : regime ? st.prior_base.id : zero;
  const auto& q = cmd.restart.reports[0].certificate;
  if (cmd.restart.count != 1 || !q.count || q.count > N || cmd.count > H) return BAD_MESSAGE;
  for (unsigned i = 0; i < q.count; ++i)
    if (!in_regime<N>(q.checkpoints[i], st.safety.market, regime, base)) return BAD_MESSAGE;
  Node m;
  if (!verify_checkpoint_certificate(committee, st.safety.market, q, m, scratch.crypto)) return BAD_MESSAGE;
  if (!certificate_linked(q, m, cmd.node)) return BAD_MESSAGE;   // hash-linked to the certified node
  // Re-executed from the parent's state: the history digest and the state commitment must be the header's.
#if TC_MAKER_SLOTS
  auto result = admit(tree, genesis, cmd.node, cmd.events, cmd.count, scratch.auth, cmd.section, cmd.section_len);
#else
  auto result = admit(tree, genesis, cmd.node, cmd.events, cmd.count, scratch.auth);
#endif
  if (result == ALREADY_STORED) return REPEAT;
  if (result == MISSING_PARENT) return UNAVAILABLE_HISTORY;
  if (result == HISTORY_FULL) return RESOURCE_UNAVAILABLE;
  return result == STORED ? ACCEPT : BAD_MESSAGE;
}

// The Falcon vote pairs a STOP carries: those held, under variant B (where
// they count); none under variant A (spec 2.11, finding 12).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN uint64_t stop_vote_pairs(const Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& c, Command<N,H>& stop, uint32_t counted) {
  uint64_t weight = 0; stop.vote_evidence_count = 0;
  if (!TC_STOP_COUNTS_VOTE_PAIRS) return 0;
  for (unsigned i = 0; i < N; ++i) if (replica.vote_pair_valid[i]) {
    stop.vote_evidence[stop.vote_evidence_count++] = replica.vote_pairs[i].first;
    stop.vote_evidence[stop.vote_evidence_count++] = replica.vote_pairs[i].second;
    if (!((counted >> i) & 1)) weight += c.weights[i];
  }
  return weight;
}
// A journaled HALT replayed after a restart sets this validator's shared halt
// word again (the word is device memory and did not survive): actor_replay.
template<uint32_t N, uint32_t H> TC_FN void share_replayed(HaltShare<N,H>* share, const Command<N,H>& record) {
  if (record.kind == HALT) halt_share_publish(share, record);
}
// The HELD record (called from evaluate): a checkpoint certificate of this
// validator's regime and base, newer than the one it holds, journaled before
// any checkpoint of its names it in `held` (review of 768b716a, finding 1).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ Transition evaluate_held(Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& committee,
                                                        const Command<N,H>& cmd, ReplicaScratch<N,H,Bytes>& scratch) {
  const auto& st = replica.candidate; const auto& q = cmd.restart.reports[0].certificate;
  if (st.stopped || !q.count || q.count > N) return BAD_MESSAGE;
  for (unsigned i = 0; i < q.count; ++i)
    if (!in_regime<N>(q.checkpoints[i], st.safety.market, st.regime, regime_base(st))) return BAD_MESSAGE;
  Node m;
  if (!verify_checkpoint_certificate(committee, st.safety.market, q, m, scratch.crypto)) return BAD_MESSAGE;
  if (replica.held_valid && replica.held.checkpoints[0].regime == st.regime && m.view <= replica.held_node.view) return REPEAT;
  replica.held_candidate = q; replica.held_candidate_node = m; replica.held_staged = 1;
  return ACCEPT;
}
// ---- The held certificate's durable slot (13 November; the coordinator's decision B) ----
// What a validator names in `held` must be durable first (review of 768b716a,
// finding 1). Until 13 November that meant a HELD record in the consensus
// journal, staged when the validator was idle or halted and its cover had
// moved: a turn the checkpoint hand-over schedule chose. A staged record opens
// a flush group and blocks its validator until the group ends, so those records
// moved other validators' acknowledgements and the journals' record counts
// differed by schedule (measured: 729 against 724 records). Now nothing
// checkpoint-timed enters the consensus journal. The certificate is durable
// in one of two places, and named only from them:
// - a DECISION record that carries it (a point consensus fixes; as before);
// - this slot: per validator and market, device-written opaque bytes the host
//   writes and acknowledges as it does journal records, never read or
//   interpreted by it. Consensus never waits for it; naming waits for its
//   acknowledgement (held_offer then makes it the certificate held).
// Two alternating copies, each one record framed as a journal record (kind
// HELD, the encoded certificate) whose sequence is the slot's counter and whose
// prior hash is the slot's domain (so no copy is ever a journal record): copy c
// at offset (c & 1) * held_copy_bytes. A torn write damages only the copy being
// written. The other copy is the newest acknowledged one, because a copy is
// staged only once the previous one was acknowledged, and nothing was named
// from the torn copy (naming waits for its acknowledgement). On load
// (held_slot_load) each copy is checked as a journal record and its
// certificate verified like any CheckpointCertificate; the newest valid one is
// offered, and taken only if newer than what the replayed DECISION records
// already hold. A missing, garbled or older slot leaves the cover the last
// DECISION record carried. The capacity of a copy is a journal record's
// allocation (the bound a HELD record had); no other size.
template<uint32_t N, uint32_t Bytes> struct alignas(16) HeldSlot {
  journal::Fence<Bytes> copy;        // the copy last staged (pending until acknowledged)
  uint64_t counter, durable;         // copies staged; the last acknowledged (0: none)
  CheckpointCertificate<N,RESTART_HEADERS> staged;
  Node staged_node;                  // the node `staged` covers
};
template<uint32_t Bytes> TC_FN constexpr uint32_t held_copy_bytes() { return journal::HEADER_BYTES + Bytes + journal::FOOTER_BYTES; }
TC_FN void held_slot_domain(uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/held-slot/v1";
  for (unsigned i = 0; i < 32; ++i) out[i] = domain[i];
}
template<uint32_t N, uint32_t Bytes> TC_FN void held_slot_init(HeldSlot<N,Bytes>& s, const journal::Identity& identity) {
  journal::init(s.copy, identity); s.counter = s.durable = 0; s.staged.count = 0; s.staged_node = {};
}
// A certificate of this validator's regime and base covering `m`, newer than
// the one it holds (or the one it holds is of another regime).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool held_newer(const Replica<R,S,H,B,N,Bytes>& r, const CheckpointCertificate<N,RESTART_HEADERS>& q, const Node& m) {
  const auto& st = r.stable;
  if (!q.count || q.count > N) return false;
  for (unsigned i = 0; i < q.count; ++i) if (!in_regime<N>(q.checkpoints[i], st.safety.market, st.regime, regime_base(st))) return false;
  if (r.held_valid && r.held.count && in_regime<N>(r.held.checkpoints[0], st.safety.market, st.regime, regime_base(st)) &&
      m.view <= r.held_node.view) return false;
  return true;
}
// A durable certificate (the slot's, acknowledged or loaded) becomes the one held.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool held_offer(Replica<R,S,H,B,N,Bytes>& r, const CheckpointCertificate<N,RESTART_HEADERS>& q, const Node& m) {
  if (!held_newer(r, q, m)) return false;
  r.held = q; r.held_node = m; r.held_valid = 1; return true;
}
// The certificate held, if durable for this regime and base: its node.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN const Node* held_journaled(const Replica<R,S,H,B,N,Bytes>& r) {
  if (!r.held_valid || !r.held.count || !in_regime<N>(r.held.checkpoints[0], r.stable.safety.market, r.stable.regime, regime_base(r.stable))) return nullptr;
  return &r.held_node;
}
// The CATCH_UP_COMMIT record (catch-up from a peer's journal,
// spec 4a.3): the covered node m of a Falcon
// checkpoint certificate of this validator's regime and base is committed if
// it is in this tree and extends the committed node (spec 2.6: a checkpoint
// certificate for a node not yet committed is a catch-up proof: quorum weight
// committed it, so an honest validator did). A certificate at or behind the
// committed node changes nothing: the committed node never moves back. The
// lock, the votes and the vote mask are not touched; the view only rises. As
// for a DECISION, the regime's first commit settles F (regime_settle) and a
// sunset node committed is noted (sunset_note); the certificate, journaled
// with the record, becomes the one held once durable if newer (held_commit).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ Transition evaluate_catch_up_commit(Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& committee,
                                                                  const Command<N,H>& cmd, ReplicaScratch<N,H,Bytes>& scratch) {
  auto& st = replica.candidate; auto& s = st.safety; auto& tree = replica.history;
  const auto& q = cmd.restart.reports[0].certificate;
  if (st.stopped || !cmd.restart.count || !q.count || q.count > N) return BAD_MESSAGE;
  for (unsigned i = 0; i < q.count; ++i)
    if (!in_regime<N>(q.checkpoints[i], s.market, st.regime, regime_base(st))) return BAD_MESSAGE;
  Node m;
  if (!verify_checkpoint_certificate(committee, s.market, q, m, scratch.crypto)) return BAD_MESSAGE;
  const auto c = find(tree, s.committed);
  if (c == B) return BAD_MESSAGE;
  if (m.view <= tree.entries[c].node.view) return REPEAT;      // at or behind the committed node
  if (find(tree, m.id) == B) return UNAVAILABLE_HISTORY;
  if (!extends(tree, m.id, s.committed)) return UNSAFE;
  if (m.view == UINT64_MAX) return VIEW_EXHAUSTED;
  Term term;
  if (!node_term(tree, s, m.id, term)) return UNAVAILABLE_HISTORY;
  uint8_t before[32]; copy32(before, s.committed);
  s.committed_term = term.term; s.committed_start = term.start; copy32(s.committed_base, term.base);
  copy32(s.committed, m.id); s.failed_views = 0;
  if (m.view >= s.view) enter_view(s, m.view + 1);
  regime_settle(st, tree);
  sunset_note(st, tree, before, m.view + 1);
#if TC_NODISK && !defined(TC_BREAK_KEY_AT_INCLUSION)
  key_note(st, committee, tree, before);  // a fresh key the catch-up commit moved over comes into force (section 18)
#endif
  if (held_newer(replica, q, m)) { replica.held_candidate = q; replica.held_candidate_node = m; replica.held_staged = 1; }
  return ACCEPT;
}
// ---- Building a restart report ----------------------------------------------------
// From what a validator holds: the certificate its book covers (the checkpoints
// at or above the covered node on its chain, with its chain's headers and the
// tree's path to any named node past the committed one), its own newest
// checkpoint, and every checkpoint it holds past the covered node.
template<uint32_t N>
TC_FN void add_header(RestartReport<N>& r, const Node& n) {
  auto& q = r.certificate;
  for (unsigned i = 0; i < q.header_count; ++i) if (equal(q.headers[i].id, n.id, 32)) return;
  if (q.header_count < RESTART_HEADERS) q.headers[q.header_count++] = n;
}
template<uint32_t N, uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
static __device__ __noinline__ void make_restart(RestartReport<N>& r, const CheckpointBook<N>& book,
                                                 const HeaderChain<L>& chain, const History<R,S,H,B>& tree,
                                                 const uint8_t committed[32], const Checkpoint* own,
                                                 uint32_t market, uint32_t signer, uint64_t regime,
                                                 const uint8_t base[32], uint64_t view,
                                                 const CheckpointCertificate<N,RESTART_HEADERS>* held = nullptr,
                                                 const Node* held_node = nullptr) {
  zero_fill(r); r.market = market; r.signer = signer; r.regime = regime; r.view = view; copy32(r.base, base);
  const bool covered = book.covered_valid && book.covered.view && !equal(book.covered.id, base, 32);
  const uint32_t m = covered ? chain_find(chain, book.covered.id) : L;
  for (unsigned i = 0; i < N; ++i) {
    const Checkpoint* cp = nullptr;
    if (book.placed_valid[i]) cp = &book.placed[i];
    else if (book.valid[i]) cp = &book.held[i];
    if (!cp || !in_regime<N>(*cp, market, regime, base)) continue;
    auto at = chain_place(chain, tree, committed, cp->node);
    if (m < L && at < L && at >= m) r.certificate.checkpoints[r.certificate.count++] = *cp;
  }
  if (m < L) {
    for (unsigned i = m; i < chain.count; ++i) add_header(r, chain.headers[i]);
    for (unsigned i = 0; i < r.certificate.count; ++i) {
      auto at = find(tree, r.certificate.checkpoints[i].node.id);
      for (unsigned step = 0; at < B && step < B && tree.entries[at].node.view; ++step) {
        add_header(r, tree.entries[at].node);
        if (equal(tree.entries[at].node.id, committed, 32)) break;
        at = find(tree, tree.entries[at].node.parent);
      }
    }
    for (unsigned i = m; i-- > 0 && r.certificate.header_count < RESTART_HEADERS;) add_header(r, chain.headers[i]);
  } else r.certificate.count = 0;
  // The journaled certificate when the book (which a restart empties) shows
  // nothing as high: what this validator acknowledged survives a restart.
  if (held && held_node && held->count &&
      (!r.certificate.count || !covered || held_node->view > book.covered.view)) {
    r.certificate = *held;
  }
  if (own && in_regime<N>(*own, market, regime, base)) { r.own = *own; r.own_valid = 1; }
  for (unsigned i = 0; i < N; ++i) {
    if (!book.valid[i] || !in_regime<N>(book.held[i], market, regime, base)) continue;
    auto at = chain_place(chain, tree, committed, book.held[i].node);
    if (m < L && at < L && at <= m) continue; // at or below the certificate's node
    r.past[r.past_count++] = book.held[i];
  }
}

// ---- Acknowledged certificates and Pm (spec 2.6, B1 decided 11 November) ---------
// A certificate covering m is acknowledged when checkpoints of this regime
// from quorum weight name in `held` m or a descendant of m. Pm, the cursor
// exits and the client's "checkpointed" act on, is the highest acknowledged
// node at or below the holder's own committed node.
template<uint32_t N> struct alignas(16) Acknowledgement {
  uint8_t held[N][32];               // the newest `held` each validator's checkpoints named
  uint32_t valid[(N + 3) / 4 * 4];
  Node node;                         // Pm (the regime's base or genesis until one is acknowledged)
  uint32_t node_valid, pad;
};
template<uint32_t N> TC_FN void ack_init(Acknowledgement<N>& a, const Node& base) {
  for (auto& v : a.valid) v = 0;
  for (unsigned i = 0; i < N; ++i) for (unsigned j = 0; j < 32; ++j) a.held[i][j] = 0;
  a.node = base; a.node_valid = 1; a.pad = 0;
}
// Where `id` sits on the holder's committed chain (Pm <= Cm: a node of the
// tree past the committed node counts as the committed node).
template<uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN uint32_t place_id(const HeaderChain<L>& chain, const History<R,S,H,B>& tree, const uint8_t committed[32],
                        const uint8_t id[32]) {
  if (zero32(id) || !chain.count) return L;
  auto at = chain_find(chain, id);
  if (at < L) return at;
  if (equal(chain.headers[chain.count-1].id, committed, 32) && find(tree, id) < B && extends(tree, id, committed)) return chain.count - 1;
  return L;
}
template<uint32_t N, uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN void ack_note(Acknowledgement<N>& a, const Checkpoint& cp, const HeaderChain<L>& chain,
                    const History<R,S,H,B>& tree, const uint8_t committed[32]) {
  if (cp.signer >= N || zero32(cp.held)) return;
  auto now = place_id(chain, tree, committed, cp.held);
  if (a.valid[cp.signer]) {
    auto was = place_id(chain, tree, committed, a.held[cp.signer]);
    if (now == L || (was < L && now <= was)) return;
  }
  copy32(a.held[cp.signer], cp.held); a.valid[cp.signer] = 1;
}
template<uint32_t N, uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN bool ack_cursor(const Committee<N>& c, Acknowledgement<N>& a, const HeaderChain<L>& chain,
                      const History<R,S,H,B>& tree, const uint8_t committed[32]) {
  if (!chain.count || !c.quorum) return false;
  uint32_t index[N];
  for (unsigned i = 0; i < N; ++i) index[i] = a.valid[i] ? place_id(chain, tree, committed, a.held[i]) : L;
  uint32_t best = L;
  for (unsigned i = 0; i < N; ++i) {
    if (index[i] == L || (best < L && index[i] <= best)) continue;
    uint64_t weight = 0;
    for (unsigned k = 0; k < N; ++k)
      if (index[k] < L && index[k] >= index[i]) weight = weight > UINT64_MAX - c.weights[k] ? UINT64_MAX : weight + c.weights[k];
    if (weight >= c.quorum) best = index[i];
  }
  if (best == L) return false;
  if (a.node_valid) {
    if (equal(a.node.id, chain.headers[best].id, 32)) return false;
    auto was = chain_find(chain, a.node.id);
    if (was < L && best <= was) return false;
  }
  a.node = chain.headers[best]; a.node_valid = 1; return true;
}
// The exit check since B1 (spec 2.6, 2.7): value at `position` leaves the
// chain only on a certificate quorum weight has acknowledged. `q` holds the
// checkpoints (which name m or descendants of it, and in `held` the
// acknowledged node) with the headers linking them.
// The exit check is exit_releasable (checkpoint.cuh): acknowledged, of this regime.
// The signer's cadence (spec 2.6, the idle rule with B1): a checkpoint is due
// unless the newest committed node is the one last checkpointed and the
// highest certificate held is the one that checkpoint named. So a quiet
// market costs one more checkpoint after its last certificate forms (the one
// that acknowledges it), then nothing.
TC_FN bool checkpoint_due(uint32_t own_valid, const Checkpoint& own, const Node& node, uint64_t regime,
                          const uint8_t held[32]) {
  return !own_valid || own.regime != regime || !equal(own.node.id, node.id, 32) || !equal(own.held, held, 32);
}
// The id this validator names in `held`: its cover, when the cover is a
// certificate of this regime (not the regime's base, not genesis).
template<uint32_t N> TC_FN void held_id(const CheckpointBook<N>& book, const uint8_t base[32], uint8_t out[32]) {
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  if (book.covered_valid && book.covered.view && !equal(book.covered.id, base, 32)) copy32(out, book.covered.id);
}
// A received checkpoint counts here only if it is of this validator's regime
// and base (spec 2.5, B3): an earlier regime's above F are void, neither cover
// nor evidence. The one gate the book is fed through.
template<uint32_t N>
TC_FN bool regime_hold(CheckpointBook<N>& book, const Checkpoint& cp, uint32_t market, uint64_t regime,
                       const uint8_t base[32]) {
  if (!in_regime<N>(cp, market, regime, base)) return false;
  return book_hold(book, cp);
}
// After a fallback to F: the committed chain ends at F, and the book starts
// again with the new regime (F covered as its base).
template<uint32_t L> TC_FN void chain_truncate(HeaderChain<L>& chain, const Node& f) {
  auto at = chain_find(chain, f.id);
  if (at < L) chain.count = at + 1;
  else chain_init(chain, f);
}
template<uint32_t N> TC_FN void book_restart(CheckpointBook<N>& book, const Node& f) {
  book_init(book, f);
}
// Whether a tentative receipt is to be read as possibly forged (spec 2.12,
// decided 10 November: receipts stay on the fast key, marked). A format-4
// receipt names its term, not its view, and a forger of the fast key can name
// any term: once the sunset's switch is set (or after a fallback), every
// fast-key receipt is marked. Arrival findings drawn from them are advisory.
TC_FN bool receipt_possibly_forged(uint64_t sunset_view, uint64_t regime) {
  return regime || sunset_view;
}
} // namespace tc::consensus
