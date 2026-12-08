#pragma once
#include "history.cuh"

namespace tc::consensus {
// Basic HotStuff, section 4 / Algorithm 2 of arXiv:1803.05069. Per-market
// cumulative histories, stake weights and individual signatures are explicit
// adaptations selected by the user. These functions prepare state transitions;
// the runtime must journal the candidate BEFORE releasing its signature/ack.
template<uint32_t N> struct Safety {
  uint32_t market, vote_mask, timeout_sent, failed_views;
  uint64_t view;
  Certificate<N> prepared, locked, decided;
  uint8_t committed[32];
  Statement votes[3];
  // Terms (spec 4.2). `tenure`: TENURE_POSITIONS of this market, from its
  // genesis configuration. The committed node's term, the position its
  // tenure started at and its term's base (the parent of the term's first
  // node): every later node's term follows from these and the chain.
  uint64_t tenure, committed_term, committed_start, term_pad;
  uint8_t committed_base[32];
};
// TENURE_PLACEHOLDER: committee.cuh.
enum Transition : uint32_t { ACCEPT, REPEAT, BAD_MESSAGE, WRONG_VIEW, UNAVAILABLE_HISTORY, UNSAFE, DOUBLE_VOTE, VIEW_EXHAUSTED, RESOURCE_UNAVAILABLE, HISTORY_PENDING_TRANSITION,
  // A restart's reports show Falcon failed (fallback.cuh): the caller stops for good.
#if TC_SETTLEMENT
  // A catch-up node whose import row this validator's ring does not hold yet
  // (replica.cuh CATCH_UP_NODE): nothing changes; catch-up stages it again later.
  FALCON_FAILED, IMPORT_WAITING_TRANSITION };
#else
  FALCON_FAILED };
#endif
template<uint32_t N> TC_FN uint32_t leader(uint64_t view) { return view ? uint32_t((view-1)%N) : N; }
// Who leads term t: the paper's fixed rotating order, schedule[t mod N], with
// equal turns in the existing order (validator t mod N; term 0 is validator 0,
// as view 1 was). OPEN (spec 4.2): equal or stake-weighted turns.
// Weights would enter HERE, as a schedule listing a validator more often.
template<uint32_t N> TC_FN uint32_t term_leader(uint64_t term) { return uint32_t(term % N); }
// A node in `view` whose parent `p` has term `term` and tenure start `start`:
// its term and tenure start (spec 4.2). Each view between them counts one
// failed view; an exhausted tenure at p counts one more. False when the view
// does not follow the parent's.
struct Term { uint64_t term, start; uint8_t base[32]; };
TC_FN bool child_term(const Node& p, const Term& at_p, uint64_t tenure, uint64_t view, Term& out) {
  if (view <= p.view || p.position < at_p.start) return false;
  const bool exhausted = p.position - at_p.start >= tenure;
  const uint64_t skipped = view - p.view - 1 + (exhausted ? 1 : 0);
  if (at_p.term > UINT64_MAX - skipped) return false;
  out.term = at_p.term + skipped;
  if (out.term == at_p.term) { out.start = at_p.start; copy32(out.base, at_p.base); }
  else { out.start = p.position; copy32(out.base, p.id); }
  return true;
}
// Build speed only: inlined, the
// zeroed Certificate these two return cost NVVM about 50 s in each of ten
// consensus functions (the runtime's front end: 1,335 s; 430 s with
// TC_NOINLINE_CERTIFICATES=1, `kernel_build.py --noinline-certificates`).
#if TC_NOINLINE_CERTIFICATES
#define TC_CERTIFICATE_FN __device__ __noinline__
#else
#define TC_CERTIFICATE_FN TC_FN
#endif
template<uint32_t N>
TC_CERTIFICATE_FN Certificate<N> genesis_certificate(const Node& genesis) {
  Certificate<N> q = {}; q.statement = statement(genesis.market, PREPARE, 0, genesis.id); return q;
}
// The base certificate of a regime's first node (spec 2.11 step 3): the
// checkpoint certificate of F, its parent, stands as its justify, as the
// genesis certificate does at view 1. Unsigned, at F's own view; accepted
// only for a node stored as the regime's first (first_justified), never by
// verify_prepare.
template<uint32_t N>
TC_FN Certificate<N> base_certificate(const Node& base) {
  Certificate<N> q = {}; q.statement = statement(base.market, PREPARE, base.view, base.id); return q;
}
template<uint32_t N>
TC_FN bool is_base_certificate(const Committee<N>& c, const Certificate<N>& q) {
  return c.regime && !q.count && q.statement.phase == PREPARE && q.statement.view == c.base_view &&
         equal(q.statement.node, c.base, 32) && zero32(q.statement.justify);
}
// The regime root (the fallback review's finding 5): what a FALLBACK sets
// `prepared`, `locked` and `decided` to. Unsigned, view 0, its node a hash of
// the genesis, the market and the regime: the same at every validator of the
// regime, whatever node that validator's own Pm is, so timeouts naming it
// from validators with different Pm agree and form a TC whose highest
// certificate is the root. It stands for genesis's certificate in a regime
// a fallback began (zero_certificate).
TC_FN Statement root_statement(const uint8_t genesis[32], uint32_t market, uint64_t regime) {
  Statement q = statement(market, PREPARE, 0);
  const uint8_t domain[32] = "amoeba/tensor/regime-root/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32);
  hash_u32(h, market); hash_u64(h, regime); sha_final(&h, q.node);
  return q;
}
template<uint32_t N>
TC_FN Statement root_statement(const Committee<N>& c, uint32_t market) { return root_statement(c.genesis, market, c.regime); }
template<uint32_t N>
TC_CERTIFICATE_FN Certificate<N> root_certificate(const uint8_t genesis[32], uint32_t market, uint64_t regime) {
  Certificate<N> q = {}; q.statement = root_statement(genesis, market, regime); return q;
}
template<uint32_t N>
TC_FN Certificate<N> root_certificate(const Committee<N>& c, uint32_t market) { return root_certificate<N>(c.genesis, market, c.regime); }
// The view-0 certificate of the committee's regime: genesis's in regime 0,
// the regime root's after a fallback.
template<uint32_t N>
TC_FN Certificate<N> zero_certificate(const Committee<N>& c, const Node& genesis) {
  return c.regime ? root_certificate(c, genesis.market) : genesis_certificate<N>(genesis);
}
// A regime's term count starts at F (spec 4.4, 2.11 "Terms after FALLBACK"):
// F's term for a first node in view v is the least term at or above v that
// is congruent to F's view modulo N, so view v on F is led by leader(v):
// term(v on F) = T + v - F.view - 1 = v - 1 modulo N. A node's term is at most
// its view (child_term adds at most the views it skips), so every term of the
// regime is above every term of the regime before, all of whose views are
// below v (v is above every honest old view: a validator refuses a first
// proposal at or below its own view). Anchored at F, the first proposal's
// parent, never at the validator's own Pm: validators with different Pm
// agree on every term.
template<uint32_t N> TC_FN uint64_t regime_term(uint64_t first_view, uint64_t f_view) {
  return first_view + (N + f_view % N - first_view % N) % N;
}
template<uint32_t N> TC_FN bool first_term(const Node& f, uint64_t view, uint64_t tenure, Term& out) {
  if (view <= f.view) return false;
  Term at_f; at_f.term = regime_term<N>(view, f.view); at_f.start = f.position; copy32(at_f.base, f.id);
  return child_term(f, at_f, tenure, view, out);
}
template<uint32_t N>
TC_FN void init_safety(Safety<N>& s, const Node& genesis, uint64_t tenure = UINT64_MAX) {
  s = {}; s.market = genesis.market; s.view = 1;
  s.prepared = s.locked = s.decided = genesis_certificate<N>(genesis);
  copy32(s.committed, genesis.id);
  // The genesis node: term 0, tenure start 0, its own base.
  s.tenure = tenure ? tenure : 1; s.committed_term = s.committed_start = 0; copy32(s.committed_base, genesis.id);
}
// The term of history node `id` (spec 4.2), from the committed node's along
// the chain between them. False when `id` is not the committed node or a
// descendant this tree holds.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ bool node_term(const History<R,S,H,B>& tree, const Safety<N>& s, const uint8_t id[32], Term& out) {
  uint32_t path[B]; uint32_t n = 0;
  auto at = find(tree, id);
  const Node* parent = nullptr;
  while (at < B && !equal(tree.entries[at].node.id, s.committed, 32)) {
    if (n == B || !tree.entries[at].node.view) return false;
    // A regime's first node above the committed node (which is the
    // validator's own Pm until the regime's first commit): its term is
    // anchored at F, its parent (first_term), not at the committed node.
    if (tree.entries[at].first) {
      auto f = find(tree, tree.entries[at].node.parent);
      if (f == B || !first_term<N>(tree.entries[f].node, tree.entries[at].node.view, s.tenure, out)) return false;
      parent = &tree.entries[at].node;
      break;
    }
    path[n++] = at; at = find(tree, tree.entries[at].node.parent);
  }
  if (!parent) {
    if (at == B) return false;
    out.term = s.committed_term; out.start = s.committed_start; copy32(out.base, s.committed_base);
    parent = &tree.entries[at].node;
  }
  for (uint32_t i = n; i-- > 0;) {
    const auto& x = tree.entries[path[i]].node;
    Term next;
    if (!child_term(*parent, out, s.tenure, x.view, next)) return false;
    out = next; parent = &x;
  }
  return true;
}
// Whether some node from `id` back to (not including) the committed node holds
// events (spec 4.1, B5).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
TC_FN bool events_above(const History<R,S,H,B>& tree, const Safety<N>& s, const uint8_t id[32]) {
  auto at = find(tree, id);
  for (unsigned i = 0; i < B && at < B; ++i) {
    const auto& e = tree.entries[at];
    if (equal(e.node.id, s.committed, 32) || !e.node.view) return false;
    if (e.event_count) return true;
    at = find(tree, e.node.parent);
  }
  return false;
}
// Whether node `id` is the last of its term: its position is at or past the
// end of its tenure (spec 4.2), so the next node belongs to the next term.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ bool last_of_term(const History<R,S,H,B>& tree, const Safety<N>& s, const uint8_t id[32]);
// The term of a node in `view` on parent `parent` (held in the tree), and so
// who leads that view when it builds on that parent.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ bool view_term(const History<R,S,H,B>& tree, const Safety<N>& s, const uint8_t parent[32],
                                             uint64_t view, Term& out) {
  Term at_parent; auto p = find(tree, parent);
  return p < B && node_term(tree, s, parent, at_parent) && child_term(tree.entries[p].node, at_parent, s.tenure, view, out);
}
#if TC_CORE_B_AVAIL && !TC_CORE_B_CHAIN
// Unchained core B with availability promises: the leader's node as up to
// CBC_RUNS runs of pool positions (batches without a quorum of promises passed over), as under the chain (below).
constexpr uint32_t CBC_RUNS = 8;
struct CbcRun { uint32_t src, count; uint64_t lo; };
__device__ CbcRun tc_cbc_runs[8][CBC_RUNS];
__device__ uint32_t tc_cbc_nruns[8];
TC_FN uint32_t cbc_run_src(uint32_t v, uint32_t i) {
  uint32_t base = 0, r = 0; const uint32_t nr = tc_cbc_nruns[v & 7];
  while (r + 1 < nr && i >= base + tc_cbc_runs[v & 7][r].count) { base += tc_cbc_runs[v & 7][r].count; ++r; }
  return tc_cbc_runs[v & 7][r].src + (i - base);
}
#endif
#if TC_CORE_B_CHAIN
// ---- Chained decisions (TC_CORE_B_CHAIN; docs/consensus.md) ---------------------------
// TEST counters a validator ([v][k]): 0 S1 a decision refused as conflicting with the committed node (UNSAFE; must
// stay 0), 1 S5 a second vote of one view refused (DOUBLE_VOTE), 2 S7 a vote for a carried result not computed here
// (must stay 0), 3 S8 a proposal naming a request its own chain names (must stay 0), 4 decisions by the chained rule,
// 5 held proposals let go at their view's end (unknown result), 6 empty nodes proposed, 7 proposals made empty
// because another leader's node on the chain is not executed yet (exclusion by arrival range only: note 2.6).
__device__ unsigned long long tc_cbc_count[8][8];
// A certificate copied in place, its used signatures only, out of line and not unrolled: an assignment (or this loop
// inlined) of these ~3 KB structures is unrolled into byte loads held in registers, which spilled 11 KB onto
// accept_message's frame (the stack check, measured with ptxas -v).
template<uint32_t N> static __device__ __noinline__ void cbc_copy(Certificate<N>& d, const Certificate<N>& s) {
  if (&d == &s) return;
  d.statement = s.statement; d.count = s.count;
#pragma unroll 1
  for (uint32_t i = 0; i < s.count && i < N; ++i) {
    d.signatures[i].signer = s.signatures[i].signer; d.signatures[i].length = s.signatures[i].length;
    const uint32_t n = s.signatures[i].length < sizeof(s.signatures[i].bytes) ? s.signatures[i].length : sizeof(s.signatures[i].bytes);
#pragma unroll 1
    for (uint32_t b = 0; b < n; ++b) d.signatures[i].bytes[b] = s.signatures[i].bytes[b];
  }
}
// The view of the newest certificate this validator staged to learn (actor drive): one above it is staged next.
__device__ uint64_t tc_cbc_learned[8];
// The leader's proposal under the chained rule starts at this pool position (its own in-flight nodes take the ones
// before it): LEADCOPY reads it (batch_wire.cuh run_leadcopy), core_b.cuh propose sets it.
__device__ uint32_t tc_cbc_skip[8];
// The leader's next node: up to CBC_RUNS runs of pool positions, gathered by LEADCOPY (batch_wire.cuh run_leadcopy).
constexpr uint32_t CBC_RUNS = 8;
struct CbcRun { uint32_t src, count; uint64_t lo; };
__device__ CbcRun tc_cbc_runs[8][CBC_RUNS];
__device__ uint32_t tc_cbc_nruns[8];
// The pool position of a node's i-th event (its runs).
TC_FN uint32_t cbc_run_src(uint32_t v, uint32_t i) {
  uint32_t base = 0, r = 0; const uint32_t nr = tc_cbc_nruns[v & 7];
  while (r + 1 < nr && i >= base + tc_cbc_runs[v & 7][r].count) { base += tc_cbc_runs[v & 7][r].count; ++r; }
  return tc_cbc_runs[v & 7][r].src + (i - base);
}
// A DECISION message's two certificates: decision.view = proof.view + CBC_DEPTH.
constexpr uint64_t CBC_DEPTH = TC_CORE_B_CHAIN_TWO ? 1 : 2;
// The lock a learned QC on node `x` gives (note 2.2 rule 2): x's parent, if its view is above the lock's. The lock is
// a statement (count 0): only its node and view are read (`prepare`), and the PRECOMMIT resend is not made.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
TC_FN bool chain_lock(Safety<N>& s, const History<R,S,H,B>& tree, const uint8_t x[32]) {
  const auto at = find(tree, x);
  if (at >= B || !tree.entries[at].node.view) return false;
  const auto pa = find(tree, tree.entries[at].node.parent);
  if (pa >= B) return false;
  const Node& p = tree.entries[pa].node;
  if (p.view <= s.locked.statement.view) return false;
  s.locked = {}; s.locked.statement = statement(s.market, PREPARE, p.view, p.id);
  return true;
}
// The node a learned QC on `x` decides (note 2.2 rule 3): x's grandparent g when g, parent(x), x are of consecutive
// views (TC_CORE_B_CHAIN_TWO: x's parent when x is of the view after it). B: none (or not held).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN uint32_t chain_decides(const History<R,S,H,B>& tree, const uint8_t x[32]) {
  const auto at = find(tree, x);
  if (at >= B || !tree.entries[at].node.view) return B;
  const auto pa = find(tree, tree.entries[at].node.parent);
  if (pa >= B || tree.entries[at].node.view != tree.entries[pa].node.view + 1) return B;
#if TC_CORE_B_CHAIN_TWO
  return pa;
#else
  if (!tree.entries[pa].node.view) return B;
  const auto ga = find(tree, tree.entries[pa].node.parent);
  if (ga >= B || tree.entries[pa].node.view != tree.entries[ga].node.view + 1) return B;
  return ga;
#endif
}
// Commit g (the tail of `decide`, for a node decided by the chained rule): refused if it conflicts with the committed
// node; nothing if it is at or below it; else committed := g with its term, decided := qc_g (a QC on g).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ Transition chain_commit(Safety<N>& candidate, const History<R,S,H,B>& tree,
                                                       const Certificate<N>& qc_g) {
  const auto& q = qc_g.statement;
  if (q.market != candidate.market || q.phase != PREPARE) return BAD_MESSAGE;
  if (extends(tree, candidate.committed, q.node)) return REPEAT;
  if (!extends(tree, q.node, candidate.committed)) return UNSAFE;
  if (q.view == UINT64_MAX) return VIEW_EXHAUSTED;
  Term term;
  if (!node_term(tree, candidate, q.node, term)) return UNAVAILABLE_HISTORY;
  candidate.committed_term = term.term; candidate.committed_start = term.start; copy32(candidate.committed_base, term.base);
  cbc_copy(candidate.decided, qc_g); copy32(candidate.committed, q.node);
  candidate.failed_views = 0;
  return ACCEPT;
}
#endif
template<uint32_t N>
TC_FN bool verify_prepare(const Committee<N>& c, const Certificate<N>& q, const Node& genesis, CryptoScratch& scratch) {
  if (q.statement.market != genesis.market || q.statement.phase != PREPARE) return false;
  // View 0: the regime's own unsigned certificate (genesis's, or the regime
  // root's after a fallback). A base certificate is no certificate here: it
  // justifies only a first node (first_justified).
  if (!q.statement.view) return !q.count && same(q.statement, zero_certificate<N>(c, genesis).statement);
  if (!q.count) return false;
  return verify_certificate(c, q, scratch);
}
// The chained commit rule read from headers alone (core B's catch-up under
// TC_CORE_B_CHAIN): g is decided when the asker holds the headers g, p, x with x.parent = p and p.parent = g (each id the
// hash of its fields), views v, v+1, v+2, and the three prepare-phase certificates QC(g), QC(p), QC(x), each on its own
// node at its own view and verified as the live rule verifies them (verify_prepare: market, phase, then
// verify_certificate at the statement's view, with the keys in force at that view). The live rule decides g on learning
// QC(x) with x, p, g linked in its tree, where x was stored only after its justify QC(p) verified and p after its justify
// QC(g): the same three certificates, the same links, the same views. Not compiled into anything unless called.
// TEST ONLY: TC_BREAK_CHAIN_PROOF_LINK drops the parent links (the selftest must catch it).
template<uint32_t N>
TC_FN bool chain_headers_decide(const Committee<N>& c, const Node& genesis, const uint8_t genesis_id[32],
                                const Node& g, const Certificate<N>& qg, const Node& p, const Certificate<N>& qp,
                                const Node& x, const Certificate<N>& qx, CryptoScratch& scratch) {
  uint8_t id[32];
  node_id(genesis_id, g, id); if (!equal(id, g.id, 32)) return false;
  node_id(genesis_id, p, id); if (!equal(id, p.id, 32)) return false;
  node_id(genesis_id, x, id); if (!equal(id, x.id, 32)) return false;
  if (g.market != genesis.market || p.market != g.market || x.market != g.market) return false;
#if !defined(TC_BREAK_CHAIN_PROOF_LINK)
  if (!equal(p.parent, g.id, 32) || !equal(x.parent, p.id, 32)) return false;
#endif
  if (!g.view || p.view != g.view + 1 || x.view != p.view + 1) return false;
  if (qg.statement.view != g.view || !equal(qg.statement.node, g.id, 32) ||
      qp.statement.view != p.view || !equal(qp.statement.node, p.id, 32) ||
      qx.statement.view != x.view || !equal(qx.statement.node, x.id, 32)) return false;
  return verify_prepare(c, qg, genesis, scratch) && verify_prepare(c, qp, genesis, scratch) && verify_prepare(c, qx, genesis, scratch);
}
// Reports: a validator's signed statement of its highest prepare certificate,
// carried beside it. Two kinds use the same form (spec section 4.1, A1):
// - a TIMEOUT for view v: the statement names view v and the signer's highest
//   prepare certificate (node and certificate id), so a timeout certificate,
//   timeouts of view v from quorum weight, names the highest certificate any
//   of its signers held. It is the certificate that moves a validator out of
//   a view that failed, and the one a proposal after it carries.
// - a NEW_VIEW report, Basic HotStuff's, which no rule drives any more since a
//   proposal is justified by the certificate of the view before or by a
//   timeout certificate (kept for the restart reports of spec section 2.11).
template<uint32_t N> struct NewView { Vote report; Certificate<N> high; };
template<uint32_t N> struct NewViews { uint32_t count; NewView<N> reports[N]; };
template<uint32_t N> using TimeoutCertificate = NewViews<N>;
template<uint32_t N>
TC_FN Statement report_statement(const Committee<N>& c, const Safety<N>& s, Phase phase) {
  auto result = statement(s.market, phase, s.view, s.prepared.statement.node);
  certificate_id(c.genesis, s.prepared.statement, result.justify); return result;
}
template<uint32_t N>
TC_FN Statement new_view_statement(const Committee<N>& c, const Safety<N>& s) { return report_statement(c, s, NEW_VIEW); }
template<uint32_t N>
static __device__ __noinline__ bool verify_report(const Committee<N>& c, const Node& genesis, Phase phase,
                                                 const NewView<N>& message, CryptoScratch& scratch) {
  auto& p = message.report.statement;
  // A timeout may name a certificate of its own view (a prepare certificate
  // formed and the view still failed); a new-view report only an earlier one.
  if (p.phase != phase || p.market != genesis.market || p.view < message.high.statement.view ||
      (phase == NEW_VIEW && p.view == message.high.statement.view) ||
      !equal(p.node, message.high.statement.node, 32) ||
      !verify_prepare(c, message.high, genesis, scratch) || !verify_vote(c, p, message.report.signature, scratch)) return false;
  uint8_t id[32]; certificate_id(c.genesis, message.high.statement, id);
  return equal(id, p.justify, 32);
}
template<uint32_t N>
static __device__ __noinline__ bool verify_new_view(const Committee<N>& c, const Node& genesis,
                                                   const NewView<N>& message, CryptoScratch& scratch) {
  return verify_report(c, genesis, NEW_VIEW, message, scratch);
}
template<uint32_t N>
static __device__ __noinline__ AddVote collect_report(const Committee<N>& c, const Node& genesis, Phase phase,
                                                     uint64_t view, NewViews<N>& messages,
                                                     const NewView<N>& message, CryptoScratch& scratch) {
  if (messages.count > N || message.report.statement.view != view || message.report.statement.phase != phase) return INVALID;
  // The same report again, byte for byte (its certificate included), was
  // verified when it was first collected.
  for (unsigned i = 0; i < messages.count; ++i) {
    const auto& old = messages.reports[i];
    if (same(old.report.statement, message.report.statement) &&
        identical(old.report.signature, message.report.signature) && identical(old.high, message.high)) return DUPLICATE;
  }
  if (!verify_report(c, genesis, phase, message, scratch)) return INVALID;
  auto signer = message.report.signature.signer;
  unsigned at = 0;
  while (at < messages.count && messages.reports[at].report.signature.signer < signer) ++at;
  if (at < messages.count && messages.reports[at].report.signature.signer == signer)
    return same(messages.reports[at].report.statement, message.report.statement) ? DUPLICATE : CONFLICT;
  if (messages.count == N) return FULL;
  for (unsigned i = messages.count; i > at; --i) messages.reports[i] = messages.reports[i-1];
  messages.reports[at] = message; ++messages.count; return ADDED;
}
template<uint32_t N>
static __device__ __noinline__ AddVote collect_new_view(const Committee<N>& c, const Node& genesis,
                                                       uint64_t view, NewViews<N>& messages,
                                                       const NewView<N>& message, CryptoScratch& scratch) {
  return collect_report(c, genesis, NEW_VIEW, view, messages, message, scratch);
}
// Reports of one view from quorum weight, every one checked, signers
// ascending. `at` is the report naming the highest certificate, N when every
// report names the genesis certificate. For timeouts this is the check of a
// timeout certificate, and that certificate is the one it names.
template<uint32_t N>
static __device__ __noinline__ bool highest_report_at(const Committee<N>& c, const Node& genesis, Phase phase,
                                                     uint64_t view, const NewViews<N>& messages,
                                                     uint32_t& at, CryptoScratch& scratch) {
  at = N;
  if (!messages.count || messages.count > N) return false;
  uint64_t weight = 0; auto high = zero_certificate<N>(c, genesis).statement;
  for (unsigned i = 0; i < messages.count; ++i) {
    auto& m = messages.reports[i]; auto signer = m.report.signature.signer;
    if (m.report.statement.view != view || (i && signer <= messages.reports[i-1].report.signature.signer) ||
        !verify_report(c, genesis, phase, m, scratch)) return false;
    if (c.weights[signer] > UINT64_MAX - weight) return false;
    weight += c.weights[signer];
    if (m.high.statement.view > high.view) { high = m.high.statement; at = i; }
    else if (m.high.statement.view == high.view && !same(m.high.statement, high)) return false;
  }
  return c.quorum && weight >= c.quorum;
}
template<uint32_t N>
static __device__ __noinline__ bool highest_report(const Committee<N>& c, const Node& genesis, Phase phase,
                                                  uint64_t view, const NewViews<N>& messages,
                                                  Certificate<N>& high, CryptoScratch& scratch) {
  uint32_t at;
  if (!highest_report_at(c, genesis, phase, view, messages, at, scratch)) return false;
  high = at < N ? messages.reports[at].high : zero_certificate<N>(c, genesis);
  return true;
}
template<uint32_t N>
static __device__ __noinline__ bool highest_prepare(const Committee<N>& c, const Node& genesis,
                                                   uint64_t view, const NewViews<N>& messages,
                                                   Certificate<N>& high, CryptoScratch& scratch) {
  return highest_report(c, genesis, NEW_VIEW, view, messages, high, scratch);
}
// The view a timeout certificate is for (zero for none). Its check is
// timeout_certificate below; this only reads.
template<uint32_t N> TC_FN uint64_t timeout_view(const TimeoutCertificate<N>& tc) {
  return tc.count && tc.count <= N ? tc.reports[0].report.statement.view : 0;
}
// A timeout certificate checked: timeouts of one view from quorum weight.
// `high` is the statement of the certificate it names.
template<uint32_t N>
static __device__ __noinline__ bool timeout_certificate(const Committee<N>& c, const Node& genesis,
                                                       const TimeoutCertificate<N>& tc, Statement& high,
                                                       CryptoScratch& scratch) {
  uint32_t at;
  if (!timeout_view(tc) || !highest_report_at(c, genesis, TIMEOUT, timeout_view(tc), tc, at, scratch)) return false;
  high = at < N ? tc.reports[at].high.statement : zero_certificate<N>(c, genesis).statement;
  return true;
}
// Which report of a checked timeout certificate holds the certificate it
// names; N when that is the genesis certificate.
template<uint32_t N>
TC_FN uint32_t timeout_high_at(const TimeoutCertificate<N>& tc) {
  uint32_t at = N; uint64_t view = 0;
  for (unsigned i = 0; i < tc.count && i < N; ++i)
    if (tc.reports[i].high.statement.view > view) { view = tc.reports[i].high.statement.view; at = i; }
  return at;
}
template<uint32_t N>
TC_FN bool identical(const TimeoutCertificate<N>& a, const TimeoutCertificate<N>& b) {
  if (a.count != b.count || a.count > N) return false;
  for (unsigned i = 0; i < a.count; ++i)
    if (!same(a.reports[i].report.statement, b.reports[i].report.statement) ||
        !identical(a.reports[i].report.signature, b.reports[i].report.signature) ||
        !identical(a.reports[i].high, b.reports[i].high)) return false;
  return true;
}
template<uint32_t N>
TC_FN Transition record_vote(Safety<N>& s, const Statement& vote) {
  if (vote.phase < PREPARE || vote.phase > COMMIT || vote.view != s.view || vote.market != s.market) return BAD_MESSAGE;
  // A validator that has timed out a view votes no more in it (spec 4.1, A1):
  // so a timeout certificate names a certificate at least as high as any lock
  // taken in that view, and the proposal it justifies is safe for every lock.
  if (s.timeout_sent) return WRONG_VIEW;
  auto bit = 1u << (vote.phase-1);
  if (s.vote_mask & bit) return same(s.votes[vote.phase-1], vote) ? REPEAT : DOUBLE_VOTE;
  s.votes[vote.phase-1] = vote; s.vote_mask |= bit; return ACCEPT;
}
template<uint32_t N>
TC_FN bool voted(const Safety<N>& s, Phase phase, const Statement& qc) {
  auto& old = s.votes[phase-1];
  return (s.vote_mask & (1u << (phase-1))) && old.view == qc.view &&
         old.market == qc.market && equal(old.node, qc.node, 32);
}
// The view a timeout certificate of view t moves its holders to (spec 4.1,
// A1 and A2, read for four phases; review R1, 11 November). Normally t+1. When
// the certificate it names is of view t itself (t's node was prepared but not
// decided), t+2: view t+1 counts as failed too, so the term formula, which
// counts the views between a node and its parent, moves the term on. A TC
// always changes the leader (spec 4.2: only a QC of the view before, which
// here is that view's decision, keeps it).
TC_FN uint64_t timeout_entry(uint64_t t, const Statement& high) {
  if (t >= UINT64_MAX - 2) return UINT64_MAX;
  return t + 1 + (high.view == t ? 1 : 0);
}
// How a proposal in view v is justified (spec 4.1, A2, for four phases), in
// exactly one of two ways:
// - directly: its justify is the prepare certificate of view v-1 AND view
//   v-1 was decided on that node: `decision` is the commit certificate of
//   view v-1 on it ("QC(v-1)", the view before succeeding; view 1 builds on
//   genesis with none). A prepare certificate alone does not keep the term:
//   review R1, a leader that withholds its pre-commit vote must not keep it;
// - after a timeout: it carries the timeout certificate whose entry view is
//   v, and its justify is the certificate that timeout certificate names.
// Anything else is refused: skipping a view needs timeouts from quorum weight.
template<uint32_t N>
static __device__ __noinline__ bool justified(const Committee<N>& c, const Node& genesis, uint64_t view,
                                             const Certificate<N>& justify, const TimeoutCertificate<N>* tc,
                                             CryptoScratch& scratch, const Certificate<N>* decision = nullptr) {
  if (!view) return false;
  if (justify.statement.view + 1 == view) {
    if (!justify.statement.view) return true;
#if TC_CORE_B_CHAIN
    // Chained (docs/consensus.md): QC(v-1) is the whole of view v-1's work; no decision of v-1.
    (void)decision; return true;
#endif
    if (!decision) return false;
    const auto& d = decision->statement;
    return d.phase == COMMIT && d.market == justify.statement.market && d.view == justify.statement.view &&
           equal(d.node, justify.statement.node, 32) && verify_certificate(c, *decision, scratch);
  }
  if (!tc || !timeout_view(*tc)) return false;
  Statement high;
  return timeout_certificate(c, genesis, *tc, high, scratch) && same(high, justify.statement) &&
         timeout_entry(timeout_view(*tc), high) == view;
}
// A regime's first proposal (spec 2.11 step 3, rules 2, 3 and 6; the fallback
// review's finding 5): its node was stored as the regime's first (the tree
// marks it: its proposal carried a quorum of restart reports, F, its parent,
// is the highest node a certificate in them covers, and its view is above
// every view they name: first_node, fallback.cuh). Its justify is F's base
// certificate. Justified while the voter holds no certificate of the regime
// (its highest is still the regime root): with no timeout certificate, or
// with a TC of the view before whose highest certificate is the root (a
// faulty first leader replaced; the next leader proposes again with its own
// reports, possibly naming another F). Once a regime QC exists, proposals
// follow the ordinary rules.
// Whether a first proposal may be made or voted for in `view` (the voter's
// part): no certificate of the regime held, and no TC or a TC entering
// `view` whose highest certificate is the regime root.
template<uint32_t N>
static __device__ __noinline__ bool first_allowed(const Committee<N>& c, const Safety<N>& s, const Node& genesis, uint64_t view,
                                                  const TimeoutCertificate<N>* tc, CryptoScratch& scratch) {
  if (!c.regime) return false;
  const auto root = root_statement(c, s.market);
  if (!same(s.prepared.statement, root)) return false;
  if (!tc) return true;
  Statement high;
  return timeout_view(*tc) && timeout_certificate(c, genesis, *tc, high, scratch) && same(high, root) &&
         timeout_entry(timeout_view(*tc), high) == view;
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ bool first_justified(const Committee<N>& c, const Safety<N>& s, const History<R,S,H,B>& tree,
                                                    uint32_t at, uint64_t view, const Certificate<N>& justify,
                                                    const TimeoutCertificate<N>* tc, CryptoScratch& scratch) {
  if (!c.regime || at >= B || !tree.entries[at].first || tree.entries[at].node.view != view || justify.count) return false;
  auto f = find(tree, tree.entries[at].node.parent);
  if (f == B || !same(justify.statement, base_certificate<N>(tree.entries[f].node).statement)) return false;
  return first_allowed(c, s, tree.genesis, view, tc, scratch);
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ Transition prepare(Safety<N>& candidate, const Committee<N>& c,
                                                  const History<R,S,H,B>& tree, const Vote& proposal,
                                                  const Certificate<N>& justify, CryptoScratch& scratch,
                                                  const TimeoutCertificate<N>* tc = nullptr,
                                                  const Certificate<N>* decision = nullptr) {
  auto& p = proposal.statement;
  if (p.view != candidate.view || p.market != candidate.market) return WRONG_VIEW;
  if (!tree.count || p.phase != PROPOSE || proposal.signature.signer >= N ||
      !verify_vote(c, p, proposal.signature, scratch)) return BAD_MESSAGE;
  auto at = find(tree, p.node);
  // A regime's first node is justified by F's base certificate (first_justified).
  if (at == B && !justify.count && c.regime) return UNAVAILABLE_HISTORY;
  const bool first = first_justified(c, candidate, tree, at, p.view, justify, tc, scratch);
  if (!first) {
    if (!verify_prepare(c, justify, tree.genesis, scratch) || justify.statement.view >= p.view) return BAD_MESSAGE;
    if (!justified(c, tree.genesis, p.view, justify, tc, scratch, decision)) return BAD_MESSAGE;
  }
  uint8_t id[32]; certificate_id(c.genesis, justify.statement, id);
  if (!equal(p.justify, id, 32)) return BAD_MESSAGE;
  if (at == B) return UNAVAILABLE_HISTORY;
  auto& node = tree.entries[at].node;
  if (node.view != p.view || !equal(node.parent, justify.statement.node, 32)) return BAD_MESSAGE;
  // From the leader of its view: the leader of the term the chain gives it
  // (spec 4.2). Only the certificate of the view before (same term), the
  // tenure boundary or a timeout certificate changes who that is. A first
  // node's term is anchored at F (first_term): view v is leader(v)'s.
  Term term; const auto f = first ? find(tree, node.parent) : B;
  const bool termed = first ? f < B && first_term<N>(tree.entries[f].node, p.view, candidate.tenure, term)
                            : view_term(tree, candidate, node.parent, p.view, term);
  if (!termed || proposal.signature.signer != term_leader<N>(term.term)) return BAD_MESSAGE;
  if (!extends(tree, node.id, candidate.committed)) return UNSAFE;
#if TC_CORE_B_CHAIN
  // Chained (note 2.1-2.2): the justify is learned before the vote: it locks its node's parent (if higher) and becomes
  // the voter's highest QC (if higher; the two-chain option's premise 3). The lock test below reads the raised lock.
  if (!first) { chain_lock(candidate, tree, justify.statement.node);
                if (justify.statement.view > candidate.prepared.statement.view) cbc_copy(candidate.prepared, justify); }
#endif
  // (A first node's voter is locked on the regime root, view 0: no lock of
  // the regime yet, whatever F's view, genesis's included.)
  if (first) {}
  else if (!extends(tree, node.id, candidate.locked.statement.node) && justify.statement.view <= candidate.locked.statement.view) return UNSAFE;
  // An empty node only finishes events already on its chain (spec 4.1, B5):
  // a leader cannot hold its tenure, or the market, with empty nodes.
  // A regime's first node is exempt: its commit is what makes F final
  // (regime_settle), so F's events are not finished before it, whatever this
  // voter's own Pm. Without this, a voter whose Pm is F refuses an empty first
  // node that a leader whose Pm lies below F proposes (failure 2 of 13
  // November, scenario 11: validator 3's view-4 node). A first node is one a
  // view, and only while no certificate of the regime is held
  // (first_justified), so the exemption cannot hold a tenure.
#if TC_ND_KEY_EMPTY
  // TC_ND_KEY_EMPTY (off, not adopted): a node that admits a fresh fast key
  // (Node::key_epoch, section 18) is exempt as well. A rejoiner reaches the chain's head only once the load has
  // ended, so its KEY node is often empty, and B5 refused it at every voter: the key never came into force. The
  // grant is the rejoiner's Falcon root's and of its next epoch on this chain (replica.cuh, checked at admission),
  // so a leader holds no tenure with these: one a grant, each moving that validator's epoch on.
  if (!first && !tree.entries[at].event_count && !node.key_epoch && !events_above(tree, candidate, node.parent)) return UNSAFE;
#else
  if (!first && !tree.entries[at].event_count && !events_above(tree, candidate, node.parent)) return UNSAFE;
#endif
  return record_vote(candidate, statement(p.market, PREPARE, p.view, p.node));
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ Transition precommit(Safety<N>& candidate, const Committee<N>& c,
                                                    const History<R,S,H,B>& tree, const Certificate<N>& qc,
                                                    CryptoScratch& scratch) {
  auto& q = qc.statement;
  if (q.view != candidate.view || q.market != candidate.market) return WRONG_VIEW;
  if (q.phase != PREPARE || !verify_certificate(c, qc, scratch)) return BAD_MESSAGE;
  auto at = find(tree, q.node);
  if (at == B) return UNAVAILABLE_HISTORY;
  if (tree.entries[at].node.view != q.view || !voted(candidate, PREPARE, q)) return BAD_MESSAGE;
  auto status = record_vote(candidate, statement(q.market, PRECOMMIT, q.view, q.node));
  if (status == ACCEPT) candidate.prepared = qc;
  return status;
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ Transition commit(Safety<N>& candidate, const Committee<N>& c,
                                                 const History<R,S,H,B>& tree, const Certificate<N>& qc,
                                                 CryptoScratch& scratch) {
  auto& q = qc.statement;
  if (q.view != candidate.view || q.market != candidate.market) return WRONG_VIEW;
  if (q.phase != PRECOMMIT || !verify_certificate(c, qc, scratch)) return BAD_MESSAGE;
  auto at = find(tree, q.node);
  if (at == B) return UNAVAILABLE_HISTORY;
  if (tree.entries[at].node.view != q.view || !voted(candidate, PRECOMMIT, q)) return BAD_MESSAGE;
  auto status = record_vote(candidate, statement(q.market, COMMIT, q.view, q.node));
  if (status == ACCEPT) candidate.locked = qc;
  return status;
}
template<uint32_t N>
TC_FN void enter_view(Safety<N>& s, uint64_t view) {
  s.view = view; s.vote_mask = 0; s.timeout_sent = 0;
  for (unsigned i = 0; i < 3; ++i) s.votes[i] = {};
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ Transition decide(Safety<N>& candidate, const Committee<N>& c,
                                                 const History<R,S,H,B>& tree, const Certificate<N>& prepared,
                                                 const Certificate<N>& qc,
                                                 CryptoScratch& scratch) {
  auto& q = qc.statement;
  if (q.market != candidate.market || q.phase != COMMIT || !verify_certificate(c, qc, scratch)) return BAD_MESSAGE;
  auto at = find(tree, q.node);
  if (at == B) return UNAVAILABLE_HISTORY;
  if (tree.entries[at].node.view != q.view) return BAD_MESSAGE;
  // Catch-up includes the prepare proof as well as the decision proof. A
  // replica that missed earlier phases must retain a real prepare certificate
  // for its next new-view report; a commit signature cannot be relabeled.
  if (prepared.statement.phase != PREPARE || prepared.statement.view != q.view ||
      prepared.statement.market != q.market || !equal(prepared.statement.node, q.node, 32) ||
      !verify_certificate(c, prepared, scratch)) return BAD_MESSAGE;
  // The committed node itself, committed by a Falcon checkpoint certificate
  // alone (CATCH_UP_COMMIT, catch-up): its commit certificate is recorded, so
  // that the validator names it in its checkpoints. Nothing else changes.
  if (equal(candidate.committed, q.node, 32) && !equal(candidate.decided.statement.node, q.node, 32)) {
    candidate.decided = qc;
    if (prepared.statement.view > candidate.prepared.statement.view) candidate.prepared = prepared;
    return ACCEPT;
  }
  // A lagging replica may learn a valid decision after it has left that view.
  // No local vote is required to learn a certified decision; execution is.
  if (extends(tree, candidate.committed, q.node)) return REPEAT;
  if (!extends(tree, q.node, candidate.committed)) return UNSAFE;
  if (q.view == UINT64_MAX) return VIEW_EXHAUSTED;
  Term term;
  if (!node_term(tree, candidate, q.node, term)) return UNAVAILABLE_HISTORY;
  candidate.committed_term = term.term; candidate.committed_start = term.start; copy32(candidate.committed_base, term.base);
  candidate.decided = qc; copy32(candidate.committed, q.node);
  if (prepared.statement.view > candidate.prepared.statement.view) candidate.prepared = prepared;
  candidate.failed_views = 0;
  if (q.view >= candidate.view) enter_view(candidate, q.view+1);
  return ACCEPT;
}
// A timeout names the signer's highest prepare certificate (report_statement);
// the message that carries it carries that certificate and the signer's
// highest timeout certificate too (actor.cuh, publish_output).
template<uint32_t N>
TC_FN Transition timeout(Safety<N>& candidate, const Committee<N>& c, Statement& out) {
  if (candidate.view == UINT64_MAX) return VIEW_EXHAUSTED;
  out = report_statement(c, candidate, TIMEOUT);
  if (candidate.timeout_sent) return REPEAT;
  candidate.timeout_sent = 1;
  // Local timeout emits a durable intent, never advances the view by itself.
  return ACCEPT;
}
// A timeout certificate of view v moves a validator in v or below to v+1 (a
// higher certificate moves it however far behind it is: spec 4.1, A1).
template<uint32_t N>
static __device__ __noinline__ Transition advance(Safety<N>& candidate, const Committee<N>& c, const Node& genesis,
                                                  const TimeoutCertificate<N>& tc, CryptoScratch& scratch) {
  auto view = timeout_view(tc);
  if (!view || tc.reports[0].report.statement.market != candidate.market) return BAD_MESSAGE;
  // A TC of view t moves its holders to t+1 or t+2 (timeout_entry): one of
  // the view before this validator's can still move it, e.g. from view t+1,
  // entered by t's decision, to t+2.
  if (view + 1 < candidate.view) return REPEAT;
  Statement high;
  if (!timeout_certificate(c, genesis, tc, high, scratch)) return BAD_MESSAGE;
  auto entry = timeout_entry(view, high);
  if (entry == UINT64_MAX) return VIEW_EXHAUSTED;
  if (entry <= candidate.view) return REPEAT;
  uint64_t skipped = entry - candidate.view;
  candidate.failed_views = skipped >= uint64_t(UINT32_MAX-candidate.failed_views) ? UINT32_MAX : candidate.failed_views+uint32_t(skipped);
  // The certificate the TC names becomes this validator's highest when it is
  // higher (spec 4.1, A1: a receiver adopts any higher QC it verifies; each
  // report's certificate was checked with the TC), so its next timeout names
  // it and a later TC cannot name an older one.
  auto at = timeout_high_at(tc);
  if (at < N && tc.reports[at].high.statement.view > candidate.prepared.statement.view) candidate.prepared = tc.reports[at].high;
  enter_view(candidate, entry);
  return ACCEPT;
}
// Overflow saturates. This is a protocol wait, not an order lifetime or a
// trading limit. Base wait is an explicit deployment parameter, never inferred
// from synthetic packet timestamps or a host kernel-lease duration.
TC_FN uint64_t view_wait(uint64_t base, uint32_t failures) {
  if (!base) return 0;
  return failures >= 64 || base > (UINT64_MAX >> failures) ? UINT64_MAX : base << failures;
}
TC_FN bool elapsed(uint64_t now, uint64_t start, uint64_t wait) { return wait && now >= start && now-start >= wait; }

template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ bool last_of_term(const History<R,S,H,B>& tree, const Safety<N>& s, const uint8_t id[32]) {
  Term t; auto at = find(tree, id);
  return at < B && node_term(tree, s, id, t) && tree.entries[at].node.position - t.start >= s.tenure;
}
} // namespace tc::consensus
