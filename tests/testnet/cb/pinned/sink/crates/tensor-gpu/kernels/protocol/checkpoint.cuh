#pragma once
#include "replica.cuh"
#include "checkpoint_statement.cuh"

namespace tc::consensus {
// Falcon checkpoints: the third cursor (spec sections 2.5 to 2.9; record
// docs/consensus.md).
//
// A checkpoint is a validator's Falcon root saying "I have executed and
// durably committed this node". A node names its parent, so it covers every
// ancestor too: checkpoints are cumulative. A checkpoint certificate for node
// m is checkpoints from validators of at least a quorum of weight, each naming
// m or a descendant of m, with the headers that link each named node down to
// m. The checkpointed position Pm is the highest such m; Pm <= Cm <= Em.
//
// Each validator signs its next checkpoint over its newest durably committed
// node as soon as its previous one is signed, and signs nothing while that
// node is the one it last checkpointed (the idle rule). No timer, no count.
// The headers of a validator's (or a client's) committed nodes, oldest first,
// each the parent of the next: what links a checkpoint's node down to an
// older one after the history tree has let go of it. L headers are
// allocation, not a rule: a checkpoint naming a node older than the oldest
// kept is simply not linked, and newer checkpoints follow it.
template<uint32_t L> struct HeaderChain {
  Node headers[L];
  // When each header was appended (the device's globaltimer, nanoseconds): a
  // diagnostic for the lag of Pm behind Cm, never read by any rule.
  uint64_t at_ns[(L + 1) / 2 * 2];
  uint32_t count, pad[3];
};
__device__ inline uint64_t device_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template<uint32_t L> TC_FN void chain_init(HeaderChain<L>& chain, const Node& genesis) {
  chain.count = 1; chain.headers[0] = genesis; chain.at_ns[0] = 0; chain.pad[0] = chain.pad[1] = chain.pad[2] = 0;
}
template<uint32_t L> TC_FN uint32_t chain_find(const HeaderChain<L>& chain, const uint8_t id[32]) {
  for (unsigned i = chain.count; i-- > 0;) if (equal(chain.headers[i].id, id, 32)) return i;
  return L;
}
template<uint32_t L> TC_FN void chain_append(HeaderChain<L>& chain, const Node& node) {
  if (!chain.count || !equal(node.parent, chain.headers[chain.count-1].id, 32)) return;
  if (chain.count == L) {
    for (unsigned i = 1; i < L; ++i) { chain.headers[i-1] = chain.headers[i]; chain.at_ns[i-1] = chain.at_ns[i]; }
    --chain.count;
  }
  chain.at_ns[chain.count] = device_ns(); chain.headers[chain.count++] = node;
}
// The committed node moved from `before` to the tree's committed node: append
// the headers in between, oldest first. Called before the tree is pruned.
template<uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN void chain_record(HeaderChain<L>& chain, const History<R,S,H,B>& tree, const uint8_t committed[32]) {
  if (!chain.count) return;
  const uint8_t* last = chain.headers[chain.count-1].id;
  uint32_t path[B], n = 0, at = find(tree, committed);
  while (at < B && n < B && !equal(tree.entries[at].node.id, last, 32)) {
    path[n++] = at;
    if (!tree.entries[at].node.view) return;
    at = find(tree, tree.entries[at].node.parent);
  }
  if (at == B) return;
  while (n) chain_append(chain, tree.entries[path[--n]].node);
}

// The newest checkpoint held from each validator, and the cursor they give.
// `held` is the newest by position, as received (it may name a node this
// holder cannot place yet, or ever: then it is only possible halt evidence).
// `placed` is the newest of each validator's checkpoints that this holder
// could place on its own committed chain (book_cursor): what the cover counts.
// (11 November, review of the votes branch, findings 1 and 2.)
template<uint32_t N> struct CheckpointBook {
  Checkpoint held[N];
  uint32_t valid[(N + 3) / 4 * 4];
  uint32_t covered_valid, pad[5];
  Node covered;          // the node Pm names (genesis until a certificate forms)
  Checkpoint placed[N];
  uint32_t placed_valid[(N + 3) / 4 * 4];
};
template<uint32_t N> TC_FN void book_init(CheckpointBook<N>& book, const Node& genesis) {
  for (auto& v : book.valid) v = 0;
  for (auto& v : book.placed_valid) v = 0;
  book.covered_valid = 1; for (auto& p : book.pad) p = 0; book.covered = genesis;
}
// Whether `named` is `m` or a descendant of it, as far as the holder can show
// from its own headers: its committed chain (oldest first), then its history
// tree, whose nodes past the committed node extend every node of the chain.
template<uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN bool descends(const HeaderChain<L>& chain, const History<R,S,H,B>& tree, const uint8_t committed[32],
                    const Node& named, const Node& m) {
  if (equal(named.id, m.id, 32)) return true;
  auto j = chain_find(chain, m.id), at = chain_find(chain, named.id);
  if (j < L && at < L) return at > j;
  if (j < L) return extends(tree, named.id, committed);
  return extends(tree, named.id, m.id);
}
// Where `named` sits on the holder's committed chain: its index in the
// chain, the committed node's index (count-1) for a node of the tree past the
// committed node (Pm <= Cm), or L when the holder cannot place it there (a node
// on another branch, past a gap, or made up). Chain indices are the ancestry
// order of the chain: equal positions (nodes without new orders) included.
template<uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN uint32_t chain_place(const HeaderChain<L>& chain, const History<R,S,H,B>& tree, const uint8_t committed[32],
                           const Node& named) {
  if (!chain.count) return L;
  auto at = chain_find(chain, named.id);
  if (at < L) return at;
  if (equal(chain.headers[chain.count-1].id, committed, 32) && find(tree, named.id) < B &&
      extends(tree, named.id, committed)) return chain.count - 1;
  return L;
}
// The checkpoint certificate this holder can show from what it holds: among
// the checkpoints it can place on its own committed chain (one a validator,
// the newer of `held` and `placed`), the newest chain node m such that the
// checkpoints naming m or a descendant of m weigh a quorum. A checkpoint the
// holder cannot place counts for nothing here, so it cannot block a cover the
// others form (finding 1 of the review of 11 November); it stays held, as
// possible halt evidence. The order is the chain's ancestry order, not
// position, so equal positions cannot reorder it (finding 2). A node past the
// committed one counts as the committed node: Pm <= Cm. m is always a node
// some checkpoint of the quorum names, or the committed node they descend from.
template<uint32_t N, uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN bool checkpoint_cover(const Committee<N>& c, const CheckpointBook<N>& book, const HeaderChain<L>& chain,
                            const History<R,S,H,B>& tree, const uint8_t committed[32], Node& out) {
  if (!chain.count || !c.quorum) return false;
  uint32_t index[N];
  for (unsigned i = 0; i < N; ++i) {
    index[i] = L;
    if (book.valid[i]) index[i] = chain_place(chain, tree, committed, book.held[i].node);
    if (book.placed_valid[i]) {
      auto p = chain_place(chain, tree, committed, book.placed[i].node);
      if (p < L && (index[i] == L || p > index[i])) index[i] = p;
    }
  }
  // The highest chain index j at which the checkpoints placed at j or above
  // weigh a quorum. Weights are added with an overflow guard.
  uint32_t best = L;
  for (unsigned i = 0; i < N; ++i) {
    if (index[i] == L || (best < L && index[i] <= best)) continue;
    uint64_t weight = 0; bool overflow = false;
    for (unsigned k = 0; k < N; ++k)
      if (index[k] < L && index[k] >= index[i]) {
        if (weight > UINT64_MAX - c.weights[k]) overflow = true; else weight += c.weights[k];
      }
    if (!overflow && weight >= c.quorum) best = index[i];
  }
  if (best == L) return false; // below a quorum, no certificate
  out = chain.headers[best];
  return true;
}
// Keep `cp` (verified) if it is newer than what is held from its signer, or if
// what is held is not the newest one this holder could place (book_cursor
// copies a placeable one into `placed`): a checkpoint naming a node the holder
// cannot place (a made-up one at a position nobody reaches, say) does not pin
// the slot against that validator's later ones. Returns whether anything changed.
template<uint32_t N> TC_FN bool book_hold(CheckpointBook<N>& book, const Checkpoint& cp) {
  if (cp.signer >= N) return false;
  auto& held = book.held[cp.signer];
  if (book.valid[cp.signer] && identical(held, cp)) return false;
  const bool newer = !book.valid[cp.signer] || cp.node.position > held.node.position ||
                     (cp.node.position == held.node.position && cp.node.view > held.node.view);
  const bool unplaced = book.valid[cp.signer] &&
                        !(book.placed_valid[cp.signer] && identical(book.placed[cp.signer], held));
  if (!newer && !unplaced) return false;
  held = cp; book.valid[cp.signer] = 1; return true;
}
// Recompute Pm from what is held. It only moves forward along the holder's
// chain (finding 2: never back to an ancestor at an equal position).
template<uint32_t N, uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN bool book_cursor(const Committee<N>& c, CheckpointBook<N>& book, const HeaderChain<L>& chain,
                       const History<R,S,H,B>& tree, const uint8_t committed[32]) {
  // What each validator's held checkpoint places at, kept if newer on the chain.
  for (unsigned i = 0; i < N; ++i) {
    if (!book.valid[i]) continue;
    auto p = chain_place(chain, tree, committed, book.held[i].node);
    if (p == L) continue;
    auto q = book.placed_valid[i] ? chain_place(chain, tree, committed, book.placed[i].node) : L;
    if (!book.placed_valid[i] || q == L || p > q) { book.placed[i] = book.held[i]; book.placed_valid[i] = 1; }
  }
  Node m;
  if (!checkpoint_cover(c, book, chain, tree, committed, m)) return false;
  if (book.covered_valid) {
    if (equal(m.id, book.covered.id, 32)) return false;
    auto now = chain_find(chain, m.id), was = chain_find(chain, book.covered.id);
    // m is a chain node (checkpoint_cover). The covered node still in the chain
    // must be an older one; one that left the chain is older than all of it.
    if (now == L || (was < L && now <= was)) return false;
  }
  book.covered = m; book.covered_valid = 1; return true;
}

// ---- The halt (spec 2.11) ------------------------------------------------------
enum Relation : uint32_t { RELATED, INCOMPARABLE, UNKNOWN_RELATION };
// How a checkpoint's node stands to the holder's committed node `committed`
// (the chain's last header). Incomparable only when shown:
// - a node of the tree that neither extends nor is extended by it;
// - a node not in the chain whose parent is a chain node other than the
//   committed one: a second child of an ancestor of the committed node, so not
//   an ancestor of it (its ancestors there are the chain) and not a descendant
//   (that would make the ancestor its own descendant), whatever its position,
//   equal or ahead (finding 3 of the review of 11 November);
// - a node not in the chain at a position strictly between the chain's oldest
//   and the committed node's (every ancestor there is in the chain, and no
//   descendant can be that low).
// A node the holder cannot place is UNKNOWN and never evidence. Limit: the
// chain holds L headers (B = 16 in the runtime and the network kernel), so a
// fork is shown only if it leaves the chain within the last L committed nodes,
// or (third case) lies above the oldest of them; an older fork is UNKNOWN.
template<uint32_t L, uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN Relation relation_to_committed(const HeaderChain<L>& chain, const History<R,S,H,B>& tree, const Node& named) {
  if (!chain.count) return UNKNOWN_RELATION;
  const auto& committed = chain.headers[chain.count-1];
  if (chain_find(chain, named.id) < L) return RELATED;
  if (find(tree, named.id) < B && find(tree, committed.id) < B)
    return extends(tree, named.id, committed.id) || extends(tree, committed.id, named.id) ? RELATED : INCOMPARABLE;
  auto parent = chain_find(chain, named.parent);
  if (parent < L && parent + 1 < chain.count) return INCOMPARABLE; // a sibling of chain node parent+1
  if (named.position < committed.position && named.position > chain.headers[0].position) return INCOMPARABLE;
  return UNKNOWN_RELATION;
}
// Two checkpoints of one root on nodes neither of which extends the other,
// as far as the holder's tree shows it: a Falcon equivocation proof.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
TC_FN bool pair_incomparable(const History<R,S,H,B>& tree, const Checkpoint& x, const Checkpoint& y) {
  if (x.signer != y.signer || equal(x.node.id, y.node.id, 32) || equal(x.node.parent, y.node.id, 32) ||
      equal(y.node.parent, x.node.id, 32)) return false;
  if (find(tree, x.node.id) == B || find(tree, y.node.id) == B) return false;
  return !extends(tree, x.node.id, y.node.id) && !extends(tree, y.node.id, x.node.id);
}
// ---- The same proof, carried (14 November) ------------------------------------
// pair_incomparable decides from the holder's tree, so a proof about a node
// only one validator ever held went nowhere (the halted-alone run of 13 and
// 14 November). A ConflictProof (checkpoint_statement.cuh) carries the
// headers that show it, and any validator checks it from the message.
//
// Accepted: two checkpoints of one signer, each in the verifier's market,
// regime and regime base (as the tree path's are: accept_checkpoint admits
// only those, and the book holds only those; a fallback restarts both, so a
// checkpoint of a voided branch or of the regime before never pairs with one
// of this regime: B3, decision 2 of 12 November), on two different nodes
// neither of which extends the other as the headers show (conflict_linked),
// each signature valid. Every condition of pair_incomparable holds: one
// signer, different ids, neither the other's parent, neither extends the
// other; only where the ancestry is read from changed. The hash links are
// checked before the two Falcon signatures.
template<uint32_t N>
static __device__ __noinline__ bool conflict_accept(const Committee<N>& c, uint32_t market, uint64_t regime,
                                                    const uint8_t base[32], const ConflictProof& p, CryptoScratch& s) {
  const auto& x = p.x; const auto& y = p.y;
  if (x.signer >= N || x.signer != y.signer) return false;
  for (const Checkpoint* cp : {&x, &y})
    if (cp->market != market || cp->regime != regime || !equal(cp->base, base, 32)) return false;
  if (!conflict_linked(c.genesis, x, y, p.path)) return false;
  return verify_checkpoint(c, market, x, s) && verify_checkpoint(c, market, y, s);
}
// Make the path for two checkpoints this validator holds: walk down from the
// higher view over the headers `find` returns (a pointer to a header with the
// id asked for, or null), then keep it only if it checks (conflict_linked):
// what a peer will check is exactly what was made. False: the headers held do
// not reach the lower view, or they show the two related.
template<typename Find>
TC_FN bool conflict_make(const uint8_t genesis[32], const Checkpoint& x, const Checkpoint& y, Find find, ConflictProof& out) {
  if (x.signer != y.signer || equal(x.node.id, y.node.id, 32)) return false;
  const Node& low = x.node.view <= y.node.view ? x.node : y.node;
  const Node* at = x.node.view <= y.node.view ? &y.node : &x.node;
  out.path.count = 0;
  while (at->view > low.view) {
    const Node* parent = find(at->parent);
    if (!parent || out.path.count == CONFLICT_HEADERS) return false;
    out.path.headers[out.path.count++] = *parent; at = parent;
  }
  out.x = x; out.y = y;
  return conflict_linked(genesis, out.x, out.y, out.path);
}

// ---- A transferable checkpoint certificate -----------------------------------
// What a client or an exit is handed: the checkpoints and the headers that link
// them, checked with nothing but the committee.
// (CheckpointCertificate itself is in checkpoint_statement.cuh, since the
// fallback build: a restart report in a journal record carries one.)
// Whether checkpoint node `from` is `to` or is shown to descend from it, by
// walking `from`'s parents through the certificate's headers.
template<uint32_t N, uint32_t L>
TC_FN bool certificate_linked(const CheckpointCertificate<N,L>& q, const Node& from, const Node& to) {
  if (equal(from.id, to.id, 32)) return true;
  Node at = from;
  for (unsigned step = 0; step <= q.header_count; ++step) {
    if (at.position < to.position) return false;   // positions never grow towards the parents
    if (equal(at.parent, to.id, 32)) return true;
    unsigned i = 0;
    for (; i < q.header_count; ++i) if (equal(q.headers[i].id, at.parent, 32)) break;
    if (i == q.header_count) return false;
    at = q.headers[i];
  }
  return false;
}
// The covered node m, computed by any verifier (spec 2.6), independent of the
// order of the checkpoints (finding 2 of the review of 11 November): a named
// node qualifies when the checkpoints shown to name it or a descendant of it
// weigh a quorum; m is the qualifying node every other qualifying node is shown
// to be an ancestor of. Qualifying nodes not so ordered: refused. Each header
// must hash to its own id.
template<uint32_t N, uint32_t L>
static __device__ __noinline__ bool verify_checkpoint_certificate(const Committee<N>& c, uint32_t market,
                                                                 const CheckpointCertificate<N,L>& q, Node& m,
                                                                 CryptoScratch& s) {
  if (!c.quorum || !q.count || q.count > N || q.header_count > L) return false;
  for (unsigned i = 0; i < q.header_count; ++i) {
    uint8_t id[32]; node_id(c.genesis, q.headers[i], id);
    if (!equal(id, q.headers[i].id, 32)) return false;
  }
  for (unsigned i = 0; i < q.count; ++i) {
    for (unsigned j = 0; j < i; ++j) if (q.checkpoints[j].signer == q.checkpoints[i].signer) return false;
    if (!verify_checkpoint(c, market, q.checkpoints[i], s)) return false;
  }
  uint32_t best = N; bool qualifies[N] = {};
  for (unsigned i = 0; i < q.count; ++i) {
    uint64_t weight = 0;
    for (unsigned k = 0; k < q.count; ++k)
      if (certificate_linked(q, q.checkpoints[k].node, q.checkpoints[i].node)) {
        auto w = c.weights[q.checkpoints[k].signer];
        weight = weight > UINT64_MAX - w ? UINT64_MAX : weight + w;
      }
    qualifies[i] = weight >= c.quorum;
    if (qualifies[i] && (best == N || certificate_linked(q, q.checkpoints[i].node, q.checkpoints[best].node))) best = i;
  }
  if (best == N) return false;
  for (unsigned i = 0; i < q.count; ++i)
    if (qualifies[i] && !certificate_linked(q, q.checkpoints[best].node, q.checkpoints[i].node)) return false;
  m = q.checkpoints[best].node;
  return true;
}
// The exit check, a test hook (spec A6, 2.6, 2.7; B1 and B3 of 4.11): value at
// `position` may leave the chain only on a checkpoint certificate covering it,
// never on a decision, and only on one quorum weight has ACKNOWLEDGED (the
// fallback point's guarantee rests on that), in the verifier's own regime and
// base (a certificate of a regime a fallback ended is void above F). The one
// release predicate. `q` holds the checkpoints (naming m or descendants of
// it) and the headers linking them; a node h at or below m is acknowledged
// when checkpoints of quorum weight name in `held` h or a node shown to
// descend from h. Review of 768b716a, finding 2: before, any valid
// certificate released, of any regime.
template<uint32_t N, uint32_t L>
TC_FN const Node* certificate_header(const CheckpointCertificate<N,L>& q, const Node& m, const uint8_t id[32]) {
  if (equal(m.id, id, 32)) return &m;
  for (unsigned h = 0; h < q.header_count; ++h) if (equal(q.headers[h].id, id, 32)) return &q.headers[h];
  for (unsigned k = 0; k < q.count; ++k) if (equal(q.checkpoints[k].node.id, id, 32)) return &q.checkpoints[k].node;
  return nullptr;
}
template<uint32_t N, uint32_t L>
static __device__ __noinline__ bool exit_releasable(const Committee<N>& c, uint32_t market,
                                                   const CheckpointCertificate<N,L>& q, uint64_t position,
                                                   CryptoScratch& s) {
  static const uint8_t zero[32] = {};
  const uint8_t* base = c.regime ? c.base : zero;
  for (unsigned i = 0; i < q.count && i < N; ++i)
    if (q.checkpoints[i].regime != c.regime || !equal(q.checkpoints[i].base, base, 32)) return false;
  Node m;
  if (!verify_checkpoint_certificate(c, market, q, m, s)) return false;
  for (unsigned i = 0; i < q.count; ++i) {
    const Node* h = certificate_header(q, m, q.checkpoints[i].held);
    if (!h || position > h->position || !certificate_linked(q, m, *h)) continue;
    uint64_t weight = 0;
    for (unsigned k = 0; k < q.count; ++k) {
      const Node* named = certificate_header(q, m, q.checkpoints[k].held);
      if (named && certificate_linked(q, *named, *h))
        weight = weight > UINT64_MAX - c.weights[q.checkpoints[k].signer] ? UINT64_MAX : weight + c.weights[q.checkpoints[k].signer];
    }
    if (weight >= c.quorum) return true;
  }
  return false;
}
// The signer worker (spec A3, A5) and its hand-off with the authority, the
// validator's turns. The worker may run beside the step lease, in another
// launch (runtime tc_runtime_checkpoint), so the two share nothing but this
// slot, and the slot has one writer at a time, passed on by `state`:
//
//   IDLE       the authority owns every field. It writes `node` and
//              `decision`, then fences and sets REQUESTED.
//   REQUESTED  waiting for a worker. A worker claims it (compare-and-swap to
//              SIGNING); one claim succeeds, so there is one worker however
//              many launches look: the signers' launch beside the lease, or
//              the lease itself when its turn has to wait (runtime.cu).
//   SIGNING    the claiming worker owns `result`, `crypto`, `last_ns` and
//              `failed`; it reads `node`, `decision` (written before the
//              release it acquired) and the fields fixed at start. When done
//              it fences and sets SIGNED.
//   SIGNED     the authority owns everything again (it fences after reading
//              the state, before the result): it takes the result and sets IDLE.
//
// Fixed from actor_init on, read by both: `signer`, `genesis`, `public_key`,
// `key` (the validator's expanded Falcon private key, which nothing writes after
// init). Nothing else of the actor is read or written by the worker: not its
// error, book, link, encoding scratch, replica, history or chain
// (each field has its fence). The
// counters after `crypto` are the authority's alone.
// handoff-model: begin (tests/handoff_model.py compiles this text)
enum SignerState : uint32_t { SIGNER_IDLE, SIGNER_REQUESTED, SIGNER_SIGNED, SIGNER_SIGNING };
struct CheckpointSigner {
  uint32_t state, signer, failed, pad;
  Node node;
  uint8_t decision[32];
  Checkpoint result;
  CryptoScratch crypto;
  uint64_t signed_count, sign_ns, lag_sum_ns, lag_max_ns, lag_count, last_ns;
  uint8_t genesis[32], public_key[912];
  const crypto::falcon::ExpandedKey* key; uint64_t key_pad;
  // Set by the authority with node and decision (fallback.cuh,
  // checkpoint_request_fields): the regime, its base and `held` the checkpoint
  // binds (spec 2.5, B1/B3).
  uint64_t regime, regime_pad;
  uint8_t base[32], held[32];
};
static_assert(sizeof(CheckpointSigner) % 16 == 0, "the signer's size must stay a multiple of 16");
// An atomic read, then a fence (acquire): seeing a state published by the
// other side's fence-then-exchange guarantees what was written before it.
// (A volatile read does not: review of 11 November, finding 2.)
TC_FN uint32_t signer_state(const CheckpointSigner& w) {
  auto s = atomicAdd(const_cast<uint32_t*>(&w.state), 0u); __threadfence(); return s;
}
// Publish a state after the fields it hands over (release).
TC_FN void signer_publish(CheckpointSigner& w, uint32_t state) {
  __threadfence(); atomicExch(&w.state, state);
}
// The worker: sign the requested node with only the slot's fields. The same
// bytes as sign_checkpoint (the same statement and deterministic Falcon), and
// the same check of its own signature.
static __device__ __noinline__ bool signer_work(CheckpointSigner& w) {
  if (signer_state(w) != SIGNER_REQUESTED || atomicCAS(&w.state, SIGNER_REQUESTED, SIGNER_SIGNING) != SIGNER_REQUESTED) return false;
  __threadfence(); // acquire: node and decision were written before REQUESTED
  auto started = device_ns(); auto& cp = w.result; auto& s = w.crypto;
  cp = {}; cp.market = w.node.market; cp.signer = w.signer; cp.node = w.node; copy32(cp.decision, w.decision);
  cp.regime = w.regime; copy32(cp.base, w.base); copy32(cp.held, w.held);
  cp.signature.signer = w.signer;
  encode_checkpoint(s.message, w.genesis, cp);
  cp.signature.length = crypto::falcon::sign_expanded(*w.key, s.message, CHECKPOINT_BYTES,
                                             cp.signature.bytes, sizeof(cp.signature.bytes), s.sign);
  uint8_t id[32]; node_id(w.genesis, cp.node, id);
  w.failed = !cp.signature.length || cp.signature.bytes[1] || !equal(id, cp.node.id, 32) ||
             !checkpoint_signature_valid(w.public_key, s.message, cp.signature, s);
  w.last_ns = device_ns() - started;
  signer_publish(w, SIGNER_SIGNED);
  return true;
}
// handoff-model: end
// What a validator may checkpoint now: its committed node as of its last
// durable acknowledgement (the DECISION record that committed it has been
// acknowledged), never a node only staged. Nothing while recovering, and
// nothing for genesis. `decision` names the commit certificate that decided it.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool checkpoint_target(const Replica<R,S,H,B,N,Bytes>& r, const Committee<N>& c, Node& node, uint8_t decision[32]) {
  if (r.recovering) return false;
  const auto& durable = r.stable.safety; // acknowledged state only
  auto at = find(r.history, durable.committed);
  if (at == B || !r.history.entries[at].node.view || !durable.decided.count) return false;
  // A node committed by a checkpoint certificate alone (CATCH_UP_COMMIT) has
  // no commit certificate of its own to name: wait for the next decision.
  if (!equal(durable.decided.statement.node, durable.committed, 32)) return false;
  node = r.history.entries[at].node; certificate_id(c.genesis, durable.decided.statement, decision);
  return true;
}
} // namespace tc::consensus
