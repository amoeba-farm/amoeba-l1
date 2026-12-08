#pragma once
#include "codec.cuh"
#include "../runtime/round_trace.cuh"

namespace tc::consensus {
// A Falcon checkpoint: the statement, its signature check and its encoding
// (spec 2.5). The rest of checkpoints is in checkpoint.cuh; this part is apart
// so that journal records (replica.cuh) can carry checkpoints as evidence.
struct Checkpoint {
  uint32_t market, signer;
  Node node;            // the header of the committed node
  uint8_t decision[32]; // certificate id of the commit certificate that decided it or a descendant
  // Bound since the fallback build (spec 2.5, faults B1 and B3 of 4.11):
  // the voting regime, the node it started from (zero for regime 0: genesis,
  // which no fallback began), and `held`, the id of the highest node covered
  // by a checkpoint certificate the signer holds in this regime (zero if none).
  uint64_t regime;
  uint8_t base[32], held[32];
  Signature signature;  // Falcon, by the signer's root
  uint32_t pad[4];      // a multiple of 16 bytes (the compiler hazard)
};
static_assert(sizeof(Checkpoint) % 16 == 0, "a checkpoint's size must stay a multiple of 16");
// "amoeba/tensor/checkpoint/v1", genesis, market, signer, regime, regime base,
// the node header (market, view, position, parent, history, state, id),
// decision, held. The node's sunset flag is bound through its id.
constexpr uint32_t CHECKPOINT_BYTES = 32 + 32 + 4 + 4 + 8 + 32 + (4 + 8 + 8 + 4 * 32) + 32 + 32;
static_assert(CHECKPOINT_BYTES <= sizeof(CryptoScratch::message), "checkpoint statement fits the scratch");
TC_FN void encode_checkpoint(uint8_t* out, const uint8_t genesis[32], const Checkpoint& cp) {
  const uint8_t domain[32] = "amoeba/tensor/checkpoint/v1";
  copy32(out, domain); copy32(out+32, genesis);
  auth::write32(out+64, cp.market); auth::write32(out+68, cp.signer);
  auth::write64(out+72, cp.regime); copy32(out+80, cp.base);
  auto n = out + 112;
  auth::write32(n, cp.node.market); auth::write64(n+4, cp.node.view); auth::write64(n+12, cp.node.position);
  copy32(n+20, cp.node.parent); copy32(n+52, cp.node.history); copy32(n+84, cp.node.state);
  copy32(n+116, cp.node.id); copy32(n+148, cp.decision); copy32(n+180, cp.held);
}
// The one function that checks a checkpoint's Falcon signature.
static __device__ __noinline__ bool checkpoint_signature_valid(const uint8_t key[897], const uint8_t* message,
                                                              const Signature& sig, CryptoScratch& s) {
  return crypto::falcon::verify(key, 897, message, CHECKPOINT_BYTES, sig.bytes, sig.length, s.verify);
}
// A checkpoint is always a Falcon root's, whatever scheme votes are in.
template<uint32_t N>
static __device__ __noinline__ bool verify_checkpoint(const Committee<N>& c, uint32_t market, const Checkpoint& cp,
                                                     CryptoScratch& s) { TC_ROUND_SPAN(CHECKING);
#if TC_S5C_DIAG_CHECKS
  TC_CHECK_SITE(2);
#endif

  if (cp.signer >= N || cp.market != market || cp.node.market != market || !cp.node.view ||
      cp.signature.signer != cp.signer || cp.signature.length < 2 || cp.signature.length > sizeof(cp.signature.bytes) ||
      cp.signature.bytes[1]) return false;
  uint8_t id[32]; node_id(c.genesis, cp.node, id);
  if (!equal(id, cp.node.id, 32)) return false;
  encode_checkpoint(s.message, c.genesis, cp);
  return checkpoint_signature_valid(c.keys[cp.signer], s.message, cp.signature, s);
}
template<uint32_t N>
static __device__ __noinline__ bool sign_checkpoint(const Committee<N>& c, const uint8_t* falcon, uint32_t signer,
                                                   const Node& node, const uint8_t decision[32], Checkpoint& cp,
                                                   CryptoScratch& s, uint64_t regime = 0,
                                                   const uint8_t* base = nullptr, const uint8_t* held = nullptr) {
  if (signer >= N || !falcon) return false;
  cp = {}; cp.market = node.market; cp.signer = signer; cp.node = node; copy32(cp.decision, decision);
  cp.regime = regime; if (base) copy32(cp.base, base); if (held) copy32(cp.held, held);
  cp.signature.signer = signer;
  encode_checkpoint(s.message, c.genesis, cp);
  cp.signature.length = crypto::falcon::sign(falcon, crypto::falcon::PRIVATE_BYTES, s.message, CHECKPOINT_BYTES,
                                             cp.signature.bytes, sizeof(cp.signature.bytes), s.sign);
  return cp.signature.length && verify_checkpoint(c, node.market, cp, s);
}
TC_FN bool identical(const Checkpoint& a, const Checkpoint& b) {
  return a.signer == b.signer && a.market == b.market && equal(a.node.id, b.node.id, 32) &&
         equal(a.decision, b.decision, 32) && a.regime == b.regime && equal(a.base, b.base, 32) &&
         equal(a.held, b.held, 32) && identical(a.signature, b.signature);
}
// A transferable checkpoint certificate: the checkpoints and the headers that
// link them (checked in checkpoint.cuh). Here, before replica.cuh, because a
// restart report (restart.cuh) carries its sender's highest one.
template<uint32_t N, uint32_t L> struct CheckpointCertificate {
  uint32_t count, header_count, pad[2];
  Checkpoint checkpoints[N];
  Node headers[L];   // any order; each named node is linked down to m through them
};

// The halt's threshold (spec 2.11, confirmed): checkpoints from
// validators of more than a third of the weight. One validator's two
// incomparable checkpoints are a slashing proof, not a halt.
// Exactly 3w > t for every pair of 64-bit values, with no multiplication:
// write t = 3q + r (r < 3). If w > q then 3(w - q) >= 3 > r; if w <= q then
// 3w <= 3q <= t. So 3w > t if and only if w > t / 3 (integer division).
// (Before 11 November: `w <= UINT64_MAX / 3 && 3w > t`, which refused weights
// above UINT64_MAX / 3 that are more than a third; found in review.)
TC_FN bool more_than_a_third(uint64_t weight, uint64_t total) { return weight > total / 3; }
template<uint32_t N> TC_FN bool halt_weight(const Committee<N>& c, uint64_t weight) {
  return more_than_a_third(weight, c.total); // more than a third
}
namespace wire {
TC_FN void encode(Writer& w, const Checkpoint& cp) {
  w.u32(cp.market); w.u32(cp.signer); encode(w, cp.node); w.bytes(cp.decision, 32);
  w.u64(cp.regime); w.bytes(cp.base, 32); w.bytes(cp.held, 32); encode(w, cp.signature);
}
TC_FN void decode(Reader& r, Checkpoint& cp) {
  cp = {}; cp.market = r.u32(); cp.signer = r.u32(); decode(r, cp.node); r.bytes(cp.decision, 32);
  cp.regime = r.u64(); r.bytes(cp.base, 32); r.bytes(cp.held, 32); decode(r, cp.signature);
}
template<uint32_t N, uint32_t L> TC_FN void encode(Writer& w, const CheckpointCertificate<N,L>& q) {
  if (q.count > N || q.header_count > L) { w.ok = false; return; }
  w.u32(q.count); w.u32(q.header_count);
  for (unsigned i = 0; i < q.count; ++i) encode(w, q.checkpoints[i]);
  for (unsigned i = 0; i < q.header_count; ++i) encode(w, q.headers[i]);
}
template<uint32_t N, uint32_t L> TC_FN void decode(Reader& r, CheckpointCertificate<N,L>& q) {
  q.count = r.u32(); q.header_count = r.u32(); q.pad[0] = q.pad[1] = 0;
  if (q.count > N || q.header_count > L) { r.ok = false; q.count = q.header_count = 0; return; }
  for (unsigned i = 0; i < q.count; ++i) decode(r, q.checkpoints[i]);
  for (unsigned i = 0; i < q.header_count; ++i) decode(r, q.headers[i]);
}
} // namespace wire

// ---- A self-contained Falcon equivocation proof (spec 2.11; 14 November) -------
// Two checkpoints of one signer, x and y, and the headers from the one with
// the higher view down to the first of its ancestors at or below the other's
// view: checkable by a validator that holds neither node. Views, not
// positions: a node's view is above its parent's (check_history), while a
// node without orders keeps its parent's position, so "the ancestor at
// position p" is not one node. Walking down from the higher node h over
// headers each hashing to its own id, named as its predecessor's parent and of
// a lower view, every ancestor of h above the lower view is seen; the first
// header at or below it is the ancestor nearest that view, so the lower node l
// is an ancestor of h exactly when that header is l. It is not: neither
// extends the other (a node never descends from one of a higher view, nor
// from another of the same view). Zero headers when the two views are equal.
// The checks of signer, regime and signatures are conflict_accept's
// (checkpoint.cuh) and the STOP record's (replica.cuh); this is the ancestry
// part alone.
//
// The capacity of one path, CONFLICT_HEADERS: the headers a validator can hold
// to make a path from (conflict_make, actor.cuh): its committed chain and its
// history tree (B = 16 each in every build), the held certificate's headers
// (RESTART_HEADERS = 24) and the nodes of its checkpoints, the book's held and
// placed checkpoints, the halt evidence (N each, N = 4): 2*16 + 24 + 4*4 = 72.
// A path is a walk over distinct headers, so none it can make is longer; the
// actor checks its own sources fit (static_assert). Not a protocol rule: a
// longer path is not made by this build for want of the headers. One message
// carries a whole path: 56 + 2 * 981 + 4 + 72 * 152 = 12,966 bytes at most,
// within the 65,536 of a message.
constexpr uint32_t CONFLICT_HEADERS = 72;
struct ConflictPath {
  uint32_t count, pad[3];
  Node headers[CONFLICT_HEADERS];   // the higher node's parent first, then its parent, ...
};
static_assert(sizeof(ConflictPath) % 16 == 0, "a conflict path is a multiple of 16 bytes");
// The paths of a STOP record's checkpoint pairs: pair k (evidence 2k, 2k+1)
// has pairs[k]. Count 0 with two different views: no path (the pair was
// judged against the holder's tree, as before 14 November).
template<uint32_t N> struct ConflictPaths { ConflictPath pairs[N]; };
struct ConflictProof { Checkpoint x, y; ConflictPath path; };
static_assert(sizeof(ConflictProof) % 16 == 0, "a conflict proof is a multiple of 16 bytes");
// Whether a pair has a path to check: carried headers, or one view.
TC_FN bool conflict_has_path(const Checkpoint& x, const Checkpoint& y, const ConflictPath& path) {
  return path.count || x.node.view == y.node.view;
}
// The ancestry part of the proof, from the message alone (genesis: the id
// node ids are made with, Committee::genesis).
TC_FN bool conflict_linked(const uint8_t genesis[32], const Checkpoint& x, const Checkpoint& y, const ConflictPath& path) {
  if (path.count > CONFLICT_HEADERS || equal(x.node.id, y.node.id, 32)) return false;
  const Node& low = x.node.view <= y.node.view ? x.node : y.node;
  const Node* at = x.node.view <= y.node.view ? &y.node : &x.node;
  for (unsigned i = 0; i < path.count; ++i) {
    if (at->view <= low.view) return false;                      // headers past the walk's end: not this proof
    const Node& h = path.headers[i]; uint8_t id[32]; node_id(genesis, h, id);
    if (!equal(id, h.id, 32) || !equal(h.id, at->parent, 32) || h.view >= at->view) return false;
    at = &h;
  }
  if (at->view > low.view) return false;                         // the walk stops short of the lower view
  return !equal(at->id, low.id, 32);
}
namespace wire {
TC_FN void encode(Writer& w, const ConflictPath& p) {
  if (p.count > CONFLICT_HEADERS) { w.ok = false; return; }
  w.u32(p.count); for (unsigned i = 0; i < p.count; ++i) encode(w, p.headers[i]);
}
TC_FN void decode(Reader& r, ConflictPath& p) {
  p.count = r.u32(); p.pad[0] = p.pad[1] = p.pad[2] = 0;
  if (p.count > CONFLICT_HEADERS) { r.ok = false; p.count = 0; return; }
  for (unsigned i = 0; i < p.count; ++i) decode(r, p.headers[i]);
}
// A CONFLICT message's body: x, y, the path.
TC_FN void encode(Writer& w, const ConflictProof& p) { encode(w, p.x); encode(w, p.y); encode(w, p.path); }
TC_FN void decode(Reader& r, ConflictProof& p) { decode(r, p.x); decode(r, p.y); decode(r, p.path); }
} // namespace wire
} // namespace tc::consensus
