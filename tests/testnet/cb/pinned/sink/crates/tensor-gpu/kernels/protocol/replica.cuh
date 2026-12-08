#pragma once
#include "codec.cuh"
#include "journal.cuh"
#include "checkpoint_statement.cuh"
#include "restart.cuh"
#include "event_ring.cuh"

namespace tc::consensus {
enum CommandKind : uint32_t {
  STORE_PREFIX = 1, FOLLOW_PROPOSAL, PREPARE_CERTIFICATE, PRECOMMIT_CERTIFICATE,
  DECISION, TIMEOUT_CERTIFICATE,
  // These are GPU-local actions. Network decoding must not invoke them.
  LOCAL_TIMEOUT, ANNOUNCE_VIEW, LEADER_PROPOSAL,
  // The halt and the stop (spec 2.11, steps 1 and 2), each journaled with its
  // evidence and durable before it acts. GPU-local too.
  HALT, STOP,
  // The restart (spec 2.11 step 3):
  // RESTART, this validator's restart report, journaled before its Falcon
  // signature is published; FALLBACK, the reset to F from a quorum of restart
  // reports, the one record that moves `committed` backward. GPU-local.
  RESTART, FALLBACK,
  // The checkpoint certificate this validator names in `held` from now on,
  // journaled before any checkpoint names it, so that what an acknowledgement
  // promised survives a restart (review of 768b716a, finding 1). GPU-local.
  // Since 13 November no longer staged as a record of its own (the held
  // slot, fallback.cuh HeldSlot, and DECISION records carry it); the kind
  // frames the slot's copies, and a peer's journal may still hold one.
  HELD,
  // History fetched while halted (spec 2.11 "Fetching F while halted", the
  // fallback review's finding 9): a node and its events, hash-linked to a node
  // a Falcon checkpoint certificate covers (carried in the record) and
  // re-executed from its parent's state; no fast-key certificate is read.
  // GPU-local: the actor stages it from a history response.
  CERTIFIED_HISTORY,
  // Catch-up from a peer's journal,
  // GPU-local too. CATCH_UP_NODE: a node and its events, admitted only by
  // re-executing them from the parent. CATCH_UP_COMMIT: a Falcon checkpoint
  // certificate (restart.reports[0].certificate, as HELD's) of this
  // validator's regime covering a node of its tree that extends its committed
  // node: that node is committed (spec 2.6, a catch-up proof).
  CATCH_UP_NODE, CATCH_UP_COMMIT
};
enum Origin : uint32_t { NETWORK, LOCAL, RECOVERY };
#if TC_SETTLEMENT
// WAITING_FOR_IMPORT: a catch-up node waits for its import row in this validator's ring.
enum ApplyCommand : uint32_t { STAGED, NO_CHANGE, REJECTED, WAITING_FOR_IO, STORAGE_EXHAUSTED, MEMORY_UNAVAILABLE, WAITING_FOR_GPU, WAITING_FOR_IMPORT };
#else
enum ApplyCommand : uint32_t { STAGED, NO_CHANGE, REJECTED, WAITING_FOR_IO, STORAGE_EXHAUSTED, MEMORY_UNAVAILABLE, WAITING_FOR_GPU };
#endif
enum OutputKind : uint32_t { NO_OUTPUT, SEND_VOTE, SEND_NEW_VIEW, SEND_PROPOSAL, FINAL_ACK, SEND_RESTART };
template<uint32_t N, uint32_t H> struct alignas(16) Command {
  uint32_t kind, count;
  Node node;
#if TC_STREAM_RING
  EventSpan events;   // the node's events, in the owner's stream ring (event_ring.cuh)
#else
  auth::Request events[H];
#endif
  Vote proposal;
  Certificate<N> proof, decision;
  NewViews<N> reports;
  // HALT: checkpoints from validators of more than a third of the weight on
  // nodes neither an ancestor nor a descendant of this validator's committed
  // node. STOP: pairs (2i, 2i+1) of one root's checkpoints on nodes neither of
  // which extends the other, from roots of more than a third of the weight.
  uint32_t evidence_count, evidence_pad[3];
  Checkpoint evidence[2 * N];
  // STOP: pairs (2i, 2i+1) of one root's conflicting Falcon votes (spec 2.11,
  // finding 12): checked in both variants, counted under variant B only.
  uint32_t vote_evidence_count, vote_evidence_pad[3];
  Vote vote_evidence[2 * N];
  // FALLBACK: the first proposal's quorum of restart reports.
  // LEADER_PROPOSAL/STORE_PREFIX of a regime's first node: the reports that
  // name F, its parent. RESTART: reports[0], this validator's, unsigned.
  // HELD, CERTIFIED_HISTORY and CATCH_UP_COMMIT: reports[0].certificate.
  // DECISION in a journal record: reports[0].certificate, the certificate
  // held (count 1), or none; on the wire to peers a decision never carries one.
  // STOP (14 November): no reports; in the same bytes, `paths`, the header
  // path of each checkpoint pair (checkpoint_statement.cuh, ConflictPaths).
  // The command's size and every other kind's bytes are unchanged.
  union {
    RestartSet<N> restart;
    ConflictPaths<N> paths;
  };
  static_assert(sizeof(ConflictPaths<N>) <= sizeof(RestartSet<N>), "a STOP's paths fit where its restart reports are");
  // STORE_PREFIX/LEADER_PROPOSAL of a node that enters the sunset: its order.
  SunsetOrder<N> sunset;
  // FALLBACK (the fallback review's finding 5): the first proposal's view v
  // and this validator's own acknowledged checkpointed node Pm, what
  // `committed` is set to. 168 bytes where 8 were: the structure grows by 160.
  uint64_t first_view;
  Node root;
  uint64_t restart_pad;
#if TC_MAKER_SLOTS
  // STORE_PREFIX/LEADER_PROPOSAL, CATCH_UP_NODE and CERTIFIED_HISTORY: the
  // node's slot section (spec 2 sections 4.1 and 4.3), applied at its start;
  // `node.slots` is its hash. Replay, recovery and catch-up read it from here
  // (the journal's record): no model runs there.
  uint32_t section_len, section_pad[3];
  uint8_t section[(slots::SECTION_MAX_BYTES + 15) / 16 * 16];
#endif
#if TC_NODISK
  // STORE_PREFIX/LEADER_PROPOSAL of a node that admits a fresh fast key (node.key_epoch set): the grant,
  // whose fields the node carries and whose Falcon signature is checked where the node is admitted (section 18).
  KeyGrant key_grant;
#endif
};
} // namespace tc::consensus
#include "command_fragments.cuh"
namespace tc::consensus {
#if TC_CORE_B
// Core B (core_b.cuh, included at the end of batch_wire.cuh): a proposed node is stored without re-execution, once
// this validator computed its order root and holds the result it carries (evaluate); its journal is its head only.
namespace coreb {
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B>
__device__ HistoryResult store_node(History<R,S,H,B>& tree, const auth::Genesis<R>& genesis, const Node& node,
                                    const auth::Request* events, uint32_t count, uint32_t validator, uint64_t view);
template<uint32_t N, uint32_t H> TC_FN bool head_plan(const Command<N,H>& c, FragScratch<H>& s);
}
#endif
template<uint32_t N, uint32_t H> struct alignas(16) HaltShare {
  uint32_t stop, claim, ready, pad;
  Command<N,H> halt;   // kind HALT, with the evidence of the market that found it
};
template<uint32_t N, uint32_t H> TC_FN void halt_share_publish(HaltShare<N,H>* share, const Command<N,H>& halt) {
  if (!share) return;
  atomicExch(&share->stop, 1u); __threadfence();            // stop first
  if (atomicCAS(&share->claim, 0u, 1u) != 0u) return;       // one writer of the evidence
  share->halt = halt; __threadfence();
  atomicExch(&share->ready, 1u);                            // the evidence is whole
}
template<uint32_t N, uint32_t H> TC_FN bool halt_share_take(HaltShare<N,H>* share, Command<N,H>& out) {
  if (!share || !word_set(&share->ready)) return false;
  __threadfence(); out = share->halt;
  return out.kind == HALT && out.evidence_count;
}
// Zero a large structure in place, 16 bytes at a time. `x = {}` on a Command
// (about 90 KB since it carries restart reports) may build the zero value on
// the thread's stack first, beyond its 64 KiB.
// One out-of-line loop, never unrolled: inlined and unrolled at every call
// site it multiplied the compiler's work (the consensus kernel's front end
// took several times as long).
static __device__ __noinline__ void zero_bytes16(uint4* p, size_t n) {
#pragma unroll 1
  for (size_t i = 0; i < n; ++i) p[i] = make_uint4(0, 0, 0, 0);
}
template<typename T> __device__ __forceinline__ void zero_fill(T& x) {
  static_assert(sizeof(T) % 16 == 0 && alignof(T) >= 16, "zero_fill: a 16-aligned structure");
  zero_bytes16(reinterpret_cast<uint4*>(&x), sizeof(T) / 16);
}
#if TC_S5C_COMMAND || TC_S5C_DIAG
// S5c (TC_S5C_COMMAND): a Command is cleared and copied up to its count of
// events. Nothing reads events at or past `count` (every encoder, decoder,
// store and leaf loop is bounded by it), so what those slots hold does not
// matter; the whole structure was cleared or copied by the one dispatching
// lane several times a turn (O(H) a turn: 3.6 MB at H = 4,096).
static __device__ __noinline__ void zero_words(uint32_t* p, size_t n) {
#pragma unroll 1
  for (size_t i = 0; i < n; ++i) p[i] = 0;
}
static __device__ __noinline__ void copy_words(uint32_t* d, const uint32_t* s, size_t n) {
#pragma unroll 1
  for (size_t i = 0; i < n; ++i) d[i] = s[i];
}
template<uint32_t N, uint32_t H> __device__ __forceinline__ void zero_fill(Command<N,H>& x) {
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG
  TC_DT_SPAN(CMD_CLEAR);
#endif
  using C = Command<N,H>;
  static_assert(sizeof(C) % 16 == 0 && alignof(C) >= 16, "zero_fill: a 16-aligned structure");
#if TC_STREAM_RING
  // The span is cleared with the rest: the command holds no events (a writer takes a fresh span).
  zero_bytes16(reinterpret_cast<uint4*>(&x), sizeof(C) / 16);
#elif TC_S5C_COMMAND
  static_assert(offsetof(C, events) % 4 == 0 && offsetof(C, proposal) % 4 == 0, "4-byte clear");
  uint8_t* b = reinterpret_cast<uint8_t*>(&x);
  zero_words(reinterpret_cast<uint32_t*>(b), offsetof(C, events) / 4);
  if constexpr (offsetof(C, proposal) % 16 == 0)
    zero_bytes16(reinterpret_cast<uint4*>(b + offsetof(C, proposal)), (sizeof(C) - offsetof(C, proposal)) / 16);
  else
    zero_words(reinterpret_cast<uint32_t*>(b + offsetof(C, proposal)), (sizeof(C) - offsetof(C, proposal)) / 4);
#else
  zero_bytes16(reinterpret_cast<uint4*>(&x), sizeof(C) / 16);
#endif
}
#endif
#if TC_S5C_COMMAND
// `out = in` for a Command, the events up to `in.count` only (see zero_fill).
template<uint32_t N, uint32_t H>
static __device__ __noinline__ void command_copy(Command<N,H>& out, const Command<N,H>& in) {
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG
  TC_DT_SPAN(CMD_COPY);
#endif
  using C = Command<N,H>;
  static_assert(offsetof(C, events) % 4 == 0 && offsetof(C, proposal) % 4 == 0 && sizeof(C) % 4 == 0, "4-byte copy");
  if (&out == &in) return;
  const uint8_t* s = reinterpret_cast<const uint8_t*>(&in); uint8_t* d = reinterpret_cast<uint8_t*>(&out);
#if TC_STREAM_RING
  // The span is copied with the rest: `out` shares `in`'s events (written once).
  copy_words(reinterpret_cast<uint32_t*>(d), reinterpret_cast<const uint32_t*>(s), sizeof(C) / 4);
  if (in.events.ring) ++in.events.ring->shared;
  return;
#endif
  copy_words(reinterpret_cast<uint32_t*>(d), reinterpret_cast<const uint32_t*>(s), offsetof(C, events) / 4);
  const uint32_t count = in.count < H ? in.count : H;
#pragma unroll 1
  for (uint32_t i = 0; i < count; ++i) out.events[i] = in.events[i];
  copy_words(reinterpret_cast<uint32_t*>(d + offsetof(C, proposal)), reinterpret_cast<const uint32_t*>(s + offsetof(C, proposal)),
             (sizeof(C) - offsetof(C, proposal)) / 4);
}
#endif
template<uint32_t N> struct RuntimeState {
  Safety<N> safety;
  Statement proposed;
  NewView<N> announced;
  Certificate<N> decided_prepare;
  // The highest timeout certificate this validator holds (spec 4.1, A1): the
  // one that moved it into its view when it entered by a timeout, carried in
  // its own timeouts and in a proposal it justifies.
  TimeoutCertificate<N> latest_timeout;
  // Set only by a durable HALT or STOP record. Halted: no fast-key message is
  // signed, collected or acted on, and the sunset is implied. Stopped: nothing
  // is signed at all; a person restarts the market from a new configuration.
  // A durable FALLBACK clears `halted`: the regime it begins is Falcon-only.
  uint32_t halted, stopped, halt_pad[2];
  // The voting regime (0 until a fallback) and its base node F (genesis for
  // regime 0); sunset_view: nonzero once the sunset's node is on the committed
  // chain (the view after the decision that committed it, read only as
  // "committed": receipts are marked from then on, receipt_possibly_forged),
  // and `sunset`, that node's id. Which key signs what is not read from
  // these but from each node's chain (node_scheme, spec 2.12); they serve for
  // nodes the tree has let go of. The view of this regime's journaled
  // restart report and whether there is one.
  uint64_t regime, sunset_view, restart_view;
  uint32_t restarted, fallbacks;
  Node base;
  uint64_t base_pad;
  uint8_t sunset[32];
  // The fallback review's finding 5. A FALLBACK opens a regime: `committed`
  // is this validator's own Pm (`root`); `base` is the F of the first
  // proposal it fell back on, not yet final; `prior_base` is the regime
  // before's base, whose restart reports a first proposal carries. The
  // regime's first commit settles F (`base_final`, regime_settle): the F of
  // the first node on the committed chain. 320 bytes, a multiple of 16.
  Node root, prior_base;
  uint32_t base_final, root_pad;
  uint64_t root_pad2;
#if TC_NODISK
  // Fast keys admitted after the genesis, as this validator's committed chain has them (section 18,
  // key_note): validator i's epoch, the key in force from views above key_view[i] + 1 (section 35: none at
  // key_view[i] + 1), its purposes and grant id,
  // and the key before (the genesis key after the first admission). key_epoch[i] 0: the genesis key only.
  uint8_t key_pub[N][32], key_grant_id[N][32], prev_pub[N][32], prev_grant_id[N][32];
  uint64_t key_epoch[(N + 1) / 2 * 2], key_view[(N + 1) / 2 * 2], key_purposes[(N + 1) / 2 * 2], prev_purposes[(N + 1) / 2 * 2];
#endif
};
// A regime a fallback began whose first commit has not happened: F is not
// settled, so no checkpoint of it exists yet (checkpoint_target: nothing is
// decided).
template<uint32_t N> TC_FN bool regime_open(const RuntimeState<N>& st) { return st.regime && !st.base_final; }
// The id a regime's checkpoints name as their base: zero for regime 0, F
// once settled. An open regime has none; its marker is one no checkpoint
// names (all bits set), so nothing counts for it.
template<uint32_t N> TC_FN const uint8_t* regime_base(const RuntimeState<N>& st) {
  static const uint8_t zero[32] = {};
  static const uint8_t open[32] = {255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
                                   255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255};
  return !st.regime ? zero : st.base_final ? st.base.id : open;
}
// The committee as this validator's durable state has it: the regime, its
// base, and whether everything is Falcon's (spec 2.11 step 1: a halt implies
// the sunset; a regime a fallback began is Falcon-only). Otherwise each
// node's chain decides (node_scheme, spec 2.12): the replica's overload below
// binds its tree.
template<uint32_t N> TC_FN void sync_committee(Committee<N>& c, const RuntimeState<N>& st) {
  c.regime = st.regime;
  c.falcon_votes = st.halted || st.stopped || st.regime ? 1 : 0;
  c.sunset_committed = st.sunset_view && !st.regime ? 1 : 0;
  copy32(c.sunset, st.sunset);
  // The base only once settled: before the regime's first commit every
  // validator's committee holds the same (none), whatever its own Pm.
  if (st.regime && st.base_final) { copy32(c.base, st.base.id); c.base_view = st.base.view; }
  else { for (unsigned i = 0; i < 32; ++i) c.base[i] = 0; c.base_view = 0; }
#if TC_NODISK
  // The keys admitted after the genesis (section 18). The genesis keys stay where accept_hot_grants put them
  // until a validator's first admission.
  for (unsigned i = 0; i < N; ++i) {
    c.key_epoch[i] = st.key_epoch[i]; c.key_view[i] = st.key_view[i];
    if (!st.key_epoch[i]) continue;
    copy32(c.hot[i], st.key_pub[i]); copy32(c.grant_ids[i], st.key_grant_id[i]); c.hot_purposes[i] = st.key_purposes[i];
    copy32(c.prev_hot[i], st.prev_pub[i]); copy32(c.prev_grant_ids[i], st.prev_grant_id[i]); c.prev_purposes[i] = st.prev_purposes[i];
  }
#endif
}
template<uint32_t N, uint32_t H> struct Output {
  uint32_t kind;
  Statement intent;
  // Public payload retained for retransmission. Its signatures are generated
  // only by publish(), after the corresponding journal acknowledgement.
  Command<N,H> command;
};
#if TC_S5C_COMMAND
// `out = in` for an Output, its command up to its count of events (command_copy).
template<uint32_t N, uint32_t H> TC_FN void output_copy(Output<N,H>& out, const Output<N,H>& in) {
  out.kind = in.kind; out.intent = in.intent; command_copy(out.command, in.command);
}
#endif
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes> struct alignas(16) Replica {
  History<R,S,H,B> history;
  RuntimeState<N> stable, candidate;
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a staged node is its header record and up to frags_for<H>()
  // fragment records, flushed together (journal::stage_more).
  journal::Fence<(Bytes + journal::HEADER_BYTES + journal::FOOTER_BYTES) * (1 + frags_for<H>()) -
                 journal::HEADER_BYTES - journal::FOOTER_BYTES> journal;
#else
  journal::Fence<Bytes> journal;
#endif
  Output<N,H> pending_output, output;
  uint32_t output_ready, recovering, recovery_eof, recovery_failed;
  // Set when a FALLBACK's reports showed Falcon failed: the proofs for the STOP.
  RestartProofs<N> proofs;
  uint32_t falcon_failed, proofs_pad[3];
  // The F a FALLBACK could not be staged for want of (UNAVAILABLE_HISTORY):
  // what the halted validator fetches, and, as the first view's leader, waits
  // for before it tries that view again (actor_restart). Device memory only.
  uint8_t fallback_wanted[32];
  uint32_t fallback_wanted_valid, fallback_wanted_pad[3];
  // The newest durably journaled HELD certificate (stable) and the one a HELD
  // record being evaluated would make so (candidate), with the node each
  // covers; replay restores them. Read only with a matching regime and base.
  CheckpointCertificate<N,RESTART_HEADERS> held, held_candidate;
  Node held_node, held_candidate_node;
  uint32_t held_valid, held_staged, held_pad[2];
  // Conflicting Falcon vote pairs held, one a signer (spec 2.11, finding 12):
  // kept as proofs in both variants (actor.cuh, VOTE_MESSAGE); counted toward
  // the stop for good under variant B only. Device memory, not journaled: a
  // STOP record carries the pairs it counted.
  VotePair vote_pairs[N];
  uint32_t vote_pair_valid[(N + 3) / 4 * 4];
};
// The committee as this replica's durable state and its own tree have it.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN void sync_committee(Committee<N>& c, const Replica<R,S,H,B,N,Bytes>& r) {
  sync_committee(c, r.stable); bind_chain(c, r.history);
}
template<uint32_t N, uint32_t H, uint32_t Bytes> struct ReplicaScratch {
  Command<N,H> command;
  Certificate<N> high;
  auth::Scratch auth;
  CryptoScratch crypto;
  uint8_t encoded[Bytes];
#if TC_PROPOSAL_FRAGMENTS
  FragScratch<H> frag;              // a node's plan or a fragment's check
  CommandAssembly<N,H> replay_asm;  // the node a journal replay is reading
#endif
};
// Reports (a timeout certificate, or none): their count, then each. A
// proposal carries the timeout certificate that justifies it, or none when its
// justify is the certificate of the view before (spec 4.1, A2).
template<uint32_t N>
TC_FN void encode_reports(wire::Writer& w, const NewViews<N>& reports) {
  if (reports.count > N) { w.ok = false; return; }
  w.u32(reports.count);
  for (unsigned i = 0; i < reports.count; ++i) wire::encode(w, reports.reports[i]);
}
template<uint32_t N>
TC_FN void decode_reports(wire::Reader& r, NewViews<N>& reports) {
  reports.count = r.u32();
  if (reports.count > N) { r.ok = false; reports.count = 0; return; }
  for (unsigned i = 0; i < reports.count; ++i) wire::decode(r, reports.reports[i]);
}
#if TC_MAKER_SLOTS
// A node's slot section: its length, then its bytes, last in the record. Only
// the bound is checked here; its structure and hash are admission's (admit).
template<uint32_t N, uint32_t H>
TC_FN void encode_section(wire::Writer& w, const Command<N,H>& c) {
  // Length 0 (a zero-filled command's, e.g. one made from a catch-up entry) is the empty section.
  if (!c.section_len) { w.u32(2); w.bytes(auth::EMPTY_SECTION, 2); return; }
  if (c.section_len < 2 || c.section_len > slots::SECTION_MAX_BYTES) { w.ok = false; return; }
  w.u32(c.section_len); w.bytes(c.section, c.section_len);
}
template<uint32_t N, uint32_t H>
TC_FN void decode_section(wire::Reader& r, Command<N,H>& c) {
  c.section_len = r.u32();
  if (c.section_len < 2 || c.section_len > slots::SECTION_MAX_BYTES) { r.ok = false; c.section_len = 0; return; }
  r.bytes(c.section, c.section_len);
}
#endif
template<uint32_t N, uint32_t H>
TC_FN void encode_command(wire::Writer& w, const Command<N,H>& c, bool events = true) {
  w.u32(c.kind);
  switch (c.kind) {
  case STORE_PREFIX: case LEADER_PROPOSAL:
    if (c.count > H) { w.ok = false; return; }
    wire::encode(w, c.node); w.u32(c.count);
    if (events) for (unsigned i = 0; i < c.count; ++i) wire::encode(w, c.events[i]);
    wire::encode(w, c.proof);
    if (c.kind == STORE_PREFIX) wire::encode(w, c.proposal);
    encode_reports(w, c.reports); wire::encode(w, c.decision);
    wire::encode(w, c.restart);
    if (c.node.sunset) wire::encode(w, c.sunset);
#if TC_MAKER_SLOTS
    encode_section(w, c);
#endif
#if TC_NODISK
    if (c.node.key_epoch) {
      if (c.key_grant.length > sizeof(c.key_grant.signature)) { w.ok = false; return; }
      w.u32(c.key_grant.length); w.bytes(c.key_grant.signature, c.key_grant.length);
    }
#endif
    break;
  case FOLLOW_PROPOSAL: wire::encode(w, c.proposal); wire::encode(w, c.proof); encode_reports(w, c.reports); wire::encode(w, c.decision); break;
  case PREPARE_CERTIFICATE: case PRECOMMIT_CERTIFICATE: wire::encode(w, c.proof); break;
  case TIMEOUT_CERTIFICATE: encode_reports(w, c.reports); break;
  case DECISION:
    wire::encode(w, c.proof); wire::encode(w, c.decision);
    // In a journal record, the certificate this validator holds, when newer
    // than the one its journal last carried (the HELD record's content, at a
    // point consensus fixes; actor_attach_held; peers catching up from the
    // journal need it there even when the slot already made it durable). Never on the wire to peers (FINAL_ACK clears
    // it). The 4-byte flag is in every encoded DECISION, journal or wire
    // (catch-up's record: the 202-order cutting traced to it, 8100879a).
    w.u32(c.restart.count ? 1u : 0u);
    if (c.restart.count) wire::encode(w, c.restart.reports[0].certificate);
    break;
  case CATCH_UP_NODE:
    if (c.count > H) { w.ok = false; return; }
    wire::encode(w, c.node); w.u32(c.count);
    if (events) for (unsigned i = 0; i < c.count; ++i) wire::encode(w, c.events[i]);
#if TC_MAKER_SLOTS
    encode_section(w, c);
#endif
    break;
  case LOCAL_TIMEOUT: case ANNOUNCE_VIEW: break;
  case HALT: case STOP:
    if (c.evidence_count > 2 * N || c.vote_evidence_count > 2 * N) { w.ok = false; return; }
    w.u32(c.evidence_count);
    for (unsigned i = 0; i < c.evidence_count; ++i) wire::encode(w, c.evidence[i]);
    if (c.kind == STOP) {
      w.u32(c.vote_evidence_count);
      for (unsigned i = 0; i < c.vote_evidence_count; ++i) wire::encode(w, c.vote_evidence[i]);
      // 14 November: each checkpoint pair's header path (count 0: none).
      for (unsigned k = 0; k < c.evidence_count / 2; ++k) wire::encode(w, c.paths.pairs[k]);
    }
    break;
  case RESTART: wire::encode(w, c.restart.reports[0], false); break;
  case FALLBACK: wire::encode(w, c.restart); w.u64(c.first_view); wire::encode(w, c.root); break;
  case HELD: case CATCH_UP_COMMIT: wire::encode(w, c.restart.reports[0].certificate); break;
  case CERTIFIED_HISTORY:
    if (c.count > H) { w.ok = false; return; }
    wire::encode(w, c.node); w.u32(c.count);
    if (events) for (unsigned i = 0; i < c.count; ++i) wire::encode(w, c.events[i]);
    wire::encode(w, c.restart.reports[0].certificate);
#if TC_MAKER_SLOTS
    encode_section(w, c);
#endif
    break;
  default: w.ok = false;
  }
}
template<uint32_t N, uint32_t H>
TC_FN void decode_command(wire::Reader& r, Command<N,H>& c, bool events = true) {
  zero_fill(c); c.kind = r.u32();
  switch (c.kind) {
  case STORE_PREFIX: case LEADER_PROPOSAL:
    wire::decode(r, c.node); c.count = r.u32();
    if (c.count > H) { r.ok = false; return; }
#if TC_STREAM_RING
    if (!events_fresh(c.events, c.count)) { r.ok = false; return; } // the ring is full: refused (sent again)
#endif
    if (events) for (unsigned i = 0; i < c.count; ++i) wire::decode(r, c.events[i]);
    wire::decode(r, c.proof);
    if (c.kind == STORE_PREFIX) wire::decode(r, c.proposal);
    decode_reports(r, c.reports); wire::decode(r, c.decision);
    wire::decode(r, c.restart);
    if (c.node.sunset) wire::decode(r, c.sunset);
#if TC_MAKER_SLOTS
    decode_section(r, c);
#endif
#if TC_NODISK
    // The grant's fields are the node's; its signature follows (section 18).
    if (c.node.key_epoch) {
      c.key_grant = {}; c.key_grant.validator = c.node.key_validator; c.key_grant.epoch = c.node.key_epoch;
      c.key_grant.purposes = c.node.key_purposes; copy32(c.key_grant.key, c.node.key_pub);
      c.key_grant.length = r.u32();
      if (c.key_grant.length < 2 || c.key_grant.length > sizeof(c.key_grant.signature)) { r.ok = false; return; }
      r.bytes(c.key_grant.signature, c.key_grant.length);
    }
#endif
    break;
  case FOLLOW_PROPOSAL: wire::decode(r, c.proposal); wire::decode(r, c.proof); decode_reports(r, c.reports); wire::decode(r, c.decision); break;
  case PREPARE_CERTIFICATE: case PRECOMMIT_CERTIFICATE: wire::decode(r, c.proof); break;
  case TIMEOUT_CERTIFICATE: decode_reports(r, c.reports); break;
  case DECISION: {
    wire::decode(r, c.proof); wire::decode(r, c.decision);
    const uint32_t held = r.u32(); if (held > 1) { r.ok = false; return; }
    c.restart.count = held;
    if (held) wire::decode(r, c.restart.reports[0].certificate);
    break;
  }
  case CATCH_UP_NODE:
    wire::decode(r, c.node); c.count = r.u32();
    if (c.count > H) { r.ok = false; return; }
#if TC_STREAM_RING
    if (!events_fresh(c.events, c.count)) { r.ok = false; return; } // the ring is full: refused (sent again)
#endif
    if (events) for (unsigned i = 0; i < c.count; ++i) wire::decode(r, c.events[i]);
#if TC_MAKER_SLOTS
    decode_section(r, c);
#endif
    break;
  case LOCAL_TIMEOUT: case ANNOUNCE_VIEW: break;
  case HALT: case STOP:
    c.evidence_count = r.u32();
    if (c.evidence_count > 2 * N) { r.ok = false; return; }
    for (unsigned i = 0; i < c.evidence_count; ++i) wire::decode(r, c.evidence[i]);
    if (c.kind == STOP) {
      c.vote_evidence_count = r.u32();
      if (c.vote_evidence_count > 2 * N) { r.ok = false; return; }
      for (unsigned i = 0; i < c.vote_evidence_count; ++i) wire::decode(r, c.vote_evidence[i]);
      for (unsigned k = 0; k < c.evidence_count / 2; ++k) wire::decode(r, c.paths.pairs[k]);
    }
    break;
  case RESTART: c.restart.count = 1; wire::decode(r, c.restart.reports[0]); break;
  case FALLBACK: wire::decode(r, c.restart); c.first_view = r.u64(); wire::decode(r, c.root); break;
  case HELD: case CATCH_UP_COMMIT: c.restart.count = 1; wire::decode(r, c.restart.reports[0].certificate); break;
  case CERTIFIED_HISTORY:
    wire::decode(r, c.node); c.count = r.u32();
    if (c.count > H) { r.ok = false; return; }
#if TC_STREAM_RING
    if (!events_fresh(c.events, c.count)) { r.ok = false; return; } // the ring is full: refused (sent again)
#endif
    if (events) for (unsigned i = 0; i < c.count; ++i) wire::decode(r, c.events[i]);
    c.restart.count = 1; wire::decode(r, c.restart.reports[0].certificate);
#if TC_MAKER_SLOTS
    decode_section(r, c);
#endif
    break;
  default: r.ok = false;
  }
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool init_replica(Replica<R,S,H,B,N,Bytes>& replica, const auth::Genesis<R>& genesis,
                        const Committee<N>& committee, uint32_t validator, uint32_t market,
                        uint64_t tenure = UINT64_MAX) {
  if (validator >= N || !committee.quorum || !equal(genesis.id, committee.genesis, 32)) return false;
  if (!init_history(replica.history, genesis, market)) return false;
  replica.stable = {}; init_safety(replica.stable.safety, replica.history.genesis, tenure);
  replica.stable.base = replica.stable.root = replica.stable.prior_base = replica.history.genesis;
  replica.stable.base_final = 1;
  replica.held_valid = replica.held_staged = 0; replica.fallback_wanted_valid = 0;
  for (auto& v : replica.vote_pair_valid) v = 0;
  replica.stable.decided_prepare = replica.stable.safety.prepared;
  journal::Identity identity = {}; copy32(identity.genesis, genesis.id);
  identity.validator = validator; identity.market = market;
  journal::init(replica.journal, identity);
  replica.output_ready = 0; replica.pending_output.kind = replica.output.kind = NO_OUTPUT;
  replica.recovering = 1; replica.recovery_eof = replica.recovery_failed = 0;
  return true;
}
// The sunset's node committed (spec 2.12): recorded for the receipts' mark
// and for when the tree lets it go, from the nodes the committed node moved
// over since `before` (a DECISION, or a catch-up commit: evaluate_catch_up_commit,
// fallback.cuh). Which key signs what does not change here: it was its
// chain's from the start (node_scheme). `view`: the view after the commit.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
TC_FN void sunset_note(RuntimeState<N>& st, const History<R,S,H,B>& tree, const uint8_t before[32], uint64_t view) {
  if (st.sunset_view) return;
  auto at = find(tree, st.safety.committed);
  for (unsigned steps = 0; at < B && steps < B && !equal(tree.entries[at].node.id, before, 32); ++steps) {
    if (tree.entries[at].node.sunset) { st.sunset_view = view; copy32(st.sunset, tree.entries[at].node.id); return; }
    if (!tree.entries[at].node.view) return;
    at = find(tree, tree.entries[at].node.parent);
  }
}
#if TC_NODISK
// Counts (all validators of a runtime): [0] a node's grant refused (signature, key, fields), [1] refused for its
// epoch (a replayed or repeated grant), [2] grants admitted where a node was stored or proposed.
__device__ unsigned long long tc_nd_key_refused[4];
// TEST ONLY (TC_TEST_KEY_REPLAY): grants a leader replayed, by leader.
__device__ unsigned long long tc_nd_key_replayed[8];
// TEST counter (actor_acknowledge): a key in force before its admitting node was decided, by validator.
__device__ unsigned long long tc_nd_key_early[8];
// Node n's fresh key into `st`: in force for statements of views above n's; the key before kept for the views
// up to it. Only as the next epoch of its validator (it was admitted as that, on its chain).
#if TC_ND_CARRY_DIAG
__device__ unsigned long long tc_nd_apply_diag[4];  // key_apply calls, last node epoch, last decided epoch, applied
#endif
template<uint32_t N>
TC_FN void key_apply(RuntimeState<N>& st, const Committee<N>& c, const Node& n) {
  const uint32_t v = n.key_validator;
#if TC_ND_CARRY_DIAG
  atomicAdd(&tc_nd_apply_diag[0], 1ull); tc_nd_apply_diag[1] = n.key_epoch; tc_nd_apply_diag[2] = st.key_epoch[v < N ? v : 0];
#endif
  if (v >= N || n.key_epoch != st.key_epoch[v] + 1) return;
#if TC_ND_CARRY_DIAG
  atomicAdd(&tc_nd_apply_diag[3], 1ull);
#endif
  if (st.key_epoch[v]) { copy32(st.prev_pub[v], st.key_pub[v]); copy32(st.prev_grant_id[v], st.key_grant_id[v]); st.prev_purposes[v] = st.key_purposes[v]; }
  else { copy32(st.prev_pub[v], c.hot[v]); copy32(st.prev_grant_id[v], c.grant_ids[v]); st.prev_purposes[v] = c.hot_purposes[v]; }
  copy32(st.key_pub[v], n.key_pub); st.key_purposes[v] = n.key_purposes; st.key_epoch[v] = n.key_epoch; st.key_view[v] = n.view;
  uint8_t statement[KEY_STATEMENT_BYTES];
  key_statement(c.configuration, v, n.key_epoch, n.key_pub, n.key_purposes, statement); key_grant_id(statement, st.key_grant_id[v]);
}
// The fresh fast keys the committed node moved over since `before` (a DECISION, or a catch-up commit): each
// comes into force, for statements of views above its node's (section 18), in chain order. `c`: this
// validator's committee as it was (the genesis keys for a validator's first admission).
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ void key_note(RuntimeState<N>& st, const Committee<N>& c, const History<R,S,H,B>& tree,
                                             const uint8_t before[32]) {
  uint32_t found[8], count = 0;
  auto at = find(tree, st.safety.committed);
  for (unsigned steps = 0; at < B && steps < B && !equal(tree.entries[at].node.id, before, 32); ++steps) {
    if (tree.entries[at].node.key_epoch && count < 8) found[count++] = at;
    if (!tree.entries[at].node.view) break;
    at = find(tree, tree.entries[at].node.parent);
  }
  for (uint32_t k = count; k-- > 0;) key_apply(st, c, tree.entries[found[k]].node);  // oldest first
}
// Validator v's epoch on the chain ending at `parent`: the newest admission for v among the nodes above the
// committed one, else the decided epoch (`st`). ~0u: the chain does not reach the committed node here.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N>
static __device__ __noinline__ uint32_t key_epoch_on_chain(const History<R,S,H,B>& tree, const RuntimeState<N>& st,
                                                           const uint8_t parent[32], uint32_t v) {
  if (v >= N) return ~0u;
  auto at = find(tree, parent);
  for (unsigned steps = 0; at < B && steps < B; ++steps) {
    const Node& n = tree.entries[at].node;
    if (equal(n.id, st.safety.committed, 32)) return uint32_t(st.key_epoch[v]);
    if (n.key_epoch && n.key_validator == v) return n.key_epoch;
    if (!n.view) break;
    at = find(tree, n.parent);
  }
  return ~0u;
}
#endif
#if TC_CORE_B_CHAIN
// ---- Chained decisions (TC_CORE_B_CHAIN; docs/consensus.md) ----------------------------
// The certificate on each recent node, as it came verified (a stored node's justify is its parent's QC; a learned QC
// is its own node's): the chained rule's lock and `decided` name QCs of nodes below the one learned. Per validator,
// the newest CBC_JUST. A QC not found here (a node fetched without its proposal) decides nothing until a later one.
constexpr uint32_t CBC_JUST = 8;
template<uint32_t N> struct alignas(16) CbcJust { Certificate<N> qc; uint32_t valid, pad[3]; };
template<uint32_t N> __device__ CbcJust<N> tc_cbc_just[8][CBC_JUST];
__device__ uint32_t tc_cbc_just_next[8];
template<uint32_t N> TC_FN const Certificate<N>* cbc_just_get(uint32_t v, const uint8_t node[32]) {
  for (uint32_t i = 0; i < CBC_JUST; ++i) {
    const auto& j = tc_cbc_just<N>[v & 7][i];
    if (j.valid && equal(j.qc.statement.node, node, 32)) return &j.qc;
  }
  return nullptr;
}
template<uint32_t N> TC_FN void cbc_just_put(uint32_t v, const Certificate<N>& q) {
  if (!q.statement.view || !q.count || cbc_just_get<N>(v, q.statement.node)) return;
  auto& j = tc_cbc_just<N>[v & 7][tc_cbc_just_next[v & 7]++ % CBC_JUST]; cbc_copy(j.qc, q); j.valid = 1;
}
// A verified QC learned (note 2.2): highest, lock, decision, view, in one candidate. `qc_g`: a QC on the node it
// decides, when the caller holds one (a DECISION message); else the kept one. ACCEPT when anything moved; `decided`
// when the committed node moved (the caller passes the decision on).
// Inline into evaluate (its frame, not one more on the deepest call path: the stack check). `before`: the committed
// node before, for the caller's notes (regime, sunset, keys) when `decided`.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN Transition chain_learn(Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& committee,
                             const Certificate<N>& q, const Certificate<N>* qc_g,
                             CryptoScratch& crypto, bool& decided, uint8_t before[32]) {
  auto& s = replica.candidate.safety; auto& tree = replica.history; const uint32_t v = replica.journal.identity.validator;
  decided = false;
  if (q.statement.market != s.market || q.statement.phase != PREPARE || !q.statement.view) return BAD_MESSAGE;
  if (!verify_prepare(committee, q, tree.genesis, crypto)) return BAD_MESSAGE;
  const auto at = find(tree, q.statement.node);
  if (at == B) return UNAVAILABLE_HISTORY;
  if (tree.entries[at].node.view != q.statement.view) return BAD_MESSAGE;
  cbc_just_put<N>(v, q);
  bool moved = false;
  if (q.statement.view > s.prepared.statement.view) { cbc_copy(s.prepared, q); moved = true; }
  if (chain_lock(s, tree, q.statement.node)) moved = true;
  const auto g = chain_decides(tree, q.statement.node);
  if (g < B && !extends(tree, s.committed, tree.entries[g].node.id)) {
    const Node& gn = tree.entries[g].node;
    const Certificate<N>* cg = (qc_g && qc_g->statement.phase == PREPARE && qc_g->statement.view == gn.view &&
                                equal(qc_g->statement.node, gn.id, 32)) ? qc_g : cbc_just_get<N>(v, gn.id);
    if (cg) {
      copy32(before, s.committed);
      const auto st = chain_commit(s, tree, *cg);
      if (st == UNSAFE) { atomicAdd(&tc_cbc_count[v & 7][0], 1ull); return UNSAFE; }
      if (st == ACCEPT) {
        moved = decided = true; atomicAdd(&tc_cbc_count[v & 7][4], 1ull);
        cbc_copy(replica.candidate.decided_prepare, q);  // the QC that decided it (passed on as the DECISION's `decision`)
      }
    }
  }
  if (q.statement.view >= s.view) { enter_view(s, q.statement.view + 1); moved = true; }
  return moved ? ACCEPT : REPEAT;
}
#endif
// Computes the candidate only. The stable voting state is not changed here.
// A newly admitted history slot is hidden behind the pending-I/O gate until
// its record is durable; a failed stage restores the old admission count.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes, typename Admission = ScalarHistoryAdmission>
static __device__ __noinline__ Transition evaluate(Replica<R,S,H,B,N,Bytes>& replica,
                                                  const auth::Genesis<R>& genesis, const Committee<N>& committee,
                                                  const Command<N,H>& cmd, ReplicaScratch<N,H,Bytes>& scratch, Admission admission = {}) {
  replica.candidate = replica.stable; replica.pending_output.kind = NO_OUTPUT; replica.held_staged = 0;
  auto& s = replica.candidate.safety;
  auto& tree = replica.history;
  auto& output = replica.pending_output;
  auto& crypto = scratch.crypto;
  Transition status = BAD_MESSAGE;
  switch (cmd.kind) {
  case STORE_PREFIX: case LEADER_PROPOSAL: {
    // A regime's first node: on F's base certificate, beside a quorum of
    // restart reports in which F is the highest node a certificate covers
    // (first_node, fallback.cuh; the fallback review's finding 5).
    const bool first = cmd.restart.count && !cmd.proof.count;
    if (cmd.count > H || cmd.node.market != s.market || cmd.node.view <= cmd.proof.statement.view ||
        !equal(cmd.node.parent, cmd.proof.statement.node, 32) ||
        (first ? !first_node(committee, replica, tree, cmd, crypto)
               : !verify_prepare(committee, cmd.proof, tree.genesis, crypto))) return BAD_MESSAGE;
    // A node that enters the sunset is admitted only beside its Falcon-quorum
    // order, and only on a chain that has none yet (spec 2.12: one b_s).
    if (cmd.node.sunset && (!verify_sunset(committee, s.market, cmd.sunset, crypto) ||
                            node_scheme(committee, cmd.node.parent) == FALCON_ROOT)) return BAD_MESSAGE;
#if TC_NODISK
    // A node that admits a fresh fast key (section 18): the grant is its validator's root's, for a key that is
    // no one's in force, and of the epoch after that validator's on this chain (BROKEN BUILD TC_BREAK_KEY_EPOCH:
    // any epoch), so an older grant replayed, or a second one of an epoch, is refused.
    if (cmd.node.key_epoch) {
      if (!key_fields_match(cmd.node, cmd.key_grant) || !key_grant_valid(committee, cmd.key_grant, crypto)) { ++tc_nd_key_refused[0]; return BAD_MESSAGE; }
#if !defined(TC_BREAK_KEY_EPOCH)
      if (cmd.node.key_epoch != key_epoch_on_chain(tree, replica.stable, cmd.node.parent, cmd.node.key_validator) + 1) { ++tc_nd_key_refused[1]; return BAD_MESSAGE; }
#endif
      ++tc_nd_key_refused[2];  // admitted (stored or proposed)
#if defined(TC_BREAK_KEY_AT_INCLUSION)
      key_apply(replica.candidate, committee, cmd.node);  // BROKEN BUILD (TEST ONLY): in force once stored, not decided
#endif
    }
#endif
    auto expected = statement(cmd.node.market, PROPOSE, cmd.node.view, cmd.node.id);
    certificate_id(committee.genesis, cmd.proof.statement, expected.justify);
    // Who leads the node's view follows from its parent's term (spec 4.2):
    // a node whose parent this tree does not hold waits for it.
    // A first node's term is anchored at F, its parent (first_term).
    Term term; const auto parent_at = find(tree, cmd.node.parent);
    if (parent_at == B) return UNAVAILABLE_HISTORY;
    if (first ? !first_term<N>(tree.entries[parent_at].node, cmd.node.view, s.tenure, term)
              : !view_term(tree, s, cmd.node.parent, cmd.node.view, term)) return BAD_MESSAGE;
    if (cmd.kind == STORE_PREFIX) {
      // The node is not in the tree yet: its scheme is its parent's, or
      // Falcon's if it is the sunset's node (spec 2.12).
      const uint32_t scheme = cmd.node.sunset ? FALCON_ROOT : node_scheme(committee, cmd.node.parent);
      if (!same(expected, cmd.proposal.statement) || cmd.proposal.signature.signer != term_leader<N>(term.term) ||
          !verify_vote(committee, cmd.proposal.statement, cmd.proposal.signature, crypto, scheme)) return BAD_MESSAGE;
    } else {
      if (cmd.node.view != s.view || term_leader<N>(term.term) != replica.journal.identity.validator) return WRONG_VIEW;
      if (replica.stable.proposed.view == s.view) return same(replica.stable.proposed, expected) ? REPEAT : DOUBLE_VOTE;
      // Justified as a voter will check it: on the certificate of the view
      // before, or on the one the timeout certificate of the view before names.
      // The first node of a regime a fallback began: on F's base certificate
      // with the reports, while this validator holds no certificate of the
      // regime, with no TC or a TC naming the regime root (first_allowed).
      if (first ? !first_allowed(committee, s, tree.genesis, s.view, cmd.reports.count ? &cmd.reports : nullptr, crypto)
                : !justified(committee, tree.genesis, s.view, cmd.proof, cmd.reports.count ? &cmd.reports : nullptr, crypto,
                             cmd.decision.count ? &cmd.decision : nullptr))
        return BAD_MESSAGE;
      if (!extends(tree, cmd.node.parent, s.committed)) return UNSAFE;
    }
#if TC_CORE_B
    // Core B: no execution before the vote. Stored iff its order root is the one this validator computed and the
    // result it carries is one this validator computed (or no vote can follow: a view below this one).
    (void)admission;
    auto result = coreb::store_node(tree, genesis, cmd.node, cmd.events, cmd.count, replica.journal.identity.validator, s.view);
#elif TC_MAKER_SLOTS
    auto result = admission(tree, genesis, cmd.node, cmd.events, cmd.count, scratch.auth, cmd.section, cmd.section_len);
#else
    auto result = admission(tree, genesis, cmd.node, cmd.events, cmd.count, scratch.auth);
#endif
    if (result == HISTORY_PENDING) return HISTORY_PENDING_TRANSITION;
    if (result == HISTORY_FULL) return RESOURCE_UNAVAILABLE;
    if (result != STORED && result != ALREADY_STORED) return result == MISSING_PARENT ? UNAVAILABLE_HISTORY : BAD_MESSAGE;
    // Marked the regime's first: its term is anchored at F (node_term), and
    // its base certificate justifies it to a voter (first_justified).
    if (first) { auto at = find(tree, cmd.node.id); if (at < B && !tree.entries[at].first) { tree.entries[at].first = 1; result = STORED; } }
#if TC_CORE_B_CHAIN
    if (cmd.proof.count) cbc_just_put<N>(replica.journal.identity.validator, cmd.proof);  // QC(parent), verified above
#endif
    if (cmd.kind == STORE_PREFIX) return result == STORED ? ACCEPT : REPEAT;
    replica.candidate.proposed = expected;
#if TC_S5C_COMMAND
    output.kind = SEND_PROPOSAL; output.intent = expected; command_copy(output.command, cmd);
#else
    output.kind = SEND_PROPOSAL; output.intent = expected; output.command = cmd;
#endif
    return ACCEPT;
  }
  case FOLLOW_PROPOSAL:
    status = prepare(s, committee, tree, cmd.proposal, cmd.proof, crypto, cmd.reports.count ? &cmd.reports : nullptr,
                     cmd.decision.count ? &cmd.decision : nullptr);
    if (status == ACCEPT) { output.kind = SEND_VOTE; output.intent = s.votes[0]; }
#if TC_CORE_B_CHAIN
    if (status == DOUBLE_VOTE) atomicAdd(&tc_cbc_count[replica.journal.identity.validator & 7][1], 1ull);  // S5: refused
#endif
    break;
#if TC_CORE_B_CHAIN
  // Chained (note 2.2-2.3): a certificate learned is applied by chain_learn (no pre-commit or commit vote); a DECISION
  // message carries proof = QC(g) on the decided node and decision = QC(x) that decided it. A decision is passed on.
  case PREPARE_CERTIFICATE: case DECISION: {
    bool decided = false; uint8_t before[32];
    const bool message = cmd.kind == DECISION;
    if (message && (cmd.proof.statement.phase != PREPARE || !verify_prepare(committee, cmd.proof, tree.genesis, crypto)))
      return BAD_MESSAGE;
    status = chain_learn(replica, committee, message ? cmd.decision : cmd.proof, message ? &cmd.proof : nullptr, crypto, decided, before);
    if (decided) {
      regime_settle(replica.candidate, tree);
      sunset_note(replica.candidate, tree, before, replica.candidate.decided_prepare.statement.view + 1);
#if TC_NODISK && !defined(TC_BREAK_KEY_AT_INCLUSION)
      key_note(replica.candidate, committee, tree, before);  // a fresh key comes into force at its node's decision
#endif
#if TC_S5C_COMMAND
      command_copy(output.command, cmd);
#else
      output.command = cmd;
#endif
      output.kind = FINAL_ACK; output.command.kind = DECISION; output.command.restart.count = 0;
      cbc_copy(output.command.proof, replica.candidate.safety.decided); cbc_copy(output.command.decision, replica.candidate.decided_prepare);
      if (message && cmd.restart.count) (void)evaluate_held(replica, committee, cmd, scratch);
    }
    break;
  }
#else
  case PREPARE_CERTIFICATE:
    status = precommit(s, committee, tree, cmd.proof, crypto);
    if (status == ACCEPT) { output.kind = SEND_VOTE; output.intent = s.votes[1]; }
    break;
  case PRECOMMIT_CERTIFICATE:
    status = commit(s, committee, tree, cmd.proof, crypto);
    if (status == ACCEPT) { output.kind = SEND_VOTE; output.intent = s.votes[2]; }
    break;
#endif
#if !TC_CORE_B_CHAIN
  case DECISION: {
    uint8_t before[32]; copy32(before, s.committed);
    status = decide(s, committee, tree, cmd.proof, cmd.decision, crypto);
    if (status == ACCEPT) {
      replica.candidate.decided_prepare = cmd.proof;
      // The regime's first commit settles F (spec 2.11 step 3, rule 5).
      regime_settle(replica.candidate, tree);
#if TC_S5C_COMMAND
      output.kind = FINAL_ACK; command_copy(output.command, cmd); output.command.restart.count = 0; // the decision alone goes out
#else
      output.kind = FINAL_ACK; output.command = cmd; output.command.restart.count = 0; // the decision alone goes out
#endif
      // The certificate held, journaled with the decision (evaluate_held, as
      // a HELD record): taken if valid and newer, else this record holds none.
      if (cmd.restart.count) (void)evaluate_held(replica, committee, cmd, scratch);
      // The sunset's node committed (spec 2.12): sunset_note.
      sunset_note(replica.candidate, tree, before, cmd.decision.statement.view + 1);
#if TC_NODISK && !defined(TC_BREAK_KEY_AT_INCLUSION)
      key_note(replica.candidate, committee, tree, before);  // a fresh key comes into force at its node's decision (section 18)
#endif
    }
    break;
  }
#endif
  case RESTART: {
    // This validator's restart report, before its signature leaves (spec
    // 2.11 step 3). Only after a durable HALT, once a regime, of this regime.
    const auto& report = cmd.restart.reports[0];
    if (!replica.candidate.halted || replica.candidate.stopped) return BAD_MESSAGE;
    if (replica.candidate.restarted) return REPEAT;
    if (cmd.restart.count != 1 || !restart_shape(report) || report.market != s.market ||
        report.signer != replica.journal.identity.validator || report.regime != replica.candidate.regime ||
        !equal(report.base, regime_base(replica.candidate), 32) || report.view != s.view) return BAD_MESSAGE;
    replica.candidate.restarted = 1; replica.candidate.restart_view = s.view;
    output.kind = SEND_RESTART; output.intent = statement(s.market, NEW_VIEW, s.view, regime_base(replica.candidate));
#if TC_S5C_COMMAND
    command_copy(output.command, cmd);
#else
    output.command = cmd;
#endif
    return ACCEPT;
  }
  case HELD:
    return evaluate_held(replica, committee, cmd, scratch); // fallback.cuh, as FALLBACK
  case CATCH_UP_COMMIT:
    return evaluate_catch_up_commit(replica, committee, cmd, scratch); // fallback.cuh
  case FALLBACK:
    // fallback.cuh, found when evaluate is instantiated (the restart's checks
    // need the checkpoint certificate code, which includes this file).
    return evaluate_fallback(replica, committee, cmd, scratch);
  case CERTIFIED_HISTORY:
    return evaluate_certified_history(replica, genesis, committee, cmd, scratch); // fallback.cuh
  case CATCH_UP_NODE: {
    // A node and its events from a peer's journal, chosen by this validator's
    // catch-up (actor.cuh) only on the path to a node a certificate it checked
    // covers. Admitted here only by re-executing the events from the parent's
    // state to the header's history digest and state commitment (admit); no
    // signature is read, and it is not a vote: nothing but the tree changes.
    if (cmd.count > H || cmd.node.market != s.market) return BAD_MESSAGE;
    // A full tree lets go of what is off this certified chain (release_off_path),
    // at staging and at replay alike, so the replayed tree is the same.
    { uint32_t parent = B;
      if (check_history(tree, genesis, cmd.node, cmd.count, parent) == HISTORY_FULL && tree.count == B)
        release_off_path(tree, cmd.node.parent, s.committed); }
#if TC_MAKER_SLOTS
    auto result = admission(tree, genesis, cmd.node, cmd.events, cmd.count, scratch.auth, cmd.section, cmd.section_len);
#else
    auto result = admission(tree, genesis, cmd.node, cmd.events, cmd.count, scratch.auth);
#endif
    if (result == HISTORY_PENDING) return HISTORY_PENDING_TRANSITION;
    if (result == HISTORY_FULL) return RESOURCE_UNAVAILABLE;
    if (result == ALREADY_STORED) return REPEAT;
    if (result == MISSING_PARENT) return UNAVAILABLE_HISTORY;
#if TC_SETTLEMENT
    // Its import row is not in this validator's ring yet (absent, not another
    // row: that is refused as BAD_MESSAGE): held, not refused; catch-up stages
    // the same node again once the host has posted the row.
    if (result == IMPORT_WAITING) return IMPORT_WAITING_TRANSITION;
#endif
    return result == STORED ? ACCEPT : BAD_MESSAGE;
  }
  case TIMEOUT_CERTIFICATE:
    status = advance(s, committee, tree.genesis, cmd.reports, crypto);
    if (status == ACCEPT) replica.candidate.latest_timeout = cmd.reports;
#if TC_CORE_B_CHAIN
    // Chained: the TC's highest certificate (now `prepared` if higher) locks its node's parent too (note 2.4).
    if (status == ACCEPT) { (void)chain_lock(s, tree, s.prepared.statement.node); cbc_just_put<N>(replica.journal.identity.validator, s.prepared); }
#endif
    break;
  case LOCAL_TIMEOUT:
    status = timeout(s, committee, output.intent);
    // The timeout goes out with the certificate it names (publish_output).
    if (status == ACCEPT) { output.kind = SEND_NEW_VIEW; output.command.proof = s.prepared; }
    break;
  case HALT: {
    // Re-checked here, so that replay decides it again: valid checkpoints of
    // distinct validators, none on this validator's committed node or on a
    // node of its tree that is related to it, of more than a third of the
    // weight. (Relations to nodes this replica has let go of were decided by
    // the actor before it staged the record: actor_halt.)
    if (replica.candidate.halted) return REPEAT;
    if (!cmd.evidence_count || cmd.evidence_count > N) return BAD_MESSAGE;
    uint64_t weight = 0; uint32_t seen = 0;
    for (unsigned i = 0; i < cmd.evidence_count; ++i) {
      const auto& cp = cmd.evidence[i];
      // Evidence is of this regime (spec 2.5, B3): an earlier regime's
      // checkpoints above F are void. A checkpoint of another market of the
      // same validator's halt (the halt is global, F7) is checked by its
      // signature; its relation was decided in its own market.
      if (cp.signer >= N || ((seen >> cp.signer) & 1) || cp.regime != replica.candidate.regime ||
          !equal(cp.base, regime_base(replica.candidate), 32) ||
          !verify_checkpoint(committee, cp.market, cp, crypto)) return BAD_MESSAGE;
      if (cp.market == s.market &&
          (equal(cp.node.id, s.committed, 32) || extends(tree, cp.node.id, s.committed) || extends(tree, s.committed, cp.node.id))) return BAD_MESSAGE;
      seen |= 1u << cp.signer; weight += committee.weights[cp.signer];
    }
    if (!halt_weight(committee, weight)) return BAD_MESSAGE;
    replica.candidate.halted = 1;
    return ACCEPT;
  }
  case STOP: {
    if (replica.candidate.stopped) return REPEAT;
    if ((!cmd.evidence_count && !cmd.vote_evidence_count) || cmd.evidence_count % 2 || cmd.evidence_count > 2 * N ||
        cmd.vote_evidence_count % 2 || cmd.vote_evidence_count > 2 * N) return BAD_MESSAGE;
    uint64_t weight = 0; uint32_t seen = 0;
    for (unsigned i = 0; i < cmd.evidence_count; i += 2) {
      const auto& x = cmd.evidence[i]; const auto& y = cmd.evidence[i+1];
      // A Falcon equivocation proof (spec 2.5, B3): one key, one regime, and
      // either one base with nodes neither of which extends the other, or two
      // bases (an honest validator enters each regime once). Proofs are of the
      // regime this validator is in.
      if (x.signer >= N || x.signer != y.signer || ((seen >> x.signer) & 1) ||
          x.regime != replica.candidate.regime || y.regime != x.regime ||
          !verify_checkpoint(committee, s.market, x, crypto) || !verify_checkpoint(committee, s.market, y, crypto)) return BAD_MESSAGE;
      // With a header path (14 November; or one view), the pair is checked
      // from the record alone (conflict_linked): no reference to this
      // replica's tree. Without one, as before: not shown related by the tree.
      if (equal(x.base, y.base, 32) && conflict_has_path(x, y, cmd.paths.pairs[i / 2])) {
        if (!conflict_linked(committee.genesis, x, y, cmd.paths.pairs[i / 2])) return BAD_MESSAGE;
      } else if (equal(x.base, y.base, 32) &&
          (equal(x.node.id, y.node.id, 32) || equal(x.node.parent, y.node.id, 32) || equal(y.node.parent, x.node.id, 32) ||
           extends(tree, x.node.id, y.node.id) || extends(tree, y.node.id, x.node.id))) return BAD_MESSAGE;
      seen |= 1u << x.signer; weight += committee.weights[x.signer];
    }
    // Falcon vote pairs (spec 2.11, finding 12), each checked in both
    // variants; under variant B a key with one counts, once.
    for (unsigned i = 0; i < cmd.vote_evidence_count; i += 2) {
      const auto& x = cmd.vote_evidence[i]; const auto& y = cmd.vote_evidence[i+1];
      if (!falcon_vote_pair(committee, s.market, x, y, crypto)) return BAD_MESSAGE;
      const uint32_t signer = x.signature.signer;
      if (TC_STOP_COUNTS_VOTE_PAIRS && !((seen >> signer) & 1)) { seen |= 1u << signer; weight += committee.weights[signer]; }
    }
    if (!halt_weight(committee, weight)) return BAD_MESSAGE; // Falcon failed: proofs of more than a third (overflow-guarded)
    replica.candidate.stopped = 1;
    return ACCEPT;
  }
  case ANNOUNCE_VIEW:
    if (replica.stable.announced.report.statement.view == s.view) return REPEAT;
    replica.candidate.announced = {};
    replica.candidate.announced.high = s.prepared;
    replica.candidate.announced.report.statement = new_view_statement(committee, s);
    output.kind = SEND_NEW_VIEW; output.intent = replica.candidate.announced.report.statement;
    output.command.proof = s.prepared;
    return ACCEPT;
  default: return BAD_MESSAGE;
  }
  return status;
}
#if TC_BATCH_WIRE
// S3 diagnostic (counts only): per validator, the cycles of a node's staging in parts: [0] the records-only plan,
// [1] its head's encoding, [2] evaluate (the node's checks and replay staging), [3] the parts' encoding and journal
// appends, [4] nodes staged, [5] their events.
__device__ unsigned long long tc_stage_diag[8][8];
#endif
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes, typename Admission = ScalarHistoryAdmission>
static __device__ __noinline__ ApplyCommand stage(Replica<R,S,H,B,N,Bytes>& replica,
                                                 const auth::Genesis<R>& genesis, const Committee<N>& committee,
                                                 const Command<N,H>& cmd, Origin origin,
                                                 ReplicaScratch<N,H,Bytes>& scratch, Admission admission = {}) {
  if (replica.recovering || replica.journal.pending || replica.output_ready) return WAITING_FOR_IO;
  if (origin == NETWORK && cmd.kind >= LOCAL_TIMEOUT) return REJECTED;
  // A stopped validator records nothing more. A halted one records its stop,
  // its restart and fallback, and Falcon-certified history only (spec 2.11,
  // "fetching F while halted"; a fast-key DECISION stays refused): its held
  // certificate, a fetched F, and catch-up.
  if (replica.stable.stopped ||
      (replica.stable.halted && cmd.kind != STOP && cmd.kind != RESTART && cmd.kind != FALLBACK && cmd.kind != HELD &&
       cmd.kind != CERTIFIED_HISTORY && cmd.kind != CATCH_UP_NODE && cmd.kind != CATCH_UP_COMMIT)) return REJECTED;
  if (origin == RECOVERY) return REJECTED; // Recovery uses replay(), never I/O staging.
  if (replica.journal.stable.sequence == UINT64_MAX) return STORAGE_EXHAUSTED;
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a node's command is journaled as its header record (kind 64), then
  // its fragment records (65), the bytes a peer receives; flushed together.
  const bool fragmented = fragment_kind(cmd.kind);
#if TC_BATCH_WIRE
  const uint64_t sd0 = clock64(); auto* sd = tc_stage_diag[replica.journal.identity.validator & 7];
#endif
#if TC_CORE_B
  // Core B: the node's journal is its head (no records plan, no part records: no per-order pass). Readers of a B
  // journal (replay, --resume, catch-up) are not built (docs/consensus.md).
  if (fragmented && !coreb::head_plan(cmd, scratch.frag)) return STORAGE_EXHAUSTED;
#else
  if (fragmented && !frag_plan(cmd, scratch.frag)) return STORAGE_EXHAUSTED;
#endif
#if TC_BATCH_WIRE
  const uint64_t sd1 = clock64();
#endif
  wire::Writer writer{scratch.encoded, Bytes, 0, true};
  if (fragmented) encode_head(writer, cmd, scratch.frag); else encode_command(writer, cmd);
#if TC_BATCH_WIRE
  const uint64_t sd2 = clock64();
#endif
#else
  wire::Writer writer{scratch.encoded, Bytes, 0, true}; encode_command(writer, cmd);
#endif
  if (!writer.ok) return STORAGE_EXHAUSTED;
  auto before = replica.history.count;
  auto status = evaluate(replica, genesis, committee, cmd, scratch, admission);
#if TC_BATCH_WIRE
  const uint64_t sd3 = clock64();
  if (fragmented) { atomicAdd(&sd[0], sd1 - sd0); atomicAdd(&sd[1], sd2 - sd1); atomicAdd(&sd[2], sd3 - sd2); }
#endif
  // A catch-up node may have let go of entries first (release_off_path): what
  // is restored is the count before the node, never more entries than remain.
  if (status != ACCEPT) {
    if (replica.history.count > before) replica.history.count = before;
    if (status == HISTORY_PENDING_TRANSITION) return WAITING_FOR_GPU;
    if (status == RESOURCE_UNAVAILABLE) return MEMORY_UNAVAILABLE;
#if TC_SETTLEMENT
    if (status == IMPORT_WAITING_TRANSITION) return WAITING_FOR_IMPORT;
#endif
    return status == REPEAT ? NO_CHANGE : REJECTED;
  }
#if TC_PROPOSAL_FRAGMENTS
  bool journaled = journal::stage(replica.journal, fragmented ? FRAG_HEAD_KIND : cmd.kind, scratch.encoded, writer.used);
  for (uint32_t k = 0; journaled && fragmented && k < scratch.frag.f; ++k) {
    wire::Writer wk{scratch.encoded, Bytes, 0, true}; encode_part(wk, cmd, scratch.frag, k);
#if defined(TC_BREAK_FRAG_JOURNAL_BYTES)
    // Broken build (B): the journal's fragment record differs from the wire's
    // (one record byte flipped): replay, recovery and catch-up read other bytes.
    if (wk.ok && wk.used > 8) scratch.encoded[wk.used - 1] ^= 1;
#endif
    journaled = wk.ok && journal::stage_more(replica.journal, FRAG_PART_KIND, scratch.encoded, wk.used);
  }
#if TC_BATCH_WIRE
  if (fragmented) { atomicAdd(&sd[3], clock64() - sd3); atomicAdd(&sd[4], 1ull); atomicAdd(&sd[5], cmd.count); }
#endif
  if (!journaled) replica.journal.pending = 0;
  if (!journaled) {
#else
  if (!journal::stage(replica.journal, cmd.kind, scratch.encoded, writer.used)) {
#endif
    if (cmd.kind == CATCH_UP_NODE && replica.history.count &&
        equal(replica.history.entries[replica.history.count - 1].node.id, cmd.node.id, 32)) --replica.history.count;
    else replica.history.count = before;
    return STORAGE_EXHAUSTED;
  }
  return STAGED;
}
#if TC_JOURNAL_GROUP
#if !TC_PROPOSAL_FRAGMENTS
#error "TC_JOURNAL_GROUP appends with journal::stage_more (TC_PROPOSAL_FRAGMENTS)"
#endif
// Group commit: the PREPARE vote's record (FOLLOW_PROPOSAL)
// appended to the fence of the STORE_PREFIX record the caller staged in this same turn and
// that has not been handed to the storage helper yet, so the two are written and fsynced
// once. The caller guarantees the fence holds that STORE_PREFIX alone: its evaluate leaves
// `candidate` equal to `stable` and no output (STORE_PREFIX changes the tree only), so
// evaluating the vote from `stable` here is evaluating it after that record's
// acknowledgement, every voting rule included. The journal's bytes are the two records one
// after the other, as two flushes would leave them, and replay reads them the same way.
// The vote leaves only once both are acknowledged (acknowledge covers the fence's last
// record). False, with the replica as it was (the STORE_PREFIX alone pending), whenever
// anything differs: the vote is then staged after the acknowledgement as before.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ bool stage_append(Replica<R,S,H,B,N,Bytes>& replica, const auth::Genesis<R>& genesis,
                                                 const Committee<N>& committee, const Command<N,H>& cmd,
                                                 ReplicaScratch<N,H,Bytes>& scratch) {
  if (!replica.journal.pending || replica.recovering || replica.output_ready || cmd.kind != FOLLOW_PROPOSAL ||
      replica.pending_output.kind != NO_OUTPUT || replica.held_staged || replica.stable.stopped || replica.stable.halted ||
      replica.journal.expected.sequence == UINT64_MAX) return false;
  wire::Writer writer{scratch.encoded, Bytes, 0, true}; encode_command(writer, cmd);
  if (!writer.ok || uint64_t(replica.journal.length) + journal::HEADER_BYTES + writer.used + journal::FOOTER_BYTES >
                    sizeof(replica.journal.bytes)) return false;
  const auto before = replica.history.count;
  const auto status = evaluate(replica, genesis, committee, cmd, scratch);
  if (status == ACCEPT && journal::stage_more(replica.journal, cmd.kind, scratch.encoded, writer.used)) return true;
  // As it was: the STORE_PREFIX's candidate is `stable` (see above).
  if (replica.history.count > before) replica.history.count = before;
  replica.candidate = replica.stable; replica.pending_output.kind = NO_OUTPUT; replica.held_staged = 0;
  return false;
}
#endif
// A HELD record became durable (acknowledged, or replayed): its certificate is
// the one this validator holds and may name.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN void held_commit(Replica<R,S,H,B,N,Bytes>& replica) {
  if (!replica.held_staged) return;
  // Never backwards: the slot (held_offer) may have made a newer one held
  // while this record waited.
  replica.held_staged = 0;
  (void)held_offer(replica, replica.held_candidate, replica.held_candidate_node);
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool acknowledge(Replica<R,S,H,B,N,Bytes>& replica, const journal::Ack& ack) {
  if (!journal::acknowledge(replica.journal, ack)) return false;
  replica.stable = replica.candidate;
  held_commit(replica);
  if (replica.pending_output.kind != NO_OUTPUT) {
#if TC_ACK_LEAN
#if !TC_S5C_COMMAND || !TC_STREAM_RING
#error "TC_ACK_LEAN is written for TC_S5C_COMMAND with TC_STREAM_RING"
#endif
    // TC_ACK_LEAN (off): a vote's output is its kind and statement (publish signs
    // `intent`; nothing reads output.command for SEND_VOTE), so its Command<N,H> is not copied: 0.71 ms a fence at
    // H 4,096. Its events span is emptied, so a stale span holds no ring entries while the vote waits to be sent.
    if (replica.pending_output.kind == SEND_VOTE) {
      replica.output.kind = SEND_VOTE; replica.output.intent = replica.pending_output.intent;
      replica.output.command.events = {}; replica.output_ready = 1;
    } else { output_copy(replica.output, replica.pending_output); replica.output_ready = 1; }
#elif TC_S5C_COMMAND
    output_copy(replica.output, replica.pending_output); replica.output_ready = 1;
#else
    replica.output = replica.pending_output; replica.output_ready = 1;
#endif
  }
  replica.pending_output.kind = NO_OUTPUT; return true;
}
// The caller transmits/copies this public output to its GPU send buffers before
// clear_output(). Queuing is not finality; FINAL_ACK includes actual proofs.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
static __device__ __noinline__ bool publish(Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& committee,
                                           const VoteKey& key, Vote& signed_output, CryptoScratch& scratch,
                                           const uint32_t* fast_stop = nullptr) {
  if (replica.recovering || replica.journal.pending || !replica.output_ready) return false;
  if (replica.stable.stopped) return false; // a stopped validator signs nothing
  // The restart report: the Falcon root's, after a durable HALT (RESTART).
  if (replica.output.kind == SEND_RESTART) {
    auto& report = replica.output.command.restart.reports[0];
    return replica.stable.halted && sign_restart(committee, key.falcon, report, scratch);
  }
  if (replica.stable.halted) return false; // no fast-key signature after a halt
  // Halt evidence held in any market of this validator stops fast signing at
  // once, before any HALT is durable (spec 2.11 step 1, F7).
  if (word_set(fast_stop) && !signs_falcon(committee, replica.output.intent.node)) return false; // at the signing call
  if (replica.output.kind == FINAL_ACK) return true; // Existing verified certificate, no manufactured signature.
  signed_output.statement = replica.output.intent;
#if TC_SIGN_CHECK_AFTER
  return sign_vote(committee, signed_output.statement, replica.journal.identity.validator,
                   key, signed_output.signature, scratch, true); // checked after it is sent (selfcheck_after)
#else
  return sign_vote(committee, signed_output.statement, replica.journal.identity.validator,
                   key, signed_output.signature, scratch);
#endif
}
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN void clear_output(Replica<R,S,H,B,N,Bytes>& replica) { replica.output_ready = 0; }
// A ready output that may never be signed (a fast-key one once the halt word
// is set) is let go of, never signed (review of 768b716a, finding 6): kept, it
// holds the replica (stage waits for it) and the market never journals its
// HALT. True when it was let go of.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool withhold_output(Replica<R,S,H,B,N,Bytes>& replica, const Committee<N>& committee, const uint32_t* fast_stop) {
  if (!replica.output_ready || replica.output.kind == SEND_RESTART || replica.output.kind == FINAL_ACK ||
      !word_set(fast_stop) || signs_falcon(committee, replica.output.intent.node)) return false;
  clear_output(replica); return true;
}

// Replays exactly the durable command sequence on the GPU, including signature
// verification, authenticated history execution and every voting/lock rule.
// The storage helper must not deserialize a Safety object into this state.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes, typename Admission = ScalarHistoryAdmission>
static __device__ __noinline__ journal::ReadResult replay(Replica<R,S,H,B,N,Bytes>& replica,
                                                        const auth::Genesis<R>& genesis, const Committee<N>& committee,
                                                        const uint8_t* bytes, uint64_t available, uint32_t& consumed,
                                                        ReplicaScratch<N,H,Bytes>& scratch, Admission admission = {}) {
  consumed = 0;
  if (!replica.recovering || replica.recovery_failed || replica.recovery_eof || replica.journal.pending) return journal::CORRUPT;
  journal::RecordView record;
  auto status = journal::read(bytes, available, Bytes, replica.journal.identity, replica.journal.stable, record);
  if (status != journal::RECORD) {
    if (status == journal::END || status == journal::TORN_TAIL) replica.recovery_eof = 1;
    else replica.recovery_failed = 1;
    return status;
  }
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a node's header and fragment records are assembled; the node is
  // evaluated when its last fragment is read (the same feed as the wire's).
  if (record.kind == FRAG_HEAD_KIND || record.kind == FRAG_PART_KIND) {
    const auto fed = record.length >= 4 && auth::read32(record.payload) == record.kind ?
                     feed(scratch.replay_asm, record.payload, record.length, scratch.frag) : uint32_t(FEED_REFUSED);
    if (fed != FEED_HELD && fed != FEED_COMPLETE) { replica.recovery_failed = 1; return journal::CORRUPT; }
    if (fed == FEED_HELD) { replica.journal.stable = record.next; consumed = record.record_bytes; return journal::RECORD; }
    copy_command(scratch.command, scratch.replay_asm.cmd);
  } else {
    wire::Reader reader{record.payload, record.length, 0, true}; decode_command(reader, scratch.command);
    if (!reader.end() || scratch.command.kind != record.kind) { replica.recovery_failed = 1; return journal::CORRUPT; }
  }
#else
  wire::Reader reader{record.payload, record.length, 0, true}; decode_command(reader, scratch.command);
  if (!reader.end() || scratch.command.kind != record.kind) { replica.recovery_failed = 1; return journal::CORRUPT; }
#endif
  auto before = replica.history.count;
  auto evaluated = evaluate(replica, genesis, committee, scratch.command, scratch, admission);
  if (evaluated == HISTORY_PENDING_TRANSITION) return journal::GPU_PENDING;
  if (evaluated != ACCEPT) {
    if (replica.history.count > before) replica.history.count = before;
    replica.recovery_failed = 1; return journal::CORRUPT;
  }
  replica.stable = replica.candidate; replica.journal.stable = record.next; held_commit(replica);
  // Retain the last durable output for retransmission after recovery completes.
  // replay itself never signs or sends; the runtime gates publish until EOF.
#if TC_S5C_COMMAND
  if (replica.pending_output.kind != NO_OUTPUT) output_copy(replica.output, replica.pending_output);
#else
  if (replica.pending_output.kind != NO_OUTPUT) replica.output = replica.pending_output;
#endif
  replica.pending_output.kind = NO_OUTPUT; replica.output_ready = 0;
  consumed = record.record_bytes; return journal::RECORD;
}
// Recovery of an intact record found after a crash is conservative: replay it,
// then require the storage helper to fsync the GPU-validated prefix (including
// truncation of an incomplete tail) before any output can be released.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
TC_FN bool finish_recovery(Replica<R,S,H,B,N,Bytes>& replica, const journal::Ack& flushed) {
  if (!replica.recovering || !replica.recovery_eof || replica.recovery_failed || replica.journal.pending ||
      flushed.sequence != replica.journal.stable.sequence || !equal(flushed.hash, replica.journal.stable.hash, 32)) return false;
  replica.recovering = 0;
  replica.output_ready = replica.output.kind == FINAL_ACK ||
      (replica.output.kind != NO_OUTPUT && replica.output.intent.view == replica.stable.safety.view);
  // A halted or stopped validator comes back halted and working: an earlier
  // fast-key output (a decision's acknowledgement before the HALT, say) is not
  // released again; only a halted validator's restart report is (review of
  // 3c1ed71e, finding 1: publish refused it and the actor stayed in error).
  if (replica.output.kind == SEND_RESTART) replica.output_ready = replica.stable.halted && !replica.stable.stopped;
  else if (replica.stable.halted || replica.stable.stopped) replica.output_ready = 0;
  // (review of 768b716a, finding 7: a crash right after FALLBACK left the
  // RESTART's report publishable while no longer halted.)
  return true;
}
} // namespace tc::consensus
