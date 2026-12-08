// Keys and grants, sending messages (emit, emit_command), history fetches (fetch_history,
// fetch_parent), and staging and settling a command (actor_stage, actor_settle).
// Part of actor.cuh (an exact slice of the former single file); included only from there.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN VoteKey vote_key(const Actor<R,S,H,B,N,Bytes>& a) { return VoteKey{a.private_key, &a.hot}; }
// Halt evidence held in any market of this validator: no fast-key signature
// on `node` (or receipt: none named means any) may be made. Read at each signing call.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool fast_held(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t* node = nullptr) {
  return a.share && word_set(&a.share->stop) && (!node || !signs_falcon(a.committee, node));
}
#if TC_NODISK
// The fast key a validator starts with (docs/keys-and-identity.md): made by
// tc_runtime_hot_grant_fresh or taken back from the ring by tc_runtime_nodisk_key, taken by
// actor_init and erased here. Nothing derives it from the Falcon key.
__device__ HotKey tc_nd_key[8];
__device__ uint32_t tc_nd_key_ready[8];
#if TC_ND_CARRY_DIAG
__device__ unsigned long long tc_nd_carry_diag[8];  // pending grants seen at proposals, last epoch on chain, last grant epoch, mismatches, proposals
#endif
// Set for a validator that rejoins after its machine was lost (tc_runtime_nodisk_fresh_key): its fresh key is
// not the committee's yet; actor_init takes it anyway and the actor waits for its KEY (section 18).
__device__ uint32_t tc_nd_rejoin[8];
#endif
// This validator's grant of its own hot key, signed by its Falcon root, for the
// committee description. Made once at provisioning; the hot key is not kept.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool actor_grant(Actor<R,S,H,B,N,Bytes>& a, uint64_t purposes, HotGrant& grant, HotScratch& s) {
  return make_hot_grant(a.committee, a.private_key, a.link.identity, purposes, grant, a.scratch.crypto, s);
}
// Before the actor starts: the committee again, now with every grant accepted
// (accept_hot_grants, once, at load), and this validator's hot key derived
// from its Falcon key. The committee must be the one the actor was made with.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool actor_adopt(Actor<R,S,H,B,N,Bytes>& a, const Committee<N>& granted, HotScratch& s) {
  if (!equal(granted.genesis, a.committee.genesis, 32) || granted.quorum != a.committee.quorum) return false;
  a.committee = granted; sync_committee(a.committee, a.replica);
  return hot_private(a.committee, a.private_key, a.link.identity, a.hot, s);
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint64_t validator_destinations(const Actor<R,S,H,B,N,Bytes>&) { return (uint64_t(1)<<N)-1; }
// A tentative receipt's: every validator but its signer, and the client.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint64_t receipt_destinations(const Actor<R,S,H,B,N,Bytes>& a) {
  return ((uint64_t(1)<<(N+1))-1) & ~(uint64_t(1)<<a.link.identity);
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool emit(Actor<R,S,H,B,N,Bytes>& a, uint32_t slot, wire::Writer& writer, uint64_t destinations = 0,
                 uint32_t later = 0, uint32_t first = UINT32_MAX) {
  if (!writer.ok || !transport::queue(a.link, slot, writer.data, writer.used,
                                     destinations ? destinations : validator_destinations(a), later, first)) {
    a.error = ACTOR_ENCODING; return false;
  }
  return true;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN wire::Writer start_message(Actor<R,S,H,B,N,Bytes>& a, MessageKind kind) {
  wire::Writer w{a.scratch.encoded, Bytes, 0, true};
  message_header(w, a.genesis.id, a.replica.stable.safety.market, kind); return w;
}
#if TC_ND_REJOIN_LIVE && !TC_NODISK
#error "TC_ND_REJOIN_LIVE is a TC_NODISK rejoin rule"
#endif
#if TC_ND_KEY_EMPTY && !TC_ND_REJOIN_LIVE
#error "TC_ND_KEY_EMPTY extends TC_ND_REJOIN_LIVE"
#endif
#if TC_NODISK
#if TC_ND_KEY_EMPTY
// A KEY grant this leader holds for some validator, not yet decided (the propose rule's third reason to propose).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool nd_grant_pending(const Actor<R,S,H,B,N,Bytes>& a) {
  for (unsigned v = 0; v < N; ++v)
    if (a.key_pending_valid[v] == 1 && a.key_pending[v].epoch > a.replica.stable.key_epoch[v]) return true;
  return false;
}
#endif
// Whether this validator's own fast key is the one in force at `view` (sections 18, 35): a rejoining validator's
// fresh key is not, until the node admitting it is decided and only for views above that node's view + 1.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool key_in_force(const Actor<R,S,H,B,N,Bytes>& a, uint64_t view) {
  return hot_key_in_force(a.committee, a.link.identity, a.hot.public_key, view);
}
TC_FN bool key_signs(uint32_t kind) {
  return kind == FOLLOW_PROPOSAL || kind == PREPARE_CERTIFICATE || kind == PRECOMMIT_CERTIFICATE || kind == LOCAL_TIMEOUT ||
         kind == ANNOUNCE_VIEW || kind == LEADER_PROPOSAL;
}
TC_FN void encode_key_grant(wire::Writer& w, const KeyGrant& g) {
  w.u32(g.validator); w.u32(g.epoch); w.u64(g.purposes); w.bytes(g.key, 32);
  if (g.length > sizeof(g.signature)) { w.ok = false; return; }
  w.u32(g.length); w.bytes(g.signature, g.length);
}
TC_FN void decode_key_grant(wire::Reader& r, KeyGrant& g) {
  g = {}; g.validator = r.u32(); g.epoch = r.u32(); g.purposes = r.u64(); r.bytes(g.key, 32); g.length = r.u32();
  if (g.length < 2 || g.length > sizeof(g.signature)) { r.ok = false; return; }
  r.bytes(g.signature, g.length);
}
#endif
#if TC_S5C_FRAG_ID_CACHE && TC_PROPOSAL_FRAGMENTS
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint32_t fid_node(Actor<R,S,H,B,N,Bytes>& a, const uint8_t hash[32], bool make) {
  for (uint32_t n = 0; n < a.FID_NODES; ++n) if (equal(a.fid_hash[n], hash, 32)) return n;
  if (!make) return a.FID_NODES;
  const uint32_t n = a.fid_next++ % a.FID_NODES;
  copy32(a.fid_hash[n], hash); for (uint32_t k = 0; k < a.FRAG_SLOTS; ++k) a.fid_has[n][k] = 0;
  return n;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void fid_put(Actor<R,S,H,B,N,Bytes>& a, const uint8_t hash[32], uint32_t k, uint32_t length, const uint8_t id[32]) {
  if (k >= a.FRAG_SLOTS) return;
  const uint32_t n = fid_node(a, hash, true);
  copy32(a.fid_ids[n][k], id); a.fid_has[n][k] = length;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN const uint8_t* fid_get(Actor<R,S,H,B,N,Bytes>& a, const uint8_t hash[32], uint32_t k, uint32_t length) {
  if (k >= a.FRAG_SLOTS) return nullptr;
  const uint32_t n = fid_node(a, hash, false);
  if (n == a.FID_NODES || a.fid_has[n][k] != length) { ++a.fid_misses; return nullptr; }
  ++a.fid_hits;
#ifdef TC_BREAK_S5C_FRAG_ID_CACHE
  a.fid_ids[n][k][0] ^= 1; // broken build: a kept id read wrong
#endif
  return a.fid_ids[n][k];
}
#endif
#if defined(TC_LANE_FETCH_KEEP) && TC_LANE_FETCH_KEEP
#if !TC_PROPOSAL_FRAGMENTS || TC_S5C_FRAG_ID_CACHE || (defined(TC_LANE_DIAG) && TC_LANE_DIAG)
#error "TC_LANE_FETCH_KEEP: fragments on, without the id cache or the lane laps"
#endif
// An answer slot group's fragment parts depend only on the node (its
// events, bound by its id): when a requester asks again for the node whose parts its group still
// holds exactly as queued (same length, destinations, queue stamp, class: nothing replaced, ended
// or emptied them), queue() would find every part identical and change nothing; the parts are then
// not planned, encoded and compared again. The header message (it carries the proof) is encoded
// and queued as before, from the kept header bytes.
constexpr uint32_t FETCH_KEEP_PARTS = 64;
struct FetchKept {
  const void* owner; uint8_t node[32], hash[32], header[proposal::HEADER_BYTES + 4]; uint32_t f, valid;
  uint64_t queued[FETCH_KEEP_PARTS]; uint32_t length[FETCH_KEEP_PARTS];
};
__device__ FetchKept tc_fetch_kept[8][8];               // [actor identity][slot group]
__device__ unsigned long long tc_fetch_kept_counts[2];  // parts made, answers that kept them (diagnostic)
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool emit_command(Actor<R,S,H,B,N,Bytes>& a, uint32_t slot, const Command<N,H>& command, uint64_t destinations = 0) {
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a node's command goes out as its header, then its fragments on the
  // slot group of `slot` (the proposal's, or a destination's answer slot).
  if (fragment_kind(command.kind)) {
    const uint32_t group = slot == SLOT_PROPOSAL ? 0u :
                           slot >= ACTOR_SLOTS + H && slot < ACTOR_SLOTS + H + N + 1 ? 1u + (slot - ACTOR_SLOTS - H) : UINT32_MAX;
#if TC_BATCH_WIRE
    // S3: the proposal's own parts go to the other validators only. The leader staged the node itself (LEADER_PROPOSAL);
    // taking its own parts in again as a follower cost it a node's assembly, copies and checks (measured: every
    // validator checked its own nodes' receipt roots, section 9.5).
    if (!destinations && group == 0 && a.link.identity < N) destinations = validator_destinations(a) & ~(uint64_t(1) << a.link.identity);
#endif
#if defined(TC_LANE_FETCH_KEEP) && TC_LANE_FETCH_KEEP
    auto& s = a.scratch.frag;
    static_assert(Actor<R,S,H,B,N,Bytes>::FRAG_SLOTS <= FETCH_KEEP_PARTS, "kept parts");
    FetchKept* kept = group >= 1 && group < 8 && a.link.identity < 8 ? &tc_fetch_kept[a.link.identity][group] : nullptr;
    if (kept && kept->valid && kept->owner == &a && equal(kept->node, command.node.id, 32) && kept->f <= a.FRAG_SLOTS) {
      const uint32_t kbase = a.FRAG_BASE + group * a.FRAG_SLOTS;
      const uint64_t kdest = destinations ? destinations : validator_destinations(a);
      bool keep = true;
      for (uint32_t k = 0; keep && k < kept->f; ++k) {
        const auto& o = a.link.outgoing[kbase + k];
        keep = o.length && o.length == kept->length[k] && o.destinations == kdest && o.queued == kept->queued[k] && !(o.later & 1);
      }
      if (keep) {
        s.f = kept->f; copy32(s.hash, kept->hash); for (uint32_t i = 0; i < sizeof(s.header); ++i) s.header[i] = kept->header[i];
        auto w = start_message(a, COMMAND_MESSAGE); encode_head(w, command, s);
        if (!emit(a, slot, w, destinations)) return false;
        for (uint32_t k = s.f; k < a.FRAG_SLOTS; ++k) transport::erase(a.link, kbase + k);
        a.frag_queued += s.f; ++tc_fetch_kept_counts[1];
        return true;  // an answer slot: nothing below applies to it
      }
    }
#if TC_BATCH_WIRE
    // S3: the proposal's own parts (group 0) name whole batches by reference where the plan found them.
    const bool wired = group == 0 && batch::wire_plan(a, command, s);
    if (!wired && (group == UINT32_MAX || !frag_plan(command, s))) { a.error = ACTOR_ENCODING; return false; }
#else
    if (group == UINT32_MAX || !frag_plan(command, s)) { a.error = ACTOR_ENCODING; return false; }
#endif
#else
    auto& s = a.scratch.frag;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    ::tc::lane::lap_start();
#endif
#if TC_BATCH_WIRE
    // S3: the proposal's own parts (group 0) name whole batches by reference where the plan found them.
    const bool wired = group == 0 && batch::wire_plan(a, command, s);
    if (!wired && (group == UINT32_MAX || !frag_plan(command, s))) { a.error = ACTOR_ENCODING; return false; }
#else
    if (group == UINT32_MAX || !frag_plan(command, s)) { a.error = ACTOR_ENCODING; return false; }
#endif
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    ::tc::lane::lap(65);
#endif
    auto w = start_message(a, COMMAND_MESSAGE); encode_head(w, command, s);
    if (!emit(a, slot, w, destinations)) return false;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    ::tc::lane::lap(67);
#endif
    const uint32_t base = a.FRAG_BASE + group * a.FRAG_SLOTS;
    for (uint32_t k = 0; k < a.FRAG_SLOTS; ++k) {
      if (k >= s.f) { transport::erase(a.link, base + k); continue; }
#if TC_BATCH_WIRE
      auto wk = start_message(a, COMMAND_MESSAGE);
      if (wired && batch::wire_part_ref(a, k)) batch::encode_ref(wk, a, command, s, k); else encode_part(wk, command, s, k);
      if (group == 0) batch::wire_part_sent(a, k, wk.used, s.count[k], wired);
#if TC_BATCH_RECEIPTS
      if (group == 0 && k + 1 == s.f && command.kind == STORE_PREFIX) batch::wire_emitted(a, command.node.position, s.f);
#endif
#else
      auto wk = start_message(a, COMMAND_MESSAGE); encode_part(wk, command, s, k);
#endif
#if TC_S5C_FRAG_ID_CACHE
      {
        const uint8_t* known = wk.ok ? fid_get(a, s.hash, k, wk.used) : nullptr;
        if (!wk.ok || !transport::queue(a.link, base + k, wk.data, wk.used,
                                        destinations ? destinations : validator_destinations(a), 0, UINT32_MAX, known)) {
          a.error = ACTOR_ENCODING; return false;
        }
        if (!known) fid_put(a, s.hash, k, wk.used, a.link.outgoing[base + k].id);
      }
#elif defined(TC_LANE_DIAG) && TC_LANE_DIAG
      ::tc::lane::lap(69);
      { const bool ok = emit(a, base + k, wk, destinations); ::tc::lane::lap(71); if (!ok) return false; }
#else
      if (!emit(a, base + k, wk, destinations)) return false;
#endif
      ++a.frag_queued;
    }
#if TC_CORE_B && TC_CB_BATCH_LATENCY
    if (wired && command.kind == STORE_PREFIX) coreb::latency_published(a.link.identity, command.node, s.f);
#endif
#if defined(TC_LANE_FETCH_KEEP) && TC_LANE_FETCH_KEEP
    if (kept) {
      kept->owner = &a; copy32(kept->node, command.node.id); copy32(kept->hash, s.hash); kept->f = s.f; kept->valid = s.f <= a.FRAG_SLOTS;
      for (uint32_t i = 0; i < sizeof(s.header); ++i) kept->header[i] = s.header[i];
      for (uint32_t k = 0; k < s.f && k < FETCH_KEEP_PARTS; ++k) { kept->queued[k] = a.link.outgoing[base + k].queued; kept->length[k] = a.link.outgoing[base + k].length; }
      ++tc_fetch_kept_counts[0];
    }
#endif
  } else {
    auto w = start_message(a, COMMAND_MESSAGE); encode_command(w, command);
    if (!emit(a, slot, w, destinations)) return false;
  }
#else
  auto w = start_message(a, COMMAND_MESSAGE); encode_command(w, command);
  if (!emit(a, slot, w, destinations)) return false;
#endif
  // (d): which node this slot's message now names.
  const uint8_t* node = slot == SLOT_PROPOSAL && command.kind == STORE_PREFIX ? command.node.id :
                        slot == SLOT_PREPARE_QC || slot == SLOT_PRECOMMIT_QC ? command.proof.statement.node :
                        slot == SLOT_DECISION ? command.decision.statement.node : nullptr;
  const uint32_t k = slot == SLOT_PROPOSAL ? 0 : slot == SLOT_PREPARE_QC ? 1 : slot == SLOT_PRECOMMIT_QC ? 2 : 3;
  if (node) {
    copy32(a.ended_node[k], node);
#if TC_CORE_B && TC_CB_BATCH_LATENCY
    if (k == 0) coreb::latency_proposal(a.link.identity, command.node, command.count);
#endif
    if (k == 3) { auto at = find(a.replica.history, node); a.ended_position = at < B ? a.replica.history.entries[at].node.position : UINT64_MAX; }
  } else if (slot == SLOT_PROPOSAL || slot == SLOT_PREPARE_QC || slot == SLOT_PRECOMMIT_QC || slot == SLOT_DECISION) {
    for (auto& b : a.ended_node[k]) b = 0;
  }
  return true;
}
// A window slot about to be emptied or replaced: its copies not yet sent once
// are counted (window_losses; `erased`: by a change of view or term), the
// client's (destination N) apart from the followers'.
#if TC_S5C_DIAG_WINDOW
__device__ unsigned long long tc_win_diag[4][8];  // emit_window, per validator (emit_window)
#endif
#if TC_S5C_DIAG_SKIPS
// S5c diagnostic: follower copies lost unsent, by site: 0 a change of view,
// 1 the next base not carrying the stream (settle_kept_receipts), 2 a slot replaced.
__device__ unsigned long long tc_loss_sites[4][4];
__device__ uint32_t tc_loss_site_now;
#endif
#if TC_S5C_DIAG_FATE
// S5c diagnostic (19 November, the arrival-audit coverage gap): per validator
// and position (below FATE_POSITIONS), what became of its receipt there
// (FATE_* bits; tc_fate_exits: take_receipt's exits seen, bit e, 16 ok, 17
// waits), and at the leader, per destination (4: the client), what became of
// the window piece holding it (LFATE_*). tc_fate_slot: per leader and window
// slot, the piece it holds (first position << 16 | leaves). Counts only;
// nothing here is read by a protocol rule.
constexpr uint32_t FATE_POSITIONS = 1u << 18, FATE_SLOTS = 1u << 15;
__device__ uint32_t tc_fate[4][FATE_POSITIONS], tc_fate_exits[4][FATE_POSITIONS], tc_fate_lead[5][FATE_POSITIONS];
__device__ uint64_t tc_fate_slot[4][FATE_SLOTS];
enum : uint32_t {
  FATE_RECV = 1u << 0, FATE_REFUSED = 1u << 1, FATE_TAKEN = 1u << 2, FATE_KEPT = 1u << 3, FATE_PEND_LOST = 1u << 4,
  FATE_AUDIT = 1u << 5, FATE_SKIP = 1u << 6, FATE_GONE = 1u << 7, FATE_HWAIT = 1u << 8, FATE_H34 = 1u << 9,
  FATE_NOT_KEPT = 1u << 10, FATE_LED = 1u << 11, FATE_AUDIT_TWICE = 1u << 12, FATE_BEHIND = 1u << 13,
  FATE_DRAIN_STREAM = 1u << 14, FATE_DRAIN_HIST = 1u << 15, FATE_ACK_SENT = 1u << 16,
  // at the leader: it executed the position (execution_step), its stream was
  // carried into a new base (tail_carried), emit_window met it as a window's last leaf
  FATE_LEAD_EXEC = 1u << 17, FATE_LEAD_CARRIED = 1u << 18, FATE_LEAD_LAST = 1u << 19
};
enum : uint32_t {
  LFATE_EMIT = 1u << 0, LFATE_ERASED_UNSENT = 1u << 1, LFATE_ERASED_ONE = 1u << 2, LFATE_ERASED_MORE = 1u << 3,
  LFATE_SITE_VIEW = 1u << 4, LFATE_SITE_BASE = 1u << 5, LFATE_SITE_SLOT = 1u << 6, LFATE_STILL = 1u << 7,
  LFATE_ACKED = 1u << 8, LFATE_CLIENT_ENDED = 1u << 9
};
TC_FN void fate_mark(uint32_t v, uint64_t p, uint32_t bits) {
  if (v < 4 && p && p < FATE_POSITIONS) atomicOr(&tc_fate[v][p], bits);
}
TC_FN void fate_exit(uint32_t v, uint64_t p, uint32_t bits) {
  if (v < 4 && p && p < FATE_POSITIONS) atomicOr(&tc_fate_exits[v][p], bits);
}
// The piece in window slot i of leader v, for destinations `to` (bit d): `bits`.
TC_FN void fate_lead_slot(uint32_t v, uint32_t i, uint64_t to, uint32_t bits) {
  if (v >= 4 || i >= FATE_SLOTS) return;
  const uint64_t s = tc_fate_slot[v][i], first = s >> 16, n = s & 0xffff;
  for (uint32_t d = 0; d < 5; ++d) if (to >> d & 1)
    for (uint64_t p = first; p < first + n && p < FATE_POSITIONS; ++p) if (p) atomicOr(&tc_fate_lead[d][p], bits);
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void count_window_loss(Actor<R,S,H,B,N,Bytes>& a, uint32_t i, bool erased) {
  const uint64_t m = transport::unsent_destinations(a.link, SLOT_TENTATIVE + i);
#if TC_S5C_DIAG_SKIPS
  if (a.link.identity < 4) atomicAdd(&tc_loss_sites[a.link.identity][tc_loss_site_now & 3], (unsigned long long)__popcll(m & ((uint64_t(1) << N) - 1)));
#endif
#if TC_S5C_DIAG_FATE
  {
    const auto& o = a.link.outgoing[SLOT_TENTATIVE + i];
    if (o.length) {
      const uint32_t site = (tc_loss_site_now & 3) == 0 ? LFATE_SITE_VIEW : (tc_loss_site_now & 3) == 1 ? LFATE_SITE_BASE : LFATE_SITE_SLOT;
      fate_lead_slot(a.link.identity, i, o.destinations & m, site | LFATE_ERASED_UNSENT);
      fate_lead_slot(a.link.identity, i, o.destinations & ~m, site | (o.retry_round <= 1 ? LFATE_ERASED_ONE : LFATE_ERASED_MORE));
    }
  }
#endif
  a.window_losses[erased ? 2 : 0] += m >> N & 1;
  a.window_losses[erased ? 3 : 1] += __popcll(m & ((uint64_t(1) << N) - 1));
}
// (d): end slot `slot`'s retransmission to validator `receiver` when its
// message names `node` (ended_node), on evidence the caller has checked.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void end_on_evidence(Actor<R,S,H,B,N,Bytes>& a, uint32_t slot, uint32_t k, const uint8_t node[32], uint32_t receiver) {
  if (receiver >= N || !equal(a.ended_node[k], node, 32)) return;
  transport::end_destination(a.link, slot, receiver);
#if TC_PROPOSAL_FRAGMENTS
  if (slot == SLOT_PROPOSAL)
    for (uint32_t f = 0; f < a.FRAG_SLOTS; ++f) transport::end_destination(a.link, a.FRAG_BASE + f, receiver);
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void fetch_history(Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32], bool parent = false) {
  // One fetch at a time. A pending one gives way when what it asks for is
  // already held (it came by another route, so it pins nothing), when this is
  // the next step of a parent walk, and otherwise stays.
  if (a.fetch_pending && !parent && find(a.replica.history, a.wanted) == B) return;
  // While catching up from journals nothing is fetched: a peer answers a fetch
  // and a journal request on the same response slot, and the journal serves
  // what a fetch would.
  if (a.catchup.active) return;
  copy32(a.wanted,id); a.fetch_pending = 1;
  // The requester's committed node and its position follow the wanted id, so
  // that a peer which cannot serve the next step from the proposals it keeps
  // can say so (NOT_KEPT; catch-up from a journal follows).
#if TC_CATCHUP_DIAG
  TC_CU(a, CU_FETCH);
#endif
  auto w = start_message(a, FETCH_HISTORY); w.bytes(id, 32);
  auto at = find(a.replica.history, a.replica.stable.safety.committed);
  w.bytes(a.replica.stable.safety.committed, 32); w.u64(at < B ? a.replica.history.entries[at].node.position : 0);
  emit(a, SLOT_FETCH, w);
}
// The position of this validator's committed node (what any fetch must build
// on). UINT64_MAX when it is not held, which no rule here can act on.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint64_t committed_position(const Actor<R,S,H,B,N,Bytes>& a) {
  auto at = find(a.replica.history, a.replica.stable.safety.committed);
  return at < B ? a.replica.history.entries[at].node.position : UINT64_MAX;
}
// A fetched node that cannot be used (refused, or at or behind the committed
// node) ends its fetch, and is never asked for again by this one: the fetch
// starts over from the newest node this validator knows it lacks, the node of
// the newest commit certificate it learned, else of its highest prepare
// certificate. Both are functions of its own state; there is no timer and no
// retry count. Nothing is fetched when it lacks neither (it is caught up, or
// the next proposal or decision will name what it lacks).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void refetch_newest(Actor<R,S,H,B,N,Bytes>& a, const uint8_t refused[32]) {
  a.fetch_pending = 0; transport::erase(a.link,SLOT_FETCH);
  const auto& r = a.replica; const auto committed_view = r.stable.safety.decided.statement.view;
  const Statement* need = nullptr;
  if (a.learned_commit.count && a.learned_commit.statement.view > committed_view &&
      find(r.history, a.learned_commit.statement.node) == B) need = &a.learned_commit.statement;
  else if (a.high.count && a.high.statement.view > committed_view && find(r.history, a.high.statement.node) == B)
    need = &a.high.statement;
  if (need && !equal(need->node, refused, 32)) TC_FETCH_NOTE(a,0) fetch_history(a, need->node);
}
// The stop rule of the parent walk, alone so that another form of it (one
// keyed on views) can take its place: a node whose parent lies at or behind
// the committed position, and is not the committed node itself (history holds
// that one), cannot extend the committed chain.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool walk_stops(const Actor<R,S,H,B,N,Bytes>& a, const Node& node, uint32_t count) {
  // Halted, or in a regime whose first commit has not happened (spec 2.11,
  // "Fetching F while halted"): the walk goes on to a node the tree holds.
  // That history is linked to a Falcon certificate and re-executed
  // (certified_fetch), never taken as an extension of the committed chain,
  // which a FALLBACK may move back below it.
  if (a.replica.stable.halted || regime_open(a.replica.stable)) return false;
  return node.position - count <= committed_position(a);
}
#if TC_CATCHUP_DEEP
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_start(Actor<R,S,H,B,N,Bytes>& a);
#endif
// A verified node whose parent this validator does not hold: fetch the parent
// (the next step of the walk), or stop there; a fetched node it stopped at
// ends its fetch. True when the walk goes on.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool fetch_parent(Actor<R,S,H,B,N,Bytes>& a, const Node& node, uint32_t count, bool requested) {
  if (walk_stops(a, node, count)) {
    if (requested) refetch_newest(a, node.id);
    return false;
  }
#if TC_CATCHUP_DEEP
  // TC_CATCHUP_DEEP: a fetched node whose parent
  // is missing too, while a verified decision past the committed node is known:
  // the decided node is two or more nodes away. The walk would store one node
  // per walk from the newest down, and commit only once the tree (B entries)
  // held the whole chain; measured, 13 nodes behind never committed that way
  // while the others went on. The journal catch-up takes it from here instead,
  // node by node in pieces of what its executor holds, to the decision.
  if (requested && !a.replica.stable.halted && !regime_open(a.replica.stable) && a.learned_commit.count &&
      a.learned_commit.statement.view > a.replica.stable.safety.decided.statement.view) {
#if TC_CATCHUP_DIAG
    TC_CU(a, CU_WALK_TO_JOURNAL);
#endif
    catchup_start(a);
#if TC_CORE_B_CHAIN && TC_CORE_B_CATCHUP
    // CHAIN3: the chained trigger may decline (not behind by more than the pending depth, or still
    // able to stage the next node): then the walk goes on the live way.
    if (!a.catchup.active) coreb::cbc3_walk_declined(a); else
#endif
    return true;
  }
#endif
#if TC_CATCHUP_DIAG
  TC_CU(a, CU_WALK_STEP);
#endif
  TC_FETCH_NOTE(a,1) fetch_history(a, node.parent, true); return true;
}
// What staging a fetched node did to its fetch: held already (NO_CHANGE)
// ends it; refused (REJECTED) ends it and it is not asked for again.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void fetched_result(Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32], bool requested, ApplyCommand result) {
#if TC_CATCHUP_DIAG
  if (requested && result == STAGED) TC_CU(a, CU_FETCH_STORED);
#endif
  if (result == NO_CHANGE && requested) { a.fetch_pending = 0; transport::erase(a.link, SLOT_FETCH); }
  else if (requested && result == REJECTED) refetch_newest(a, id);
}
// A verified tentative receipt whose base (its proof's node) this validator
// does not hold: fetch the base, unless the receipt is already obsolete, its
// position at or behind the committed one or its base at or behind the
// committed node's view. Such a base cannot extend the committed chain, and
// may be one no peer can serve: a review of 12 November, finding 3, a
// delayed first-view receipt carrying the genesis proof, after the follower
// committed past genesis and pruned it, pinned a fetch for genesis (served
// from neither evidence nor settled) that kept every later fetch out. When
// the committed node itself is not held nothing here can judge, and the base
// is fetched as before. True when it fetched.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool fetch_receipt_base(Actor<R,S,H,B,N,Bytes>& a, const Statement& base, uint64_t position) {
  auto at = find(a.replica.history, a.replica.stable.safety.committed);
  if (at < B) {
    const auto& committed = a.replica.history.entries[at].node;
    if (position <= committed.position || base.view <= committed.view) return false;
  }
#if TC_S5C_FETCH_ASSEMBLING && TC_PROPOSAL_FRAGMENTS
  // S5c: the base is arriving (its fragments are being assembled from its
  // leader): no fetch of the whole node beside it (r70: a fetch answer costs
  // the leader ~545 M cycles; 14-18 a run were these).
  for (unsigned i = 0; i < N; ++i)
#ifdef TC_BREAK_S5C_FETCH_ASSEMBLING
    if (true) return false; // broken build: a receipt's base is never fetched
#else
    if (a.assembly[i].live && equal(a.assembly[i].cmd.node.id, base.node, 32)) return false;
#endif
#endif
  TC_FETCH_NOTE(a,2) fetch_history(a, base.node); return true;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void remember(Actor<R,S,H,B,N,Bytes>& a, const Command<N,H>& command) {
  if (command.kind != STORE_PREFIX && command.kind != LEADER_PROPOSAL) return;
  for (unsigned i = 0; i < a.evidence_count; ++i)
    if (equal(a.evidence[i].node.id, command.node.id, 32)) {
#if TC_S5C_COMMAND
      if (command.kind == STORE_PREFIX) command_copy(a.evidence[i], command);
      return;
    }
  if (a.evidence_count == B) { a.error = ACTOR_MEMORY; return; }
  command_copy(a.evidence[a.evidence_count++], command);
#else
      if (command.kind == STORE_PREFIX) a.evidence[i] = command;
      return;
    }
  if (a.evidence_count == B) { a.error = ACTOR_MEMORY; return; }
  a.evidence[a.evidence_count++] = command;
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void catchup_start(Actor<R,S,H,B,N,Bytes>& a);
#if TC_VOTE_AUDIT
// TEST ONLY (the kill-point test): what a receiver sees of a signer that
// forgot what it sent. [receiver][signer]: votes of the receiver's current view on another node than
// the one the receiver voted for (a second vote of that signer in the view, or a second proposal of
// the view's leader that someone voted on), and proposals stored for a view in which this receiver
// already holds another node from the same leader. Read by tc_runtime_vote_audit; no rule reads them.
__device__ unsigned long long tc_audit_foreign_votes[8][8], tc_audit_second_proposals[8][8];
#endif
#if TC_JOURNAL_GROUP
// Group commit (group_vote below): a peer's proposal staged in this turn (set by actor_stage,
// cleared at the turn's end); appended / declined votes.
__device__ uint32_t tc_group_want[8];
__device__ unsigned long long tc_group_counts[8][2];
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes, typename Admission = ScalarHistoryAdmission>
static __device__ __noinline__ ApplyCommand actor_stage(Actor<R,S,H,B,N,Bytes>& a, const Command<N,H>& command, Origin origin, Admission admission = {}) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(STAGE);
#endif
#if TC_NODISK
  // Nothing that this validator would sign is staged while its own key is not the one in force (section 18):
  // a rejoining validator abstains until its KEY is decided, and for views above the admitting node's only.
  if (origin != RECOVERY && key_signs(command.kind) && !key_in_force(a, a.replica.stable.safety.view)) { ++a.key_abstained; return WAITING_FOR_IO; }
#endif
  auto result = stage(a.replica, a.genesis, a.committee, command, origin, a.scratch, admission);
#ifdef TC_DECISION_TIME
  ::tc::dtime::staged(command.kind, result == STAGED);
#endif
#if TC_VOTE_AUDIT
  if (result == STAGED && command.kind == STORE_PREFIX && origin == NETWORK)
    for (unsigned i = 0; i < a.evidence_count; ++i)
      if (a.evidence[i].kind == STORE_PREFIX && a.evidence[i].node.view == command.node.view &&
          a.evidence[i].proposal.signature.signer == command.proposal.signature.signer && !equal(a.evidence[i].node.id, command.node.id, 32))
        ++tc_audit_second_proposals[a.link.identity & 7][command.proposal.signature.signer & 7];
#endif
#if TC_JOURNAL_GROUP
  if (result == STAGED && command.kind == STORE_PREFIX && origin == NETWORK) tc_group_want[a.link.identity & 7] = 1;
#endif
#if TC_S5C_COMMAND
  if (result == STAGED && command.kind == STORE_PREFIX) { command_copy(a.pending_evidence, command); a.evidence_pending = 1; }
#else
  if (result == STAGED && command.kind == STORE_PREFIX) { a.pending_evidence = command; a.evidence_pending = 1; }
#endif
  if (result == MEMORY_UNAVAILABLE) ++a.history_full;
  // A peer's proposal (live or fetched) that does not fit a full history tree.
  // Every way the tree fills while this validator is behind ends here: with
  // nodes ahead of the committed node on the decided chain, with forks of it
  // (voided views), or with entries off the committed node's branch. Only a
  // commit frees it, and the ordinary path commits only a decided node it
  // holds with its whole chain from the committed node, which may be longer
  // than the tree. Measured natively (catchup-restart, 14 November; any
  // validator that far behind, restarted or not): 16 decided nodes behind
  // while the peers still kept all 16 (so none answered NOT_KEPT), it fetched
  // 15, could commit none (the decision it held named the 16th) and failed
  // here. It catches up from its peers' journals instead: they commit node by
  // node, nodes held are taken as held, and a stretch node that finds the tree
  // full lets go of what is off its certified chain (CATCH_UP_NODE, replica).
  // Not an error; nothing is staged.
  if (result == MEMORY_UNAVAILABLE && origin == NETWORK && command.kind == STORE_PREFIX && a.replica.history.count == B) {
#if TC_CATCHUP_DIAG
    if (!a.catchup.active) TC_CU(a, CU_START_FULL);
#endif
    catchup_start(a); return result;
  }
  if ((result == MEMORY_UNAVAILABLE || result == STORAGE_EXHAUSTED) && !a.memory_kind) {
    auto& h = a.replica.history; const uint8_t* c = a.replica.stable.safety.committed;
    a.memory_kind = command.kind; a.memory_result = result; a.memory_origin = origin; a.memory_history = h.count;
    a.memory_ahead = a.memory_off = 0;
    for (unsigned i = 0; i < h.count; ++i) {
      if (equal(h.entries[i].node.id, c, 32)) continue;
      if (extends(h, h.entries[i].node.id, c)) ++a.memory_ahead;
      else if (!extends(h, c, h.entries[i].node.id)) ++a.memory_off;
    }
  }
  if (result == MEMORY_UNAVAILABLE || result == STORAGE_EXHAUSTED) a.error = ACTOR_MEMORY;
  return result;
}
// The committed node moved. Storage lets go of what can no longer matter:
// conflicting branches, the state of nodes behind the committed one, and pooled
// requests that have run or can never run. Signed proposals on the committed
// path stay in a ring for peers catching up. None of this is a market rule.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void actor_settle(Actor<R,S,H,B,N,Bytes>& a) {
  auto& r = a.replica; const uint8_t* committed = r.stable.safety.committed;
  if (find(r.history, committed) == B) return;
  unsigned kept = 0;
  for (unsigned i = 0; i < a.evidence_count; ++i) {
    const uint8_t* id = a.evidence[i].node.id;
    if (extends(r.history, id, committed)) {
#if TC_S5C_COMMAND
      if (kept != i) command_copy(a.evidence[kept], a.evidence[i]);
#else
      if (kept != i) a.evidence[kept] = a.evidence[i];
#endif
      ++kept;
    } else if (a.evidence[i].kind == STORE_PREFIX && extends(r.history, committed, id)) {
      a.settled[a.settled_next] = a.evidence[i]; a.settled_next = (a.settled_next+1)%B;
      if (a.settled_count < B) ++a.settled_count;
    } else if (a.evidence[i].kind == LEADER_PROPOSAL && extends(r.history, committed, id)) {
      auto& l = a.led[a.led_next]; const auto& e = a.evidence[i];
#if TC_STREAM_RING
      l.node = e.node; l.count = e.count; events_share(l.events, e.events); // shared: written once
#else
      l.node = e.node; l.count = e.count; for (unsigned k = 0; k < e.count && k < H; ++k) l.events[k] = e.events[k];
#endif
#if TC_MAKER_SLOTS
      catchup_keep_section(l, e);
#endif
      a.led_next = (a.led_next+1)%B; if (a.led_count < B) ++a.led_count;
    }
#if TC_MAKER_SLOTS
    // This leader's proposal off the committed chain (its view lost): the outputs
    // its section included are forgotten (slot_proposer_forget: only where still
    // the last included), so the next section takes them again (record 9.8).
    else if (a.evidence[i].kind == LEADER_PROPOSAL)
      slot_proposer_forget(a.proposer, a.evidence[i].section, a.evidence[i].section_len, true);
#endif
  }
  a.evidence_count = kept;
  if (r.history.count > a.history_peak) a.history_peak = r.history.count;
  // F's state is kept back to Pm (spec 7 C1) by the pinned state, not by the
  // tree (13 November): the tree is pruned at the committed node as on the
  // integrated tree, so admission never depends on when checkpoints come. The
  // pin is moved first, while the tree still holds the nodes being let go.
#if TC_CORE_B_CATCHUP
  coreb::cbc_archive(a);  // core B's catch-up: the newly committed nodes' headers, served to peers that are behind
#endif
#if TC_CORE_B
  coreb::enqueue_committed(a);  // the newly committed nodes, oldest first, to execute (before the tree lets go of them)
#endif
  pin_note(a);
#if TC_CB_PRUNE_LEAN
  a.pruned_nodes += prune(r.history, committed, true);
#else
  a.pruned_nodes += prune(r.history, committed);
#endif
  auto at = find(r.history, committed);
  if (at == B) { a.error = ACTOR_STATE; return; }
  const auto& state = r.history.entries[at].execution;
#if TC_BATCH_POOL
  // S2: what the keep test below reads is noted, and the compaction runs
  // as a grid job at the start of this validator's next drive (batch::step).
#if TC_CORE_B
  (void)state; return;  // core B: the pool is compacted after the decided node is executed (exec_finish), from the decided state
#endif
  batch::settle_note(a, state, r.history);
#if TC_TEST_BATCH_COMPARE
  // TEST: the serial keep test's answer for each position (the loop below, without its moves), for the
  // grid job to compare with its own.
  {
    auto& serial = batch::note_of(a).serial; auth::Parsed parsed, grant;
    for (unsigned w = 0; w < sizeof(serial) / sizeof(serial[0]); ++w) serial[w] = 0;
    for (unsigned i = 0; i < a.request_count; ++i) {
      bool keep = auth::parse(a.requests[i].bytes, a.requests[i].length, parsed) && !auth::spent(state, parsed);
      if (keep && parsed.kind == auth::TRADE) {
        bool known = false;
        for (unsigned n = 0; n < r.history.count && !known; ++n) {
          const auto& execution = r.history.entries[n].execution;
          for (unsigned j = 0; j < execution.session_count; ++j)
            if (execution.sessions[j].account == parsed.account && execution.sessions[j].id == parsed.session) { known = true; break; }
        }
        for (unsigned j = 0; j < a.request_count && !known; ++j)
          known = auth::parse(a.requests[j].bytes, a.requests[j].length, grant) && auth::grant_kind(grant.kind) &&
                  grant.account == parsed.account && grant.nonce == parsed.session;
        keep = known;
      }
      if (keep) serial[i / 64] |= uint64_t(1) << (i % 64);
    }
  }
#endif
  return;
#endif
  unsigned live = 0; auth::Parsed parsed, grant; uint64_t mask = 0;
#if TC_S5C_REQUEST_SEEN
  bool seen_unspent = false;
#endif
  for (unsigned i = 0; i < a.request_count; ++i) {
    bool keep = auth::parse(a.requests[i].bytes, a.requests[i].length, parsed) && !auth::spent(state, parsed);
#if TC_MAKER_SLOTS
    if (keep && auth::session_kind(parsed.kind)) {
#else
    if (keep && parsed.kind == auth::TRADE) {
#endif
      // A trade stays only while its session is known somewhere: in a state
      // this actor holds, or as a grant still waiting in the pool.
      bool known = false;
      for (unsigned n = 0; n < r.history.count && !known; ++n) {
        const auto& execution = r.history.entries[n].execution;
        for (unsigned j = 0; j < execution.session_count; ++j)
          if (execution.sessions[j].account == parsed.account && execution.sessions[j].id == parsed.session) { known = true; break; }
      }
      for (unsigned j = 0; j < a.request_count && !known; ++j)
        known = auth::parse(a.requests[j].bytes, a.requests[j].length, grant) && auth::grant_kind(grant.kind) &&
                grant.account == parsed.account && grant.nonce == parsed.session;
      keep = known;
    }
#if TC_S5C_REQUEST_SEEN
    if (!keep && auth::parse(a.requests[i].bytes, a.requests[i].length, parsed) && !auth::spent(state, parsed)) seen_unspent = true;
#endif
    if (!keep) { ++a.pruned_requests; continue; }
    if (live != i) { a.requests[live] = a.requests[i]; a.arrivals.held[live] = a.arrivals.held[i]; }
#if TC_S5B
    if (live != i) pool_move(a, i, live);
#else
    if ((a.executed_mask >> i) & 1) mask |= uint64_t(1) << live;
#endif
    ++live;
  }
  // Pool positions moved: the pass starts over, knowing what it had executed.
#if TC_S5C_REQUEST_SEEN
  if (seen_unspent) seen_clear(a); // a request let go unspent: its message must be taken again
#endif
  if (live != a.request_count) {
#if TC_S5B
    pool_trim(a, live, a.request_count);
    a.request_count = live; a.request_scan = 0; a.pass_progress = a.window_ready = 0;
#if TC_S5B_POOL_EPOCH
    ++a.pool_epoch;
#endif
#else
    a.request_count = live; a.request_scan = 0; a.pass_progress = a.window_ready = 0; a.executed_mask = mask;
#endif
  }
#if TC_INDEXED_ADMISSION
  admit_index::removed(a);
#endif
}
