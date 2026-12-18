// Part of auth.cuh, included only from there (inside namespace tc::auth).
// One executed event made final (record), a node's events, version tags, the transcript, the signature
// checks (ScalarVerification), and the event's execution on the market (ScalarExecution).

// One executed event becomes final in the state: its leaf joins the transcript,
// the history root moves, and the result is kept in the recent ring. The slot's
// identity fields were written by admission. A path that learns a trade's
// outcome after admission (deferred matching) restores the parent's transcript
// and calls this again, in stream order, with the real outcome.
#if TC_FORMAT_B
// Format B (plan I4, D9): the event's leaf is the hash its outcome carries. A
// trade's was streamed by the matcher (tc.cuh apply_event, or a collective
// matcher, from the request hash admission gave it). Any other event (grant,
// revoke) has no fills and its head is (position, status CONTROL_STATUS, 0, 0,
// filled = kind, rested = control, 0), written into result.trade so that the
// receipt shows what the leaf binds; its leaf is format_b.cuh event_leaf over
// that head. The leaf is kept as the result's history too: the node's event
// root is built from the kept results (node_events). No running transcript.
constexpr uint8_t CONTROL_STATUS = 2;
TC_FN bool control_leaf(Result& result, const uint8_t request[32]) {
  auto& out = result.trade;
  out = {}; out.position = result.position; out.status = CONTROL_STATUS;
  out.filled = result.kind; out.rested = result.control;
  return merkle::b::event_leaf(request, nullptr, 0, &out, merkle::b::RUNTIME_LEAF, out.digest);
}

#if TC_WORM_VM
// worm/worm_vm_auth.cuh: a v2 event's leaf, binding the bank's manifest head.
TC_FN bool worm_vm_leaf(const tc_worm::coreb::Bank& bank, const uint8_t id[32], Result& result, uint32_t code);
// A tick's placements (worm/worm_vm_auth.cuh apply_worm_vm_tick; 9 December): the WORM_TICK at `tick` placed `n`
// orders, the j-th (1 <= j <= n) resting at position tick + j inside the TICK's event. After the TICK's own record,
// each of those positions takes its receipt and leaf here, in order, and the history ends at the last: the receipt
// unsigned (account 0, root 2: no retry matches it), its request coreb placement_request(tick, j) (the tick id and j);
// its result the event's kind (WORM_TICK, control 0) at tick + j, its head (tick + j, CONTROL_STATUS, filled
// WORM_TICK, rested j); its leaf that head's format B leaf over that request, no fills (= coreb placement_leaf, which
// tensor-worm-vm coreb/leaf.rs pins). No manifest head: the TICK's own leaf binds it once, after the whole tick.
// Each request and leaf is a function of the tick and j only: the walk's grid makes them side by side after the tick's
// settle (worm/worm_vm_auth.cuh WormVmPlaceLeaves) and here they are copied, or formed here when it made none.
TC_FN bool worm_vm_place_leaf(uint64_t tick, uint32_t j, uint8_t request[32], uint8_t digest[32]);
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool worm_vm_placed(State<R,S,H>& s, uint64_t tick, uint32_t n) {
  if (n > tc_worm::coreb::PENDING || n > H || tick + n < tick || tick + n > s.market.executed) return false;
  for (uint32_t j = 1; j <= n; ++j) {
    const uint64_t position = tick + j;
    auto& kept = s.receipts[(position - 1) % H];
    kept = {}; kept.root = 2u;
    if (s.receipt_count < H) ++s.receipt_count;
    Result& r = kept.result;
    r = {}; r.kind = WORM_TICK; r.position = position;
    auto& out = r.trade;
    out.position = position; out.status = CONTROL_STATUS; out.filled = WORM_TICK; out.rested = j;
    if (!worm_vm_place_leaf(tick, j, kept.request, out.digest)) {
      tc_worm::coreb::placement_request(tick, j, kept.request);
      if (!merkle::b::event_leaf(kept.request, nullptr, 0, &out, merkle::b::RUNTIME_LEAF, out.digest)) return false;
    }
    for (unsigned i = 0; i < 32; ++i) r.history[i] = s.history[i] = out.digest[i];
  }
  return true;
}
#if TC_UNIFIED_WORM_VM
// A unified chain's tick placements (worm/worm_vm_unified.cuh; docs/worm.md 6.8): the TICK at
// chain position `tick` is the bank section's position `section` (its tick id), and its j-th placed order rests in the
// section's book at `section` + j. Each takes chain position tick + j (its receipt, unsigned, root 2, and its leaf in the
// node), its result's head names the section's position as every unified outcome does (contract 14.1), and its leaf is
// coreb placement_leaf(section, j): placement_request(section, j) under head(section + j, CONTROL_STATUS, filled
// WORM_TICK, rested j), so a replay that holds the section's book finds each placement by its own position.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool worm_uni_placed(State<R,S,H>& s, uint64_t tick, uint64_t section, uint32_t n) {
  if (n > tc_worm::coreb::PENDING || n > H || tick + n < tick || tick + n > s.market.executed || section + n < section)
    return false;
  for (uint32_t j = 1; j <= n; ++j) {
    const uint64_t position = tick + j;
    auto& kept = s.receipts[(position - 1) % H];
    kept = {}; kept.root = 2u;
    if (s.receipt_count < H) ++s.receipt_count;
    Result& r = kept.result;
    r = {}; r.kind = WORM_TICK; r.position = position;
    auto& out = r.trade;
    out.position = section + j; out.status = CONTROL_STATUS; out.filled = WORM_TICK; out.rested = j;
#ifdef TC_BREAK_UWA_PLACE_CHAIN
    out.position = position;   // Broken build: the chain's positions in place of the section's.
    tc_worm::coreb::placement_request(tick, j, kept.request);
#else
    tc_worm::coreb::placement_request(section, j, kept.request);
#endif
    if (!merkle::b::event_leaf(kept.request, nullptr, 0, &out, merkle::b::RUNTIME_LEAF, out.digest)) return false;
    for (unsigned i = 0; i < 32; ++i) r.history[i] = s.history[i] = out.digest[i];
  }
  return true;
}
#endif
#endif
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool record(State<R,S,H>& s, const Genesis<R>& genesis, Result& result) {
  (void)genesis;
  // A collective window records its events after all were admitted (parallel/
  // prefix.cuh), so the state may already be past this one.
  if (!result.position || result.position > s.market.executed) return false;
  auto& kept = s.receipts[(result.position-1) % H];
  if (result.control == AWAITING_BACKUP && result.kind != TRADE) {
    // A backup context opened (any root kind, CASH too) or a piece verified (docs/keys-and-identity.md): no
    // effect but its position, a control leaf.
    if (!control_leaf(result, kept.request)) return false;
  } else
#if TC_WORM_GUARD
  // A worm event's leaf was formed where it ran (apply_worm), as a trade's.
  if (result.kind == worm::WORM_KIND || result.kind == worm::PLACE_KIND) {
    if (result.trade.position != result.position) return false;
  } else
#endif
#if TC_WORM_VM
  // A v2 event's leaf binds the bank's manifest head after it (worm_vm_auth.cuh worm_vm_leaf; a tick's, after the
  // whole tick: its placements follow it below).
#if TC_UNIFIED_WORM_VM
  // A unified chain: every v2 event's leaf was formed by the engine where it ran (tc/unified_worm.cuh worm_close), its
  // outcome's position the bank section's (contract 14.1), the result's the chain's.
  if (worm_vm_kind(result.kind)) {
    if (!result.trade.position) return false;
  } else
#else
  if (result.kind == WORM_UPLOAD_PART || result.kind == WORM_TICK || result.kind == WORM_FUND) {
    if (result.trade.position != result.position) return false;
  } else if (result.kind == WORM_REGISTER || result.kind == WORM_CONTROL) {
    if (!worm_vm_leaf(s.worm_vm, kept.request, result, result.trade.rested)) return false;   // its code: apply_worm_vm_signed
  } else
#endif
#endif
#if TC_COLLATERAL
  // A cash request's leaf was formed where it ran (tc::apply_event), as a trade's.
  // A bridge deposit's (kind 12, bridge_chain.cuh) too.
  if (result.kind == TRADE || result.kind == CASH || result.kind == 7u /* settle::IMPORT_KIND */ || result.kind == 8u /* PLACEMENT_KIND */ ||
#if TC_MARKET_TRANSFER
      result.kind == 13u ||
#endif
#if TC_SPOT || TC_UNIFIED
      result.kind == 23u /* a spot market's observed AMBA: bridge_chain.cuh, as kind 12 */ ||
#endif
      result.kind == 12u /* bridge_chain::DEPOSIT_KIND */) {
#elif TC_MAKER_SLOTS || TC_SETTLEMENT
  // A placement point's and an import row's leaf were formed where they ran
  // (apply_section; settle::finish_event): kept as given, as a trade's.
  if (result.kind == TRADE || result.kind == 7u /* settle::IMPORT_KIND */ || result.kind == 8u /* PLACEMENT_KIND */) {
#else
  if (result.kind == TRADE) {
#endif
#if !TC_UNIFIED
    // (The unified engine: the outcome's position is its section's, the result's the chain's: contract 14.1.)
    if (result.trade.position != result.position) return false;
#endif
  } else if (!control_leaf(result, kept.request)) return false;
  for (unsigned i = 0; i < 32; ++i) result.history[i] = s.history[i] = result.trade.digest[i];
  kept.result = result;
#if TC_WORM_VM
  // An applied tick's code (rested) is its placement count: their positions follow its own.
#if TC_UNIFIED_WORM_VM
  // (A unified chain: the placements' chain positions follow the TICK's, their book positions the section's.)
  if (result.kind == WORM_TICK && !worm_uni_placed(s, result.position, result.trade.position, result.trade.rested))
    return false;
#else
  if (result.kind == WORM_TICK && !worm_vm_placed(s, result.position, result.trade.rested)) return false;
#endif
#endif
  return true;
}
// The event root of the node that ends at s.market.executed and follows a parent
// at `parent_position` (plan I4): node_events over the leaves of positions
// parent_position + 1 .. executed, read from the kept results. False when one of
// them is not kept here (a node never holds more than H events: check_history).
// `last`: the node's last position when it ends before the state does (a carried
// tail, actor.cuh carry_tail); its leaves must still be kept here.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool node_events(const State<R,S,H>& s, const Genesis<R>& genesis,
                                                uint64_t parent_position, uint8_t* out, uint64_t last = UINT64_MAX) {
#if TC_PROPOSAL_FRAGMENTS && TC_S5C_BOUND
  // S5c: up to 16,384 leaves (K peaks hold 2^K - 1 leaves; eight below 256 as before).
#if TC_HISTORY > 16384
  // H 32,768: one more peak.
  constexpr uint32_t PEAKS = H < 256 ? 8 : H == 256 ? 9 : H == 512 ? 10 : H == 1024 ? 11 : H == 2048 ? 12 :
                             H == 4096 ? 13 : H == 8192 ? 14 : H == 16384 ? 15 : 16;
  static_assert(H <= 32768 && (H < 256 || (1u << (PEAKS - 1)) == H), "the peaks cover a node's leaves");
#else
  constexpr uint32_t PEAKS = H < 256 ? 8 : H == 256 ? 9 : H == 512 ? 10 : H == 1024 ? 11 : H == 2048 ? 12 :
                             H == 4096 ? 13 : H == 8192 ? 14 : 15;
  static_assert(H <= 16384 && (H < 256 || (1u << (PEAKS - 1)) == H), "the peaks cover a node's leaves");
#endif
  merkle::Accumulator<PEAKS> fold; merkle::transcript_init(fold);
#elif TC_PROPOSAL_FRAGMENTS
  // S5b B: K peaks hold 2^K - 1 leaves; eight below 256 as before.
  constexpr uint32_t PEAKS = H < 256 ? 8 : H == 256 ? 9 : H == 512 ? 10 : H == 1024 ? 11 : H == 2048 ? 12 : 13;
  static_assert(H <= 4096 && (H < 256 || (1u << (PEAKS - 1)) == H), "the peaks cover a node's leaves");
  merkle::Accumulator<PEAKS> fold; merkle::transcript_init(fold);
#else
  static_assert(H < 256, "eight peaks cover a node's leaves");
  merkle::Accumulator<8> fold; merkle::transcript_init(fold);
#endif
  const uint64_t executed = last < s.market.executed ? last : s.market.executed;
  if (parent_position > executed || executed - parent_position > H) return false;
  uint8_t tree[32];
#ifdef TC_BREAK_B_TREE_ORDER_FREE
  // Broken build (tests/format_b_runtime_mutations.py): the leaves folded without order.
  for (int i = 0; i < 32; ++i) tree[i] = 0;
  for (uint64_t p = parent_position + 1; p <= executed; ++p) {
    const Receipt* kept = receipt_at(s, p);
    if (!kept) return false;
    for (int i = 0; i < 32; ++i) tree[i] ^= kept->result.history[i];
  }
#else
  for (uint64_t p = parent_position + 1; p <= executed; ++p) {
    const Receipt* kept = receipt_at(s, p);
#ifdef TC_BREAK_S4B_IMPORT_LEAF_OMITTED
    if (kept && kept->result.kind == 7u) continue;  // Broken build (s4b mutations): an import row left out of the tree.
#endif
    if (!kept || !merkle::transcript_append(fold, kept->result.history)) return false;
  }
  merkle::transcript_tree(fold, tree);
#endif
#if TC_UNIFIED
  // The chain's market id (contract 14.1), where a single market's chain names its market.
  merkle::b::node_events_root(genesis.id, s.chain, parent_position + 1, executed - parent_position, tree, out);
#elif defined(TC_BREAK_B_NODE_FIRST_UNBOUND)
  merkle::b::node_events_root(genesis.id, s.market.market, 1, executed - parent_position, tree, out);
#elif defined(TC_BREAK_B_NODE_COUNT_UNBOUND)
  merkle::b::node_events_root(genesis.id, s.market.market, parent_position + 1, 0, tree, out);
#else
  merkle::b::node_events_root(genesis.id, s.market.market, parent_position + 1, executed - parent_position, tree, out);
#endif
  return true;
}
// The market's version tag for its kept trees (plan I13; commitment/market.cuh
// Kept): H(D || base node id || serial), set where a state is based on a node:
// a stored history entry (serial 0) and the leader's stream at the start of a
// view (the actor's serial, bumped every time). Never committed. The kept trees
// that followed the state still follow it under the new tag.
TC_CONST char VERSION_DOMAIN[32] = "amoeba/tensor/kept-version/b1";
#if TC_UNIFIED
// The unified engine's kept trees (commitment/unified.cuh) follow a run of events through one Touched (the U2 note:
// marked once, never cleared per event). The rule: while marks_open, the trees describe the state at marks_since
// (named (version, marks_since)) and `marks` holds everything every event since then wrote; every change of the engine
// goes through uni::apply_request, apply_import or place with unified_marks(s) as its Touched (null while closed: the
// trees then no longer follow and the next root rebuilds them whole). unified_marks_close marks them into the trees
// (only when they still describe the state at marks_since) and names them for the state as it stands;
// unified_marks_open starts the next run (after a root, with the trees named for this state).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN uni::Touched* unified_marks(State<R,S,H>& s) { return s.marks_open ? &s.marks : nullptr; }
// Whether the run's marks go into the trees at its close: the trees still describe the state at marks_since.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool unified_marks_due(const State<R,S,H>& s) {
  if (!s.marks_open || !s.kept.named || s.kept.executed != s.marks_since) return false;
  bool same = true;
  for (int i = 0; i < 32; ++i) same = same && s.kept.tag[i] == s.market.digest[i];
  return same;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void unified_marks_close(State<R,S,H>& s) {
  if (unified_marks_due(s)) { uni::kept_mark(s.kept, &s.market, s.marks); uni::kept_name(s.kept, &s.market, s.market.digest); }
  s.marks_open = 0;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void unified_marks_open(State<R,S,H>& s) {
  s.marks_open = 0;
  if (!uni::kept_follows(s.kept, &s.market, s.market.digest)) return;
  uni::touched_clear(&s.marks);
  s.marks_since = s.market.executed;
  s.marks_open = 1;
}
// The engine changed by something that told the trees nothing (an opening, a recovery): they are rebuilt whole.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void unified_marks_drop(State<R,S,H>& s) { s.marks_open = 0; uni::kept_reset(s.kept); }
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void set_version(State<R,S,H>& s, const uint8_t* node, uint64_t serial) {
  // The marks so far go into the trees under the old tag first; the trees that followed the state follow it under
  // the new tag, as set_version's rule is for a market's.
  unified_marks_close(s);
  const bool follows = uni::kept_follows(s.kept, &s.market, s.market.digest);
  Sha256 h; sha_init(&h); sha_update(&h, VERSION_DOMAIN, 32); sha_update(&h, node, 32);
  uint8_t* tag = s.market.digest;
  for (int i = 0; i < 8; ++i) tag[i] = uint8_t(serial >> (8 * i));
  sha_update(&h, tag, 8); sha_final(&h, tag);
  if (follows) uni::kept_name(s.kept, &s.market, s.market.digest);
  unified_marks_open(s);
}
#if TC_SETTLEMENT
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void settle_rebase(State<R,S,H>& s) {
  if (!merkle::equal32(s.settle.tag, s.market.digest)) { s.settle.base = s.market.executed; merkle::copy32(s.settle.tag, s.market.digest); }
}
#endif
#else
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void set_version(State<R,S,H>& s, const uint8_t* node, uint64_t serial) {
  const bool follows = merkle::kept_follows(s.kept, s.market);
  Sha256 h; sha_init(&h); sha_update(&h, VERSION_DOMAIN, 32); sha_update(&h, node, 32);
  uint8_t* tag = s.market.digest;
  for (int i = 0; i < 8; ++i) tag[i] = uint8_t(serial >> (8 * i));
  sha_update(&h, tag, 8); sha_final(&h, tag);
  if (follows) merkle::kept_name(s.kept, s.market);
}
#if TC_SETTLEMENT
// The closed and final roots bind the event root of the node a state belongs to
// (settle_phase_root): the leaves after settle.base. A state re-tagged by
// set_version (based on a node) keeps its base until its first event: then the
// node built on it starts here (apply_with, apply_section). The leader's carried
// stream sets both itself (actor.cuh base_stream). A node with no event after a
// re-tag is not covered (see the S4 step 2 record, Not done).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void settle_rebase(State<R,S,H>& s) {
  if (!merkle::equal32(s.settle.tag, s.market.digest)) { s.settle.base = s.market.executed; merkle::copy32(s.settle.tag, s.market.digest); }
}
#endif
#endif  // TC_UNIFIED
#else
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool record(State<R,S,H>& s, const Genesis<R>& genesis, Result& result) {
  if (!result.position || s.transcript.size + 1 != result.position) return false;
  auto& kept = s.receipts[(result.position-1) % H];
  merkle::EventLeaf leaf = {};
  for (unsigned i = 0; i < 32; ++i) leaf.request[i] = kept.request[i];
  leaf.position = result.position; leaf.kind = result.kind; leaf.control = result.control; leaf.trade = result.trade;
  uint8_t hash[32]; merkle::event_leaf(leaf, hash);
  if (!merkle::transcript_append(s.transcript, hash)) return false;
  merkle::transcript_root(s.transcript, genesis.id, s.market.market, s.history);
  for (unsigned i = 0; i < 32; ++i) result.history[i] = s.history[i];
  kept.result = result;
  return true;
}
#endif
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void restore_transcript(State<R,S,H>& s, const State<R,S,H>& parent) {
  s.transcript = parent.transcript;
  for (unsigned i = 0; i < 32; ++i) s.history[i] = parent.history[i];
}
// `table`: the prepared table of a session's key, where the caller has one (a
// session of the state). Without one (a key named by a grant not admitted yet)
// the key is checked as before.
struct ScalarVerification {
  TC_FN bool verify(bool root,const uint8_t* key,const uint8_t* bytes,uint32_t length,
                    const Parsed& p,Scratch& scratch,const SessionTable* table=nullptr) {
    (void)length;
    if (root) return p.signature[1]==0 && crypto::falcon::verify(key,crypto::falcon::PUBLIC_BYTES,
      bytes,p.signed_len,p.signature,p.signature_len,scratch.falcon);
    // A session key was checked to be a valid key when its grant was admitted,
    // and its table built from it then.
    if (table) return crypto::ed25519::fast::verify_prepared<SESSION_TABLE>(key,32,*table,bytes,p.signed_len,
      p.signature,p.signature_len,scratch.ed);
    return crypto::ed25519::verify_valid_key(key,32,bytes,p.signed_len,p.signature,p.signature_len,scratch.ed);
  }
  // A Falcon session's signature (apply_with): checked here (parallel::FactVerification takes a checked fact's answer).
  TC_FN bool falcon_session(const uint8_t* key,const uint8_t* bytes,uint32_t length,const Parsed& p,
                            FalconScratch& scratch) {
    (void)length;
    return falcon_session_valid(key,bytes,p,scratch);
  }
};
// A session-signed request's signature under session `v` (in slot `slot` of the state it is read from), by the scheme
// its record names (apply_with's decision, without its facts or tables): for the checks outside ordered admission that
// only keep a request out of a pool or save work (actor.cuh pool_request). A Falcon session whose key this validator
// cannot name: false.
TC_FN bool session_signature_valid(const Session& v, uint32_t slot, const uint8_t* bytes, const Parsed& p,
                                   Scratch& scratch) {
  if (session_falcon(v)) {
    FalconKeyRead key;
    if (!falcon_key_read(v, slot, key)) return false;
    const bool valid = falcon_session_valid(key.key, bytes, p, scratch.falcon);
    return falcon_key_kept(key) && valid;
  }
  return session_ed25519(v) && p.signature_len == 64 &&
         crypto::ed25519::verify_valid_key(v.key, 32, bytes, p.signed_len, p.signature, p.signature_len, scratch.ed);
}
#if TC_MAKER_SLOTS
// apply_slot_trade with the kept trees following it, as merkle::apply_event_kept.
#if TC_FORMAT_B
// Format B: the request hash goes into the trade's leaf; trees named by (tag, executed).
static __device__ __noinline__ void slots_apply_kept(slots::SlotMarket& s, merkle::Kept* k, slots::BankKept* b,
                                                    const TxVector* tx, Outcome* out, const uint8_t* request) {
  bool market = k && merkle::kept_follows(*k, s.market), bank = b && slots::bank_kept_follows(*b, s.market);
  if (!market && !bank) { slots::apply_slot_trade(s, tx, out, nullptr, nullptr, request); return; }
  Touched touched = {};
  uint64_t written[slots::SLOT_BANK / 64] = {};
  slots::apply_slot_trade(s, tx, out, &touched, written, request);
  if (market) { merkle::kept_mark(*k, touched); merkle::kept_name(*k, s.market); }
  if (bank) {
    for (uint32_t slot = 0; slot < slots::SLOT_BANK; ++slot)
      if ((written[slot / 64] >> (slot % 64)) & 1) slots::bank_kept_mark(*b, slot);
    slots::bank_kept_name(*b, s.market);
  }
}
#else
static __device__ __noinline__ void slots_apply_kept(slots::SlotMarket& s, merkle::Kept* k, slots::BankKept* b,
                                                    const TxVector* tx, Outcome* out) {
  bool market = k && merkle::kept_follows(*k, s.market), bank = b && slots::bank_kept_follows(*b, s.market);
  if (!market && !bank) { slots::apply_slot_trade(s, tx, out); return; }
  Touched touched = {};
  uint64_t written[slots::SLOT_BANK / 64] = {};
  slots::apply_slot_trade(s, tx, out, &touched, written);
  if (market) { merkle::kept_mark(*k, touched); merkle::copy32(k->digest, s.market.digest); }
  if (bank) {
    for (uint32_t slot = 0; slot < slots::SLOT_BANK; ++slot)
      if ((written[slot / 64] >> (slot % 64)) & 1) slots::bank_kept_mark(*b, slot);
    merkle::copy32(b->digest, s.market.digest);
  }
}
#endif
#endif
// `kept`: the trees of the state being changed, told what the event wrote.
// With none the event runs the same and the state's trees stop describing it.
struct ScalarExecution {
#if TC_UNIFIED
  // The unified engine (contract 14.8): a TRADE or CASH request is uni::apply_request's, its writes marked into the
  // state's run of marks (unified_marks; null: the trees no longer follow, rebuilt at the next root).
  uni::Touched* marks = nullptr;
  TC_FN void apply(uni::Engine* engine,const TxVector* tx,Outcome* outcome,const uint8_t* request) {
    uni::apply_request(engine,tx,outcome,request,marks);
  }
#else
  merkle::Kept* kept = nullptr;
#endif
#if TC_UNIFIED
#elif TC_MAKER_SLOTS
  // apply_event with the slot changes (slots::apply_slot_trade): last_fill, a filled
  // slot quote leaves its record, the capacity rule, a cancel of a slot quote
  // refused. `market` is the first member of its state's SlotMarket view. The
  // kept trees (market and bank) are told what the event wrote.
  slots::BankKept* bank_kept = nullptr;
#if TC_FORMAT_B
  TC_FN void apply(MarketState* market,const TxVector* tx,Outcome* outcome,const uint8_t* request) {
    slots_apply_kept(*reinterpret_cast<slots::SlotMarket*>(market), kept, bank_kept, tx, outcome, request);
  }
#else
  TC_FN void apply(MarketState* market,const TxVector* tx,Outcome* outcome) {
    slots_apply_kept(*reinterpret_cast<slots::SlotMarket*>(market), kept, bank_kept, tx, outcome);
  }
#endif
#else
#if TC_FORMAT_B
  TC_FN void apply(MarketState* market,const TxVector* tx,Outcome* outcome,const uint8_t* request) {
    merkle::apply_event_kept(market,kept,tx,outcome,request);
  }
#else
  TC_FN void apply(MarketState* market,const TxVector* tx,Outcome* outcome) { merkle::apply_event_kept(market,kept,tx,outcome); }
#endif
#endif
};
