// Worm VM v2 on a unified chain (TC_UNIFIED_WORM_VM with TC_WORM_VM; docs/worm.md
// 6.8, stage 2b). Included by worm_vm_auth.cuh, inside namespace tc::auth, in place of the futures market's ordered
// effects (worm_vm_market.cuh and the rest of that file): the bank is the engine's (State::market.worm, a coreb::Bank
// bound to one spot section by its opening, tc/unified_worm.cuh worm_open), and every v2 effect is the engine's entry
// point for it (uni::worm_upload, worm_register, worm_control, worm_tick), with this state's run of marks so the kept
// trees follow. The blob arena, the tick's scratch and record, and the lock above are the futures sink's, shared.
//
// What this file keeps of the futures path's rules (worm_vm_auth.cuh), and what differs:
// - The kinds: 19 WORM_UPLOAD_PART (unsigned), 20 WORM_REGISTER and 21 WORM_CONTROL (root-signed; a PAUSE also with the
//   owner's hot session), 22 WORM_TICK (the leader's row, unsigned, account 0, its body's first 8 bytes the
//   leader-stamped time). Kind 23 is not WORM_FUND here: a unified chain's kind 23 is BRIDGE_IN of AMBA into the row
//   (bridge_chain.cuh), and the stake is the row's (requests 15 STAKE, 16 UNSTAKE).
// - Every v2 request names the bank's section as its header's market; any other market is WRONG_MARKET (no position,
//   no nonce used), as a futures market's check of p.market is. A bank never opened: WRONG_MARKET too.
// - A bound sub-account's own requests never act (apply_with: the same rule, on the engine's bank).
// - Refused by the engine (no position, nothing changed, no nonce used): the outcome's class and code into
//   result.control (class << 8 | code); class 1 MALFORMED, class 2 WORM_REFUSED, class 3 (this validator's blob arena or
//   work ran out) CORRUPT_STATE, the engine's BAD_MARKET (its bank's section not live) WRONG_MARKET.
// - Applied: the engine took the bank section's next position (the outcome's position, contract 14.1) and the chain's
//   (State::market.executed: the result's, its receipt's slot), and formed the leaf: the unified event leaf over
//   sha256(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || the manifest head after it), no fills (the
//   futures v2 leaf's binding, in the unified outcome's head). Its receipt: unsigned rows root 2 (no retry of a root or
//   session request matches one), REGISTER and CONTROL their own root flag and nonce (apply_with's tail). The manifest
//   head is recorded for the row proofs (worm_vm_proof.cuh), by the chain position.
// - A TICK at chain position P (section position P_s, its tick id) that placed n orders takes chain positions
//   P .. P + n and section positions P_s .. P_s + n; placement j's receipt and leaf at chain P + j are coreb
//   placement_leaf(P_s, j) (auth/record.cuh worm_uni_placed). Its input: tick id P_s, the parent hash the state's last
//   leaf (s.history, as the futures tick's), the leader-stamped time, the opening's units, margin 10,000.
// - The VM phase runs on one thread here (the engine's worm_tick: tick_prepare, tick_invoke for each admitted worm,
//   tick_settle, tick_commit). The walk's grid tick (worm_vm_grid_tick on the futures path: the VMs a warp each, the
//   manifest head in chunks) is not ported to the engine yet: worm_vm_grid_tick and worm_vm_grid_head below do nothing,
//   so rank 0 applies a TICK row through apply_with as any scalar path does (the same bytes, slower: stage 4 measures).
// Broken builds (traffic/unified_worm_auth.py --mutants): TC_BREAK_UWA_MARKS (a TICK's writes not marked for the kept
// trees: the kept state root differs from the root hashed whole), TC_BREAK_UWA_RECEIPT_ROOT (an unsigned row's receipt
// with a root's flag); TC_BREAK_UWA_PLACE_CHAIN in auth/record.cuh (placements bound to the chain's tick position).
#pragma once

TC_FN void worm_vm_request_id(const uint8_t* bytes, uint32_t signed_len, uint8_t id[32]) {
  Sha256 h; sha_init(&h);
  const uint8_t domain[32] = "amoeba/tensor/request/v1";
  sha_update(&h, domain, 32); sha_update(&h, bytes, signed_len); sha_final(&h, id);
}

// The request names the bank's section (an opened bank).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool worm_uni_market(const State<R,S,H>& s, const Parsed& p) {
  return s.market.worm_open && p.market == s.market.worm.market;
}
// An engine refusal as an admission (nothing changed, no position).
TC_FN Admission worm_uni_refused(const Outcome& o, Result& result) {
  if (o.reason == ::tc::BAD_MARKET) return WRONG_MARKET;
  result.control = uint32_t(o.pad[0]) << 8 | o.pad[1];
  if (o.pad[0] == tc_worm::coreb::CLASS_PROVISION) return CORRUPT_STATE;
  return o.pad[0] == tc_worm::coreb::CLASS_MALFORMED ? MALFORMED : WORM_REFUSED;
}
// An applied unsigned v2 row (a part, a TICK) at chain position `position`: its receipt (root 2), the head for the row
// proofs, and record (the engine formed the leaf; a TICK's placements follow it there).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission worm_uni_positioned(State<R,S,H>& s, const Genesis<R>& genesis, const Parsed& p,
                                                             const uint8_t id[32], uint64_t position, Result& result,
                                                             const uint8_t head[32]) {
  result.kind = p.kind;
  result.position = position;
  auto& saved = s.receipts[(position - 1) % H];
#ifdef TC_BREAK_UWA_RECEIPT_ROOT
  saved = {}; saved.account = p.account; saved.root = 1u; saved.session = 0; saved.nonce = p.nonce;  // Broken build
#else
  saved = {}; saved.account = p.account; saved.root = 2u; saved.session = 0; saved.nonce = p.nonce;
#endif
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  worm_vm_head_record(position, head);
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}

// WORM_UPLOAD_PART (unsigned, no nonce): uni::worm_upload on the datagram as sent.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_part(State<R,S,H>& s, const Genesis<R>& genesis,
                                                            const uint8_t* bytes, const Parsed& p, Result& result) {
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
  if (!worm_uni_market(s, p)) return WRONG_MARKET;
  uint8_t id[32], head[32];
  worm_vm_request_id(bytes, p.signed_len, id);
  Outcome o{};
  uni::worm_upload(&s.market, bytes, p.signed_len + 2, id, &o, unified_marks(s), head);
  if (o.status != STATUS_ACCEPTED) return worm_uni_refused(o, result);
  result.trade = o;
  return worm_uni_positioned(s, genesis, p, id, s.market.executed, result, head);
}

// WORM_REGISTER and WORM_CONTROL, after apply_with's signature, retry, nonce and R-commitment rules: the engine's, under
// the arena's lock. Applied: the engine moved the counts and formed the leaf over `id` (apply_with's: a paired root's
// last piece's); apply_with's tail keeps the receipt, uses the nonce and records.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_signed(State<R,S,H>& s, const Parsed& p, const uint8_t id[32],
                                                              Result& result) {
  if (!worm_uni_market(s, p)) return WRONG_MARKET;
  worm_vm_lock();
  tc_worm::coreb::Blobs blobs = worm_vm_blobs();
  Outcome o{};
  uint8_t head[32];
  if (p.kind == WORM_REGISTER) uni::worm_register(&s.market, blobs, p.account, p.body, id, &o, unified_marks(s), head);
  else uni::worm_control(&s.market, blobs, p.account, p.body, id, &o, unified_marks(s), head);
  if (o.status == STATUS_ACCEPTED) worm_vm_blobs_keep(blobs);
  worm_vm_unlock();
  if (o.status != STATUS_ACCEPTED) return worm_uni_refused(o, result);
  result.trade = o;
  worm_vm_head_record(s.market.executed, head);
  return APPLIED;
}

// WORM_TICK, the leader's row: one logical tick of the bank's section at chain position P = executed + 1 (its worst
// case, 1 + coreb placement_bound of the opening's units, must fit the chain's count: else POSITION_EXHAUSTED).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_tick(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                            const Parsed& p, Result& result) {
  const uint64_t most = tc_worm::coreb::placement_bound(s.market.worm_units, tc_worm::coreb::WORMS);
  const uint64_t before = s.market.executed;
  if (before == UINT64_MAX || before + 1 + most < before) return POSITION_EXHAUSTED;
  if (!worm_uni_market(s, p)) return WRONG_MARKET;
  uint8_t id[32], head[32];
  worm_vm_request_id(bytes, p.signed_len, id);
  Outcome o{};
  worm_vm_lock();
  tc_worm::coreb::Blobs blobs = worm_vm_blobs();
#ifdef TC_BREAK_UWA_MARKS
  uni::worm_tick(&s.market, blobs, worm_vm_work, worm_vm_tick_record, s.history, read64(p.body), id, &o,
                 nullptr, head);   // Broken build: the tick's writes kept out of the run of marks.
#else
  uni::worm_tick(&s.market, blobs, worm_vm_work, worm_vm_tick_record, s.history, read64(p.body), id, &o,
                 unified_marks(s), head);
#endif
  worm_vm_unlock();
  if (o.status != STATUS_ACCEPTED) return worm_uni_refused(o, result);
  // The engine took the TICK's position and its placements': P .. P + n on the chain.
  if (s.market.executed != before + 1 + o.rested) return CORRUPT_STATE;
  result.trade = o;
  return worm_uni_positioned(s, genesis, p, id, before + 1, result, head);
}

// The walk's grid tick (core_b_exec/walk.cuh): not ported to the engine (above), so every rank returns at once and rank
// 0's apply_with runs the tick on one thread; and no head is left for the grid to hash.
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN void worm_vm_grid_tick(State<R,S,H>&, const Genesis<R>&, const uint8_t*, uint32_t, Group&) {}
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN Admission worm_vm_grid_head(State<R,S,H>&, const Genesis<R>&, Result&, Group&) { return APPLIED; }
// The grid's placement leaves (auth/record.cuh declares it for the futures path): none on a unified chain.
TC_FN bool worm_vm_place_leaf(uint64_t, uint32_t, uint8_t*, uint8_t*) { return false; }

// ---- The carry (stage 2b): the bank across a term end, as a futures market's (coreb carry.cuh) ----------------------
// The words a unified bank carries (coreb CarryWords): the opening's units, mark_n 0 (the mark is its section's function
// of the committed sample, no oracle position), margin 10,000 (spot takes full margin only).
TC_FN tc_worm::coreb::CarryWords worm_uni_words(const uni::Engine& e) {
#ifdef TC_BREAK_UW_CARRY_WORDS
  return tc_worm::coreb::CarryWords{e.worm_units, 1, 10000};   // Broken build: an oracle position carried.
#else
  return tc_worm::coreb::CarryWords{e.worm_units, 0, 10000};
#endif
}
// What the opening digest binds of the bank (core_b_live_sink/term_end.cuh opening_digest, last; the futures form):
// pad32("amoeba/tensor/worm-vm-open/v2") || the carried manifest head with `chain` in its chain field || the words.
// A bank never opened binds nothing.
TC_FN void worm_uni_opening(Sha256& h, const uni::Engine& e, const uint8_t chain[32]) {
  if (!e.worm_open) return;
  uint8_t domain[32] = {}, head[32], word[8];
  const char text[] = "amoeba/tensor/worm-vm-open/v2";
  for (uint32_t i = 0; i + 1 < sizeof text; ++i) domain[i] = uint8_t(text[i]);
  tc_worm::coreb::carried_head(e.worm, chain, head);
  sha_update(&h, domain, 32); sha_update(&h, head, 32);
  const tc_worm::coreb::CarryWords w = worm_uni_words(e);
  for (int i = 0; i < 8; ++i) word[i] = uint8_t(w.units >> (8 * i));
  sha_update(&h, word, 8);
  for (int i = 0; i < 8; ++i) word[i] = uint8_t(w.mark_n >> (8 * i));
  sha_update(&h, word, 8);
  for (int i = 0; i < 4; ++i) word[i] = uint8_t(w.margin_bps >> (8 * i));
  sha_update(&h, word, 4);
}
// A carried section into the engine's bank at a term's opening (core_b_live_sink/authority.cuh open_carried, after the
// engine's own opening: rows, directory, sections): carry.cuh install_section for the spot section the section names
// (word 3: its market; a live spot section, else 5) with the positions in its index at most that section's count, the
// words a unified bank carries (else 13), the installed mark its section's function of the committed sample (else 21),
// and the rows holding the stake (the engine's invariants: every free AMBA at least 0, else 8). 0: the bank is open
// with the carried units; else carry.cuh's reason (or the ones above), and the opening refuses (100 + it).
TC_FN uint32_t worm_uni_install(uni::Engine& e, tc_worm::coreb::Blobs& blobs, const uint8_t* section, uint64_t bytes,
                                const uint8_t chain[32], tc_worm::coreb::CarryScratch& scratch) {
  const uint32_t market = bytes >= 32 ? tc_worm::coreb::rd32(section + 24) : 0;
  const uint32_t slot = market ? uni::slot_of(&e, market) : NIL;
  if (slot == NIL || e.sections[slot].kind != uni::KIND_SPOT) return tc_worm::coreb::X_MARKET;
  tc_worm::coreb::CarryWords w{};
  uint8_t head[32];
  const uint32_t why = tc_worm::coreb::install_section(e.worm, blobs, section, bytes, market, e.sections[slot].executed,
                                                       chain, w, head, scratch);
  if (why) return why;
  if (w.mark_n || w.margin_bps != 10000) return 13;
  uint16_t tick = 0;
  const bool present = uni::worm_mark_of(&e.sections[slot], tick);
#ifndef TC_BREAK_UW_CARRY_MARK
  if (e.worm.mark_present != (present ? 1 : 0) || (present && e.worm.mark != tick)) return 21;
#endif
  e.worm_units = w.units; e.worm_open = 1; e.worm_pad = 0;
#ifndef TC_BREAK_UW_CARRY_STAKE
  if (!uni::invariants(&e)) { e.worm_open = 0; return 8; }   // (Broken build: a stake no row holds carried.)
#endif
  return 0;
}

// Latency evidence (the futures path's WormVmTiming, read by the sink's tc_live_sink_worm_vm_timing): not stamped on a
// unified chain yet; the ring stays empty.
struct WormVmTiming {
  uint64_t seq, tick, flags;
  uint64_t prepare, prepared, vm, vm_end, finish, leaves, settled, leafed;
  uint32_t admitted, tripped, units, intents, fills, placements, positions, active;
};
static_assert(sizeof(WormVmTiming) == 120, "tc_live_sink_worm_vm_timing's 15 words an entry");
constexpr uint32_t WORM_VM_TIMING = 512, WORM_VM_UNTIMED = 0xffffffffu;
__device__ WormVmTiming worm_vm_timing[WORM_VM_TIMING];
__device__ unsigned long long worm_vm_timing_n;
