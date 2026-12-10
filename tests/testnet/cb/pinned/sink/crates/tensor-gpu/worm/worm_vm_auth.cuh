// Worm VM v2 in core B (TC_WORM_VM; docs/worm.md, section 6; Slices 1 and 2): the ordered
// effects of WORM_UPLOAD_PART, WORM_REGISTER, WORM_CONTROL (kinds 19-21) and the leader's WORM_TICK row (22; since
// 9 December a tick's orders rest inside its own event, no slot rows) on this state's v2 bank (State::worm_vm,
// coreb::Bank) and its market. Included in protocol/auth.cuh before apply_with, which hands every v2 request here
// after its signature, retry and nonce rules (REGISTER, CONTROL) or before them (the unsigned kinds). The bank's rules are crates/tensor-gpu/worm_vm/coreb (a copy of
// crates/tensor-gpu/kernels/worm_vm/coreb, the CUDA port of the Rust reference tensor-worm-vm::coreb, checked against
// it byte for byte by tensor/scripts/worm_vm_coreb_check.sh).
#pragma once
#include "worm_vm_proof.cuh"   // the heads v2 leaves bound, kept for the leader's row proofs (not consensus state)

namespace tc::auth {

// Code and weights bytes, shared by every bank of this market's module: append-only, so a byte a bank references never
// moves, and a discarded bank leaves only unreferenced bytes. Not consensus state (the manifest and the subroot bind
// the bytes through the headers' hashes). What a term may write is consensus (coreb TERM_BLOB_BYTES, OWNER_BLOB_BYTES:
// a write past either is refused), and an object already here is used where it is (coreb blob_find over this module's
// index), so a write that several walks apply takes its bytes once and the arena holds at most the term's writes:
// sized above TERM_BLOB_BYTES with room for a REGISTER's assembly and verifier scratch. A full arena still stops the
// validator (CORRUPT_STATE) rather than refuse, since how full it is depends on this validator's discarded speculation.
#ifndef TC_WORM_VM_BLOB_BYTES
#define TC_WORM_VM_BLOB_BYTES (32u << 20)
#endif
static_assert(uint64_t(TC_WORM_VM_BLOB_BYTES) >= tc_worm::coreb::TERM_BLOB_BYTES + (1ull << 20),
              "the blob arena holds a term's writes and a REGISTER's assembly and scratch");
// The index: TERM_BLOB_BYTES / BLOB_MIN_CHARGE objects at most a term, kept below half the table.
#ifndef TC_WORM_VM_BLOB_KEYS
#define TC_WORM_VM_BLOB_KEYS 16384u
#endif
static_assert(uint64_t(TC_WORM_VM_BLOB_KEYS) >= 2 * (tc_worm::coreb::TERM_BLOB_BYTES / tc_worm::coreb::BLOB_MIN_CHARGE),
              "the blob index holds every object a term may write");
__device__ uint8_t worm_vm_blob_bytes[TC_WORM_VM_BLOB_BYTES];
__device__ uint64_t worm_vm_blob_used;
__device__ tc_worm::coreb::BlobKey worm_vm_blob_keys[TC_WORM_VM_BLOB_KEYS];
__device__ uint32_t worm_vm_blob_keys_n;
TC_FN tc_worm::coreb::Blobs worm_vm_blobs() {
  return tc_worm::coreb::Blobs{worm_vm_blob_bytes, worm_vm_blob_used, uint64_t(TC_WORM_VM_BLOB_BYTES),
                               tc_worm::coreb::BlobIndex{worm_vm_blob_keys, TC_WORM_VM_BLOB_KEYS, &worm_vm_blob_keys_n}};
}
TC_FN void worm_vm_blobs_keep(const tc_worm::coreb::Blobs& b) { worm_vm_blob_used = b.used; }
// The blob tables a carried bank's export and install work in (coreb carry.cuh; Slice 3): in global memory, not on a
// thread's stack. Used by one thread at a time, outside the chain's path: the opening (open_carried, before any range)
// and the term end's export (tc_live_sink_worm_vm_export, the chain stopped).
__device__ tc_worm::coreb::CarryScratch worm_vm_carry_scratch;

// The tick's scratch (frozen snapshot, views, invocations, results, working book, auction overlays): one per module,
// taken under a lock so two walks of this market (a speculative one, a preview) never share it at once. The lock
// orders nothing: each tick is a function of its own bank and market.
__device__ tc_worm::coreb::Work worm_vm_work;
__device__ uint32_t worm_vm_work_lock;
// The last tick's record (admitted, outcomes, fills, placements: coreb::TickRecord), for diagnostics; the event's leaf
// binds the manifest head after the whole tick, which commits to everything the record says about the bank.
__device__ tc_worm::coreb::TickRecord worm_vm_tick_record;
// The VM's persistent private copies and scratch for the scalar path (one invocation at a time).
TC_FN void worm_vm_lock() { while (atomicCAS(&worm_vm_work_lock, 0u, 1u)) {} __threadfence(); }
TC_FN void worm_vm_unlock() { __threadfence(); atomicExch(&worm_vm_work_lock, 0u); }

// The market as coreb sees it (coreb/API.md, "Market view"): every write keeps the account's resting sums (co_agg_add)
// and marks the kept trees, as apply_worm's book writes do.
struct WormVmMarket {
  MarketState& m;
  merkle::Kept& kept;
  TC_FN uint64_t executed() const { return m.executed; }
  TC_FN void set_executed(uint64_t e) { m.executed = e; }
  TC_FN tc_worm::coreb::Funded row(uint32_t a) const {
    if (a >= ACCOUNTS) return {0, 0};
#if TC_COLLATERAL
    return {m.accounts[a].net_lots, m.accounts[a].collateral};
#else
    return {m.accounts[a].net_lots, m.accounts[a].cash_ticks};
#endif
  }
  TC_FN void set_row(uint32_t a, tc_worm::coreb::Funded r) {
    if (a >= ACCOUNTS) return;
    m.accounts[a].net_lots = r.net_lots;
#if TC_COLLATERAL
    m.accounts[a].collateral = r.collateral;
#else
    m.accounts[a].cash_ticks = r.collateral;
#endif
    merkle::touch_account(kept.trees, a);
  }
  TC_FN uint32_t live() const { return m.live; }
  TC_FN uint32_t capacity() const { return ORDERS; }
  template<class F> TC_FN void each(F f) const {
    for (uint32_t u = 0; u < units(); ++u) each_unit(u, f);
  }
  // The book in independent parts for the tick's lanes (coreb tick_prepare_lanes): one price level each, both sides.
  TC_FN uint32_t units() const { return 2u * TICKS; }
  template<class F> TC_FN void each_unit(uint32_t u, F f) const {
    const uint32_t side = u / TICKS, tick = u % TICKS;
    if (side > 1) return;
    for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next) {
      const Order& o = m.orders[at];
      tc_worm::coreb::CbOrder c{};
      c.position = o.position; c.account = o.account; c.side = uint8_t(side); c.tick = uint16_t(tick);
      c.remaining = o.remaining;
      f(c);
    }
  }
  TC_FN uint32_t slot_of(uint64_t position, uint8_t side, uint16_t tick) const {
    if (side > 1 || tick >= TICKS) return NIL;
    for (uint32_t at = m.levels[side][tick].head; at != NIL; at = m.orders[at].next)
      if (m.orders[at].position == position) return at;
    return NIL;
  }
  TC_FN bool find(uint64_t position, uint8_t side, uint16_t tick, tc_worm::coreb::CbOrder& out) const {
    const uint32_t at = slot_of(position, side, tick);
    if (at == NIL) return false;
    out.position = position; out.account = m.orders[at].account; out.side = side; out.tick = tick;
    out.remaining = m.orders[at].remaining;
    return true;
  }
  TC_FN void remove(const tc_worm::coreb::CbOrder& c) {
    const uint32_t at = slot_of(c.position, c.side, c.tick);
    if (at == NIL) return;
#if TC_COLLATERAL
    co_agg_add(m.agg[m.orders[at].account], c.side, -int64_t(m.orders[at].remaining), c.tick);
#endif
    unlink_order(&m, c.side, c.tick, at);
    merkle::touch_level(kept.trees, c.side, c.tick);
  }
  TC_FN void set_remaining(const tc_worm::coreb::CbOrder& c, uint32_t remaining) {
    const uint32_t at = slot_of(c.position, c.side, c.tick);
    if (at == NIL) return;
    if (!remaining) { remove(c); return; }
#if TC_COLLATERAL
    co_agg_add(m.agg[m.orders[at].account], c.side, int64_t(remaining) - int64_t(m.orders[at].remaining), c.tick);
#endif
    m.orders[at].remaining = remaining;
    merkle::touch_level(kept.trees, c.side, c.tick);
  }
  // Rest at the tail of its level, as tc::do_limit rests a remainder.
  TC_FN bool append(const tc_worm::coreb::CbOrder& c) {
    if (m.free_head == NIL || m.live >= ORDERS || c.side > 1 || c.tick >= TICKS || c.account >= ACCOUNTS) return false;
    const uint32_t at = m.free_head;
    Order* order = &m.orders[at];
    m.free_head = order->next;
    Level* lv = &m.levels[c.side][c.tick];
    order->position = c.position; order->account = c.account; order->remaining = c.remaining;
    order->next = NIL; order->prev = lv->tail;
    if (lv->tail != NIL) m.orders[lv->tail].next = at; else lv->head = at;
    lv->tail = at;
    m.live++;
    if (c.side == BID) { if (m.best_bid == NIL || c.tick > m.best_bid) m.best_bid = c.tick; }
    else if (m.best_ask == NIL || c.tick < m.best_ask) m.best_ask = c.tick;
#if TC_COLLATERAL
    co_agg_add(m.agg[c.account], c.side, int64_t(c.remaining), c.tick);
#endif
    merkle::touch_level(kept.trees, c.side, c.tick);
    return true;
  }
};

// The v2 event's leaf binds its request id and the bank's manifest head after it (plan, "State needed to resume"):
// the leaf's request is sha256(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || manifest head), its head the
// control row (position, CONTROL_STATUS, filled = kind, rested = the v2 outcome code). The receipt keeps the request's
// own id (an exact retry is answered from it).
// worm_vm_leaf_at: with the head already formed (a tick on the walk's grid: worm_vm_grid_head).
TC_FN bool worm_vm_leaf_at(const uint8_t head[32], const uint8_t id[32], Result& result, uint32_t code) {
  uint8_t bound[32];
  {
    Sha256 h; sha_init(&h);
    const uint8_t domain[32] = "amoeba/tensor/worm-vm-leaf/v2";
    sha_update(&h, domain, 32); sha_update(&h, id, 32); sha_update(&h, head, 32); sha_final(&h, bound);
  }
  worm_vm_head_record(result.position, head);   // worm_vm_proof.cuh: the proof builder's copy (TC/api-proof/v3)
  auto& out = result.trade;
  out = {}; out.position = result.position; out.status = CONTROL_STATUS;
  out.filled = result.kind; out.rested = code;
  return merkle::b::event_leaf(bound, nullptr, 0, &out, merkle::b::RUNTIME_LEAF, out.digest);
}
TC_FN bool worm_vm_leaf(const tc_worm::coreb::Bank& bank, const uint8_t id[32], Result& result, uint32_t code) {
  uint8_t head[32];
  tc_worm::coreb::manifest_head(bank, head);
  return worm_vm_leaf_at(head, id, result, code);
}

// Latency evidence only (WormVmTiming, below): a tick's own leaf formed.
TC_FN void worm_vm_time_leafed(uint32_t at);
// Positioned v2 event at `position` (the market has taken it: a part's executed, a tick's P before its placements):
// keep the receipt (root 2: no retry of a root or session request matches an unsigned part or a leader row;
// REGISTER/CONTROL keep their own root flag), form the leaf, record (for a TICK, record also gives its placements at
// P + 1 .. P + code their receipts and leaves: auth/record.cuh worm_vm_placed). `timed`: a tick's timing entry.
// The request's fields worm_vm_positioned keeps (its receipt), copied out of a Parsed so a tick on the walk's grid can
// finish after the grid hashed its head (WormVmHead).
struct WormVmRequest {
  uint32_t kind, account;
  uint64_t session, nonce;
};
// `head`: the manifest head after the event when the grid formed it (worm_vm_grid_head); null: hashed here.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission worm_vm_positioned_at(State<R,S,H>& s, const Genesis<R>& genesis,
                                                               const WormVmRequest& q, const uint8_t id[32],
                                                               uint32_t receipt_root, Result& result, uint32_t code,
                                                               uint64_t position, uint32_t timed, const uint8_t* head) {
  // The outcome code is the leaf's (rested), never result.control: an applied row's control 4 reads as a paired
  // root's AWAITING_BACKUP piece (record, a reply). result.control stays 0 (apply_with zeroed it); refusals keep theirs.
  result.kind = q.kind;
  result.position = position;
  auto& saved = s.receipts[(result.position - 1) % H];
  saved = {}; saved.account = q.account; saved.root = receipt_root;
  saved.session = receipt_root == 0 ? q.session : 0; saved.nonce = q.nonce;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!(head ? worm_vm_leaf_at(head, id, result, code) : worm_vm_leaf(s.worm_vm, id, result, code)))
    return CORRUPT_STATE;
  worm_vm_time_leafed(timed);
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission worm_vm_positioned(State<R,S,H>& s, const Genesis<R>& genesis, const Parsed& p,
                                                            const uint8_t id[32], uint32_t receipt_root, Result& result,
                                                            uint32_t code, uint64_t position,
                                                            uint32_t timed = 0xffffffffu) {
  const WormVmRequest q{uint32_t(p.kind), p.account, p.session, p.nonce};
  return worm_vm_positioned_at(s, genesis, q, id, receipt_root, result, code, position, timed, nullptr);
}

TC_FN void worm_vm_request_id(const uint8_t* bytes, uint32_t signed_len, uint8_t id[32]) {
  Sha256 h; sha_init(&h);
  const uint8_t domain[32] = "amoeba/tensor/request/v1";
  sha_update(&h, domain, 32); sha_update(&h, bytes, signed_len); sha_final(&h, id);
}

// WORM_UPLOAD_PART (unsigned, no nonce): staged by its request id. A part takes a position (its sender's receipt) when
// it is new or already staged; a refused one (malformed past parse, full staging) takes none: WORM_REFUSED, its code in
// result.control.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_part(State<R,S,H>& s, const Genesis<R>& genesis,
                                                            const uint8_t* bytes, const Parsed& p, Result& result) {
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
  const tc_worm::coreb::Outcome o = tc_worm::coreb::upload(s.worm_vm, bytes, p.signed_len + 2);
  if (o.cls != 0) { result.control = uint32_t(o.cls) << 8 | o.code; return o.cls == 1 ? MALFORMED : WORM_REFUSED; }
  uint8_t id[32];
  worm_vm_request_id(bytes, p.signed_len, id);
  ++s.market.executed;
  return worm_vm_positioned(s, genesis, p, id, 2u, result, o.code, s.market.executed);   // 0 staged, 1 already staged
}

// WORM_REGISTER and WORM_CONTROL, after apply_with's signature, retry, nonce and R-commitment rules (and, for a paired
// root, at its last SLH piece): every v2 rule is checked before the first change; refused: WORM_REFUSED (no position,
// the nonce unused), else the effects, the position and the event at once. The caller consumes the nonce and keeps the
// receipt as for any root or session request.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_signed(State<R,S,H>& s, const Parsed& p, Result& result) {
  // The blob arena is shared by every walk of this module (a speculative one, a preview): its appends are taken under
  // the module's lock, so two never write the same free bytes.
  worm_vm_lock();
  tc_worm::coreb::Blobs blobs = worm_vm_blobs();
  WormVmMarket view{s.market, s.kept};
  const bool follows = merkle::kept_follows(s.kept, s.market);
  tc_worm::coreb::Outcome o{};
  uint32_t code = 0;
  if (p.kind == WORM_REGISTER) {
    const uint32_t sub = read32(p.body + 32);
    uint64_t worm_id = 0; uint32_t parts = 0;
    // The sub-account must hold no resting order (the worm's ownership index starts empty).
    uint32_t live = 0;
    if (sub < ACCOUNTS) view.each([&](const tc_worm::coreb::CbOrder& c) { live += c.account == sub; });
    o = tc_worm::coreb::register_worm(s.worm_vm, blobs, p.account, p.body, view.row(sub), live, &worm_id, &parts);
    code = parts;
  } else {
    uint32_t cancel_sub = UINT32_MAX;
    o = tc_worm::coreb::control(s.worm_vm, blobs, p.account, p.body, &cancel_sub);
    if (o.cls == 0 && cancel_sub != UINT32_MAX) code = tc_worm::coreb::cancel_all(view, cancel_sub);
  }
  if (o.cls == 0) worm_vm_blobs_keep(blobs);
  worm_vm_unlock();
  // Class 3: this validator's blob arena ran out (its fill depends on its discarded speculation): never a refusal,
  // which would depend on it too. The term's caps are refusals (class 2) before it, and the arena is sized above them.
  if (o.cls == 3) return CORRUPT_STATE;
  if (o.cls != 0) { result.control = uint32_t(o.cls) << 8 | o.code; return o.cls == 1 ? MALFORMED : WORM_REFUSED; }
  if (follows) merkle::kept_name(s.kept, s.market);
  // The code rides in trade.rested to record (worm_vm_leaf), never in result.control (see worm_vm_positioned).
  result.trade.rested = code;
  return APPLIED;
}

// The tick on the execution walk's grid (core_b_exec.cuh calls worm_vm_grid_tick before rank 0 applies a WORM_TICK
// row): the walk's first block prepares the tick into worm_vm_grid_work on its threads (coreb tick_prepare_lanes:
// snapshot, breakers, admission, exactly as apply_worm_vm_tick would at this row), every warp of the group runs
// admitted invocations (one 32-lane block of the VM each: Slice 0's tc_worm_vm_tick body), the first block settles
// them (tick_settle_lanes: staging, the auction, the ledger, the subroot, the record; nothing written to the bank or
// the market), and apply_worm_vm_tick then only commits (tick_commit); the whole grid then hashes the manifest head in
// chunks (worm_vm_grid_head) and rank 0 forms the leaf and records. The first block's barrier
// is cheap; the rest of the grid waits at its next sync. A prepared tick serves only the same state at the same
// position; the scalar path (apply_with anywhere else) prepares, runs and finishes on one thread on its own Work under
// the lock, with the same bytes.
__device__ tc_worm::coreb::Work worm_vm_grid_work;
__device__ tc_worm::coreb::LaneWork worm_vm_lane_work;   // the lanes' scratch beside it
__device__ tc_worm::coreb::TickInput worm_vm_grid_in;     // the tick's input, from rank 0 to the first block
struct WormVmPrepared {
  const void* state; uint64_t position; uint32_t armed, ok;
  uint32_t go, settled;   // go: the row opened a tick (its input is in worm_vm_grid_in); settled: the lanes settled it
  uint8_t cls, code;      // the settle's outcome
  uint64_t began;         // latency evidence (WormVmTiming): the tick's first stamp
};
__device__ WormVmPrepared worm_vm_prepared;
// The first block's threads as the tick's lanes (coreb lanes.cuh: rank, size, sync).
struct WormVmLanes {
  __device__ unsigned rank() const { return threadIdx.x; }
  __device__ unsigned size() const { return blockDim.x; }
  __device__ void sync() const { __syncthreads(); }
};
// A tick's placement leaves, made side by side by the whole grid after its settle (worm_vm_grid_tick): placement j's
// receipt request (coreb placement_request(P, j)) and its leaf (the format B leaf of head(P + j, CONTROL_STATUS,
// filled WORM_TICK, rested j) over that request), exactly what auth/record.cuh worm_vm_placed forms, which copies them
// (worm_vm_place_leaf) instead of hashing up to 640 of them on rank 0. Each is a function of the tick's position P and
// j only, so a copy made for P serves any walk of P. Valid for j <= n once `ready`.
struct WormVmPlaceLeaves {
  uint64_t tick;
  uint32_t n, ready, failed;
  uint8_t request[tc_worm::coreb::PENDING][32], digest[tc_worm::coreb::PENDING][32];
};
__device__ WormVmPlaceLeaves worm_vm_place_leaves;
// A tick's manifest head, hashed by the walk's whole grid between rank 0's commit and the tick's leaf (9 December card
// run: the 29,968-byte manifest of 80 worms on one thread was 2 of a tick's 2.7 ms). On the grid path
// apply_worm_vm_tick commits, keeps here what the leaf and the record need (`armed`) and returns APPLIED; the walk then
// runs worm_vm_grid_head: rank k of the grid hashes chunk k (coreb manifest_chunk), and rank 0 forms the head from the
// digests (manifest_head_of_chunks), the TICK's leaf and its record before the walk's next row: the bytes
// worm_vm_positioned forms on one thread. Valid while `armed`.
struct WormVmHead {
  uint32_t armed, chunks;
  uint64_t length;
  const void* state;
  WormVmRequest request;
  uint8_t id[32];
  uint32_t placed, timed;
  uint64_t position;
  uint8_t digest[tc_worm::coreb::MANIFEST_CHUNKS_MAX][32];
};
__device__ WormVmHead worm_vm_head;
// The leaf of placement j (1 <= j <= n) of the tick at `tick`, formed as worm_vm_placed forms it.
TC_FN bool worm_vm_place_form(uint64_t tick, uint32_t j, uint8_t request[32], uint8_t digest[32]) {
  tc_worm::coreb::placement_request(tick, j, request);
  Result r = {};
  r.kind = WORM_TICK; r.position = tick + j;
  auto& out = r.trade;
  out.position = tick + j; out.status = CONTROL_STATUS; out.filled = WORM_TICK; out.rested = j;
  if (!merkle::b::event_leaf(request, nullptr, 0, &out, merkle::b::RUNTIME_LEAF, out.digest)) return false;
  for (unsigned i = 0; i < 32; ++i) digest[i] = out.digest[i];
  return true;
}
// auth/record.cuh worm_vm_placed: the grid's copy of placement j of the tick at `tick`, if it made one.
TC_FN bool worm_vm_place_leaf(uint64_t tick, uint32_t j, uint8_t request[32], uint8_t digest[32]) {
  const WormVmPlaceLeaves& b = worm_vm_place_leaves;
  if (!b.ready || b.tick != tick || j < 1 || j > b.n) return false;
  for (unsigned i = 0; i < 32; ++i) { request[i] = b.request[j - 1][i]; digest[i] = b.digest[j - 1][i]; }
  return true;
}

// Latency evidence (TEST; tc_live_sink_worm_vm_timing, worm_vm_host.py Watch): the last WORM_VM_TIMING ticks that
// passed tick_prepare, each with the device's %globaltimer (ns) at its phase boundaries and what it did. Rank 0 of the
// walk's grid (or the one thread of the scalar path) writes it; nothing reads it but that entry, so a stamp never
// changes consensus state or control flow. Stamps: prepare (the tick's first step: parse, opening, tick_prepare),
// prepared (its end), vm and vm_end (the grid's VM phase between its two syncs; the scalar path's invoke loop),
// finish (tick_commit done: the auction, settlement and the placements in the market), leaves (the row's own leaf,
// binding the manifest head, and its placements' receipts and leaves recorded: apply_worm_vm_tick's end); and, since
// 9 December's lanes, settled (the settle done: the grid's first block, or the scalar path's tick_settle; vm_end ..
// settled is the settle, settled .. finish the commit) and leafed (the row's own leaf formed: finish .. leafed is the
// manifest head and the leaf, leafed .. leaves its record and its placements' receipts and leaves). 0 where a tick
// never got there. flags: bit 0 the grid path, bit 1 finished, bit 2 the leaves stamped, bit 3 the row was applied;
// bits 8..15 and 16..23 a refusal's class and code. positions: the event's, 1 + placements (9 December: the two words
// that were the slot rows' stamp and count).
struct WormVmTiming {
  uint64_t seq, tick, flags;
  uint64_t prepare, prepared, vm, vm_end, finish, leaves, settled, leafed;
  uint32_t admitted, tripped, units, intents, fills, placements, positions, active;
};
static_assert(sizeof(WormVmTiming) == 120, "tc_live_sink_worm_vm_timing's 15 words an entry");
constexpr uint32_t WORM_VM_TIMING = 512, WORM_VM_UNTIMED = 0xffffffffu;
__device__ WormVmTiming worm_vm_timing[WORM_VM_TIMING];
__device__ unsigned long long worm_vm_timing_n;            // ticks timed so far (entry n at n % WORM_VM_TIMING)
__device__ uint32_t worm_vm_timing_at = WORM_VM_UNTIMED;   // the entry of the tick being timed
TC_FN uint64_t worm_vm_now() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// A prepared tick's entry (tick_prepare applied): its ring slot, now the one being timed.
TC_FN uint32_t worm_vm_time_open(uint64_t tick, uint64_t began, uint32_t grid, const tc_worm::coreb::Work& w) {
  const unsigned long long n = atomicAdd(&worm_vm_timing_n, 1ull);
  const uint32_t at = uint32_t(n % WORM_VM_TIMING);
  WormVmTiming& e = worm_vm_timing[at];
  e = {};
  e.seq = n + 1; e.tick = tick; e.flags = grid; e.prepare = began; e.prepared = worm_vm_now();
  e.admitted = w.admitted; e.tripped = w.n_tripped;
  worm_vm_timing_at = at;
  return at;
}
TC_FN void worm_vm_time_vm(uint32_t at, bool end, const tc_worm::coreb::Work& w) {
  if (at >= WORM_VM_TIMING) return;
  WormVmTiming& e = worm_vm_timing[at];
  if (!end) { e.vm = worm_vm_now(); return; }
  e.vm_end = worm_vm_now();
  uint32_t units = 0, intents = 0;
  for (uint32_t k = 0; k < w.admitted && k < tc_worm::coreb::WORMS; ++k) {
    units += w.res[k].units_used; intents += w.res[k].intent_count;
  }
  e.units = units; e.intents = intents;
}
// The settle's end (the grid's first block, or the scalar tick_settle); the row's own leaf formed (worm_vm_positioned).
TC_FN void worm_vm_time_settled(uint32_t at) {
  if (at < WORM_VM_TIMING) worm_vm_timing[at].settled = worm_vm_now();
}
TC_FN void worm_vm_time_leafed(uint32_t at) {
  if (at < WORM_VM_TIMING) worm_vm_timing[at].leafed = worm_vm_now();
}
TC_FN void worm_vm_time_finish(uint32_t at, const tc_worm::coreb::Outcome& o, bool applied) {
  if (at >= WORM_VM_TIMING) return;
  WormVmTiming& e = worm_vm_timing[at];
  e.finish = worm_vm_now();
  e.flags |= 2u | (applied ? 8u : 0u) | uint64_t(o.cls) << 8 | uint64_t(o.code & 0xff) << 16;
  if (applied) {
    e.fills = worm_vm_tick_record.n_fills; e.placements = worm_vm_tick_record.n_placements;
    e.active = worm_vm_tick_record.active_after;
  }
}
// apply_worm_vm_tick's end: the row's leaf and its placements' receipts and leaves recorded.
TC_FN void worm_vm_time_leaves(uint32_t at, uint32_t positions) {
  if (at >= WORM_VM_TIMING) return;
  worm_vm_timing[at].leaves = worm_vm_now(); worm_vm_timing[at].positions = positions;
  worm_vm_timing[at].flags |= 4u;
}
// What every path does first at a WORM_TICK: the tick's input. Whether any v2 phase runs is coreb's (tick_prepare: no
// active worm and no stake due at this epoch refuses; stake due with no worm active is a tick that only ends the
// epoch). The tick takes P = executed + 1 and its placements P + 1 .. P + n, n at most coreb placement_bound: the
// execution walk refuses a TICK row whose worst case does not fit its node (core_b_exec/walk.cuh).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool worm_vm_tick_opening(State<R,S,H>& s, const Parsed& p, tc_worm::coreb::TickInput& in) {
  const uint64_t most = tc_worm::coreb::placement_bound(s.worm_vm_units, tc_worm::coreb::WORMS);
  if (s.market.executed == UINT64_MAX || s.market.executed + 1 + most < s.market.executed) return false;
  in = {};
  in.tick_id = s.market.executed + 1;
  for (uint32_t i = 0; i < 32; ++i) in.block_hash[i] = s.history[i];
  in.units = s.worm_vm_units; in.margin_bps = uint16_t(s.worm_vm_margin_bps);
  in.time_ms = read64(p.body);   // the leader-stamped time (auth_wire.cuh)
  return true;
}
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN void worm_vm_grid_tick(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes, uint32_t length, Group& g) {
  // The first block of the group (its ranks below blockDim.x: block 0 of the grid) is the tick's lanes.
  const bool first = g.rank() < blockDim.x;
  if (!g.rank()) {
    worm_vm_prepared.began = worm_vm_now();   // latency evidence only (WormVmTiming)
    worm_vm_timing_at = WORM_VM_UNTIMED;
    worm_vm_prepared.armed = 0; worm_vm_prepared.go = 0; worm_vm_prepared.ok = 0; worm_vm_prepared.settled = 0;
    worm_vm_place_leaves.ready = 0; worm_vm_place_leaves.n = 0; worm_vm_place_leaves.failed = 0;
    Parsed p;
    tc_worm::coreb::TickInput in;
    if (parse(bytes, length, p) && p.kind == WORM_TICK && equal(bytes + 32, signing_chain(genesis.id), 32) &&
        p.market == s.market.market && p.account < R && consistent(s) && worm_vm_tick_opening(s, p, in)) {
      worm_vm_grid_in = in;
      worm_vm_prepared.go = 1;
    }
    __threadfence();
  }
  g.sync();
  if (!*reinterpret_cast<volatile uint32_t*>(&worm_vm_prepared.go)) return;   // every lane: no tick at this row
  if (first) {
    const tc_worm::coreb::TickInput in = worm_vm_grid_in;
    WormVmMarket view{s.market, s.kept};
    const tc_worm::coreb::Outcome o = tc_worm::coreb::tick_prepare_lanes(
        s.worm_vm, worm_vm_blobs(), view, in, worm_vm_grid_work, worm_vm_lane_work, WormVmLanes{});
    if (!g.rank()) {
      worm_vm_prepared.state = &s; worm_vm_prepared.position = in.tick_id;
      worm_vm_prepared.ok = o.cls == 0; worm_vm_prepared.armed = 1;
      if (o.cls == 0) worm_vm_time_open(in.tick_id, worm_vm_prepared.began, 1u, worm_vm_grid_work);
      __threadfence();
    }
  }
  g.sync();
  const bool prepared = *reinterpret_cast<volatile uint32_t*>(&worm_vm_prepared.ok);
  if (!g.rank()) worm_vm_time_vm(worm_vm_timing_at, false, worm_vm_grid_work);
  if (prepared) {
    const uint32_t warps = g.size() / 32, warp = g.rank() / 32, lane = g.rank() % 32;
    if (warp < warps)
      for (uint32_t i = warp; i < worm_vm_grid_work.admitted; i += warps)
        tc_worm::coreb::tick_invoke(worm_vm_grid_work, i, tc_worm::Workers{lane, 32});
  }
  g.sync();
  if (!g.rank()) worm_vm_time_vm(worm_vm_timing_at, true, worm_vm_grid_work);
  if (prepared && first) {
    WormVmMarket view{s.market, s.kept};
    const tc_worm::coreb::Outcome o = tc_worm::coreb::tick_settle_lanes(
        s.worm_vm, view, worm_vm_grid_work, worm_vm_lane_work, worm_vm_tick_record, WormVmLanes{});
    if (!g.rank()) {
      worm_vm_prepared.cls = o.cls; worm_vm_prepared.code = o.code; worm_vm_prepared.settled = 1;
      worm_vm_time_settled(worm_vm_timing_at);
      worm_vm_place_leaves.tick = worm_vm_prepared.position;
      worm_vm_place_leaves.n = o.cls == 0 ? worm_vm_tick_record.n_placements : 0;
      __threadfence();
    }
  }
  // The placements' leaves, side by side on the whole grid (WormVmPlaceLeaves). None: no sync after this one; rank 0
  // (in the first block, which settled) applies the row next.
  g.sync();
  const uint32_t placed = *reinterpret_cast<volatile uint32_t*>(&worm_vm_place_leaves.n);
  if (!placed || placed > tc_worm::coreb::PENDING) return;
  const uint64_t tick = *reinterpret_cast<volatile uint64_t*>(&worm_vm_place_leaves.tick);
  for (uint32_t j = g.rank() + 1; j <= placed; j += g.size())
    if (!worm_vm_place_form(tick, j, worm_vm_place_leaves.request[j - 1], worm_vm_place_leaves.digest[j - 1]))
      atomicOr(&worm_vm_place_leaves.failed, 1u);   // (unreachable: no fills; then record forms them itself)
  __threadfence();
  g.sync();
  if (!g.rank()) worm_vm_place_leaves.ready = !*reinterpret_cast<volatile uint32_t*>(&worm_vm_place_leaves.failed);
}

// WORM_TICK: one logical tick of this market (coreb tick_prepare / tick_invoke / tick_finish) at the row's position
// P = executed + 1: tick id P, block hash the state's history before it (the last event's leaf: fixed before the VM
// runs, the same on every validator, unknown to any worm earlier). With no active worm, or an input outside the v2
// domain, the row is refused (WORM_REFUSED, no position, nothing changed): every v2 phase is skipped and the range seals
// as usual. Applied, the one event does everything (9 December; no slot rows): the batch's fills and cancellations at
// P, then every surviving fresh order (ascending tie priority) rests at its level's tail, the j-th at P + j (a real
// Core B row: positions unique, ascending in each level, bounded by executed = P + n after). Leaves: P's is the v2 leaf
// binding the manifest head after the whole tick, its code (rested) n; P + j's is coreb's placement leaf, binding the
// tick id and j (auth/record.cuh worm_vm_placed). The reply: position P, control 0, rested n, so the operator accounts
// for positions P .. P + n. Here on one thread (scalar VM); the execution walk runs the same three phases on its grid
// (core_b_exec.cuh).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_worm_vm_tick(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                            const Parsed& p, Result& result) {
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
  const bool grid = worm_vm_prepared.armed && worm_vm_prepared.ok && worm_vm_prepared.settled &&
                    worm_vm_prepared.state == &s && worm_vm_prepared.position == s.market.executed + 1;
  worm_vm_prepared.armed = 0;
  // Latency evidence only (WormVmTiming): the grid's entry, opened by worm_vm_grid_tick for this very tick; the scalar
  // path opens its own below.
  uint32_t timed = grid && worm_vm_timing_at < WORM_VM_TIMING &&
                   worm_vm_timing[worm_vm_timing_at].tick == s.market.executed + 1 ? worm_vm_timing_at : WORM_VM_UNTIMED;
  worm_vm_timing_at = WORM_VM_UNTIMED;
  tc_worm::coreb::TickInput in;
  if (!worm_vm_tick_opening(s, p, in)) return POSITION_EXHAUSTED;
  tc_worm::coreb::Blobs blobs = worm_vm_blobs();
  WormVmMarket view{s.market, s.kept};
  const bool follows = merkle::kept_follows(s.kept, s.market);
  tc_worm::coreb::Outcome o{};
  if (grid) {
    // Prepared, invoked and settled by the walk's grid at this row (worm_vm_grid_tick): commit its work.
    o = tc_worm::coreb::Outcome{worm_vm_prepared.cls, worm_vm_prepared.code};
    if (o.cls == 0) o = tc_worm::coreb::tick_commit(s.worm_vm, view, worm_vm_grid_work, worm_vm_tick_record);
  } else {
    worm_vm_lock();
    tc_worm::coreb::Work& work = worm_vm_work;
    const uint64_t began = worm_vm_now();
    o = tc_worm::coreb::tick_prepare(s.worm_vm, blobs, view, in, work);
    if (o.cls == 0) {
      timed = worm_vm_time_open(in.tick_id, began, 0u, work);
      worm_vm_time_vm(timed, false, work);
      for (uint32_t i = 0; i < work.admitted; ++i) tc_worm::coreb::tick_invoke(work, i, tc_worm::Workers{0, 1});
      worm_vm_time_vm(timed, true, work);
      o = tc_worm::coreb::tick_settle(s.worm_vm, view, work, worm_vm_tick_record);
      worm_vm_time_settled(timed);
      if (o.cls == 0) o = tc_worm::coreb::tick_commit(s.worm_vm, view, work, worm_vm_tick_record);
    }
    worm_vm_unlock();
  }
  worm_vm_time_finish(timed, o, o.cls == 0);
  if (o.cls == 3) return CORRUPT_STATE;
  if (o.cls != 0) { result.control = uint32_t(o.cls) << 8 | o.code; return WORM_REFUSED; }
  // tick_finish took the row's position P and its placements' P + 1 .. P + n (executed = P + n): the batch's fills
  // and cancellations at P, each placed order at its own.
  const uint32_t placed = worm_vm_tick_record.n_placements;
  if (s.market.executed != in.tick_id + placed) return CORRUPT_STATE;
  if (follows) merkle::kept_name(s.kept, s.market);
  uint8_t id[32];
  worm_vm_request_id(bytes, p.signed_len, id);
  if (grid) {
    // The walk's grid hashes the manifest's chunks next and rank 0 then forms the leaf and records (WormVmHead).
    const uint64_t length = tc_worm::coreb::manifest_length(s.worm_vm);
    const uint32_t chunks = tc_worm::coreb::manifest_chunks(length);
    if (chunks && chunks <= tc_worm::coreb::MANIFEST_CHUNKS_MAX) {
      auto& h = worm_vm_head;
      h.length = length; h.chunks = chunks; h.state = &s;
      h.request = WormVmRequest{uint32_t(p.kind), p.account, p.session, p.nonce};
      for (unsigned i = 0; i < 32; ++i) h.id[i] = id[i];
      h.placed = placed; h.timed = timed; h.position = in.tick_id;
      __threadfence();
      h.armed = 1;
      return APPLIED;
    }
  }
  const Admission applied = worm_vm_positioned(s, genesis, p, id, 2u, result, placed, in.tick_id, timed);
  worm_vm_time_leaves(timed, 1 + placed);
  return applied;
}

// The walk's whole grid at a WORM_TICK row right after rank 0 applied it (core_b_exec walk.cuh), every rank, after a
// grid sync: when apply_worm_vm_tick left the tick's head to the grid (WormVmHead armed), the chunks are hashed one a
// warp, the warps that hash them spread evenly over the grid (coreb manifest_chunk_owner: which thread hashes a chunk
// changes no byte); then rank 0 forms the head, the TICK's leaf and its record into `result` (the row's). Returns rank
// 0's admission (CORRUPT_STATE: the leaf or the record failed, as worm_vm_positioned would); APPLIED elsewhere.
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN Admission worm_vm_grid_head(State<R,S,H>& s, const Genesis<R>& genesis, Result& result, Group& g) {
  auto& h = worm_vm_head;
  if (!*reinterpret_cast<volatile uint32_t*>(&h.armed)) return APPLIED;
  const uint32_t chunks = *reinterpret_cast<volatile uint32_t*>(&h.chunks);
  const tc_worm::coreb::ChunkOwner own = tc_worm::coreb::manifest_chunk_owner(g.rank(), g.size(), chunks);
  for (uint32_t k = own.first; k < chunks; k += own.stride)
    tc_worm::coreb::manifest_chunk(s.worm_vm, nullptr, false, k, h.digest[k]);
  __threadfence();
  g.sync();
  if (g.rank()) return APPLIED;
  h.armed = 0;
  if (h.state != &s) return CORRUPT_STATE;
  uint8_t head[32];
  tc_worm::coreb::manifest_head_of_chunks(h.digest, chunks, h.length, head);
  const Admission applied = worm_vm_positioned_at(s, genesis, h.request, h.id, 2u, result, h.placed, h.position,
                                                  h.timed, head);
  worm_vm_time_leaves(h.timed, 1 + h.placed);
  return applied;
}

}  // namespace tc::auth

namespace tc::auth {
// A leader row's kind (WORM_TICK) from its bytes, without a full parse; 0 for anything else. The exec walk uses it to
// run a tick's VM phase on its grid and to check the tick's room in its node.
TC_FN uint32_t worm_vm_row_kind(const uint8_t* bytes, uint32_t length) {
  if (length != HEADER_BYTES + 64 + 2) return 0;
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  if (!equal(bytes, domain, 32)) return 0;
  const uint32_t kind = read32(bytes + 64);
  return worm_vm_row(kind) ? kind : 0;
}
}  // namespace tc::auth
