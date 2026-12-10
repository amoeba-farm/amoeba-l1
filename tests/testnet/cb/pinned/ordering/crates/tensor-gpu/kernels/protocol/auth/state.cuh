// Part of auth.cuh, included only from there (inside namespace tc::auth).
// Admission and control codes, root cursors, nonce windows, sessions, results, receipts, the genesis, the
// State, the slot bank (TC_MAKER_SLOTS), the Scratch, whole-state copies, the hashing of outcomes and
// results, and init (in the sink's copy: auth/sessions.cuh, auth/state.cuh, auth/falcon_scratch.cuh).

enum Admission : uint32_t {
  APPLIED, RETRY, MALFORMED, WRONG_GENESIS, WRONG_MARKET, UNKNOWN_ACCOUNT,
  BAD_SIGNATURE, UNKNOWN_SESSION, REVOKED_SESSION, NONCE_GAP, NONCE_CONFLICT,
  CAPACITY_UNAVAILABLE, CORRUPT_STATE, POSITION_EXHAUSTED,
  // The nonce was used and its result is no longer kept here. Like RETRY it
  // takes no stream position; the recorded result is the event's transcript leaf.
  ALREADY_EXECUTED,
  // A session nonce below its window (more than NONCE_WINDOW below the
  // highest used), or UINT64_MAX: dead for good. No stream position.
  NONCE_EXPIRED,
  // OPEN's refusals (the execution tree's auth.cuh apply_key).
  KEY_INCOMPLETE,
  ACCOUNT_TAKEN,
  // 18 is BUSY, the leader's own reply code (core_b_external_api_source.cuh), never an admission.
  // GRANT_KEYED naming a scheme no market accepts (the execution tree's auth.cuh).
  SCHEME_REFUSED = 19,
  // An SLH_PART with no open backup context to take it (the execution tree's auth.cuh).
  BACKUP_REFUSED = 20
#if TC_WORM_VM
  // Worm VM v2's refusal, the execution tree's number (its auth/sessions.cuh; 21 there is UNFUNDED): the reply rows
  // carry its class and code (tests/core_b_external_api.cuh capture_fields).
  , WORM_REFUSED = 22
#endif
};
// NO_FREE_SLOT (decided 12 November): a grant with every session slot held
// by an active session is a market rejection: it takes its position, uses its
// root nonce and installs nothing.
// AWAITING_BACKUP: a paired root's request waiting for its backup signature (the execution tree's auth.cuh).
enum ControlResult : uint32_t { CONTROL_OK, SESSION_NOT_FOUND, NO_FREE_SLOT, GRANT_BEFORE_REVOKE, AWAITING_BACKUP };
// An account's root nonces (grants, revocations): consecutive. `revoked`: the
// revocation watermark (decided 12 November): one more than the root nonce
// of the account's latest revocation, 0 for none. A grant whose root nonce is
// below it is a market rejection (GRANT_BEFORE_REVOKE). With consecutive root
// nonces it cannot fire; it keeps a grant signed before a revocation from ever
// taking effect after it should root ordering be loosened. Why a revoked
// session is dead for good without a list of dead keys.
// Committed (seal). 32 bytes.
struct Cursor { uint64_t next; uint32_t exhausted, pad; uint64_t revoked, pad2; };
static_assert(sizeof(Cursor) == 32, "a root cursor grows by 16 bytes");
// A session's replay state (decided on
// 12 November): the highest nonce used and which of the
// NONCE_WINDOW nonces below it were used. A nonce is accepted once, inside or
// above the window; one above moves the window up; one below it is dead for
// good. Nothing below has to be filled, so a skipped nonce never stalls the
// session; nonces prevent replay and do not order a session's own actions.
// Root nonces (grants and revocations) stay consecutive (Cursor).
constexpr uint32_t NONCE_WINDOW = 64;
static_assert(NONCE_WINDOW == 64, "the window is one 64-bit word");
struct NonceWindow {
  uint64_t top;   // highest nonce used + 1; 0: none used yet
  uint64_t used;  // bit i: nonce top - 2 - i was used, i < NONCE_WINDOW
};
static_assert(sizeof(NonceWindow) == 16, "a session keeps its size");
enum NonceState : uint32_t { NONCE_FREE, NONCE_USED, NONCE_DEAD };
TC_FN NonceState window_state(const NonceWindow& w, uint64_t n) {
  if (n == UINT64_MAX) return NONCE_DEAD;
  if (!w.top || n >= w.top) return NONCE_FREE;
  const uint64_t below = w.top - 1 - n; // 0: the highest itself
  if (!below) return NONCE_USED;
  if (below > NONCE_WINDOW) return NONCE_DEAD;
  return ((w.used >> (below - 1)) & 1) ? NONCE_USED : NONCE_FREE;
}
// Mark n used; n is NONCE_FREE in w (anything else is left as it is).
TC_FN void window_use(NonceWindow& w, uint64_t n) {
  if (n == UINT64_MAX) return;
  if (!w.top) { w.top = n + 1; w.used = 0; return; }
  if (n < w.top && (n + 1 == w.top || w.top - 1 - n > NONCE_WINDOW)) return;
  if (n >= w.top) {
    const uint64_t d = n - (w.top - 1); // >= 1: how far the highest moves
    w.used = d < NONCE_WINDOW ? (w.used << d) | (uint64_t(1) << (d - 1))
                              : (d == NONCE_WINDOW ? uint64_t(1) << (NONCE_WINDOW - 1) : 0);
    w.top = n + 1; return;
  }
  w.used |= uint64_t(1) << (w.top - 2 - n);
}
// A session key's prepared table (crypto/ed25519_fast.cuh) at the smallest
// layout, T = 16: 3,872 bytes a session. Decided on
// 11 November.
#ifndef TC_AUTH_SESSION_TABLE_GEOMETRY
#define TC_AUTH_SESSION_TABLE_GEOMETRY 16
#endif
constexpr unsigned SESSION_TABLE = TC_AUTH_SESSION_TABLE_GEOMETRY;
static_assert(SESSION_TABLE == 2 || SESSION_TABLE == 4 || SESSION_TABLE == 8 || SESSION_TABLE == 16,
              "unsupported Ed25519 session table geometry");
using SessionTable = crypto::ed25519::fast::KeyTable<SESSION_TABLE>;
static_assert(sizeof(SessionTable) % 16 == 0, "a session grows by a multiple of 16");
struct Session {
  uint32_t account, active;
  uint64_t id, granted_at;
  uint8_t key[32];
  NonceWindow nonce;
  // Byte 0: the session's scheme mark, byte 1: its key's way, as in the execution tree's record (its auth.cuh
  // session_mark, session_way): 0 Ed25519. This tree keeps no KEY parts and no Falcon
  // keys, so its apply_with installs no Falcon session (GRANT_KEYED 0x02 is KEY_INCOMPLETE here) and every session it
  // holds has mark and way 0. Added 6 December: the table below moved 8 bytes.
  uint64_t pad_align;
  // Built from `key` when the grant is admitted (apply_with), and from then on
  // what the session's orders are checked with (verify_prepared: the same
  // decision as verify_valid_key for the key it was built from, and a table
  // built from another key is refused). Derived from `key`: NOT committed
  // (seal hashes the fields above) and not consensus state. Last, so every
  // other offset is as it was.
  SessionTable table;
};
TC_FN uint32_t session_mark(const Session& v) { return uint32_t(v.pad_align & 0xff); }
TC_FN bool session_ed25519(const Session& v) { return session_mark(v) == 0; }
TC_FN bool session_falcon(const Session& v) { return session_mark(v) == SCHEME_FALCON; }
TC_FN uint32_t session_way(const Session& v) { return uint32_t((v.pad_align >> 8) & 0xff); }
// The u32 the authority hashes in place of `active`: scheme and way folded in only when not 0 (always 0 here).
TC_FN uint32_t session_active_word(const Session& v) {
  return v.active | (session_mark(v) << 8) | (session_way(v) << 16);
}
struct Result {
  uint64_t position;
  uint32_t kind, control;
  Outcome trade;
  uint8_t history[32];
};
struct Receipt {
  uint32_t account, root;
  uint64_t session, nonce;
  uint8_t request[32];
  Result result;
};
template<uint32_t Roots> struct Genesis {
  uint8_t id[32];
  uint8_t keys[Roots][crypto::falcon::PUBLIC_BYTES];
  // Each root's SLH-DSA half, all zero for a Falcon-only root (the execution tree's auth.cuh; runtime/genesis.cuh).
  uint8_t slh[Roots][SLH_KEY_BYTES];
  // The schemes this market's genesis starts with deprecated (the execution tree's field; read by nothing here).
  uint32_t deprecated, deprecated_pad;
#if TC_SPOT
  // The spot market at genesis (the execution tree's layout: each root's base and quote, the grid, the faucet flag).
  uint8_t base[Roots][8], quote[Roots][8];
  uint8_t grid_lo[8], grid_step[8], grid_lot[8];
  uint8_t test_faucet;
  uint8_t spot_pad[7];
#elif TC_COLLATERAL
  // Collateral at genesis (collateral spec section 4.1: a test network may
  // allocate collateral to accounts; the faucet flag lets deposits credit).
  // Bound by the genesis state's root (the rows and the total), not by the
  // genesis id: binding them into the configuration bytes is not done.
  // Bytes (little-endian i64 a root), so the struct keeps byte alignment and
  // grows by a multiple of 16 (the compiler hazard: sizes by 16s).
  uint8_t collateral[Roots][8];
  uint8_t test_faucet;
  uint8_t collateral_pad[(Roots % 2) ? 7 : 15];
#endif
};
// Template sizes allocate prototype storage; they are not trading limits.
// Commitment format 2 (docs/state-commitments.md). Consensus state is the
// market, the nonce cursors, the sessions and the transcript. A market does not
// stop when a table here fills: results are committed once, as transcript
// leaves, and are not part of the state.
template<uint32_t Roots, uint32_t Sessions, uint32_t Receipts> struct State {
  MarketState market;
#if TC_MAKER_SLOTS
  // The slot bank beside the market: market, bank and capacity are laid out as
  // slots::SlotMarket (slot_market() below), so the slot layer works on them in
  // place. Committed: the bank root is auth-state/v3's fourth input.
  slots::SlotBank bank;
  uint32_t slot_capacity, slot_pad;
#endif
  Cursor roots[Roots];
  Session sessions[Sessions];
  // The most recent results, by position: receipts[(position-1) % Receipts], and
  // receipt_count of those slots in use. Kept so an exact retry can be answered
  // and a retransmitted receipt checked. NOT committed and not consensus state:
  // two validators may keep different amounts without disagreeing on anything.
  Receipt receipts[Receipts];
  uint32_t session_count, receipt_count;
  // The transcript root at market.executed: the chain, the market, the count,
  // and the tree over exactly those events.
  uint8_t history[32];
  merkle::Transcript transcript;
  // The market's three trees as last hashed, with marks on what has changed
  // since (commitment/market.cuh). They travel with the state so that a state
  // made from this one rehashes only what it changed. NOT committed and not
  // consensus state: a state root is the same bytes with or without them, and
  // `commitment` below never reads them. Last, so every other offset is as it was.
  merkle::Kept kept;
#if TC_SETTLEMENT
  // The phase and settlement record (committed through the market's root in its
  // phase, settle::phase_market_root) and the market's terms.
  settle::Chain settle;
  // This validator's checked-value ring and how admissions use it (settle/chain.cuh).
  // NOT committed and not consensus state; copied with the state, so every state
  // made from a validator's genesis entry reads that validator's ring.
  const settle::Ring* ring;
  uint32_t ring_mode, ring_pad;
#endif
#if TC_MAKER_SLOTS
  // The bank root's tree as last hashed (slots::BankKept), on the same terms as
  // `kept`: not committed, never read by `commitment`.
  slots::BankKept bank_kept;
#endif
#if TC_NODE_TIME
  // The time of the node this state is being built as (its leader's stamp, or the
  // node's own when a follower or replay applies it): set before the node's
  // placement point, read by it and by slot requests. NOT committed here (the bank's
  // time_last and the node id bind it).
  uint64_t node_time;
#endif
};
#if TC_MAKER_SLOTS
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN slots::SlotMarket& slot_market(State<R,S,H>& s) {
  using St = State<R,S,H>;
  static_assert(offsetof(St, bank) - offsetof(St, market) == offsetof(slots::SlotMarket, bank) &&
                offsetof(St, slot_capacity) - offsetof(St, market) == offsetof(slots::SlotMarket, capacity),
                "market, bank and capacity laid out as slots::SlotMarket");
  return *reinterpret_cast<slots::SlotMarket*>(&s.market);
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN const slots::SlotMarket& slot_market(const State<R,S,H>& s) {
  return slot_market(const_cast<State<R,S,H>&>(s));
}
// An empty bank: every slot unassigned (reference.Bank()).
static __device__ __noinline__ void bank_init(slots::SlotBank& b) {
  b.d = 0; b.time_last = 0;
  b.last_fill = slots::OptPrice{}; for (int k = 0; k < 3; ++k) b.r_last[k] = slots::OptPrice{};
  for (uint32_t i = 0; i < slots::SLOT_BANK; ++i) slots::slot_record_default(b.slots[i]);
}
#endif
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN const Receipt* receipt_at(const State<R,S,H>& s, uint64_t position) {
  if (!position || position > s.market.executed || s.market.executed - position >= H) return nullptr;
  const auto& kept = s.receipts[(position-1) % H];
  return kept.result.position == position ? &kept : nullptr;
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool consistent(const State<R,S,H>& s) {
#if TC_FORMAT_B
  // Format B keeps no transcript over the whole stream: each node's event root
  // is built from its own leaves (node_events below).
  return s.session_count <= S &&
         s.receipt_count == (s.market.executed < H ? s.market.executed : H);
#else
  return s.session_count <= S && s.transcript.size == s.market.executed &&
         s.receipt_count == (s.market.executed < H ? s.market.executed : H);
#endif
}
struct Scratch {
  crypto::falcon::VerifyScratch falcon;
  crypto::ed25519::VerifyScratch ed;
  Parsed parsed;
  // Room for building a session's table at its grant (fast::prepare): one
  // field element per entry, 8 * 64 / SESSION_TABLE of them.
  crypto::ed25519::ref10::fe prepare_z[8 * 64 / SESSION_TABLE];
  // And the points it works on (fast::PrepareWork), off the device stack.
  crypto::ed25519::fast::PrepareWork prepare_work;
#if TC_MAKER_SLOTS
  // The placement point at a node's start (slots::slot_epilogue), off the stack.
  slots::EpilogueScratch epilogue;
  slots::PointResult point;
#endif
};
static_assert(sizeof(crypto::ed25519::ref10::fe[8 * 64 / SESSION_TABLE]) % 16 == 0 &&
              sizeof(crypto::ed25519::fast::PrepareWork) % 16 == 0, "scratch grows by a multiple of 16");
#if TC_MAKER_SLOTS
// The slot section of a node with no new model output: count 0 (spec 2 section 4.1).
TC_CONST uint8_t EMPTY_SECTION[2] = {0, 0};
// A node's placement point (PLACEMENT_POINT = NODE_END_V1): its slot section applied
// through the guard to its parent's final state, before its first request, by
// leader, followers, replay and catch-up alike (the recorded section; no model
// runs here). False: the section is refused (the node is invalid) or the state
// broke an invariant; `s` is then not usable (callers work on a copy).
//
// The kept trees follow it (commitment_kept): the epilogue writes book lines only
// at the prices of slot quotes it withdraws or places, and slot records, so the
// levels of every slot quote before and after it are marked, and every bank leaf
// (pass 0 writes each record's status). Marking more than was written costs time only.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ uint32_t slot_quotes_mark(State<R,S,H>& s, uint32_t follows, uint32_t first, uint32_t end) {
  for (uint32_t slot = first; slot < end; ++slot) {
    const slots::SlotRecord& rec = s.bank.slots[slot];
    if (follows & 1)
      for (uint32_t i = 0; i < rec.nquotes && i < slots::QUOTES_MAX; ++i)
        merkle::touch_level(s.kept.trees, rec.quotes[i].side, rec.quotes[i].price);
    if (follows & 2) slots::bank_kept_mark(s.bank_kept, slot);
  }
  return follows;
}
// A whole state copied by every thread of a group (8 bytes a thread a step); the
// caller supplies the barrier after it. A State is plain bytes.
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN void copy_state(const State<R,S,H>& from, State<R,S,H>& to, Group group) {
  static_assert(sizeof(State<R,S,H>) % 8 == 0 && alignof(State<R,S,H>) >= 8, "copied in 8-byte words");
  const uint32_t rank = group.rank(), size = group.size();
  const uint64_t* f = reinterpret_cast<const uint64_t*>(&from);
  uint64_t* t = reinterpret_cast<uint64_t*>(&to);
  for (uint64_t i = rank; i < sizeof(State<R,S,H>) / 8; i += size) t[i] = f[i];
}
// Which kept trees describe `s` now: bit 0 the market's, bit 1 the bank's.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN uint32_t kept_following(const State<R,S,H>& s) {
  return (merkle::kept_follows(s.kept, s.market) ? 1u : 0u) | (slots::bank_kept_follows(s.bank_kept, s.market) ? 2u : 0u);
}
// After a change whose writes were all marked: the trees that followed before describe the new digest.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void kept_caught_up(State<R,S,H>& s, uint32_t follows) {
#if TC_FORMAT_B
  // Format B: the trees are named by (version tag, executed) (plan I13).
  if (follows & 1) merkle::kept_name(s.kept, s.market);
  if (follows & 2) slots::bank_kept_name(s.bank_kept, s.market);
#else
  if (follows & 1) merkle::copy32(s.kept.digest, s.market.digest);
  if (follows & 2) merkle::copy32(s.bank_kept.digest, s.market.digest);
#endif
}
#if TC_FORMAT_B
// Format B (plan I15, D3): a placement point takes the next stream position and
// is an event leaf there, format_b.cuh placement_leaf(record hash, head) with
// head (position, PLACEMENT_STATUS, 0, 0, filled = slots changed, 0, notional =
// the bank's point count d). It is kept in the results ring as any event's leaf
// (kind PLACEMENT_KIND, no request, root 2 so no retry matches it), so the
// node's event root (node_events) and a carried tail's range bind it, also
// after a node's last event (the leader's cut). Nothing is chained into m.digest.
constexpr uint32_t PLACEMENT_KIND = 8;
constexpr uint8_t PLACEMENT_STATUS = 3;
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void placement_point(State<R,S,H>& s, const slots::PointResult& point) {
  const uint64_t position = ++s.market.executed;
  auto& saved = s.receipts[(position - 1) % H];
  saved = {}; saved.root = 2;
  Result& r = saved.result;
  r.position = position; r.kind = PLACEMENT_KIND;
  r.trade.position = position; r.trade.status = PLACEMENT_STATUS; r.trade.filled = point.nchanged;
  r.trade.notional = s.bank.d;
#ifdef TC_BREAK_S4B_PLACEMENT_POSITION
  r.trade.position = position + 1;  // Broken build (s4b mutations): the leaf's head at the wrong position.
#endif
  merkle::b::placement_leaf(point.record_hash, &r.trade, r.trade.digest);
#ifdef TC_BREAK_S4B_PLACEMENT_UNBOUND
  for (int i = 0; i < 32; ++i) r.trade.digest[i] = 0;  // Broken build: the point is no leaf (a constant).
#endif
  for (int i = 0; i < 32; ++i) r.history[i] = s.history[i] = r.trade.digest[i];
  if (s.receipt_count < H) ++s.receipt_count;
}
#endif
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool apply_section(State<R,S,H>& s, const uint8_t* section, uint32_t length, Scratch& scratch) {
#if TC_SETTLEMENT
  // Once the market is Closed or Final no slot quote is placed: only the empty section.
  if (s.settle.record.phase != settle::PHASE_OPEN && !(length == 2 && !section[0] && !section[1])) return false;
#endif
  uint32_t follows = slot_quotes_mark(s, kept_following(s), 0, slots::SLOT_BANK);
#if TC_FORMAT_B
  if (s.market.executed >= slots::POSITION_LAST) return false;
#if TC_SETTLEMENT
  settle_rebase(s);
#endif
#endif
#if TC_NODE_TIME && !defined(TC_BREAK_NT_LAPSE_DECISIONS)
  // Lapse and max_age in ms of node time (guards with FLAG_TIME_UNIT).
  bool ok = slots::slot_epilogue(slot_market(s), section, length, true, s.node_time, slots::Rules{true}, scratch.epilogue,
                                 scratch.point, nullptr, 0) == slots::SECTION_OK;
#else
  bool ok = slots::slot_epilogue(slot_market(s), section, length, false, 0, slots::Rules{false}, scratch.epilogue,
                                 scratch.point, nullptr, 0) == slots::SECTION_OK;
#endif
#if TC_FORMAT_B
  if (ok) placement_point(s, scratch.point);
#endif
  if (ok) kept_caught_up(s, slot_quotes_mark(s, follows & 1, 0, slots::SLOT_BANK) | follows);
  return ok;
}
#endif
#if TC_SETTLEMENT && !TC_MAKER_SLOTS
// (As with slots on.) A whole state copied by every thread of a group (8 bytes a thread a step); the
// caller supplies the barrier after it. A State is plain bytes.
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN void copy_state(const State<R,S,H>& from, State<R,S,H>& to, Group group) {
  static_assert(sizeof(State<R,S,H>) % 8 == 0 && alignof(State<R,S,H>) >= 8, "copied in 8-byte words");
  const uint32_t rank = group.rank(), size = group.size();
  const uint64_t* f = reinterpret_cast<const uint64_t*>(&from);
  uint64_t* t = reinterpret_cast<uint64_t*>(&to);
  for (uint64_t i = rank; i < sizeof(State<R,S,H>) / 8; i += size) t[i] = f[i];
}
#endif
TC_FN void consume(Cursor& c) {
  if (c.next == UINT64_MAX) c.exhausted = 1;
  else ++c.next;
}
TC_FN void hash_outcome(Sha256& h, const Outcome& o) {
  hash_u64(h, o.position); hash_u32(h, o.status); hash_u32(h, o.reason);
  hash_u32(h, o.fills); hash_u32(h, o.filled); hash_u32(h, o.rested); hash_u64(h, o.notional);
  sha_update(&h, o.digest, 32);
}
TC_FN void hash_result(Sha256& h, const Result& r) {
  hash_u64(h, r.position); hash_u32(h, r.kind); hash_u32(h, r.control); hash_outcome(h, r.trade);
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void init(State<R,S,H>& s, const Genesis<R>& genesis, uint32_t market) {
  static_assert(R && R <= ACCOUNTS && S && H, "nonempty prototype storage and valid account indices");
  s = {};
  market_init(&s.market, market);
#if TC_SPOT
  {
    // The spot market's genesis (the execution tree's init).
    uint64_t base = 0, quote = 0;
    for (uint32_t a = 0; a < R; ++a) {
      const uint64_t b = read64(genesis.base[a]), q = read64(genesis.quote[a]);
      s.market.accounts[a].base = int64_t(b); s.market.accounts[a].quote = int64_t(q);
      base += b; quote += q;
    }
    s.market.total_base = base; s.market.total_quote = quote;
    s.market.grid_lo = read64(genesis.grid_lo); s.market.grid_step = read64(genesis.grid_step);
    s.market.grid_lot = read64(genesis.grid_lot);
    s.market.test_faucet = genesis.test_faucet;
  }
#elif TC_COLLATERAL
  {
    uint64_t total = 0;
    for (uint32_t a = 0; a < R; ++a) {
      uint64_t v = 0;
      for (uint32_t i = 0; i < 8; ++i) v |= uint64_t(genesis.collateral[a][i]) << (8 * i);
      s.market.accounts[a].collateral = int64_t(v); total += v;
    }
    s.market.total_collateral = total;
    s.market.test_faucet = genesis.test_faucet;
  }
#endif
#if TC_MAKER_SLOTS
  bank_init(s.bank); s.slot_capacity = ORDERS;
#if defined(TC_SLOTS_TEST_ASSIGN)
  // Test builds only (the runtime's engine run): slot 0 assigned to account 0
  // at genesis, as reference.assign_slot does (no stake logic, spec 2 brief).
  s.bank.slots[0].owner = 0; s.bank.slots[0].d_owner = s.bank.d + 1; s.bank.slots[0].t_owner = 0;
#endif
#endif
  merkle::transcript_init(s.transcript);
#if TC_FORMAT_B
  (void)genesis; // s.history (zero here) is the last event's leaf under B (record)
#else
  merkle::transcript_root(s.transcript, genesis.id, market, s.history);
#endif
}
