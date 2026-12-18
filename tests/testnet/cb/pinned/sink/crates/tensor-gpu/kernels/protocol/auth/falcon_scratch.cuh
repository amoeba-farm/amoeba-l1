// Part of auth.cuh, included only from there (inside namespace tc::auth).
// Falcon session keys (their pool, reads and writes, the det512 check), the slot bank (TC_MAKER_SLOTS),
// the Scratch, whole-state copies, the hashing of outcomes and results, and init.

// Falcon session keys (docs/keys-and-identity.md,
// "Sessions"): the 897 bytes of each Falcon session's key, by session slot, two ways a slot, each way tagged with the
// sha256 of the key it holds. Outside the state and outside consensus, like opened_keys and the lazy Ed25519 points:
// the state commits the key's hash (Session.key) and its way (session_way); one sink module is one validator. Written
// only by a GRANT_KEYED 0x02 that installs into slot k (apply_with, after every refusal, before the first change), into
// the way the session the executing state holds in slot k does NOT use (way 0 when that slot is new or its session is
// not a Falcon session), and by a carried session at a term's opening, into the way its record names (open_carried).
// So the executing state, and every state after it, never names an overwritten key: the way overwritten held the key
// of a session slot k held before the one being replaced, gone from the state (a session is found by account and id,
// so a request of it is UNKNOWN_SESSION before any key is read). A reader takes the way the record names and checks the
// tag equals Session.key and that the entry did not change while it read it (`version`: odd while written); otherwise
// CORRUPT_STATE (the validator stops, as for a root key it cannot name). A full physical pool also stops this validator.
// Residual risk (the build record): an OLDER state than the executing one (a bank a discard returns to, a node's start a
// re-run goes back to) names a key a later grant overwrote when slot k was granted twice after it, which needs a full
// session table, slot k twice the oldest revoked one, and then the discard; that validator stops.
#ifndef TC_FALCON_SESSION_SLOTS
#ifdef TC_TRAFFIC_SESSIONS
#define TC_FALCON_SESSION_SLOTS TC_TRAFFIC_SESSIONS
#else
#define TC_FALCON_SESSION_SLOTS 64
#endif
#endif
constexpr uint32_t FALCON_SLOTS = TC_FALCON_SESSION_SLOTS, FALCON_WAYS = 2;
static_assert(FALCON_SLOTS >= 1, "room for Falcon session keys");
struct FalconKey {
  uint32_t version;                                // even: stable; odd: being written
  uint8_t tag[32];                                 // sha256 of key; all zero: never written
  uint8_t key[crypto::falcon::PUBLIC_BYTES];
  uint8_t pad[(16 - (4 + 32 + crypto::falcon::PUBLIC_BYTES) % 16) % 16 - 4];
  uint32_t account;  // logical slot * 2 + way, for compact checkpoint readback
};
static_assert(sizeof(FalconKey) % 16 == 0 && offsetof(FalconKey, tag) == 4 && offsetof(FalconKey, key) == 36 &&
              offsetof(FalconKey, account) + 4 == sizeof(FalconKey),
              "a Falcon key entry: version, tag, key (checkpoint layout words 54..57)");
#ifndef TC_FALCON_KEY_POOL
#define TC_FALCON_KEY_POOL 16384
#endif
// The Falcon session keys a term may install (PoolCounts.falcon: those its opening carried in and those its grants
// wrote): a Falcon grant past it is a market rejection, NO_FREE_SLOT (apply_with). Below the pool by the room a
// discarded speculation's entries may take; no cap when the pool holds both ways of every session slot.
#ifndef TC_FALCON_INSTALL_CAP
#define TC_FALCON_INSTALL_CAP (TC_FALCON_KEY_POOL / 4 * 3)   // three quarters of the pool: 12,288 of 16,384
#endif
static_assert(TC_FALCON_KEY_POOL > 0);
constexpr uint32_t FALCON_POOL_CAP = TC_FALCON_KEY_POOL < FALCON_SLOTS * 2 ? TC_FALCON_KEY_POOL : FALCON_SLOTS * 2;
static_assert(FALCON_POOL_CAP == FALCON_SLOTS * 2 || TC_FALCON_INSTALL_CAP < FALCON_POOL_CAP,
              "the Falcon keys' cap below the pool");
#ifdef TC_BREAK_KEY_POOL_CAPS
constexpr uint32_t FALCON_INSTALL_CAP = UINT32_MAX;   // Broken build: no cap.
#else
constexpr uint32_t FALCON_INSTALL_CAP = FALCON_POOL_CAP == FALCON_SLOTS * 2 ? UINT32_MAX : TC_FALCON_INSTALL_CAP;
#endif
__device__ FalconKey falcon_keys_pool[FALCON_POOL_CAP];
__device__ uint32_t falcon_key_index[FALCON_SLOTS][2], falcon_key_count;
TC_FN FalconKey* falcon_key_ptr(uint32_t a, uint32_t way) {
  return a < FALCON_SLOTS && way < 2 ? pool_ptr(falcon_keys_pool, falcon_key_index[a][way]) : nullptr;
}
TC_FN FalconKey* falcon_key_alloc(uint32_t a, uint32_t way) {
  return a < FALCON_SLOTS && way < 2 ? pool_alloc(falcon_keys_pool, falcon_key_index[a][way], falcon_key_count, 2 * a + way) : nullptr;
}
__device__ unsigned long long falcon_key_written, falcon_key_busy;   // entries written; writes refused (entry busy)
TC_FN uint32_t falcon_key_version(const FalconKey& e) {
  const uint32_t version = *reinterpret_cast<volatile const uint32_t*>(&e.version);
  __threadfence();
  return version;
}
TC_FN bool same_bytes(const uint8_t* a, const uint8_t* b, uint32_t n) {
  uint32_t i = 0, diff = 0;
  if (!((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3))
    for (; i + 4 <= n; i += 4) diff |= *reinterpret_cast<const uint32_t*>(a + i) ^ *reinterpret_cast<const uint32_t*>(b + i);
  for (; i < n; ++i) diff |= a[i] ^ b[i];
  return !diff;
}

// One read of a Falcon session's key: its bytes and the entry's version when read (falcon_key_kept checks it after use).
struct FalconKeyRead { const FalconKey* entry; const uint8_t* key; uint32_t version; };
// The key Falcon session `v`, in slot `slot` of the executing state, names: false when v is not a Falcon session, its
// slot or way is outside the table, the entry is being written or its tag is not v.key.
TC_FN bool falcon_key_read(const Session& v, uint32_t slot, FalconKeyRead& r) {
  const uint32_t way = session_way(v);
  if (!session_falcon(v) || slot >= FALCON_SLOTS || way >= FALCON_WAYS) return false;
  const auto* entry = falcon_key_ptr(slot, way);
  if (!entry) return false;
  const FalconKey& e = *entry;
  const uint32_t version = falcon_key_version(e);
  if ((version & 1) || !same_bytes(e.tag, v.key, 32)) return false;
  r.entry = entry; r.key = e.key; r.version = version;
  return true;
}
// After a read's key was used: true when the entry did not change meanwhile (else what was read may be torn).
TC_FN bool falcon_key_kept(const FalconKeyRead& r) {
  __threadfence();  // finish the tag/key reads before sampling the version again
  return falcon_key_version(*r.entry) == r.version;
}
// Only the seqlocked tag is needed to rebind a fact. The grant and opening
// loaders checked SHA-256(key) before publishing the tagged bytes.
TC_FN bool falcon_key_tag_present(const Session& v, uint32_t slot) {
  FalconKeyRead read;
  return falcon_key_read(v, slot, read) && falcon_key_kept(read);
}
// Write `key` (897 bytes, whose sha256 the caller has checked is `hash`) into `slot`'s `way`. Nothing is written when the
// way already holds it (the same grant run again: a re-run, another bank). False: slot or way outside the table, or
// another writer holds the entry (two executions writing one way at once: only the residual case above).
constexpr uint32_t FALCON_ALREADY_STORED = UINT32_MAX;
// Reserve all append-only destinations before publishing any key in a window.
// A stable even version is also the rollback token while its bytes are untouched.
TC_FN bool falcon_key_reserve(uint32_t slot, uint32_t way, const uint8_t hash[32], uint32_t& token) {
  token = FALCON_ALREADY_STORED;
  if (slot >= FALCON_SLOTS || way >= FALCON_WAYS) return false;
  auto* entry = falcon_key_alloc(slot, way);
  if (!entry) return false;
  FalconKey& e = *entry;
  const uint32_t version = falcon_key_version(e);
  if (!(version & 1) && equal(e.tag, hash, 32) && falcon_key_version(e) == version) return true;
  if ((version & 1) || atomicCAS(&e.version, version, version + 1) != version) {
    atomicAdd(&falcon_key_busy, 1ull);
    return false;
  }
  token = version;
  return true;
}
TC_FN void falcon_key_publish(uint32_t slot, uint32_t way, uint32_t version, const uint8_t hash[32], const uint8_t* key) {
  if (version == FALCON_ALREADY_STORED) return;
  FalconKey& e = *falcon_key_ptr(slot, way);
  __threadfence();
  for (uint32_t i = 0; i < 32; ++i) e.tag[i] = hash[i];
  for (uint32_t i = 0; i < crypto::falcon::PUBLIC_BYTES; ++i) e.key[i] = key[i];
  __threadfence();
  atomicExch(&e.version, version + 2);
  atomicAdd(&falcon_key_written, 1ull);
}
TC_FN bool falcon_key_write(uint32_t slot, uint32_t way, const uint8_t hash[32], const uint8_t* key) {
  uint32_t token;
  if (!falcon_key_reserve(slot, way, hash, token)) return false;
  falcon_key_publish(slot, way, token, hash, key);
  return true;
}
// A det512 session signature over the request's signed bytes under the key (Falcon-512, as a root's is checked:
// ScalarVerification, apply_key): byte 1 of the signature zero, 2..713 bytes.
#if TC_CB_SLIM_LIVE_SINK
using FalconScratch = crypto::falcon::RowVerifyScratch;
#else
using FalconScratch = crypto::falcon::VerifyScratch;
#endif
TC_FN bool falcon_session_valid(const uint8_t* key, const uint8_t* bytes, const Parsed& p,
                                FalconScratch& scratch) {
  return p.signature_len >= 2 && p.signature[1] == 0 &&
         crypto::falcon::verify(key, crypto::falcon::PUBLIC_BYTES, bytes, p.signed_len, p.signature, p.signature_len,
                                scratch);
}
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
  // After root verification the mixed window borrows control rows for a
  // private pending bucket and the exact key consumed by each kept grant.
#if TC_CB_SLIM_LIVE_SINK
  // Scalar fallbacks verify independently per thread. Queued Falcon rows also
  // retain both decoded polynomials until the consuming warp has joined.
  // Neither phase uses this row's Ed25519 verifier or projected grant key.
  union {
    FalconScratch falcon;
    crypto::ed25519::VerifyScratch ed;
    uint8_t joined_key[crypto::falcon::PUBLIC_BYTES];
    Sha256 memo_hash;
  };
  uint8_t memo_digest[32];  // survives hash/decode until the warp publishes its verdict
#else
  union { crypto::falcon::VerifyScratch falcon; PendingKey pending_bucket[PENDING_WAYS]; };
  union { crypto::ed25519::VerifyScratch ed; uint8_t joined_key[crypto::falcon::PUBLIC_BYTES]; struct { Sha256 memo_hash; uint8_t memo_digest[32]; }; };
#endif
  Parsed parsed;
#if TC_CB_LAZY_KEY_TABLES
  // Lazy key tables: fast::prepare_point is unused; only prepare_work.row (160 B)
  // is needed for public_key_point / canonical_key_point decompression.
  struct { crypto::ed25519::ref10::ge_p3 row; } prepare_work;
#else
  // Room for building a session's table at its grant (fast::prepare): one
  // field element per entry, 8 * 64 / SESSION_TABLE of them.
  crypto::ed25519::ref10::fe prepare_z[8 * 64 / SESSION_TABLE];
  // And the points it works on (fast::PrepareWork), off the device stack.
  crypto::ed25519::fast::PrepareWork prepare_work;
#endif
#if TC_MAKER_SLOTS
  // The placement point at a node's start (slots::slot_epilogue), off the stack.
  slots::EpilogueScratch epilogue;
  slots::PointResult point;
#endif
};
#if !TC_CB_LAZY_KEY_TABLES
static_assert(sizeof(crypto::ed25519::ref10::fe[8 * 64 / SESSION_TABLE]) % 16 == 0 &&
              sizeof(crypto::ed25519::fast::PrepareWork) % 16 == 0, "scratch grows by a multiple of 16");
#else
static_assert(sizeof(crypto::ed25519::ref10::ge_p3) % 16 == 0, "scratch grows by a multiple of 16");
#endif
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
#if TC_UNIFIED
  // The unified engine (contract 14.2): empty (no rows, sections or directory) with the genesis flag; the opening
  // writes the rest. `chain`: the chain's market id (contract 14.1). Its kept trees start rebuilt.
  uni::engine_init(&s.market, genesis.test_faucet);
  s.chain = market;
  uni::kept_reset(s.kept);
#else
  market_init(&s.market, market);
#endif
  // A Falcon-512 public key starts with its header byte 9 (committee.cuh configure); a keyless slot is all zero.
  for (uint32_t a = 0; a < R; ++a) s.roots[a].keyed = genesis.keys[a][0] == 9;
  s.deprecated = genesis.deprecated;
#if TC_UNIFIED
#elif TC_SPOT
  {
    // The spot market's genesis (Genesis above): each root's base and quote, both totals, the grid, the faucet flag.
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
#if TC_WORM_GUARD
  worm::table_init(s.worm);  // no slot assigned (assignment: the sink's tc_live_sink_worm_assign before any range)
#endif
#if TC_WORM_VM && !TC_UNIFIED_WORM_VM
  // (A unified chain's bank is closed by engine_init until its opening: worm/worm_vm_unified.cuh.)
  // No funds, allocations or parameters until the opening's (tc_live_sink_worm_vm_open): every v2 request is refused.
  tc_worm::coreb::init(s.worm_vm, genesis.id, market);
  s.worm_vm_margin_bps = 10000;
  s.worm_vm_units = s.worm_vm_mark_n = 0;
  s.worm_vm_open = 0;
#endif
  merkle::transcript_init(s.transcript);
#if TC_FORMAT_B
  (void)genesis; // s.history (zero here) is the last event's leaf under B (record)
#else
  merkle::transcript_root(s.transcript, genesis.id, market, s.history);
#endif
}
